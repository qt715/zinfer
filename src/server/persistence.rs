use anyhow::{Result, bail};
use parking_lot::Mutex;
use regex::Regex;
use rusqlite::{Connection, OptionalExtension, Row, params};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeSet, HashSet};
use std::path::Path;
use std::sync::LazyLock;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UserPreference {
    pub id: i64,
    pub category: String,
    pub pattern: String,
    pub policy: String,
    pub note: String,
    pub match_count: i64,
    pub created_at: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlaybookEntry {
    pub id: i64,
    pub title: String,
    pub body: String,
    pub tags: Vec<String>,
    pub created_at: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WspAuditRow {
    pub id: i64,
    pub version: u64,
    pub action: String,
    pub detail: Value,
    pub created_at: f64,
}

pub struct Store {
    conn: Mutex<Connection>,
}

static TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-z0-9]+").unwrap());
static WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"[^\s'"`]+"#).unwrap());

fn tokens(text: &str) -> HashSet<String> {
    let low = text.to_lowercase();
    TOKEN_RE.find_iter(&low).map(|m| m.as_str()).filter(|t| t.len() >= 2).map(String::from).collect()
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// Whole-string shell glob: `*`, `?`, `[seq]`, `[!seq]` (case-sensitive).
pub fn fnmatch(name: &str, pat: &str) -> bool {
    fn class_match(p: &[char], mut i: usize, c: char) -> Option<(bool, usize)> {
        i += 1;
        let negate = i < p.len() && p[i] == '!';
        if negate {
            i += 1;
        }
        let start = i;
        let mut matched = false;
        while i < p.len() && (p[i] != ']' || i == start) {
            if i + 2 < p.len() && p[i + 1] == '-' && p[i + 2] != ']' {
                matched |= p[i] <= c && c <= p[i + 2];
                i += 3;
            } else {
                matched |= p[i] == c;
                i += 1;
            }
        }
        (i < p.len()).then_some((matched != negate, i + 1))
    }

    let n: Vec<char> = name.chars().collect();
    let p: Vec<char> = pat.chars().collect();
    let (mut ni, mut pi) = (0, 0);
    let mut star = None;
    while ni < n.len() {
        if p.get(pi) == Some(&'*') {
            pi += 1;
            star = Some((ni, pi));
            continue;
        }
        let (matches, next) = match p.get(pi) {
            Some('?') => (true, pi + 1),
            Some('[') => class_match(&p, pi, n[ni]).unwrap_or((n[ni] == '[', pi + 1)),
            Some(&c) => (n[ni] == c, pi + 1),
            None => (false, pi),
        };
        if matches {
            ni += 1;
            pi = next;
        } else if let Some((at, after)) = star {
            ni = at + 1;
            pi = after;
            star = Some((ni, after));
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|&c| c == '*')
}

fn json_column<T: serde::de::DeserializeOwned>(row: &Row<'_>, col: usize) -> rusqlite::Result<T> {
    let text: String = row.get(col)?;
    serde_json::from_str(&text).map_err(|e| rusqlite::Error::FromSqlConversionFailure(col, rusqlite::types::Type::Text, Box::new(e)))
}

fn playbook_row(row: &Row<'_>) -> rusqlite::Result<PlaybookEntry> {
    Ok(PlaybookEntry { id: row.get(0)?, title: row.get(1)?, body: row.get(2)?, tags: json_column(row, 3)?, created_at: row.get(4)? })
}

impl Store {
    fn initialize(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS user_preferences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL, pattern TEXT NOT NULL, policy TEXT NOT NULL, note TEXT NOT NULL,
                match_count INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL);
             CREATE INDEX IF NOT EXISTS idx_pref_cat ON user_preferences(category, policy);
             CREATE TABLE IF NOT EXISTS playbook (
                id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, body TEXT NOT NULL,
                tags TEXT NOT NULL, created_at REAL NOT NULL);
             CREATE TABLE IF NOT EXISTS wsp_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT, version INTEGER NOT NULL, action TEXT NOT NULL,
                detail TEXT NOT NULL, created_at REAL NOT NULL);",
        )?;
        Ok(Self { conn: Mutex::new(conn) })
    }

    pub fn open(path: &Path) -> Result<Self> {
        Self::initialize(Connection::open(path)?)
    }

    pub fn in_memory() -> Result<Self> {
        Self::initialize(Connection::open_in_memory()?)
    }

    pub fn add_preference(&self, category: &str, pattern: &str, policy: &str, note: &str) -> Result<i64> {
        if !matches!(policy, "confirm" | "allow" | "deny") {
            bail!("Unsupported policy={policy:?}; expected confirm|allow|deny.");
        }
        let conn = self.conn.lock();
        let existing: Option<i64> = conn
            .query_row("SELECT id FROM user_preferences WHERE category = ?1 AND pattern = ?2", params![category, pattern], |r| r.get(0))
            .optional()?;
        if let Some(id) = existing {
            conn.execute("UPDATE user_preferences SET policy = ?1, note = ?2 WHERE id = ?3", params![policy, note, id])?;
            return Ok(id);
        }
        conn.execute(
            "INSERT INTO user_preferences (category, pattern, policy, note, match_count, created_at) VALUES (?1, ?2, ?3, ?4, 0, ?5)",
            params![category, pattern, policy, note, now()],
        )?;
        Ok(conn.last_insert_rowid())
    }

    pub fn list_preferences(&self) -> Result<Vec<UserPreference>> {
        let conn = self.conn.lock();
        let mut st = conn.prepare(
            "SELECT id, category, pattern, policy, note, match_count, created_at FROM user_preferences ORDER BY created_at DESC, id DESC",
        )?;
        let rows = st.query_map([], |r| {
            Ok(UserPreference {
                id: r.get(0)?,
                category: r.get(1)?,
                pattern: r.get(2)?,
                policy: r.get(3)?,
                note: r.get(4)?,
                match_count: r.get(5)?,
                created_at: r.get(6)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn match_preferences(&self, query: &str) -> Result<Vec<UserPreference>> {
        let q_toks = tokens(query);
        let q_low = query.to_lowercase();
        let q_words: Vec<_> = WORD_RE.find_iter(&q_low).map(|m| m.as_str()).collect();
        let mut scored = Vec::new();
        for pref in self.list_preferences()? {
            let pat_low = pref.pattern.to_lowercase();
            let p_toks = tokens(&format!("{} {} {}", pref.category, pref.pattern, pref.note));
            let inter = q_toks.intersection(&p_toks).count();
            let union = q_toks.union(&p_toks).count().max(1);
            let jaccard = inter as f64 / union as f64;
            let sub_hit: f64 = if q_low.contains(&pat_low) { 0.40 } else { 0.0 };
            let glob_hit: f64 = if q_words.iter().any(|w| fnmatch(w, &pat_low)) { 0.50 } else { 0.0 };
            let token_recall = inter as f64 / tokens(&pref.pattern).len().max(1) as f64;
            let score = jaccard.max(0.55 * token_recall) + sub_hit.max(glob_hit);
            if score >= 0.15 {
                scored.push((score, pref));
            }
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let matched: Vec<_> = scored.into_iter().take(3).map(|(_, p)| p).collect();
        if !matched.is_empty() {
            let mut conn = self.conn.lock();
            let tx = conn.transaction()?;
            for p in &matched {
                tx.execute("UPDATE user_preferences SET match_count = match_count + 1 WHERE id = ?1", params![p.id])?;
            }
            tx.commit()?;
        }
        Ok(matched)
    }

    pub fn add_playbook_entry(&self, title: &str, body: &str, tags: &[String]) -> Result<i64> {
        let tags = serde_json::to_string(tags)?;
        let conn = self.conn.lock();
        conn.execute("INSERT INTO playbook (title, body, tags, created_at) VALUES (?1, ?2, ?3, ?4)", params![title, body, tags, now()])?;
        Ok(conn.last_insert_rowid())
    }

    pub fn search_playbook(&self, query: &str, limit: usize) -> Result<Vec<PlaybookEntry>> {
        let terms: BTreeSet<_> = query.split_whitespace().map(str::to_lowercase).collect();
        let patterns: Vec<_> = terms
            .iter()
            .map(|term| {
                // Search user terms literally; only these surrounding wildcards are intentional.
                let mut pattern = String::from("%");
                for c in term.chars() {
                    if matches!(c, '%' | '_' | '\\') {
                        pattern.push('\\');
                    }
                    pattern.push(c);
                }
                pattern.push('%');
                pattern
            })
            .collect();
        let patterns = serde_json::to_string(&patterns)?;
        let limit = i64::try_from(limit).unwrap_or(i64::MAX);
        let conn = self.conn.lock();
        // Each term can contribute one match in each of title, body, and tags.
        let mut st = conn.prepare(
            "WITH terms AS (SELECT value AS pattern FROM json_each(?1)), ranked AS (
                 SELECT p.*, COALESCE((SELECT SUM((p.title LIKE pattern ESCAPE '\\') +
                     (p.body LIKE pattern ESCAPE '\\') + (p.tags LIKE pattern ESCAPE '\\')) FROM terms), 0) AS score
                 FROM playbook p
             ) SELECT id, title, body, tags, created_at FROM ranked
             WHERE score > 0 OR NOT EXISTS (SELECT 1 FROM terms)
             ORDER BY score DESC, created_at DESC, id DESC LIMIT ?2",
        )?;
        let rows = st.query_map(params![patterns, limit], playbook_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn list_playbook(&self) -> Result<Vec<PlaybookEntry>> {
        let conn = self.conn.lock();
        let mut st = conn.prepare("SELECT id, title, body, tags, created_at FROM playbook ORDER BY created_at DESC, id DESC")?;
        let rows = st.query_map([], playbook_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn log_wsp_event(&self, version: u64, action: &str, detail: &Value) -> Result<i64> {
        let detail = serde_json::to_string(detail)?;
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO wsp_audit (version, action, detail, created_at) VALUES (?1, ?2, ?3, ?4)",
            params![version, action, detail, now()],
        )?;
        Ok(conn.last_insert_rowid())
    }

    pub fn wsp_audit(&self, limit: usize) -> Result<Vec<WspAuditRow>> {
        let limit = i64::try_from(limit).unwrap_or(i64::MAX);
        let conn = self.conn.lock();
        let mut st = conn.prepare("SELECT id, version, action, detail, created_at FROM wsp_audit ORDER BY id DESC LIMIT ?1")?;
        let rows = st.query_map([limit], |r| {
            Ok(WspAuditRow { id: r.get(0)?, version: r.get(1)?, action: r.get(2)?, detail: json_column(r, 3)?, created_at: r.get(4)? })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }
}
