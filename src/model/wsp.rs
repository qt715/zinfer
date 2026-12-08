use serde::Serialize;
use serde_json::{Map, Value, json};
use std::collections::VecDeque;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub struct WspState {
    pub m: usize,
    pub c: usize,
    pub d: usize,
    pub k_eff: Vec<f32>,
    pub b: Vec<f32>,
    pub steer: Option<Steering>,
    pub version: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Steering {
    pub rank: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub alpha: f32,
}

#[derive(Clone, Debug)]
pub struct WspGuard {
    pub max_abs: f32,
    pub max_rel_change: f32,
    pub max_rank: usize,
    pub max_alpha: f32,
    pub max_snapshots: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WspPatchOutcome {
    pub version: u64,
    pub dry_run: bool,
    pub rel_change_k: f32,
    pub rel_change_b: f32,
    pub steering: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WspError {
    Invalid(String),
    Guard(String),
    NotFound(String),
}

impl fmt::Display for WspError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) | Self::Guard(msg) | Self::NotFound(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for WspError {}

pub type SharedWsp = std::sync::Arc<parking_lot::Mutex<WspEngine>>;

const AUDIT_TAIL: usize = 32;

pub struct WspEngine {
    state: WspState,
    guard: WspGuard,
    snapshots: VecDeque<WspState>,
    audit: Vec<Value>,
}

pub fn k_eff_from_raw(k_raw: &[f32], m: usize, c: usize) -> Vec<f32> {
    let mut out = k_raw.to_vec();
    project_k_eff(&mut out, m, c);
    out
}

fn project_k_eff(k: &mut [f32], m: usize, c: usize) {
    let n = m * c;
    assert_eq!(k.len(), n * n);
    for i in 0..n {
        let block = i / c * c;
        k[i * n + block..i * n + block + c].fill(0.0);
        for j in block + c..n {
            // The average of two finite f32s is finite, even when their sum is not.
            let avg = (0.5 * (f64::from(k[i * n + j]) + f64::from(k[j * n + i]))) as f32;
            k[i * n + j] = avg;
            k[j * n + i] = avg;
        }
    }
}

fn norm(x: &[f32]) -> f64 {
    x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt()
}

fn relative_change(old: &[f32], new: &[f32]) -> f64 {
    let delta = old.iter().zip(new).map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2)).sum::<f64>().sqrt();
    delta / norm(old).max(1e-12)
}

fn object<'a>(v: &'a Value, name: &str) -> Result<&'a Map<String, Value>, WspError> {
    v.as_object().ok_or_else(|| WspError::Invalid(format!("{name} must be an object")))
}

fn scalar(v: &Value, name: &str) -> Result<f32, WspError> {
    let x = v.as_f64().ok_or_else(|| WspError::Invalid(format!("{name} must be a number")))? as f32;
    if !x.is_finite() {
        return Err(WspError::Guard(format!("{name} must be finite")));
    }
    Ok(x)
}

fn required<'a>(obj: &'a Map<String, Value>, key: &str, name: &str) -> Result<&'a Value, WspError> {
    obj.get(key).ok_or_else(|| WspError::Invalid(format!("missing {name}")))
}

fn check_abs(x: &[f32], name: &str, max_abs: f32) -> Result<(), WspError> {
    for (i, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            return Err(WspError::Guard(format!("{name}[{i}] must be finite")));
        }
        if v.abs() > max_abs {
            return Err(WspError::Guard(format!("{name}[{i}] exceeds max_abs={max_abs}")));
        }
    }
    Ok(())
}

fn tensor(v: &Value, count: usize, name: &str, max_abs: f32) -> Result<Vec<f32>, WspError> {
    let arr = v.as_array().ok_or_else(|| WspError::Invalid(format!("{name} must be an array")))?;
    if arr.len() != count {
        return Err(WspError::Invalid(format!("{name} must contain {count} elements, got {}", arr.len())));
    }
    let values = arr.iter().map(|v| scalar(v, name)).collect::<Result<Vec<_>, _>>()?;
    check_abs(&values, name, max_abs)?;
    Ok(values)
}

fn patched_tensor(v: &Value, old: &[f32], name: &str, add: bool, max_abs: f32) -> Result<Vec<f32>, WspError> {
    let mut new = tensor(v, old.len(), name, max_abs)?;
    if add {
        for (v, &o) in new.iter_mut().zip(old) {
            *v += o;
        }
        check_abs(&new, name, max_abs)?;
    }
    Ok(new)
}

impl WspEngine {
    pub fn new(initial: WspState, guard: WspGuard) -> Self {
        Self { state: initial, guard, snapshots: VecDeque::new(), audit: Vec::new() }
    }

    pub fn state(&self) -> &WspState {
        &self.state
    }

    pub fn version(&self) -> u64 {
        self.state.version
    }

    pub fn inspect(&self) -> Value {
        let s = &self.state;
        let n = s.m * s.c;
        let symmetric = (0..n).all(|i| (i + 1..n).all(|j| s.k_eff[i * n + j] == s.k_eff[j * n + i]));
        let zero_blocks = (0..n).all(|i| (i / s.c * s.c..(i / s.c + 1) * s.c).all(|j| s.k_eff[i * n + j] == 0.0));
        let steering = s.steer.as_ref().map(|st| {
            json!({
                "rank": st.rank, "alpha": st.alpha, "a_norm": norm(&st.a), "b_norm": norm(&st.b),
            })
        });
        json!({
            "version": s.version,
            "m": s.m, "c": s.c, "d": s.d,
            "cram": {
                "k_norm": norm(&s.k_eff), "b_norm": norm(&s.b),
                "symmetric": symmetric, "zero_blocks": zero_blocks,
            },
            "steering": steering,
            "snapshots": self.snapshots.iter().map(|s| s.version).collect::<Vec<_>>(),
            "audit_tail": &self.audit[self.audit.len().saturating_sub(AUDIT_TAIL)..],
        })
    }

    fn next_version(&self) -> Result<u64, WspError> {
        self.version().checked_add(1).ok_or_else(|| WspError::Guard("version counter exhausted".into()))
    }

    fn steering(&self, v: &Value) -> Result<Option<Steering>, WspError> {
        if v.is_null() {
            return Ok(None);
        }
        let obj = object(v, "steering")?;
        let rank = required(obj, "rank", "steering.rank")?
            .as_u64()
            .and_then(|r| usize::try_from(r).ok())
            .filter(|&r| r > 0)
            .ok_or_else(|| WspError::Invalid("steering.rank must be a positive integer".into()))?;
        if rank > self.guard.max_rank {
            return Err(WspError::Guard(format!("steering.rank exceeds max_rank={}", self.guard.max_rank)));
        }
        let alpha = scalar(required(obj, "alpha", "steering.alpha")?, "steering.alpha")?;
        if alpha.abs() > self.guard.max_alpha {
            return Err(WspError::Guard(format!("steering.alpha exceeds max_alpha={}", self.guard.max_alpha)));
        }
        let count = rank.checked_mul(self.state.d).ok_or_else(|| WspError::Invalid("steering shape overflows".into()))?;
        let a = tensor(required(obj, "a", "steering.a")?, count, "steering.a", self.guard.max_abs)?;
        let b = tensor(required(obj, "b", "steering.b")?, count, "steering.b", self.guard.max_abs)?;
        Ok(Some(Steering { rank, a, b, alpha }))
    }

    fn check_relative_change(&self, old: &[f32], new: &[f32], name: &str) -> Result<f32, WspError> {
        let change = relative_change(old, new);
        if change > f64::from(self.guard.max_rel_change) {
            return Err(WspError::Guard(format!("{name} relative change {change} exceeds max_rel_change={}", self.guard.max_rel_change)));
        }
        Ok(change as f32)
    }

    pub fn apply_patch(&mut self, body: &Value) -> Result<WspPatchOutcome, WspError> {
        let body = object(body, "patch")?;
        let dry_run =
            body.get("dry_run").map_or(Ok(false), |v| v.as_bool().ok_or_else(|| WspError::Invalid("dry_run must be a boolean".into())))?;
        let note = body.get("note").map_or(Ok(""), |v| v.as_str().ok_or_else(|| WspError::Invalid("note must be a string".into())))?;
        let mut k = None;
        let mut b = None;
        if let Some(cram) = body.get("cram") {
            let cram = object(cram, "cram")?;
            let add = match cram.get("mode") {
                None => false,
                Some(v) => match v.as_str() {
                    Some("replace") => false,
                    Some("add") => true,
                    _ => return Err(WspError::Invalid("cram.mode must be replace or add".into())),
                },
            };
            if cram.contains_key("k_eff") && cram.contains_key("k_raw") {
                return Err(WspError::Invalid("provide only one of cram.k_eff and cram.k_raw".into()));
            }
            if let Some(v) = cram.get("k_eff").or_else(|| cram.get("k_raw")) {
                let name = if cram.contains_key("k_eff") { "cram.k_eff" } else { "cram.k_raw" };
                let mut raw = patched_tensor(v, &self.state.k_eff, name, add, self.guard.max_abs)?;
                project_k_eff(&mut raw, self.state.m, self.state.c);
                k = Some(raw);
            }
            if let Some(v) = cram.get("b") {
                b = Some(patched_tensor(v, &self.state.b, "cram.b", add, self.guard.max_abs)?);
            }
        }
        let steering = body.get("steering").map(|v| self.steering(v)).transpose()?;
        if k.is_none() && b.is_none() && steering.is_none() {
            return Err(WspError::Invalid("patch must include a CRAM tensor or steering".into()));
        }
        let rel_change_k = k.as_ref().map_or(Ok(0.0), |k| self.check_relative_change(&self.state.k_eff, k, "cram.k_eff"))?;
        let rel_change_b = b.as_ref().map_or(Ok(0.0), |b| self.check_relative_change(&self.state.b, b, "cram.b"))?;
        let has_steering = steering.as_ref().map_or(self.state.steer.is_some(), Option::is_some);
        let version = if dry_run { self.version() } else { self.next_version()? };
        let outcome = WspPatchOutcome { version, dry_run, rel_change_k, rel_change_b, steering: has_steering };
        if !dry_run {
            if self.guard.max_snapshots > 0 {
                if self.snapshots.len() == self.guard.max_snapshots {
                    self.snapshots.pop_front();
                }
                self.snapshots.push_back(self.state.clone());
            }
            if let Some(k) = k {
                self.state.k_eff = k;
            }
            if let Some(b) = b {
                self.state.b = b;
            }
            if let Some(st) = steering {
                self.state.steer = st;
            }
            self.state.version = version;
            self.audit.push(json!({"version": version, "action": "patch", "note": note,
                "rel_change_k": rel_change_k, "rel_change_b": rel_change_b, "steering": has_steering}));
        }
        Ok(outcome)
    }

    pub fn rollback(&mut self, body: &Value) -> Result<u64, WspError> {
        let body = object(body, "rollback")?;
        let snapshot = match body.get("version") {
            Some(v) => {
                let version = v.as_u64().ok_or_else(|| WspError::Invalid("version must be a nonnegative integer".into()))?;
                self.snapshots
                    .iter()
                    .find(|s| s.version == version)
                    .ok_or_else(|| WspError::NotFound(format!("unknown snapshot version {version}")))?
            }
            None => self.snapshots.back().ok_or_else(|| WspError::NotFound("no WSP snapshots".into()))?,
        };
        let version = self.next_version()?;
        let restored_version = snapshot.version;
        self.state = snapshot.clone();
        self.state.version = version;
        self.audit.push(json!({"version": version, "action": "rollback", "restored_version": restored_version}));
        Ok(version)
    }
}
