//! DRY ("Don't Repeat Yourself") n-gram sequence-extension penalty — exact port of
//! `warp_engine.sampling.compute_dry_penalties` (llama.cpp / ik_llama.cpp semantics).

use std::collections::HashSet;

use super::params::{SamplingParams, SpecialTokenIds};

#[derive(Debug, Clone)]
pub struct DryConfig {
    pub multiplier: f32,
    pub base: f32,
    pub allowed_length: usize,
    pub penalty_last_n: usize,
    pub breakers: HashSet<u32>,
    /// Sequence breakers used inside `<think>` (omits `\n` so multi-line reasoning loops don't escape DRY).
    pub think_breakers: HashSet<u32>,
}

impl Default for DryConfig {
    fn default() -> Self {
        Self::from_params(&SamplingParams::default(), &SpecialTokenIds::default())
    }
}

impl DryConfig {
    pub fn from_params(params: &SamplingParams, specials: &SpecialTokenIds) -> Self {
        Self {
            multiplier: params.dry_multiplier,
            base: params.dry_base,
            allowed_length: params.dry_allowed_length,
            penalty_last_n: params.dry_penalty_last_n,
            breakers: specials.dry_breakers.clone(),
            think_breakers: specials.think_dry_breakers.clone(),
        }
    }
}

/// Inline stack-resident breaker lookup for small sets (<= 16 tokens, avoiding SipHash in
/// the inner n-gram scan), falling back to `&HashSet<u32>` for larger custom sets.
struct FastBreakers<'a> {
    inline: [u32; 16],
    len: usize,
    fallback: Option<&'a HashSet<u32>>,
}

impl<'a> FastBreakers<'a> {
    #[inline]
    fn new(set: &'a HashSet<u32>) -> Self {
        if set.len() <= 16 {
            let mut inline = [0u32; 16];
            let mut len = 0usize;
            for &tok in set {
                inline[len] = tok;
                len += 1;
            }
            Self { inline, len, fallback: None }
        } else {
            Self { inline: [0; 16], len: 0, fallback: Some(set) }
        }
    }

    #[inline]
    fn contains(&self, tok: u32) -> bool {
        match self.fallback {
            Some(fb) => fb.contains(&tok),
            None => self.inline[..self.len].contains(&tok),
        }
    }
}

/// Fills `out` with `(next_token, logit_penalty)` pairs (cleared first). `scratch` holds
/// `(candidate, max_match_len)` and is reused across calls (no per-step allocation once warm).
pub fn compute_dry_penalties(
    recent: &[u32],
    cfg: &DryConfig,
    breakers: &HashSet<u32>,
    scratch: &mut Vec<(u32, usize)>,
    out: &mut Vec<(u32, f32)>,
) {
    out.clear();
    scratch.clear();
    if cfg.multiplier <= 0.0 || recent.len() < cfg.allowed_length.max(2) {
        return;
    }
    let win =
        if cfg.penalty_last_n > 0 && recent.len() > cfg.penalty_last_n { &recent[recent.len() - cfg.penalty_last_n..] } else { recent };
    let n = win.len();
    // Starting at index `i <= n - 2`, maximum possible suffix match length is `i + 1 <= n - 1`.
    if n < 2 || n - 1 < cfg.allowed_length || cfg.allowed_length == 0 || cfg.allowed_length > 64 {
        return;
    }
    let fast_breakers = FastBreakers::new(breakers);
    let last_tok = win[n - 1];
    if fast_breakers.contains(last_tok) {
        return;
    }
    // Every extension compares against the same trailing suffix. A breaker in
    // that suffix limits ALL candidates, so check it once instead of inside
    // every prior-occurrence scan. Cap scan length relative to allowed_length
    // so allowed_length > 20 works without unbounded O(n^2) matching.
    let max_scan = n.min((cfg.allowed_length + 12).clamp(20, 64));
    let suffix_len = (1..max_scan).find(|&s| fast_breakers.contains(win[n - 1 - s])).unwrap_or(max_scan);
    if suffix_len < cfg.allowed_length {
        return;
    }
    let min_i = cfg.allowed_length.saturating_sub(1);
    // Scan backwards for prior occurrences of `last_tok` at index iu (followed by candidate win[iu+1]).
    for iu in (min_i..=n - 2).rev() {
        if win[iu] == last_tok {
            let cand = win[iu + 1];
            if !fast_breakers.contains(cand) {
                let mut match_len = 1usize;
                let max_ext = iu.min(suffix_len - 1);
                for s in 1..=max_ext {
                    let prev = win[iu - s];
                    if prev != win[n - 1 - s] {
                        break;
                    }
                    match_len += 1;
                }
                if match_len >= cfg.allowed_length {
                    match scratch.iter_mut().find(|(c, _)| *c == cand) {
                        Some(e) => {
                            if match_len > e.1 {
                                e.1 = match_len;
                            }
                        }
                        None => scratch.push((cand, match_len)),
                    }
                }
            }
        }
    }
    for &(tok, mlen) in scratch.iter() {
        let exp = (mlen - cfg.allowed_length).min(12) as i32;
        out.push((tok, cfg.multiplier * cfg.base.powi(exp)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dry_handles_window_shorter_than_allowed_length_and_large_breakers() {
        let cfg = DryConfig { multiplier: 0.8, base: 1.75, allowed_length: 4, penalty_last_n: 3, ..Default::default() };
        let recent = [1u32, 2, 3, 4, 5, 1, 2, 3, 4];
        let mut scratch = Vec::new();
        let mut out = Vec::new();
        let breakers = HashSet::new();
        compute_dry_penalties(&recent, &cfg, &breakers, &mut scratch, &mut out);
        assert!(out.is_empty());

        // > 16 breakers exercises the HashSet fallback path.
        let many_breakers: HashSet<u32> = (100..125).collect();
        let cfg2 = DryConfig { multiplier: 1.0, base: 2.0, allowed_length: 2, penalty_last_n: 64, ..Default::default() };
        let seq = [10u32, 20, 30, 100, 10, 20];
        compute_dry_penalties(&seq, &cfg2, &many_breakers, &mut scratch, &mut out);
        assert_eq!(out, vec![(30, 1.0)]);

        // Breaker at candidate blocks penalty.
        let seq_blk = [10u32, 20, 105, 10, 20];
        compute_dry_penalties(&seq_blk, &cfg2, &many_breakers, &mut scratch, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn dry_caps_match_len_and_exponent() {
        let cfg = DryConfig { multiplier: 0.5, base: 2.0, allowed_length: 2, penalty_last_n: 128, ..Default::default() };
        let mut seq = Vec::new();
        for i in 1..=25u32 {
            seq.push(i);
        }
        seq.push(99);
        for i in 1..=25u32 {
            seq.push(i);
        }
        let mut scratch = Vec::new();
        let mut out = Vec::new();
        compute_dry_penalties(&seq, &cfg, &HashSet::new(), &mut scratch, &mut out);
        // match_len caps at 20, exp = (20 - 2).min(12) = 12 => 0.5 * 2^12 = 2048.0.
        assert_eq!(out, vec![(99, 0.5 * 2.0f32.powi(12))]);
    }

    #[test]
    fn dry_supports_allowed_length_above_20() {
        let cfg = DryConfig { multiplier: 0.5, base: 2.0, allowed_length: 24, penalty_last_n: 256, ..Default::default() };
        let mut seq: Vec<u32> = (1..=25).collect();
        seq.push(999);
        seq.extend(1..=25);
        let mut scratch = Vec::new();
        let mut out = Vec::new();
        compute_dry_penalties(&seq, &cfg, &HashSet::new(), &mut scratch, &mut out);
        // 25-token match with allowed_length=24 -> exp=1 -> 0.5 * 2^1 = 1.0.
        assert_eq!(out, vec![(999, 1.0)]);
    }
}
