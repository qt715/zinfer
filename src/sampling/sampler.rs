//! Sparse GPU logit edits and a shared CPU sampling distribution for GPU candidates and full vocabularies.

use super::{DryConfig, SamplingParams, SamplingState, compute_dry_penalties};
use rand::Rng;
use std::cell::RefCell;

#[derive(Default)]
struct DryScratch {
    matches: Vec<(u32, usize)>,
    penalties: Vec<(u32, f32)>,
}

thread_local! {
    static DRY_SCRATCH: RefCell<DryScratch> = RefCell::new(DryScratch::default());
    static CPU_PENALTIES: RefCell<Vec<PenaltyEntry>> = const { RefCell::new(Vec::new()) };
    static CPU_IDS: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    static WEIGHTS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

pub const MAX_GPU_TOPK: usize = 1024;
/// Upper bound on top-k extracted per draft step for stochastic speculative rejection sampling.
/// Qwen4's official `top_k = 20` fits well inside this bound with exact support match.
pub const MAX_DRAFT_TOPK: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PenaltyEntry {
    pub id: i32,
    pub mul: f32,
    pub add: f32,
}

fn tail(tokens: &[u32], n: usize) -> &[u32] {
    &tokens[tokens.len().saturating_sub(n)..]
}

/// Logistic context-length scaling factor in `[0, 1]`: `0.5` at `midpoint`, steepness `scale`.
#[inline]
pub fn ctx_penalty_logistic(context_len: usize, midpoint: usize, scale: f32) -> f32 {
    if scale <= 0.0 {
        return if context_len >= midpoint { 1.0 } else { 0.0 };
    }
    let x = ((context_len as f32 - midpoint as f32) / scale).clamp(-60.0, 60.0);
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn effective_dry_multiplier(params: &SamplingParams, state: &SamplingState, context_len: usize) -> f32 {
    if effective_temp_and_min_p(params, state).0 <= 0.0 || state.in_tool_call {
        return 0.0;
    }
    let boost = if params.ctx_dry_boost > 0.0 {
        ctx_penalty_logistic(context_len, params.ctx_penalty_midpoint, params.ctx_penalty_scale) * params.ctx_dry_boost
    } else {
        0.0
    };
    (params.dry_multiplier + boost).max(0.0)
}

/// History is the entire prior sequence; generated tokens are its completion suffix. Base
/// repetition sees the history window, whereas presence, frequency, DRY, and context-scaled
/// repetition boosts only see completion tokens so long-context prompt copying stays intact.
pub fn build_penalties(
    params: &SamplingParams,
    state: &SamplingState,
    history: &[u32],
    generated: &[u32],
    dry_breakers: &DryConfig,
    out: &mut Vec<PenaltyEntry>,
) {
    out.clear();
    let sampled = effective_temp_and_min_p(params, state).0 > 0.0;
    // Skip context-scaled anti-loop boosts during tool calls so repeating JSON/code syntax is preserved.
    let ctx_active = sampled && !state.in_tool_call;
    let ctx_g = if ctx_active && (params.ctx_dry_boost > 0.0 || params.ctx_rep_boost > 0.0 || params.ctx_presence_boost > 0.0) {
        ctx_penalty_logistic(history.len(), params.ctx_penalty_midpoint, params.ctx_penalty_scale)
    } else {
        0.0
    };
    let eff_presence = params.presence_penalty + if ctx_active { ctx_g * params.ctx_presence_boost } else { 0.0 };
    if eff_presence != 0.0 || params.frequency_penalty != 0.0 {
        out.extend(tail(generated, params.penalty_window).iter().map(|&id| PenaltyEntry { id: id as i32, mul: 1.0, add: 1.0 }));
        out.sort_unstable_by_key(|e| e.id);
        out.dedup_by(|a, b| {
            if a.id == b.id {
                b.add += a.add;
                true
            } else {
                false
            }
        });
        for entry in out.iter_mut() {
            entry.add = eff_presence + params.frequency_penalty * entry.add;
        }
    }
    if params.repetition_penalty != 1.0 && params.repetition_penalty > 0.0 {
        out.extend(tail(history, params.penalty_window).iter().map(|&id| PenaltyEntry {
            id: id as i32,
            mul: params.repetition_penalty,
            add: 0.0,
        }));
    }
    if ctx_active && params.ctx_rep_boost > 0.0 {
        let eff_gen_rep = params.repetition_penalty + ctx_g * params.ctx_rep_boost;
        if eff_gen_rep != 1.0 && eff_gen_rep > 0.0 {
            out.extend(tail(generated, params.penalty_window).iter().map(|&id| PenaltyEntry {
                id: id as i32,
                mul: eff_gen_rep,
                add: 0.0,
            }));
        }
    }
    // DRY is skipped during tool calls so repeating code/JSON syntax is not suppressed.
    let eff_dry_mul = if ctx_active { (params.dry_multiplier + ctx_g * params.ctx_dry_boost).max(0.0) } else { 0.0 };
    if eff_dry_mul > 0.0 {
        let cfg = DryConfig {
            multiplier: eff_dry_mul,
            base: params.dry_base,
            allowed_length: params.dry_allowed_length,
            penalty_last_n: params.dry_penalty_last_n,
            breakers: Default::default(),
            think_breakers: Default::default(),
        };
        let breakers = if state.in_think && !dry_breakers.think_breakers.is_empty() {
            &dry_breakers.think_breakers
        } else {
            &dry_breakers.breakers
        };
        DRY_SCRATCH.with_borrow_mut(|s| {
            compute_dry_penalties(generated, &cfg, breakers, &mut s.matches, &mut s.penalties);
            out.extend(s.penalties.iter().map(|&(id, add)| PenaltyEntry { id: id as i32, mul: 1.0, add }));
        });
    }
    out.sort_unstable_by_key(|e| e.id);
    out.dedup_by(|a, b| {
        if a.id != b.id {
            return false;
        }
        // Pick the stronger multiplicative penalty deterministically regardless of unstable sort order.
        if a.mul != 1.0 && (b.mul == 1.0 || (a.mul - 1.0).abs() > (b.mul - 1.0).abs()) {
            b.mul = a.mul;
        }
        b.add += a.add;
        true
    });
}

#[inline]
pub fn effective_temp_and_min_p(params: &SamplingParams, state: &SamplingState) -> (f32, f32) {
    if let Some(ct) = params.code_temperature
        && (!state.in_think || state.in_tool_call)
        && params.temperature > 0.0
    {
        // Preserve caller/official `min_p` rather than silently injecting a non-zero floor.
        (ct, params.min_p)
    } else {
        (params.temperature, params.min_p)
    }
}

/// GPU penalties and the no-tools guard are applied before extraction, so no candidate padding is needed.
pub fn recommended_gpu_topk(params: &SamplingParams, state: &SamplingState) -> usize {
    if effective_temp_and_min_p(params, state).0 <= 0.0 {
        1
    } else if params.top_k > 0 {
        (params.top_k as usize).min(MAX_GPU_TOPK)
    } else {
        MAX_GPU_TOPK
    }
}

#[inline]
fn sample_sorted<R: Rng + ?Sized>(
    len: usize,
    candidate: impl Fn(usize) -> (u32, f32),
    params: &SamplingParams,
    state: &mut SamplingState,
    rng: &mut R,
) -> u32 {
    if len == 0 {
        return 0;
    }
    let (first_id, max_logit) = candidate(0);
    let (temperature, min_p) = effective_temp_and_min_p(params, state);
    if temperature <= 0.0 || len == 1 || !max_logit.is_finite() {
        return first_id;
    }
    let n = if params.top_k > 0 { len.min(params.top_k as usize) } else { len };
    // Compute each exponential just once; preserve the original accumulation
    // order and inverse-CDF subtraction semantics for seeded sampling.
    WEIGHTS.with_borrow_mut(|weights| {
        weights.clear();
        weights.extend((0..n).map(|i| ((candidate(i).1 - max_logit) / temperature).exp()));
        let total: f32 = weights.iter().copied().sum();
        let target = params.top_p.clamp(0.0, 1.0) * total;
        let adaptive = params.adaptive_target > 0.0 && params.adaptive_target < 1.0;
        let adj = (2.0 * params.adaptive_target - if state.adaptive_initialized { state.adaptive_ema } else { params.adaptive_target })
            .clamp(0.01, 0.99);
        let adjusted_weight = |w: f32| if adaptive { w * (-4.0 * (w / total - adj).abs()).exp() } else { w };
        let mut prefix = 0.0;
        let mut mass = 0.0;
        let mut kept = 0;
        for (i, &w) in weights.iter().enumerate() {
            if i > 0 && (w < min_p || prefix >= target || w <= 0.0) {
                break;
            }
            prefix += w;
            mass += adjusted_weight(w);
            kept += 1;
        }
        let mut draw = rng.random::<f32>() * mass;
        for (i, &w) in weights[..kept].iter().enumerate() {
            draw -= adjusted_weight(w);
            if draw < 0.0 || i + 1 == kept {
                if adaptive {
                    let p = w / total;
                    state.adaptive_ema = if state.adaptive_initialized {
                        params.adaptive_decay * state.adaptive_ema + (1.0 - params.adaptive_decay) * p
                    } else {
                        p
                    };
                    state.adaptive_initialized = true;
                }
                return candidate(i).0;
            }
        }
        first_id
    })
}

/// Convert sorted descending `(id, logit)` candidates into a normalized sparse probability
/// distribution `[(tok_id, prob)]`, matching `sample_topk_kernel` (`temperature` / `top_k` /
/// `min_p` / `top_p`) exactly.
pub fn topk_candidates_to_probs(
    ids: &[i32],
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: usize,
    out: &mut Vec<(u32, f32)>,
) {
    out.clear();
    let len = ids.iter().take(logits.len()).take_while(|&&id| id >= 0).count();
    if len == 0 {
        return;
    }
    let first_id = ids[0] as u32;
    let max_logit = logits[0];
    if temperature <= 0.0 || len == 1 || !max_logit.is_finite() {
        out.push((first_id, 1.0));
        return;
    }
    let n = if top_k > 0 { len.min(top_k) } else { len };
    WEIGHTS.with_borrow_mut(|weights| {
        weights.clear();
        let mut total = 0.0f32;
        for i in 0..n {
            let l = logits[i];
            let w = if l.is_finite() {
                if l == max_logit { 1.0 } else { ((l - max_logit) / temperature).exp() }
            } else {
                0.0
            };
            weights.push(w);
            total += w;
        }
        if total <= 0.0 || !total.is_finite() {
            out.push((first_id, 1.0));
            return;
        }
        for w in weights.iter_mut() {
            *w /= total;
        }
        let min_weight = min_p * weights[0];
        let nucleus = top_p.clamp(0.0, 1.0);
        let mut retained = 0.0f32;
        let mut keep = 0usize;
        for (i, &p) in weights.iter().enumerate() {
            if !(p > 0.0 && p >= min_weight) {
                break;
            }
            retained += p;
            keep = i + 1;
            if nucleus < 1.0 && retained >= nucleus {
                break;
            }
        }
        if keep == 0 || retained <= 0.0 {
            out.push((first_id, 1.0));
            return;
        }
        let inv = 1.0 / retained;
        out.reserve(keep);
        for i in 0..keep {
            out.push((ids[i] as u32, weights[i] * inv));
        }
    });
}

/// Sample one token from a sparse probability distribution using an explicit `u in [0, 1)`.
pub fn sample_from_probs_with_u(probs: &[(u32, f32)], u: f32) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let total: f32 = probs.iter().map(|&(_, p)| p).sum();
    let mut draw = u.clamp(0.0, 1.0 - f32::EPSILON) * total;
    for &(id, p) in probs {
        draw -= p;
        if draw < 0.0 {
            return id;
        }
    }
    probs[probs.len() - 1].0
}

/// Exact Leviathan/Chen stochastic speculative rejection sampling.
///
/// Given target distribution `target_probs` (`p`), draft token `draft_tok` (`d`), and draft
/// distribution `draft_probs` (`q`, where `d ~ q`):
/// - Accepts `d` with probability `min(1, p(d) / q(d))`, returning `(d, true)`.
/// - On rejection, samples from normalized residual `max(0, p(x) - q(x))`, returning `(x, false)`.
///
/// Marginal output distribution equals `p(x)` identically for any valid `q` (even when `q` is
/// top-k- or draft-vocabulary-truncated relative to `p`).
pub fn rejection_sample_spec<R: Rng + ?Sized>(
    target_probs: &[(u32, f32)],
    draft_tok: u32,
    draft_probs: &[(u32, f32)],
    rng: &mut R,
) -> (u32, bool) {
    if target_probs.is_empty() {
        return (draft_tok, false);
    }
    let p_d = target_probs.iter().find(|&&(id, _)| id == draft_tok).map_or(0.0f32, |&(_, p)| p);
    let q_d = draft_probs.iter().find(|&&(id, _)| id == draft_tok).map_or(0.0f32, |&(_, q)| q);
    if p_d > 0.0 && (q_d <= 0.0 || p_d >= q_d || rng.random::<f32>() * q_d < p_d) {
        return (draft_tok, true);
    }
    let mut res_sum = 0.0f64;
    for &(id, p) in target_probs {
        let q = draft_probs.iter().find(|&&(qid, _)| qid == id).map_or(0.0f32, |&(_, q)| q);
        if p > q {
            res_sum += (p - q) as f64;
        }
    }
    if res_sum > 0.0 {
        let mut draw = rng.random::<f64>() * res_sum;
        let mut last_pos = target_probs[0].0;
        for &(id, p) in target_probs {
            let q = draft_probs.iter().find(|&&(qid, _)| qid == id).map_or(0.0f32, |&(_, q)| q);
            if p > q {
                last_pos = id;
                draw -= (p - q) as f64;
                if draw <= 0.0 {
                    return (id, false);
                }
            }
        }
        return (last_pos, false);
    }
    (sample_from_probs_with_u(target_probs, rng.random::<f32>()), false)
}

/// Exact bottom-up Optimal Block Verification / Traversal Verification for linear draft chains
/// (`arXiv:2505.12398` / Sun et al. `arXiv:2405.03946`).
///
/// Given a draft chain `draft_toks[0..K]` sampled sequentially from `draft_probs[0..K]` (`q_i`)
/// and verified target distributions `target_probs[0..=K]` (`p_i`, where `p_K` is the bonus
/// distribution after `draft_toks[K-1]`):
/// 1. Truncates at the first `eos_id` inside `draft_toks` (if any) at `eff_k = e + 1` so EOS stops
///    generation without ever requiring `p_{e+1}`.
/// 2. Computes top-down cumulative path acceptance probabilities in `f64`:
///    `r[0] = 1.0`, `r[i+1] = min(1.0, r[i] * p_i(d_i) / q_i(d_i))`.
/// 3. Evaluates leaf `eff_k` first (accepting full chain with prob `r[eff_k]`), then traverses
///    bottom-up `i = eff_k - 1` down to `0` using exact residual mass
///    `w_i(x) = max(0, r[i] * p_i(x) - q_i(x))`, `Z_i = sum_x w_i(x)`, and conditional node
///    acceptance probability `p'(X_i) = Z_i / (Z_i + 1 - r[i])`.
///
/// Preserves the exact joint target distribution `prod_i p_i(x_i)` (`TVD = 0.0`) for all `K >= 1`,
/// sparse top-k/shortlist supports, and any temperature, while strictly dominating top-down
/// token-by-token `rejection_sample_spec` in expected accepted tokens whenever downstream
/// `p_j(d_j) > q_j(d_j)` compensates an earlier `p_i(d_i) < q_i(d_i)`.
///
/// Returns `(acc, bonus)` where the emitted tokens are `[draft_toks[0..acc], bonus]`.
pub fn optimal_block_verify_chain_with_u(
    target_probs: &[&[(u32, f32)]],
    draft_toks: &[u32],
    draft_probs: &[&[(u32, f32)]],
    eos_id: Option<u32>,
    u_acc: &[f32],
    u_res: &[f32],
) -> (usize, u32) {
    let raw_k = draft_toks.len().min(draft_probs.len()).min(target_probs.len().saturating_sub(1));
    if raw_k == 0 {
        let u0 = u_res.first().copied().unwrap_or(0.0);
        let tok = target_probs
            .first()
            .filter(|p| !p.is_empty())
            .map_or(0, |p| sample_from_probs_with_u(p, u0));
        return (0, tok);
    }

    // Truncate at first EOS inside `draft_toks` (exact: stopping at EOS is a deterministic function
    // of the target-distributed prefix, and `eff_k` never inspects tokens past EOS).
    let (eff_k, leaf_is_eos) = match eos_id.and_then(|e| draft_toks[..raw_k].iter().position(|&t| t == e)) {
        Some(e_idx) => (e_idx + 1, true),
        None => (raw_k, false),
    };

    // Pass 1: top-down cumulative path acceptance probabilities `r[0..=eff_k]`.
    let mut r = [0.0f64; 17];
    let eff_k = eff_k.min(16);
    r[0] = 1.0;
    for i in 0..eff_k {
        let p_i = target_probs[i];
        let q_i = draft_probs[i];
        if r[i] <= 0.0 || p_i.is_empty() {
            r[i + 1] = 0.0;
            continue;
        }
        let d_i = draft_toks[i];
        let p_d = p_i.iter().find(|&&(id, _)| id == d_i).map_or(0.0f64, |&(_, p)| p as f64);
        let q_d = q_i.iter().find(|&&(id, _)| id == d_i).map_or(0.0f64, |&(_, q)| q as f64);
        if p_d <= 0.0 {
            r[i + 1] = 0.0;
        } else if q_d <= 0.0 {
            r[i + 1] = 1.0;
        } else {
            r[i + 1] = (r[i] * (p_d / q_d)).min(1.0);
        }
    }

    // Pass 2: leaf acceptance check at `eff_k`.
    let u_leaf = u_acc.get(eff_k - 1).copied().unwrap_or(0.0) as f64;
    if r[eff_k] >= 1.0 || (r[eff_k] > 0.0 && u_leaf < r[eff_k]) {
        if leaf_is_eos {
            // `draft_toks[eff_k - 1] == eos_id`: emit `[draft_toks[0..eff_k-1], eos_id]`.
            return (eff_k - 1, draft_toks[eff_k - 1]);
        }
        let u_b = u_res.get(eff_k).copied().unwrap_or(0.0);
        let bonus = if target_probs[eff_k].is_empty() {
            draft_toks[eff_k - 1]
        } else {
            sample_from_probs_with_u(target_probs[eff_k], u_b)
        };
        return (eff_k, bonus);
    }

    // Pass 3: bottom-up traversal `i = eff_k - 1` down to `0`.
    for i in (0..eff_k).rev() {
        let ri = r[i];
        if i > 0 && ri <= 0.0 {
            continue;
        }
        let p_i = target_probs[i];
        let q_i = draft_probs[i];
        if p_i.is_empty() {
            if i == 0 {
                return (0, draft_toks[0]);
            }
            continue;
        }
        let mut z_i = 0.0f64;
        for &(id, pv) in p_i {
            let qv = q_i.iter().find(|&&(qid, _)| qid == id).map_or(0.0f64, |&(_, q)| q as f64);
            let diff = ri * (pv as f64) - qv;
            if diff > 0.0 {
                z_i += diff;
            }
        }
        let accept_node = if i == 0 || ri >= 1.0 {
            true
        } else {
            let denom = z_i + (1.0 - ri);
            let p_prime = if denom > 0.0 { z_i / denom } else { 0.0 };
            let u_i = u_acc.get(i - 1).copied().unwrap_or(0.0) as f64;
            z_i > 0.0 && u_i < p_prime
        };
        if accept_node {
            let u_r = u_res.get(i).copied().unwrap_or(0.0);
            if z_i > 0.0 {
                let mut draw = (u_r as f64) * z_i;
                let mut last_pos = p_i[0].0;
                for &(id, pv) in p_i {
                    let qv = q_i.iter().find(|&&(qid, _)| qid == id).map_or(0.0f64, |&(_, q)| q as f64);
                    let diff = ri * (pv as f64) - qv;
                    if diff > 0.0 {
                        last_pos = id;
                        draw -= diff;
                        if draw <= 0.0 {
                            return (i, id);
                        }
                    }
                }
                return (i, last_pos);
            }
            return (i, sample_from_probs_with_u(p_i, u_r));
        }
    }

    let u0 = u_res.first().copied().unwrap_or(0.0);
    (0, sample_from_probs_with_u(target_probs[0], u0))
}

/// Convenience RNG wrapper around [`optimal_block_verify_chain_with_u`].
pub fn optimal_block_verify_chain<R: Rng + ?Sized>(
    target_probs: &[&[(u32, f32)]],
    draft_toks: &[u32],
    draft_probs: &[&[(u32, f32)]],
    eos_id: Option<u32>,
    rng: &mut R,
) -> (usize, u32) {
    let k = draft_toks.len().min(draft_probs.len()).min(target_probs.len().saturating_sub(1)).min(16);
    let mut u_acc = [0.0f32; 16];
    let mut u_res = [0.0f32; 17];
    for u in &mut u_acc[..k] {
        *u = rng.random::<f32>();
    }
    for u in &mut u_res[..=k] {
        *u = rng.random::<f32>();
    }
    optimal_block_verify_chain_with_u(target_probs, draft_toks, draft_probs, eos_id, &u_acc[..k], &u_res[..=k])
}

/// Sample already-penalised, grammar-masked GPU candidates sorted by descending logit with low-id ties.
pub fn sample_from_topk_candidates<R: Rng + ?Sized>(
    ids: &[i32],
    logits: &[f32],
    params: &SamplingParams,
    state: &mut SamplingState,
    rng: &mut R,
) -> u32 {
    // Padding follows valid candidates in the GPU launcher.
    let n = ids.iter().take(logits.len()).take_while(|&&id| id >= 0).count();
    sample_sorted(n, |i| (ids[i] as u32, logits[i]), params, state, rng)
}

/// CPU fallback. Like the GPU path, the caller applies grammar and control-token masks/forcing
/// first and advances the request state once the token has been chosen.
pub fn sample_next_token<R: Rng + ?Sized>(
    logits: &mut [f32],
    params: &SamplingParams,
    state: &mut SamplingState,
    history: &[u32],
    generated: &[u32],
    dry: &DryConfig,
    rng: &mut R,
) -> u32 {
    CPU_PENALTIES.with_borrow_mut(|entries| {
        build_penalties(params, state, history, generated, dry, entries);
        for entry in entries.iter() {
            if let Some(logit) = logits.get_mut(entry.id as usize) {
                *logit = (if *logit > 0.0 { *logit / entry.mul } else { *logit * entry.mul }) - entry.add;
            }
        }
    });
    if effective_temp_and_min_p(params, state).0 <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |(best, max), (i, &x)| if x > max { (i as u32, x) } else { (best, max) })
            .0;
    }
    if params.top_n_sigma > 0.0 {
        let (n, sum, max) = logits
            .iter()
            .filter(|x| x.is_finite())
            .fold((0usize, 0.0f64, f32::NEG_INFINITY), |(n, sum, max), &x| (n + 1, sum + x as f64, max.max(x)));
        if n > 0 {
            let mean = sum / n as f64;
            let variance = logits.iter().filter(|x| x.is_finite()).map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n as f64;
            let std = variance.sqrt() as f32;
            if std > 1e-6 {
                let limit = max - params.top_n_sigma * std;
                for x in logits.iter_mut() {
                    if *x < limit {
                        *x = f32::NEG_INFINITY;
                    }
                }
            }
        }
    }
    CPU_IDS.with_borrow_mut(|ids| {
        ids.clear();
        ids.extend(0..logits.len() as u32);
        let compare = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
        if params.top_k > 0 && (params.top_k as usize) < ids.len() {
            let k = params.top_k as usize;
            ids.select_nth_unstable_by(k - 1, compare);
            ids.truncate(k);
        }
        ids.sort_unstable_by(compare);
        sample_sorted(ids.len(), |i| (ids[i], logits[ids[i] as usize]), params, state, rng)
    })
}
