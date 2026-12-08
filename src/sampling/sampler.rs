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

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PenaltyEntry {
    pub id: i32,
    pub mul: f32,
    pub add: f32,
}

fn tail(tokens: &[u32], n: usize) -> &[u32] {
    &tokens[tokens.len().saturating_sub(n)..]
}

/// History is the entire prior sequence; generated tokens are its completion suffix. Repetition
/// sees the history window, whereas presence, frequency and DRY only see completion tokens.
pub fn build_penalties(
    params: &SamplingParams,
    state: &SamplingState,
    history: &[u32],
    generated: &[u32],
    dry_breakers: &DryConfig,
    out: &mut Vec<PenaltyEntry>,
) {
    out.clear();
    if params.presence_penalty != 0.0 || params.frequency_penalty != 0.0 {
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
            entry.add = params.presence_penalty + params.frequency_penalty * entry.add;
        }
    }
    if params.repetition_penalty != 1.0 && params.repetition_penalty > 0.0 {
        out.extend(tail(history, params.penalty_window).iter().map(|&id| PenaltyEntry {
            id: id as i32,
            mul: params.repetition_penalty,
            add: 0.0,
        }));
    }
    // DRY is skipped during tool calls so repeating code/JSON syntax is not suppressed.
    if effective_temp_and_min_p(params, state).0 > 0.0 && params.dry_multiplier > 0.0 && !state.in_tool_call {
        let cfg = DryConfig {
            multiplier: params.dry_multiplier,
            base: params.dry_base,
            allowed_length: params.dry_allowed_length,
            penalty_last_n: params.dry_penalty_last_n,
            breakers: Default::default(),
        };
        DRY_SCRATCH.with_borrow_mut(|s| {
            compute_dry_penalties(generated, &cfg, &dry_breakers.breakers, &mut s.matches, &mut s.penalties);
            out.extend(s.penalties.iter().map(|&(id, add)| PenaltyEntry { id: id as i32, mul: 1.0, add }));
        });
    }
    out.sort_unstable_by_key(|e| e.id);
    out.dedup_by(|a, b| {
        if a.id != b.id {
            return false;
        }
        if a.mul != 1.0 {
            b.mul = a.mul;
        }
        b.add += a.add;
        true
    });
}

#[inline]
fn effective_temp_and_min_p(params: &SamplingParams, state: &SamplingState) -> (f32, f32) {
    if let Some(ct) = params.code_temperature
        && (!state.in_think || state.in_tool_call)
        && params.temperature > 0.0
    {
        (ct, if params.min_p <= 0.0 { 0.03 } else { params.min_p })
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
