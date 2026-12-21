//! Zero-training speculative draft accelerators (Arm 1):
//! 1. Prompt + generation suffix n-gram lookup (`SuffixDrafter`) — instant O(L) match for code edits,
//!    JSON schemas, repeated identifiers, and structured reasoning traces.
//! 2. Adaptive Multi-Token Prediction (`AmtpController`, arXiv:2610.28619) — confidence-gated
//!    early stopping for native MTP chains so low-confidence drafts never waste target verify FLOPs.

/// Longest-recent-suffix n-gram drafter over a sequence's token history.
#[derive(Debug, Clone, Copy)]
pub struct SuffixDrafter {
    pub min_ngram: usize,
    pub max_ngram: usize,
    /// Cap backward scan window so lookup stays <20 µs even at 131K context.
    pub max_window: usize,
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        Self { min_ngram: 3, max_ngram: 12, max_window: 16_384 }
    }
}

impl SuffixDrafter {
    /// Propose up to `max_draft` continuation tokens from the most recent longest suffix match
    /// of `history` (excluding trivial overlap with the very end). Returns `(drafts, match_len)`.
    pub fn propose(&self, history: &[u32], max_draft: usize) -> (Vec<u32>, usize) {
        let Some((&last, prefix)) = history.split_last() else {
            return (Vec::new(), 0);
        };
        self.propose_with_last(prefix, last, max_draft)
    }

    /// Zero-copy variant when the latest emitted token `last` has not yet been appended to `prefix`.
    pub fn propose_with_last(&self, prefix: &[u32], last: u32, max_draft: usize) -> (Vec<u32>, usize) {
        let n = prefix.len() + 1;
        if max_draft == 0 || n < self.min_ngram + 1 {
            return (Vec::new(), 0);
        }
        let win_start = n.saturating_sub(self.max_window);
        let max_k = self.max_ngram.min(n - 1);
        let at = |idx: usize| if idx == prefix.len() { last } else { prefix[idx] };

        let mut best_end: Option<usize> = None;
        let mut best_len: usize = 0;

        let mut end = n - 1;
        while end > win_start + self.min_ngram - 1 {
            if prefix[end - 1] == last {
                let mut m = 1usize;
                let lim = max_k.min(end);
                while m < lim && prefix[end - 1 - m] == at(n - 1 - m) {
                    m += 1;
                }
                if m >= self.min_ngram && m > best_len {
                    best_len = m;
                    best_end = Some(end);
                    if best_len == max_k {
                        break;
                    }
                }
            }
            end -= 1;
        }

        let Some(pos) = best_end else {
            return (Vec::new(), 0);
        };
        let avail = (n - pos).min(max_draft);
        let mut out = Vec::with_capacity(avail);
        for i in 0..avail {
            out.push(at(pos + i));
        }
        (out, best_len)
    }

}

/// Adaptive MTP (arXiv:2610.28619) early-exit controller based on draft top-1 margin/probability.
#[derive(Debug, Clone, Copy)]
pub struct AmtpController {
    /// Minimum cumulative draft survival probability before stopping sequential MTP expansion.
    pub min_cum_prob: f32,
    /// Minimum per-step top-1 probability (estimated over top-k logits) to keep drafting.
    pub min_step_prob: f32,
    pub max_drafts: usize,
}

impl Default for AmtpController {
    fn default() -> Self {
        Self { min_cum_prob: 0.35, min_step_prob: 0.55, max_drafts: 6 }
    }
}

impl AmtpController {
    /// Estimate normalized top-1 probability from sorted top-k draft logits (`logits[0]` is max).
    pub fn top1_prob_from_topk(logits: &[f32]) -> f32 {
        if logits.is_empty() {
            return 0.0;
        }
        let m = logits[0];
        let mut denom = 0.0f32;
        for &v in logits {
            denom += (v - m).exp();
        }
        if denom > 0.0 { 1.0 / denom } else { 0.0 }
    }

    /// Given the sequence of per-step top-1 probabilities `[p_1, p_2, ...]` drafted so far,
    /// return whether another sequential MTP step should be taken.
    pub fn should_continue(&self, step_probs: &[f32]) -> bool {
        if step_probs.len() >= self.max_drafts {
            return false;
        }
        let Some(&last_p) = step_probs.last() else {
            return true;
        };
        if last_p < self.min_step_prob {
            return false;
        }
        let cum: f32 = step_probs.iter().copied().product();
        cum >= self.min_cum_prob
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_drafter_prefers_longest_and_most_recent() {
        let sd = SuffixDrafter::default();
        // Pattern [10, 20, 30] appears twice: once followed by [99, 98], later followed by [40, 50, 60].
        let hist = vec![1, 10, 20, 30, 99, 98, 2, 10, 20, 30, 40, 50, 60, 3, 10, 20, 30];
        let (drafts, mlen) = sd.propose(&hist, 4);
        assert_eq!(mlen, 3);
        assert_eq!(drafts, vec![40, 50, 60, 3]);
    }

    #[test]
    fn suffix_drafter_prefers_longer_earlier_over_shorter_recent() {
        let sd = SuffixDrafter::default();
        let hist = vec![5, 6, 7, 8, 9, 100, 101, 1, 7, 8, 9, 200, 2, 6, 7, 8, 9];
        let (drafts, mlen) = sd.propose(&hist, 2);
        assert_eq!(mlen, 4);
        assert_eq!(drafts, vec![100, 101]);
    }

    #[test]
    fn amtp_controller_stops_on_low_confidence() {
        let c = AmtpController::default();
        assert!(c.should_continue(&[0.92]));
        assert!(c.should_continue(&[0.92, 0.85]));
        // Cumulative 0.92 * 0.60 * 0.60 = 0.3312 < 0.35 -> stop!
        assert!(!c.should_continue(&[0.92, 0.60, 0.60]));
        // Single step drop below 0.55 -> stop immediately!
        assert!(!c.should_continue(&[0.48]));
        let p = AmtpController::top1_prob_from_topk(&[10.0, 5.0, 4.0]);
        assert!(p > 0.99);
    }
}
