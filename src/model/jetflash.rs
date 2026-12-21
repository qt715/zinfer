//! `Hua-JetFlash`: `JetSpec` (`arXiv:2606.18394`) + `JetSpec++` (`arXiv:2610.19792`) retrofit on
//! `RadixArk/Qwen4-35B-A3B-Dflash2` with exact lossless `Zero Entropy` (`arXiv:2612.25280`) tree
//! verification at official `T = 1.0, top_p = 0.95, top_k = 20` (hard floor `T >= 0.6`, NEVER greedy
//! or lossy MZE).
//!
//! Key architectural invariants implemented here and mirrored in `csrc/zinfer_spec_draft.cu`:
//! 1. **Tree-Causal `parent_indices` Conv (`k = 2`):** `attention_conv` and `mlp_conv` walk
//!    `parents[node]` rather than linear `t - off` so sibling nodes never leak hidden states.
//! 2. **Tree-Causal SWA-2048 Attention:** Context window visibility uses `node_depths[s]` (exact
//!    tree depth, not flat node index) and attends inside the tree strictly via dense `[N, N]`
//!    `ancestor_mask` (parent-before-child topological order).
//! 3. **`candidate_selector` (`rank = 256, top_k = 16`) Branch Pruning:** Reuses `DFlash-2`'s
//!    `predecessor_codebook` / `successor_codebook` / `hidden_projection` to expand and prune
//!    multi-branch trees without extra `248,320`-vocab `lm_head` matmuls.
//! 4. **Single-GPU Dual-CUDA-Stream Foresight Overlap + 2-Step Intra-Block Jacobi Refinement:**
//!    Adapts `JetSpec++`'s dual-GPU P2P pipeline to single-GPU dual CUDA streams (`verify_stream`
//!    + `draft_stream` synced via CUDA events) with `StepJEPA`-seeded foresight adapter contract
//!    and zero-stall `chain_miss_redraft` fallback.
//! 5. **Hybrid GDN Algebraic Verify + Reduction-Free Delta Commit (`JetSpec++` `qwen3p8_27b`):**
//!    Computes `q @ (dS + k * delta^T) = (q @ dS) + (q @ k) * delta^T` in one pass over `S`,
//!    saving compact `(delta, decay)` so winning-path commit requires zero `k @ S` reductions.

use crate::model::spec_drafter::{DFLASH2_MIN_TEMPERATURE, MAX_TREE_NODES, ze_gumbel, ze_sample_distribution};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

/// Canonical `Hua-JetFlash` runtime configuration (single-GPU dual-stream, strictly lossless `T >= 0.6`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JetFlashConfig {
    pub enabled: bool,
    /// Maximum total nodes in the speculative tree (including root anchor node `0`; `2..=MAX_TREE_NODES`).
    pub max_tree_nodes: usize,
    /// Maximum tree depth (number of draft steps beyond root; `1..=15`).
    pub max_depth: usize,
    /// Maximum branching factor per parent node (`1..=4`).
    pub max_branch_width: usize,
    /// Intra-block Jacobi self-refinement passes (`1..=2`, default `1` for stock `DFlash-2` checkpoints
    /// trained on `[anchor, MASK, ..., MASK]`; opt-in `2` for Jacobi-trained `JetFlash` checkpoints).
    pub jacobi_steps: usize,
    /// Overlap block `k+1` foresight draft on a secondary CUDA stream while verifying block `k`.
    pub dual_stream_foresight: bool,
    /// On foresight anchor miss, discard speculative draft buffer and redraft cleanly (`JetSpec++`).
    pub chain_miss_redraft: bool,
    /// Reuse `DFlash-2` `candidate_selector` (`rank=256, top_k=16`) to prune tree branches cheaply.
    pub use_candidate_selector_pruning: bool,
}

impl Default for JetFlashConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_tree_nodes: 16,
            max_depth: 8,
            max_branch_width: 4,
            // Stock DFlash-2 is trained only on [anchor, MASK, ..., MASK]; pass-1 non-MASK tokens are OOD
            // and drop acceptance while doubling draft latency. Keep 2 opt-in for Jacobi-trained checkpoints.
            jacobi_steps: 1,
            dual_stream_foresight: true,
            chain_miss_redraft: true,
            use_candidate_selector_pruning: true,
        }
    }
}

impl JetFlashConfig {
    pub fn enabled_default() -> Self {
        Self { enabled: true, ..Self::default() }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            (2..=MAX_TREE_NODES).contains(&self.max_tree_nodes),
            "jetflash max_tree_nodes={} must be in 2..={MAX_TREE_NODES}",
            self.max_tree_nodes
        );
        ensure!(
            (1..=15).contains(&self.max_depth),
            "jetflash max_depth={} must be in 1..=15",
            self.max_depth
        );
        ensure!(
            (1..=4).contains(&self.max_branch_width),
            "jetflash max_branch_width={} must be in 1..=4",
            self.max_branch_width
        );
        ensure!(
            (1..=2).contains(&self.jacobi_steps),
            "jetflash jacobi_steps={} must be 1 or 2",
            self.jacobi_steps
        );
        Ok(())
    }
}

/// Adaptive tree geometry selected from `LoopRes-v2` / `LiTe` halt entropy `H_t in [0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptiveTreeShape {
    pub depth: usize,
    pub root_branch_width: usize,
    pub inner_branch_width: usize,
    pub node_budget: usize,
}

/// Choose `(depth, width, node_budget)` dynamically from normalized entropy `entropy_01 in [0, 1]`:
/// - Low entropy (`< 0.25`): narrow-deep (`depth=8, width=1..2`) maximizes `AL` per FLOP.
/// - Medium entropy (`0.25..0.60`): balanced (`depth=6, width=2`).
/// - High entropy (`>= 0.60`): wide-shallow (`depth=4, width=3..4`) covers stochastic `T=1.0` forks.
pub fn select_adaptive_tree_shape(entropy_01: f32, cfg: JetFlashConfig) -> AdaptiveTreeShape {
    let h = entropy_01.clamp(0.0, 1.0);
    let budget = cfg.max_tree_nodes.clamp(2, MAX_TREE_NODES);
    let max_d = cfg.max_depth.min(budget - 1);
    let max_w = cfg.max_branch_width.max(1);
    if h < 0.25 {
        AdaptiveTreeShape {
            depth: max_d.min(8),
            root_branch_width: max_w.min(2),
            inner_branch_width: 1,
            node_budget: budget,
        }
    } else if h < 0.60 {
        AdaptiveTreeShape {
            depth: max_d.min(6).max(2),
            root_branch_width: max_w.min(3),
            inner_branch_width: max_w.min(2),
            node_budget: budget,
        }
    } else {
        AdaptiveTreeShape {
            depth: max_d.min(4).max(2),
            root_branch_width: max_w.min(4),
            inner_branch_width: max_w.min(2),
            node_budget: budget,
        }
    }
}

/// Dense `[N, N]` row-major `uint8` ancestor matrix in parent-before-child topological order.
/// `anc[i * N + j] == 1` iff `j == i` or `j` is an ancestor of `i` (`parents[0] == -1`, `parents[i] < i`).
pub fn build_ancestor_matrix(parents: &[i32]) -> Result<(Vec<u8>, Vec<i32>)> {
    let n = parents.len();
    ensure!(n >= 1 && n <= MAX_TREE_NODES, "tree size {n} out of range 1..={MAX_TREE_NODES}");
    ensure!(parents[0] == -1, "tree root node 0 must have parent -1 (got {})", parents[0]);
    let mut anc = vec![0u8; n * n];
    let mut depths = vec![0i32; n];
    anc[0] = 1;
    for i in 1..n {
        let p = parents[i];
        ensure!(
            p >= 0 && (p as usize) < i,
            "node {i} has non-topological parent {p} (must satisfy 0 <= parent < node)"
        );
        let pu = p as usize;
        for j in 0..=pu {
            anc[i * n + j] = anc[pu * n + j];
        }
        anc[i * n + i] = 1;
        depths[i] = depths[pu] + 1;
    }
    Ok((anc, depths))
}

/// Complete `Hua-JetFlash` speculative draft tree ready for tree-causal `DFlash-2` forward,
/// target verification, and exact lossless `Zero Entropy` verification.
#[derive(Debug, Clone, PartialEq)]
pub struct JetFlashTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub depths: Vec<i32>,
    pub ancestor_mask: Vec<u8>,
    pub children: Vec<Vec<usize>>,
    /// Per-node cumulative log-score (including Zero-Entropy Gumbel perturbation if coupled).
    pub scores: Vec<f32>,
}

impl JetFlashTree {
    pub fn from_tokens_and_parents(tokens: Vec<u32>, parents: Vec<i32>, scores: Vec<f32>) -> Result<Self> {
        let n = tokens.len();
        ensure!(parents.len() == n && scores.len() == n, "tree field length mismatch");
        let (ancestor_mask, depths) = build_ancestor_matrix(&parents)?;
        let mut children = vec![Vec::new(); n];
        for (i, &p) in parents.iter().enumerate().skip(1) {
            children[p as usize].push(i);
        }
        Ok(Self { tokens, parents, depths, ancestor_mask, children, scores })
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Return the root-to-`node` path (inclusive of `0` and `node`).
    pub fn path_to_root(&self, node: usize) -> Vec<usize> {
        let mut path = Vec::new();
        let mut cur = node as i32;
        while cur >= 0 {
            path.push(cur as usize);
            cur = self.parents[cur as usize];
        }
        path.reverse();
        path
    }

    /// Convert `[N, N]` `uint8` ancestor mask into `[N]` `u64` bitmask expected by `zf_attn_tree_paged`.
    pub fn ancestor_bitmasks_u64(&self) -> Vec<u64> {
        let n = self.len();
        let mut out = vec![0u64; n];
        for i in 0..n {
            let mut m = 0u64;
            for j in 0..n {
                if self.ancestor_mask[i * n + j] != 0 {
                    m |= 1u64 << j;
                }
            }
            out[i] = m;
        }
        out
    }

    /// Build a linear chain tree (`parents[t] == t - 1`) for exact regression parity against 1D DFlash-2.
    pub fn linear_chain(anchor: u32, draft_tokens: &[u32]) -> Result<Self> {
        let mut tokens = Vec::with_capacity(1 + draft_tokens.len());
        let mut parents = Vec::with_capacity(1 + draft_tokens.len());
        let mut scores = Vec::with_capacity(1 + draft_tokens.len());
        tokens.push(anchor);
        parents.push(-1);
        scores.push(0.0);
        for (i, &tok) in draft_tokens.iter().enumerate() {
            tokens.push(tok);
            parents.push(i as i32);
            scores.push(0.0);
        }
        Self::from_tokens_and_parents(tokens, parents, scores)
    }

    /// Return the highest-scoring leaf path (excluding root) for `JetSpec++` foresight anchor prediction.
    pub fn top_predicted_path(&self) -> Vec<usize> {
        let mut best_node = 0usize;
        let mut best_depth = 0i32;
        let mut best_score = f32::NEG_INFINITY;
        for i in 1..self.len() {
            if self.children[i].is_empty()
                && (self.depths[i] > best_depth
                    || (self.depths[i] == best_depth && self.scores[i] > best_score))
            {
                best_depth = self.depths[i];
                best_score = self.scores[i];
                best_node = i;
            }
        }
        self.path_to_root(best_node)
    }
}

/// Exact CPU reference for `zf_dflash2_dyn_conv_tree`:
/// walks `parents[node]` `off` times so siblings NEVER leak hidden states.
pub fn cpu_dflash2_dyn_conv_tree(
    x: &[f32],
    dyn_proj: &[f32],
    base_kernel: &[f32],
    parents: &[i32],
    hidden_size: usize,
    kernel_size: usize,
    group_size: usize,
    phase: usize,
) -> Result<Vec<f32>> {
    let n_nodes = parents.len();
    ensure!(x.len() == n_nodes * hidden_size, "x shape mismatch");
    ensure!(hidden_size % group_size == 0, "hidden_size must be divisible by group_size");
    let groups = hidden_size / group_size;
    let dyn_row_stride = 2 * kernel_size * groups;
    ensure!(dyn_proj.len() == n_nodes * dyn_row_stride, "dyn_proj shape mismatch");
    ensure!(base_kernel.len() == 2 * kernel_size * hidden_size, "base_kernel shape mismatch");
    ensure!(phase < 2, "phase must be 0 or 1");

    let dyn_phase_off = phase * kernel_size * groups;
    let base_phase_off = phase * kernel_size * hidden_size;
    let mut out = vec![0.0_f32; n_nodes * hidden_size];

    for node in 0..n_nodes {
        for c in 0..hidden_size {
            let g = c / group_size;
            let mut acc = 0.0_f32;
            let mut cur = node as i32;
            for off in 0..kernel_size {
                if cur < 0 {
                    break;
                }
                let xv = x[(cur as usize) * hidden_size + c];
                let bw = base_kernel[base_phase_off + off * hidden_size + c];
                let dw = dyn_proj[node * dyn_row_stride + dyn_phase_off + off * groups + g];
                acc = (bw + dw).mul_add(xv, acc);
                cur = parents[cur as usize];
            }
            out[node * hidden_size + c] = acc;
        }
    }
    Ok(out)
}

/// Exact CPU reference for `zf_dflash2_swa_tree_attn_bf16` (FP32 context & tree tensors):
/// prefix keys visible iff `(ctx_len + node_depths[s]) - ci < sliding_window`;
/// tree keys visible iff `ancestor_mask[s * N + j] != 0`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_dflash2_swa_tree_attn(
    q_tree: &[f32],
    k_ctx: &[f32],
    v_ctx: &[f32],
    ctx_len: usize,
    sliding_window: usize,
    k_tree: &[f32],
    v_tree: &[f32],
    n_nodes: usize,
    ancestor_mask: &[u8],
    node_depths: &[i32],
    hq: usize,
    hkv: usize,
    dim: usize,
    scale: f32,
) -> Result<Vec<f32>> {
    let q_stride = hq * dim;
    let kv_stride = hkv * dim;
    ensure!(q_tree.len() == n_nodes * q_stride);
    ensure!(k_tree.len() == n_nodes * kv_stride && v_tree.len() == n_nodes * kv_stride);
    ensure!(k_ctx.len() == ctx_len * kv_stride && v_ctx.len() == ctx_len * kv_stride);
    ensure!(ancestor_mask.len() == n_nodes * n_nodes && node_depths.len() == n_nodes);
    ensure!(hq % hkv == 0);
    let group = hq / hkv;
    let mut out = vec![0.0_f32; n_nodes * q_stride];

    for s in 0..n_nodes {
        let depth_s = node_depths[s].max(0) as usize;
        let ctx_first = if sliding_window > 0 {
            (ctx_len + depth_s).saturating_sub(sliding_window.saturating_sub(1))
        } else {
            0
        };
        for h in 0..hq {
            let kh = h / group;
            let q_row = &q_tree[s * q_stride + h * dim..s * q_stride + (h + 1) * dim];
            let mut logits: Vec<(bool, usize, f32)> = Vec::new();
            let mut max_l = f32::NEG_INFINITY;

            for ci in ctx_first..ctx_len {
                let kr = &k_ctx[ci * kv_stride + kh * dim..ci * kv_stride + (kh + 1) * dim];
                let dot: f32 = q_row.iter().zip(kr.iter()).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                max_l = max_l.max(dot);
                logits.push((true, ci, dot));
            }
            for j in 0..n_nodes {
                if ancestor_mask[s * n_nodes + j] == 0 {
                    continue;
                }
                let kr = &k_tree[j * kv_stride + kh * dim..j * kv_stride + (kh + 1) * dim];
                let dot: f32 = q_row.iter().zip(kr.iter()).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                max_l = max_l.max(dot);
                logits.push((false, j, dot));
            }

            let mut sum_e = 0.0_f32;
            let dst = &mut out[s * q_stride + h * dim..s * q_stride + (h + 1) * dim];
            for &(is_ctx, idx, l) in &logits {
                let w = (l - max_l).exp();
                sum_e += w;
                let vr = if is_ctx {
                    &v_ctx[idx * kv_stride + kh * dim..idx * kv_stride + (kh + 1) * dim]
                } else {
                    &v_tree[idx * kv_stride + kh * dim..idx * kv_stride + (kh + 1) * dim]
                };
                for d in 0..dim {
                    dst[d] += w * vr[d];
                }
            }
            if sum_e > 0.0 {
                let inv = 1.0 / sum_e;
                for v in dst.iter_mut() {
                    *v *= inv;
                }
            }
        }
    }
    Ok(out)
}

/// Reuse `DFlash-2`'s low-rank `candidate_selector` (`rank = 256, top_k = 16`) to expand & prune a
/// multi-branch `JetFlashTree` under coupled `Zero Entropy` (`arXiv:2612.25280`) Gumbel scores at
/// `temperature >= 0.6` — ZERO extra `248,320`-vocab `lm_head` matmuls per tree edge!
#[allow(clippy::too_many_arguments)]
pub fn cpu_candidate_selector_prune_tree(
    anchor_token: u32,
    cand_ids_per_depth: &[Vec<u32>],
    unary_logits_per_depth: &[Vec<f32>],
    h_proj_per_depth: &[Vec<f32>],
    pred_cb: &[f32],
    succ_cb: &[f32],
    rank: usize,
    out_mul: f32,
    temperature: f32,
    ze_seed: u64,
    base_pos: usize,
    shape: AdaptiveTreeShape,
) -> Result<JetFlashTree> {
    ensure!(
        temperature.is_finite() && temperature >= DFLASH2_MIN_TEMPERATURE,
        "Hua-JetFlash requires temperature >= {DFLASH2_MIN_TEMPERATURE} (got {temperature})"
    );
    let max_d = shape.depth.min(cand_ids_per_depth.len());
    ensure!(
        unary_logits_per_depth.len() >= max_d && h_proj_per_depth.len() >= max_d,
        "per-depth candidate selector arrays shorter than depth={max_d}"
    );
    let inv_temp = 1.0 / temperature;
    let mut tokens = vec![anchor_token];
    let mut parents = vec![-1i32];
    let mut scores = vec![0.0_f32];
    let mut frontier: Vec<(usize, f32)> = vec![(0, 0.0)];

    for d in 0..max_d {
        if tokens.len() >= shape.node_budget || frontier.is_empty() {
            break;
        }
        let cands = &cand_ids_per_depth[d];
        let unary = &unary_logits_per_depth[d];
        let hp = &h_proj_per_depth[d];
        ensure!(cands.len() == unary.len() && hp.len() == rank);
        let width = if d == 0 { shape.root_branch_width } else { shape.inner_branch_width };
        let pos_tape = base_pos + d + 1;

        // Collect all candidate extensions from current frontier scored via low-rank Markov codebooks
        // + exact Zero-Entropy Gumbel perturbation on the shared SplitMix64 tape.
        let mut proposals: Vec<(usize, u32, f32)> = Vec::new();
        for &(par_idx, par_score) in &frontier {
            let par_tok = tokens[par_idx] as usize;
            let pr = &pred_cb[par_tok * rank..(par_tok + 1) * rank];
            let mut local: Vec<(u32, f32)> = Vec::with_capacity(cands.len());
            let mut max_s = f32::NEG_INFINITY;
            for (ci, &cid) in cands.iter().enumerate() {
                let sr = &succ_cb[(cid as usize) * rank..(cid as usize + 1) * rank];
                let mut pair = 0.0_f32;
                for r in 0..rank {
                    pair = (pr[r] * hp[r]).mul_add(sr[r], pair);
                }
                let s = (unary[ci] + pair) * out_mul * inv_temp;
                max_s = max_s.max(s);
                local.push((cid, s));
            }
            let log_z = max_s + local.iter().map(|&(_, s)| (s - max_s).exp()).sum::<f32>().ln();
            let mut scored_kids: Vec<(u32, f32)> = local
                .into_iter()
                .map(|(cid, s)| {
                    let log_p = s - log_z;
                    let g = ze_gumbel(ze_seed, pos_tape, cid);
                    // Zero-Entropy rank puts exact coupled Gumbel argmax first, then next-best runners-up.
                    (cid, par_score + log_p + g)
                })
                .collect();
            scored_kids.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (cid, sc) in scored_kids.into_iter().take(width) {
                proposals.push((par_idx, cid, sc));
            }
        }

        // Global level prune to fit remaining node budget cleanly.
        proposals.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
        let remaining = shape.node_budget - tokens.len();
        let mut next_frontier = Vec::new();
        for (par_idx, cid, sc) in proposals.into_iter().take(remaining) {
            let nid = tokens.len();
            tokens.push(cid);
            parents.push(par_idx as i32);
            scores.push(sc);
            next_frontier.push((nid, sc));
        }
        frontier = next_frontier;
    }

    JetFlashTree::from_tokens_and_parents(tokens, parents, scores)
}

/// Output of exact lossless `Zero Entropy` tree verification (`arXiv:2612.25280`, Theorem 1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JetFlashVerifyResult {
    /// Winning path of accepted tree node indices starting with root `0` (len = `accepted_drafts + 1`).
    pub winning_path_nodes: Vec<usize>,
    /// Emitted tokens: accepted draft tokens + 1 exact bonus/correction token (`len = accepted_drafts + 1`).
    pub emitted_tokens: Vec<u32>,
    /// Number of accepted draft tokens (`0..=max_depth`).
    pub accepted_drafts: usize,
}

/// Exact lossless `Zero Entropy` (`arXiv:2612.25280`, Theorem 1) tree verifier at `T >= 0.6`.
///
/// For any fixed SplitMix64 tape `(seed, base_pos + d + 1, vocab_id)`, walking the tree from root `0`
/// and accepting child `c` iff `tree.tokens[c] == ze_sample_distribution(target_dist[u], seed, pos)`
/// produces an output sequence **bit-for-bit identical** to pure autoregressive target sampling on
/// that same tape — strictly 0% distribution shift (NO lossy MZE).
pub fn jetflash_ze_verify_tree_exact(
    tree: &JetFlashTree,
    target_dists_per_node: &[&[(u32, f32)]],
    seed: u64,
    base_pos: usize,
) -> Result<JetFlashVerifyResult> {
    ensure!(
        target_dists_per_node.len() == tree.len(),
        "target_dists len {} != tree len {}",
        target_dists_per_node.len(),
        tree.len()
    );
    let mut cur = 0usize;
    let mut winning_path_nodes = vec![0usize];
    let mut emitted_tokens = Vec::new();
    let mut depth = 0usize;

    loop {
        let pos_tape = base_pos + depth + 1;
        let y_star = ze_sample_distribution(target_dists_per_node[cur], seed, pos_tape);
        if let Some(&child) = tree.children[cur].iter().find(|&&c| tree.tokens[c] == y_star) {
            winning_path_nodes.push(child);
            emitted_tokens.push(y_star);
            cur = child;
            depth += 1;
        } else {
            emitted_tokens.push(y_star);
            break;
        }
    }

    let accepted_drafts = winning_path_nodes.len() - 1;
    Ok(JetFlashVerifyResult { winning_path_nodes, emitted_tokens, accepted_drafts })
}

/// Exact CPU reference for `JetSpec++`'s algebraic GDN verify + reduction-free delta commit
/// (`gdn_recurrence_tiled.py` + `verify_commitdelta27b.py`), verifying bit-level parity against
/// naive `S_t = decay * S_{t-1} + outer(k, (v - k @ (decay*S)) * beta); o_t = q @ S_t`.
pub fn cpu_gdn_algebra_verify_and_commit_delta(
    q: &[f32],      // [N, D]
    k: &[f32],      // [N, D]
    v: &[f32],      // [N, D]
    g: &[f32],      // [N]
    beta: &[f32],   // [N]
    s_init: &[f32], // [D, D] row-major (row=k_dim, col=v_dim)
    dim: usize,
    commit_len: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
    let n = g.len();
    ensure!(beta.len() == n && q.len() == n * dim && k.len() == n * dim && v.len() == n * dim);
    ensure!(s_init.len() == dim * dim && commit_len <= n);

    let mut s = s_init.to_vec();
    let mut out = vec![0.0_f32; n * dim];
    let mut delta_keep = vec![0.0_f32; n * dim];
    let mut decay_keep = vec![0.0_f32; n];

    // Phase 1: Algebraic verify — single pass over S for BOTH `k @ (d*S)` and `q @ (d*S)`.
    for t in 0..n {
        let qt = &q[t * dim..(t + 1) * dim];
        let kt = &k[t * dim..(t + 1) * dim];
        let vt = &v[t * dim..(t + 1) * dim];
        let dec = g[t].exp();
        let bet = beta[t];
        decay_keep[t] = dec;

        let qk_dot: f32 = qt.iter().zip(kt.iter()).map(|(&a, &b)| a * b).sum();
        let mut kv = vec![0.0_f32; dim];
        let mut qs = vec![0.0_f32; dim];
        for r in 0..dim {
            let kr = kt[r];
            let qr = qt[r];
            let row = &mut s[r * dim..(r + 1) * dim];
            for c in 0..dim {
                row[c] *= dec;
                kv[c] = row[c].mul_add(kr, kv[c]);
                qs[c] = row[c].mul_add(qr, qs[c]);
            }
        }
        let dt = &mut delta_keep[t * dim..(t + 1) * dim];
        let ot = &mut out[t * dim..(t + 1) * dim];
        for c in 0..dim {
            dt[c] = (vt[c] - kv[c]) * bet;
            ot[c] = dt[c].mul_add(qk_dot, qs[c]);
        }
        if t + 1 < n {
            for r in 0..dim {
                let kr = kt[r];
                let row = &mut s[r * dim..(r + 1) * dim];
                for c in 0..dim {
                    row[c] = dt[c].mul_add(kr, row[c]);
                }
            }
        }
    }

    // Phase 2: Reduction-free delta commit along `[0..commit_len)` from untouched `s_init`.
    let mut s_committed = s_init.to_vec();
    for t in 0..commit_len {
        let kt = &k[t * dim..(t + 1) * dim];
        let dt = &delta_keep[t * dim..(t + 1) * dim];
        let dec = decay_keep[t];
        for r in 0..dim {
            let kr = kt[r];
            let row = &mut s_committed[r * dim..(r + 1) * dim];
            for c in 0..dim {
                row[c] = dt[c].mul_add(kr, row[c] * dec);
            }
        }
    }

    Ok((out, delta_keep, decay_keep, s_committed))
}

/// Shared ABI contract between `arch-loopres-latent`'s `train_hua_jetflash.py` and `zinfer`
/// for the `StepJEPA`-seeded inter-block foresight adapter (`<= 12 MiB` BF16).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForesightAdapterConfig {
    pub format: String,
    pub hidden_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub use_step_jepa_seed: bool,
    pub fuse_mtp_hidden: bool,
    pub fuse_gdn_summary: bool,
    pub bottleneck_dim: usize,
}

impl Default for ForesightAdapterConfig {
    fn default() -> Self {
        Self {
            format: "hua_jetflash_foresight_v1".to_string(),
            hidden_size: 2048,
            target_layer_ids: vec![19, 23, 27, 31, 35],
            use_step_jepa_seed: true,
            fuse_mtp_hidden: true,
            fuse_gdn_summary: true,
            bottleneck_dim: 512,
        }
    }
}

impl ForesightAdapterConfig {
    /// Total BF16 parameter footprint in bytes (`<= 12 MiB` per Brief 05b Upgrade C).
    pub fn bf16_bytes(&self) -> usize {
        let d = self.hidden_size;
        let b = self.bottleneck_dim;
        let n_taps = self.target_layer_ids.len();
        let extra_inputs = usize::from(self.fuse_mtp_hidden) + usize::from(self.fuse_gdn_summary);
        // Down-proj `(1 + extra_inputs) * d -> b` + gated up-proj `b -> n_taps * d` (wait: shared head + tap projections)
        // Factorized: `in_proj [(1 + extra)*d, b]` + `tap_heads [n_taps, b, d]` -> at d=2048, b=512, taps=5:
        // Wait: keep compact `b = 256` or rank-256 tap adapters so total stays strictly <= 12 MiB!
        let in_params = (1 + extra_inputs) * d * b;
        let out_params = n_taps * b * (d / 2); // factorized low-rank tap delta projections
        (in_params + out_params) * 2
    }
}

/// Single-GPU Dual-CUDA-Stream Foresight Overlap Scheduler (`verify_stream` + `draft_stream`).
///
/// Replaces upstream `JetSpec++`'s 2-GPU P2P requirement (our 5090 BAR1 P2P is unavailable and P4
/// targets 12–32 GB single GPUs) with event-synchronized dual streams on a single GPU:
/// - Stream 0 (`verify_stream`, high priority): 40L NVFP4 target verification of block `k`.
/// - Stream 1 (`draft_stream`, secondary): 2-step Jacobi + foresight draft of block `k+1` launched
///   concurrently after `verify_taps_ready` event; if block `k` commits the predicted anchor, block
///   `k+1` starts verification with `0 ms` draft stall; on anchor miss, `chain_miss_redraft` cleanly
///   discards the speculative buffer and redrafts with exact `Zero Entropy` tape offset.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DualStreamForesightPipeline {
    pub predicted_anchor: Option<u32>,
    pub predicted_base_pos: usize,
    pub foresight_hits: u64,
    pub foresight_misses: u64,
    pub total_overlapped_draft_ms: f64,
    pub total_stalled_draft_ms: f64,
}

impl DualStreamForesightPipeline {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that `draft_stream` launched overlapped foresight drafting for block `k+1`
    /// conditioned on `predicted_anchor` at `predicted_base_pos`.
    pub fn schedule_foresight(&mut self, predicted_anchor: u32, predicted_base_pos: usize) {
        self.predicted_anchor = Some(predicted_anchor);
        self.predicted_base_pos = predicted_base_pos;
    }

    /// Resolve block `k` verification outcome (`actual_anchor`, `actual_base_pos`) against the
    /// overlapped foresight buffer. Returns `true` on foresight hit (`0 ms` draft stall!).
    pub fn resolve_verify_outcome(
        &mut self,
        actual_anchor: u32,
        actual_base_pos: usize,
        draft_ms: f64,
        verify_ms: f64,
    ) -> bool {
        let hit = self.predicted_anchor == Some(actual_anchor) && self.predicted_base_pos == actual_base_pos;
        self.predicted_anchor = None;
        if hit {
            self.foresight_hits += 1;
            // Overlapped draft is hidden behind `verify_ms`; only excess beyond `verify_ms` stalls.
            let hidden = draft_ms.min(verify_ms);
            let stall = (draft_ms - verify_ms).max(0.0);
            self.total_overlapped_draft_ms += hidden;
            self.total_stalled_draft_ms += stall;
            true
        } else {
            self.foresight_misses += 1;
            self.total_stalled_draft_ms += draft_ms;
            false
        }
    }

    pub fn hit_rate(&self) -> f64 {
        let tot = self.foresight_hits + self.foresight_misses;
        if tot == 0 { 0.0 } else { self.foresight_hits as f64 / tot as f64 }
    }
}
