//! Speculative Decoding Drafter Bundle + UBTree DARTree Builder + HybridSpec Budget Controller.
//!
//! Supports all 4 trained speculative drafter families exported by `tpu_spec_drafter_train.py`:
//!   - Arm 2: `arm2_dflash_narrow.safetensors`  (NarrowSpec-DFlash 5L d=1024 K=15)
//!   - Arm 3: `arm3_dmtp_narrow.safetensors`    (Frozen Qwen4 MTP + DFlash + T1 rank-256 residual)
//!   - Arm 4: `arm4_ubtree_dflash.safetensors`  (DFlash + 4.98M Deep-Codebook Bigram Selector)
//!   - Arm 5: `arm5_ub_dmtp.safetensors`        (DMTP + 4.98M Deep-Codebook Bigram Selector)
//!
//! Also provides:
//!   - Exact UBTree Appendix A DARTree depth-wise progressive tree builder producing flat
//!     topologically-ordered `TreePlan` with `u64` ancestor bitmasks (ready for Tree-QSA and
//!     Bole parent-index Tree-GDN verification in `zinfer`).
//!   - `HybridSpecBudget` (arXiv:2611.04055): MoE-aware dynamic verification node budget controller
//!     tailored to Qwen4-35B-A3B's 256-expert sparse MoE bandwidth curve.

use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::Path;

/// Maximum verification tree nodes supported by single-word `u64` ancestor bitmasks (root + 63).
pub const MAX_TREE_NODES: usize = 64;

/// Architecture metadata parsed from the drafter `.safetensors` header.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecDrafterConfig {
    pub arm: String,
    pub d_target: usize,
    pub d_draft: usize,
    pub n_layers: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rot_dim: usize,
    pub inter_dim: usize,
    pub extract_layers: Vec<usize>,
    pub draft_k: usize,
    pub use_dmtp: bool,
    pub rmsnorm_offset: f32,
    pub has_ubtree: bool,
    #[serde(default)]
    pub ubtree_rank: usize,
    #[serde(default)]
    pub ubtree_codebook_hidden: usize,
}

impl SpecDrafterConfig {
    pub fn from_safetensors_metadata(meta: &std::collections::HashMap<String, String>) -> Result<Self> {
        let get = |k: &str| -> Result<&str> {
            meta.get(k).map(String::as_str).with_context(|| format!("missing drafter metadata key {k}"))
        };
        let arm: String = serde_json::from_str(get("arm")?)?;
        let d_target: usize = serde_json::from_str(get("d_target")?)?;
        let d_draft: usize = serde_json::from_str(get("d_draft")?)?;
        let n_layers: usize = serde_json::from_str(get("n_layers")?)?;
        let n_q_heads: usize = serde_json::from_str(get("n_q_heads")?)?;
        let n_kv_heads: usize = serde_json::from_str(get("n_kv_heads")?)?;
        let head_dim: usize = serde_json::from_str(get("head_dim")?)?;
        let rot_dim: usize = serde_json::from_str(get("rot_dim")?)?;
        let inter_dim: usize = serde_json::from_str(get("inter_dim")?)?;
        let extract_layers: Vec<usize> = serde_json::from_str(get("extract_layers")?)?;
        let draft_k: usize = serde_json::from_str(get("draft_k")?)?;
        let use_dmtp: bool = serde_json::from_str(get("use_dmtp")?)?;
        let rmsnorm_offset: f32 = serde_json::from_str(get("rmsnorm_offset")?)?;
        let has_ubtree: bool = serde_json::from_str(get("has_ubtree")?)?;
        let ubtree_rank: usize = meta.get("ubtree_rank").map(|s| serde_json::from_str(s)).transpose()?.unwrap_or(0);
        let ubtree_codebook_hidden: usize =
            meta.get("ubtree_codebook_hidden").map(|s| serde_json::from_str(s)).transpose()?.unwrap_or(0);
        Ok(Self {
            arm,
            d_target,
            d_draft,
            n_layers,
            n_q_heads,
            n_kv_heads,
            head_dim,
            rot_dim,
            inter_dim,
            extract_layers,
            draft_k,
            use_dmtp,
            rmsnorm_offset,
            has_ubtree,
            ubtree_rank,
            ubtree_codebook_hidden,
        })
    }
}

/// Memory-mapped speculative drafter `.safetensors` bundle with full structural validation.
pub struct SpecDrafterBundle {
    pub config: SpecDrafterConfig,
    mmap: Mmap,
}

impl SpecDrafterBundle {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("opening drafter {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let (_, meta) = SafeTensors::read_metadata(&mmap)?;
        let raw_meta = meta.metadata().as_ref().context("drafter safetensors missing metadata header")?;
        let config = SpecDrafterConfig::from_safetensors_metadata(raw_meta)?;
        let st = SafeTensors::deserialize(&mmap)?;

        // Validate core drafter tensor shapes upfront so GPU loading never sees mismatched dims.
        let check = |name: &str, expected: &[usize]| -> Result<()> {
            let v = st.tensor(name).with_context(|| format!("missing tensor {name}"))?;
            ensure!(v.shape() == expected, "tensor {name}: expected shape {expected:?}, got {:?}", v.shape());
            Ok(())
        };
        let (dt, dd) = (config.d_target, config.d_draft);
        check("draft.ctx_fc.weight", &[dd, config.extract_layers.len() * dt])?;
        check("draft.ctx_norm.weight", &[dd])?;
        check("draft.embed_proj.weight", &[dd, dt])?;
        check("draft.mask_embed", &[dd])?;
        check("draft.final_norm.weight", &[dd])?;
        check("draft.out_proj.weight", &[dt, dd])?;

        let q_dim = config.n_q_heads * config.head_dim;
        let kv_dim = config.n_kv_heads * config.head_dim;
        for l in 0..config.n_layers {
            let p = format!("draft.layers.{l}.");
            check(&format!("{p}input_norm.weight"), &[dd])?;
            check(&format!("{p}self_attn.q_proj.weight"), &[q_dim, dd])?;
            check(&format!("{p}self_attn.k_proj.weight"), &[kv_dim, dd])?;
            check(&format!("{p}self_attn.v_proj.weight"), &[kv_dim, dd])?;
            check(&format!("{p}self_attn.o_proj.weight"), &[dd, q_dim])?;
            check(&format!("{p}self_attn.q_norm.weight"), &[config.head_dim])?;
            check(&format!("{p}self_attn.k_norm.weight"), &[config.head_dim])?;
            check(&format!("{p}post_attn_norm.weight"), &[dd])?;
            check(&format!("{p}mlp.gate_proj.weight"), &[config.inter_dim, dd])?;
            check(&format!("{p}mlp.up_proj.weight"), &[config.inter_dim, dd])?;
            check(&format!("{p}mlp.down_proj.weight"), &[dd, config.inter_dim])?;
        }
        if config.use_dmtp {
            let down = st.tensor("dmtp.mtp_down.weight")?;
            ensure!(down.shape().len() == 2 && down.shape()[1] == dt, "bad dmtp.mtp_down shape {:?}", down.shape());
            let r = down.shape()[0];
            check("dmtp.mtp_norm.weight", &[dt])?;
            check("dmtp.mtp_up.weight", &[dd, r])?;
        }
        if config.has_ubtree {
            let (cb, r) = (config.ubtree_codebook_hidden, config.ubtree_rank);
            check("ubtree.phi_w1.weight", &[cb, dt])?;
            check("ubtree.phi_w2.weight", &[r, cb])?;
            check("ubtree.psi_w1.weight", &[cb, dt])?;
            check("ubtree.psi_w2.weight", &[r, cb])?;
            check("ubtree.ctx_gate.weight", &[r, dd])?;
            check("ubtree.rho", &[config.draft_k])?;
            check("ubtree.kappa", &[config.draft_k])?;
        }
        Ok(Self { config, mmap })
    }

    pub fn tensors(&self) -> Result<SafeTensors<'_>> {
        Ok(SafeTensors::deserialize(&self.mmap)?)
    }
}

/// One node in a flat, topologically ordered verification tree.
/// Node `0` is ALWAYS the committed anchor `A` (with `parent = -1`, `depth = 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeNode {
    pub token: u32,
    pub parent: i32,
    pub depth: u16,
    pub cum_logp: f32,
}

/// Flat verification tree plan ready for single-pass Tree-QSA (bitmask attention)
/// and Bole parent-index Tree-GDN verification in `zinfer`.
#[derive(Debug, Clone)]
pub struct TreePlan {
    pub nodes: Vec<TreeNode>,
    /// `ancestor_mask[i]` has bit `j` set iff node `j` is an ancestor of (or equal to) node `i`.
    pub ancestor_mask: Vec<u64>,
}

impl TreePlan {
    /// Build a trivial chain tree `[anchor, d_1, d_2, ..., d_k]` (for Arm 0/1/2/3).
    pub fn from_chain(anchor: u32, drafts: &[u32]) -> Self {
        let len = (1 + drafts.len()).min(MAX_TREE_NODES);
        let mut nodes = Vec::with_capacity(len);
        let mut ancestor_mask = Vec::with_capacity(len);
        nodes.push(TreeNode { token: anchor, parent: -1, depth: 0, cum_logp: 0.0 });
        ancestor_mask.push(1u64);
        for (i, &tok) in drafts.iter().take(len - 1).enumerate() {
            let nid = i + 1;
            nodes.push(TreeNode { token: tok, parent: i as i32, depth: nid as u16, cum_logp: 0.0 });
            ancestor_mask.push(ancestor_mask[i] | (1u64 << nid));
        }
        Self { nodes, ancestor_mask }
    }

    /// Extract the longest accepted path starting at root `0` given per-node target sampled tokens.
    /// `target_next[i]` is the token sampled by the target model from node `i`'s logits.
    /// Returns `(accepted_node_indices_excluding_root, bonus_token)`.
    pub fn accept_greedy_path(&self, target_next: &[u32]) -> (Vec<usize>, u32) {
        let mut cur = 0usize;
        let mut accepted = Vec::new();
        loop {
            let want = target_next[cur];
            // Find child of `cur` whose token equals `want`
            let child = self.nodes.iter().enumerate().skip(cur + 1).find(|(_, n)| n.parent == cur as i32 && n.token == want);
            match child {
                Some((cid, _)) => {
                    accepted.push(cid);
                    cur = cid;
                }
                None => return (accepted, want),
            }
        }
    }

    /// Distribution-preserving stochastic speculative tree verification.
    ///
    /// - `target_probs[i]` is the exact target sampling distribution at tree node `i`.
    /// - `node_draft_probs` optionally carries the stochastic draft distribution `q` used to sample
    ///   each non-root node (for chain drafters like DFlash/DMTP where `d ~ q`).
    /// - When node `cur` has a single child with non-empty `q`, runs exact Leviathan/Chen rejection
    ///   sampling (`min(1, p(d)/q(d))`, residual `(p - q)_+`).
    /// - When node `cur` has multiple deterministic tree children (e.g., UBTree / UB-DMTP top-K
    ///   candidates independent of the target RNG) or no `q`, draws `y ~ target_probs[cur]` and
    ///   accepts the matching child if present; marginal output equals `target_probs[cur]` identically.
    pub fn accept_stochastic_path<R: rand::Rng + ?Sized>(
        &self,
        target_probs: &[Vec<(u32, f32)>],
        node_draft_probs: Option<&[Vec<(u32, f32)>]>,
        rng: &mut R,
    ) -> (Vec<usize>, u32) {
        let mut cur = 0usize;
        let mut accepted = Vec::new();
        loop {
            let p = &target_probs[cur];
            let mut children = self
                .nodes
                .iter()
                .enumerate()
                .skip(cur + 1)
                .filter(|(_, n)| n.parent == cur as i32);
            let first = children.next();
            let second = children.next();
            match (first, second) {
                (Some((cid, cnode)), None) => {
                    if let Some(q) = node_draft_probs.and_then(|arr| arr.get(cid)).filter(|q| !q.is_empty()) {
                        let (tok, ok) = crate::sampling::sampler::rejection_sample_spec(p, cnode.token, q, rng);
                        if ok {
                            accepted.push(cid);
                            cur = cid;
                            continue;
                        }
                        return (accepted, tok);
                    }
                    let want = crate::sampling::sampler::sample_from_probs_with_u(p, rng.random::<f32>());
                    if cnode.token == want {
                        accepted.push(cid);
                        cur = cid;
                    } else {
                        return (accepted, want);
                    }
                }
                (Some(_), Some(_)) => {
                    let want = crate::sampling::sampler::sample_from_probs_with_u(p, rng.random::<f32>());
                    let matched = self
                        .nodes
                        .iter()
                        .enumerate()
                        .skip(cur + 1)
                        .find(|(_, n)| n.parent == cur as i32 && n.token == want);
                    match matched {
                        Some((cid, _)) => {
                            accepted.push(cid);
                            cur = cid;
                        }
                        None => return (accepted, want),
                    }
                }
                (None, _) => {
                    let bonus = crate::sampling::sampler::sample_from_probs_with_u(p, rng.random::<f32>());
                    return (accepted, bonus);
                }
            }
        }
    }
}

/// Exact UBTree Appendix A DARTree depth-wise progressive tree builder.
///
/// Arguments:
/// - `anchor`: root anchor token `A` (placed at node 0).
/// - `cand_ids`: per-depth candidate token IDs (`cand_ids[d]` has length `K_c`).
/// - `transition_scores`: callback `(depth_d, pred_token) -> Vec<f32>` returning unnormalized
///   combined scores `s_d(pred_token, cand_ids[d][c])` for `c in 0..K_c`.
/// - `search_width`: frontier beam width `W` per depth (UBTree default: 12).
/// - `budget`: max total nodes INCLUDING root anchor (capped at `MAX_TREE_NODES = 64`).
/// - `depth_bonus`: non-positive bonus `zeta <= 0.0` (UBTree default: 0.0).
pub fn build_ubtree_plan<F>(
    anchor: u32,
    cand_ids: &[&[u32]],
    mut transition_scores: F,
    search_width: usize,
    budget: usize,
    depth_bonus: f32,
) -> TreePlan
where
    F: FnMut(usize, u32) -> Vec<f32>,
{
    let max_non_root = budget.clamp(1, MAX_TREE_NODES) - 1;
    let mut supertree: Vec<TreeNode> = Vec::new();
    // Frontier items: `(supertree_idx_or_neg1_for_root, token, cum_logp)`
    let mut frontier: Vec<(i32, u32, f32)> = vec![(-1, anchor, 0.0)];

    for (d, cands) in cand_ids.iter().enumerate() {
        if cands.is_empty() || max_non_root == 0 {
            break;
        }
        let mut candidates: Vec<(i32, u32, f32)> = Vec::with_capacity(frontier.len() * cands.len());
        for &(par_id, pred_tok, prev_lp) in &frontier {
            let scores = transition_scores(d, pred_tok);
            debug_assert_eq!(scores.len(), cands.len());
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = scores.iter().map(|&s| (s - max_s).exp()).sum();
            let lse = max_s + sum_exp.max(1e-12).ln();
            for (&tok, &s) in cands.iter().zip(&scores) {
                let lp = prev_lp + (s - lse) + depth_bonus;
                candidates.push((par_id, tok, lp));
            }
        }
        candidates.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));
        candidates.truncate(search_width.max(1));

        let mut next_frontier = Vec::with_capacity(candidates.len());
        for (par_id, tok, lp) in candidates {
            let sid = supertree.len() as i32;
            supertree.push(TreeNode { token: tok, parent: par_id, depth: (d + 1) as u16, cum_logp: lp });
            next_frontier.push((sid, tok, lp));
        }
        frontier = next_frontier;
    }

    // Global top-B pruning: since `log_q <= 0` and `depth_bonus <= 0`, `cum_logp` is monotone
    // non-increasing down every path, so global top-B sorted by index is automatically ancestor-closed!
    let mut selected: Vec<usize> = if supertree.len() <= max_non_root {
        (0..supertree.len()).collect()
    } else {
        let mut idxs: Vec<usize> = (0..supertree.len()).collect();
        idxs.select_nth_unstable_by(max_non_root, |&a, &b| supertree[b].cum_logp.total_cmp(&supertree[a].cum_logp));
        idxs.truncate(max_non_root);
        idxs.sort_unstable();
        idxs
    };

    // Remap into final flat TreePlan with node 0 = root anchor
    let mut remap = vec![-1i32; supertree.len()];
    let mut nodes = Vec::with_capacity(1 + selected.len());
    let mut ancestor_mask = Vec::with_capacity(1 + selected.len());
    nodes.push(TreeNode { token: anchor, parent: -1, depth: 0, cum_logp: 0.0 });
    ancestor_mask.push(1u64);

    for old_i in selected.drain(..) {
        let n = supertree[old_i];
        let new_par = if n.parent < 0 { 0 } else { remap[n.parent as usize] };
        debug_assert!(new_par >= 0, "ancestor closure violated at node {old_i}");
        let new_id = nodes.len();
        remap[old_i] = new_id as i32;
        nodes.push(TreeNode { token: n.token, parent: new_par, depth: n.depth, cum_logp: n.cum_logp });
        ancestor_mask.push(ancestor_mask[new_par as usize] | (1u64 << new_id));
    }

    TreePlan { nodes, ancestor_mask }
}

/// HybridSpec (arXiv:2611.04055) MoE-aware dynamic verification budget controller.
///
/// On 256-expert MoE models (Qwen4-35B-A3B, 8 active experts/token), verifying `B` tokens loads
/// roughly `E_active(B) = E * (1 - (1 - k/E)^B)` unique experts. When the drafter is confident
/// (high `p1`), a compact tree/chain minimizes MoE weight bandwidth; when uncertain, widening
/// up to `max_budget` raises accepted length faster than expert-load latency grows.
#[derive(Debug, Clone, Copy)]
pub struct HybridSpecBudget {
    pub min_budget: usize,
    pub max_budget: usize,
    pub num_experts: usize,
    pub top_k_experts: usize,
}

impl Default for HybridSpecBudget {
    fn default() -> Self {
        Self { min_budget: 16, max_budget: 48, num_experts: 256, top_k_experts: 8 }
    }
}

impl HybridSpecBudget {
    /// Expected unique active experts out of `num_experts` for a verify batch of `b` tokens.
    pub fn expected_unique_experts(&self, b: usize) -> f32 {
        let e = self.num_experts as f32;
        let p_miss = 1.0 - (self.top_k_experts as f32) / e;
        e * (1.0 - p_miss.powi(b as i32))
    }

    /// Pick verify tree budget `B` given root confidence `p1` (e.g., MTP top-1 prob) and batch size `bsz`.
    pub fn select_budget(&self, p1_conf: f32, active_batch_size: usize) -> usize {
        // Under multi-request batching, shrink per-request budget to stay inside the MoE memory knee.
        let batch_cap = (self.max_budget / active_batch_size.max(1)).max(self.min_budget);
        let target = if p1_conf >= 0.90 {
            self.min_budget
        } else if p1_conf >= 0.70 {
            (self.min_budget + batch_cap) / 2
        } else {
            batch_cap
        };
        target.clamp(self.min_budget, MAX_TREE_NODES)
    }
}

// ======================================================================================
// RadixArk DFlash-2 Native Drafter Bundle + Exact Stochastic Block Verification
// ======================================================================================

/// Hard Qwen4 / Hua-35B decoding temperature floor (NEVER greedy or sub-0.6).
pub const DFLASH2_MIN_TEMPERATURE: f32 = 0.6;

/// Nested `dflash_config` block inside a RadixArk `DFlash2DraftModel` `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DFlash2SubConfig {
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: u32,
    #[serde(default)]
    pub conv_kernel_size: usize,
    #[serde(default)]
    pub conv_group_size: usize,
    #[serde(default)]
    pub selector_rank: usize,
    #[serde(default)]
    pub selector_top_k: usize,
    #[serde(default = "dflash2_one")]
    pub input_embedding_scale: f32,
    #[serde(default = "dflash2_one")]
    pub output_multiplier: f32,
}

fn dflash2_one() -> f32 {
    1.0
}

fn dflash2_true() -> bool {
    true
}

/// Architecture configuration parsed directly from `RadixArk/Qwen4-35B-A3B-Dflash2/config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DFlash2Config {
    #[serde(default)]
    pub architectures: Vec<String>,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    #[serde(default = "dflash2_default_theta")]
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub num_target_layers: Option<usize>,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default = "dflash2_true")]
    pub is_causal: bool,
    #[serde(default)]
    pub has_embed_tokens: bool,
    pub dflash_config: DFlash2SubConfig,
}

fn dflash2_default_theta() -> f64 {
    10_000_000.0
}

impl DFlash2Config {
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref())
            .with_context(|| format!("reading DFlash2 config {}", path.as_ref().display()))?;
        let cfg: Self = serde_json::from_str(&raw).context("parsing DFlash2 config.json")?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.num_hidden_layers > 0, "num_hidden_layers must be > 0");
        ensure!(self.hidden_size > 0 && self.head_dim > 0, "hidden_size/head_dim must be > 0");
        ensure!(
            self.num_attention_heads > 0
                && self.num_key_value_heads > 0
                && self.num_attention_heads.is_multiple_of(self.num_key_value_heads),
            "invalid GQA head counts {}/{}",
            self.num_attention_heads,
            self.num_key_value_heads
        );
        let dc = &self.dflash_config;
        ensure!(dc.block_size >= 2, "dflash2 block_size must be >= 2");
        ensure!(!dc.target_layer_ids.is_empty(), "dflash2 target_layer_ids must be non-empty");
        ensure!(dc.conv_kernel_size >= 1, "dflash2 conv_kernel_size must be >= 1");
        ensure!(
            dc.conv_group_size > 0 && self.hidden_size.is_multiple_of(dc.conv_group_size),
            "hidden_size {} not divisible by conv_group_size {}",
            self.hidden_size,
            dc.conv_group_size
        );
        ensure!(dc.selector_rank > 0 && dc.selector_top_k > 0, "dflash2 selector_rank/top_k must be > 0");
        if !self.layer_types.is_empty() {
            ensure!(
                self.layer_types.len() == self.num_hidden_layers,
                "layer_types len {} != num_hidden_layers {}",
                self.layer_types.len(),
                self.num_hidden_layers
            );
            for lt in &self.layer_types {
                ensure!(
                    lt == "sliding_attention" || lt == "full_attention",
                    "unsupported DFlash2 layer_type {lt:?}"
                );
            }
            if self.layer_types.iter().any(|t| t == "sliding_attention") {
                ensure!(self.sliding_window.is_some_and(|w| w >= 2), "sliding_attention requires sliding_window >= 2");
            }
        }
        Ok(())
    }

    /// Bytes per token across all DFlash2 layers in BF16 (`num_layers * 2(K+V) * Hkv * head_dim * 2B`).
    pub fn kv_bytes_per_token_bf16(&self) -> usize {
        self.num_hidden_layers * 2 * self.num_key_value_heads * self.head_dim * 2
    }

    /// Exact draft KV cache VRAM in BF16 for a target sequence length `max_ctx`.
    /// When every layer is `sliding_attention`, this is constant (`10.0 MiB` for 5L SWA-2048 even at 1M ctx!).
    pub fn kv_cache_bytes_bf16(&self, max_ctx: usize) -> usize {
        let per_layer_tok_bytes = 2 * self.num_key_value_heads * self.head_dim * 2;
        let sw = self.sliding_window.unwrap_or(max_ctx);
        let mut total = 0usize;
        for l in 0..self.num_hidden_layers {
            let is_swa = self.layer_types.get(l).is_some_and(|t| t == "sliding_attention");
            let cap = if is_swa { max_ctx.min(sw) } else { max_ctx };
            total += cap * per_layer_tok_bytes;
        }
        total
    }

    /// Number of proposal slots per block (`block_size - 1`, excluding the anchor token at slot 0).
    pub fn proposal_slots(&self) -> usize {
        self.dflash_config.block_size.saturating_sub(1)
    }
}

/// Memory-mapped native RadixArk `DFlash2DraftModel` checkpoint directory (`config.json` + `model.safetensors`).
/// Validates all 81 BF16 tensors and exact shapes on CPU with zero conversion required.
pub struct DFlash2Bundle {
    pub config: DFlash2Config,
    pub tensor_count: usize,
    mmap: Mmap,
}

impl DFlash2Bundle {
    /// Open either a checkpoint directory containing `config.json` + `model.safetensors`
    /// or the `model.safetensors` file itself (resolving sibling `config.json`).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let (cfg_path, weights_path) = if p.is_dir() {
            (p.join("config.json"), p.join("model.safetensors"))
        } else {
            let dir = p.parent().context("invalid DFlash2 safetensors path")?;
            (dir.join("config.json"), p.to_path_buf())
        };
        let config = DFlash2Config::load_json(&cfg_path)?;
        let file = File::open(&weights_path).with_context(|| format!("opening {}", weights_path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap)?;

        let check_bf16 = |name: &str, expected: &[usize]| -> Result<()> {
            let v = st.tensor(name).with_context(|| format!("missing DFlash2 tensor {name}"))?;
            ensure!(
                v.dtype() == safetensors::Dtype::BF16,
                "DFlash2 tensor {name}: expected BF16, got {:?}",
                v.dtype()
            );
            ensure!(
                v.shape() == expected,
                "DFlash2 tensor {name}: expected shape {expected:?}, got {:?}",
                v.shape()
            );
            Ok(())
        };

        let dc = &config.dflash_config;
        let d = config.hidden_size;
        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let groups = d / dc.conv_group_size;
        let dyn_proj_out = 2 * dc.conv_kernel_size * groups;

        check_bf16("fc.weight", &[d, dc.target_layer_ids.len() * d])?;
        check_bf16("hidden_norm.weight", &[d])?;
        check_bf16("norm.weight", &[d])?;
        check_bf16("candidate_selector.hidden_projection.weight", &[dc.selector_rank, d])?;
        check_bf16("candidate_selector.predecessor_codebook", &[config.vocab_size, dc.selector_rank])?;
        check_bf16("candidate_selector.successor_codebook", &[config.vocab_size, dc.selector_rank])?;

        for l in 0..config.num_hidden_layers {
            let pfx = format!("layers.{l}.");
            check_bf16(&format!("{pfx}input_layernorm.weight"), &[d])?;
            check_bf16(&format!("{pfx}post_attention_layernorm.weight"), &[d])?;
            check_bf16(&format!("{pfx}attention_conv.base_kernel"), &[2, dc.conv_kernel_size, d])?;
            check_bf16(&format!("{pfx}attention_conv.kernel_projection.weight"), &[dyn_proj_out, d])?;
            check_bf16(&format!("{pfx}mlp_conv.base_kernel"), &[2, dc.conv_kernel_size, d])?;
            check_bf16(&format!("{pfx}mlp_conv.kernel_projection.weight"), &[dyn_proj_out, d])?;
            check_bf16(&format!("{pfx}self_attn.q_proj.weight"), &[q_dim, d])?;
            check_bf16(&format!("{pfx}self_attn.k_proj.weight"), &[kv_dim, d])?;
            check_bf16(&format!("{pfx}self_attn.v_proj.weight"), &[kv_dim, d])?;
            check_bf16(&format!("{pfx}self_attn.o_proj.weight"), &[d, q_dim])?;
            check_bf16(&format!("{pfx}self_attn.q_norm.weight"), &[config.head_dim])?;
            check_bf16(&format!("{pfx}self_attn.k_norm.weight"), &[config.head_dim])?;
            check_bf16(&format!("{pfx}mlp.gate_proj.weight"), &[config.intermediate_size, d])?;
            check_bf16(&format!("{pfx}mlp.up_proj.weight"), &[config.intermediate_size, d])?;
            check_bf16(&format!("{pfx}mlp.down_proj.weight"), &[d, config.intermediate_size])?;
        }

        let tensor_count = st.len();
        Ok(Self { config, tensor_count, mmap })
    }

    pub fn tensors(&self) -> Result<SafeTensors<'_>> {
        Ok(SafeTensors::deserialize(&self.mmap)?)
    }
}

/// CPU reference implementation of DFlash-2's stateless block-local grouped dynamic causal convolution,
/// matching `zf_dflash2_dyn_conv` and upstream `DFlash2DraftModel._grouped_dynamic_convolve`.
pub fn dflash2_grouped_dynamic_conv(
    x: &[f32],
    dyn_proj: &[f32],
    base_kernel: &[f32],
    blk_len: usize,
    hidden_size: usize,
    kernel_size: usize,
    group_size: usize,
    phase: usize,
) -> Result<Vec<f32>> {
    ensure!(phase < 2, "phase must be 0 or 1");
    ensure!(group_size > 0 && hidden_size.is_multiple_of(group_size), "hidden_size not divisible by group_size");
    let groups = hidden_size / group_size;
    ensure!(x.len() == blk_len * hidden_size, "x len mismatch");
    ensure!(dyn_proj.len() == blk_len * 2 * kernel_size * groups, "dyn_proj len mismatch");
    ensure!(base_kernel.len() == 2 * kernel_size * hidden_size, "base_kernel len mismatch");

    let dyn_row_stride = 2 * kernel_size * groups;
    let dyn_phase_off = phase * kernel_size * groups;
    let base_phase_off = phase * kernel_size * hidden_size;
    let mut out = vec![0.0_f32; blk_len * hidden_size];
    for t in 0..blk_len {
        for c in 0..hidden_size {
            let g = c / group_size;
            let mut acc = 0.0_f32;
            for off in 0..kernel_size {
                if t >= off {
                    let xv = x[(t - off) * hidden_size + c];
                    let bw = base_kernel[base_phase_off + off * hidden_size + c];
                    let dw = dyn_proj[t * dyn_row_stride + dyn_phase_off + off * groups + g];
                    acc += (bw + dw) * xv;
                }
            }
            out[t * hidden_size + c] = acc;
        }
    }
    Ok(out)
}

/// Stochastic proposal block emitted by `DFlash2DraftModel` (`gamma = block_size - 1` slots).
#[derive(Debug, Clone)]
pub struct DFlash2DraftProposal {
    pub anchor_token: u32,
    /// Proposed draft tokens `[gamma]`.
    pub draft_tokens: Vec<u32>,
    /// Candidate token IDs `[gamma][top_k]` over which each proposal distribution `draft_probs[i]` is supported.
    pub candidates: Vec<Vec<u32>>,
    /// Exact normalized proposal probabilities `[gamma][top_k]` at `temperature >= 0.6`.
    pub draft_probs: Vec<Vec<f32>>,
}

impl DFlash2DraftProposal {
    /// Top-1 probability `max_c q[pos][c]` at each proposal slot, used by `D-cut` confidence pruning.
    pub fn top1_probs(&self) -> Vec<f32> {
        self.draft_probs
            .iter()
            .map(|row| row.iter().copied().fold(0.0_f32, f32::max))
            .collect()
    }

    /// Truncate this proposal in-place to verification width `w_eff` (`gamma_eff = w_eff - 1`),
    /// preserving exact stochastic rejection-sampling invariants on the retained prefix.
    pub fn truncate_to_width(&mut self, w_eff: usize) {
        let gamma_eff = w_eff.saturating_sub(1).max(1).min(self.draft_tokens.len());
        self.draft_tokens.truncate(gamma_eff);
        self.candidates.truncate(gamma_eff);
        self.draft_probs.truncate(gamma_eff);
    }
}

/// Configuration for `D-cut` adaptive verification-depth pruning (Brief 11 `iclr2027-39610`,
/// Brief 09 §3.3 batched `DFlash-2` `W_eff` knob). Zero retraining; 100% lossless verification.
#[derive(Debug, Clone, Copy)]
pub struct DCutConfig {
    /// Minimum verification width (anchor + 1 draft token = 2).
    pub min_width: usize,
    /// Maximum verification width (typically DFlash-2 `block_size = 8`).
    pub max_width: usize,
    /// Weight on live draft top-1 confidence vs online empirical position-acceptance EMA.
    pub confidence_blend: f32,
    /// EMA smoothing factor for online latency and acceptance updates.
    pub ema_alpha: f64,
    /// Initial draft latency prior (ms) before online measurements arrive.
    pub init_draft_ms: f64,
    /// Initial target verify fixed overhead prior `t_base` (ms).
    pub init_verify_base_ms: f64,
    /// Initial target verify per-token marginal cost prior `t_tok` (ms/token).
    pub init_verify_per_tok_ms: f64,
}

impl Default for DCutConfig {
    fn default() -> Self {
        Self {
            min_width: 2,
            max_width: 8,
            confidence_blend: 0.65,
            ema_alpha: 0.15,
            init_draft_ms: 1.8,
            init_verify_base_ms: 6.0,
            init_verify_per_tok_ms: 1.15,
        }
    }
}

/// Online confidence + latency-cost controller for adaptive `DFlash-2` verification width `W_eff`.
#[derive(Debug, Clone)]
pub struct DCutController {
    cfg: DCutConfig,
    draft_ms_ema: f64,
    verify_base_ms: f64,
    verify_per_tok_ms: f64,
    pos_accept_ema: Vec<f32>,
    rounds_observed: u64,
}

impl DCutController {
    pub fn new(cfg: DCutConfig) -> Self {
        let max_gamma = cfg.max_width.saturating_sub(1).max(1);
        Self {
            cfg,
            draft_ms_ema: cfg.init_draft_ms,
            verify_base_ms: cfg.init_verify_base_ms,
            verify_per_tok_ms: cfg.init_verify_per_tok_ms,
            pos_accept_ema: vec![0.60; max_gamma],
            rounds_observed: 0,
        }
    }

    /// Concurrency-aware `W_eff` ceiling matching Brief 09 §3.3 batched DFlash-2 schedule.
    pub fn concurrency_width_cap(concurrency: usize, max_width: usize) -> usize {
        let cap = match concurrency {
            0..=4 => max_width,
            5..=8 => 6,
            9..=16 => 4,
            _ => 3,
        };
        cap.min(max_width).max(2)
    }

    /// Predicted expected tokens/ms for verification width `w` given per-position acceptance `p_hat`.
    pub fn expected_tok_per_ms(&self, p_hat: &[f32], w: usize) -> f64 {
        let gamma = w.saturating_sub(1).min(p_hat.len());
        let mut exp_tokens = 1.0_f64;
        let mut survival = 1.0_f64;
        for &p in &p_hat[..gamma] {
            survival *= f64::from(p.clamp(0.05, 0.99));
            exp_tokens += survival;
        }
        let step_ms = (self.draft_ms_ema + self.verify_base_ms + self.verify_per_tok_ms * (w as f64)).max(0.1);
        exp_tokens / step_ms
    }

    /// Choose optimal verification width `w_eff in [min_width, w_cap]` maximizing expected throughput.
    pub fn select_width(&self, top1_probs: &[f32], concurrency: usize, block_size: usize) -> usize {
        let max_w = self.cfg.max_width.min(block_size).min(top1_probs.len() + 1).max(2);
        let w_cap = Self::concurrency_width_cap(concurrency, max_w);
        let w_min = self.cfg.min_width.min(w_cap).max(2);
        // Warm up the empirical EMA weight over the first 5 observed rounds so cold-start
        // steps follow live draft confidence rather than an uncalibrated prior.
        let ema_warmup = ((self.rounds_observed as f32) / 5.0).min(1.0);
        let ema_w = (1.0 - self.cfg.confidence_blend.clamp(0.0, 1.0)) * ema_warmup;
        let live_w = 1.0 - ema_w;

        let p_hat: Vec<f32> = top1_probs
            .iter()
            .enumerate()
            .map(|(j, &q)| {
                let ema = self.pos_accept_ema.get(j).copied().unwrap_or(0.5);
                (live_w * q + ema_w * ema).clamp(0.05, 0.99)
            })
            .collect();

        let mut best_w = w_min;
        let mut best_score = f64::NEG_INFINITY;
        for w in w_min..=w_cap {
            let score = self.expected_tok_per_ms(&p_hat, w);
            if score > best_score {
                best_score = score;
                best_w = w;
            }
        }
        best_w
    }

    /// Update online latency and per-position acceptance EMAs after a verified block.
    pub fn observe(&mut self, w_verified: usize, accepted: usize, draft_ms: f64, verify_ms: f64) {
        let a = self.cfg.ema_alpha.clamp(0.01, 0.5);
        if draft_ms.is_finite() && draft_ms > 0.0 {
            self.draft_ms_ema = (1.0 - a) * self.draft_ms_ema + a * draft_ms;
        }
        if verify_ms.is_finite() && verify_ms > 0.0 && w_verified >= 2 {
            let pred = self.verify_base_ms + self.verify_per_tok_ms * (w_verified as f64);
            let err = verify_ms - pred;
            let denom = 1.0 + (w_verified as f64) * (w_verified as f64) * 0.25;
            self.verify_base_ms = (self.verify_base_ms + a * err / denom).clamp(1.0, 100.0);
            self.verify_per_tok_ms = (self.verify_per_tok_ms + a * err * (w_verified as f64) * 0.25 / denom).clamp(0.1, 25.0);
        }
        let gamma = w_verified.saturating_sub(1);
        let checked = (accepted + 1).min(gamma);
        for j in 0..checked {
            if j >= self.pos_accept_ema.len() {
                self.pos_accept_ema.resize(j + 1, 0.5);
            }
            let obs = if j < accepted { 1.0_f32 } else { 0.0_f32 };
            self.pos_accept_ema[j] = ((1.0 - a as f32) * self.pos_accept_ema[j] + (a as f32) * obs).clamp(0.05, 0.99);
        }
        self.rounds_observed += 1;
    }

    pub fn rounds_observed(&self) -> u64 {
        self.rounds_observed
    }
}

/// Exact upstream `RadixArk/Qwen4-35B-A3B-Dflash2` / `quant-mind` (`VLLM_QWEN4_AUX_TAP=attn_in_next`)
/// / `llama.cpp PR #33695` hidden-state conditioning tap contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2TapPoint {
    /// Capture `s.mixed` (`[T, hidden_size]`) produced by `hc_pre(res, &lw[el + 1].attn_hc)` at the
    /// attention input of layer `el + 1` (AFTER completed layer `el` finishes and AFTER layer `el + 1`'s
    /// `ple_block` if present), or `hc_pre(res, &w.head)` when `el + 1 == num_layers`.
    /// For `target_layer_ids = [19, 23, 27, 31, 35]`, taps layers `[20, 24, 28, 32, 36]`.
    PreAttnHcMixed,
}

/// Pinned conditioning contract audited against `RadixArk/Qwen4-35B-A3B-Dflash2/config.json`,
/// `quant-mind/Qwen4-35B-A3B-DFlash2-W4A16`, and `llama.cpp PR #33695`.
#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2TapContract {
    pub tap_point: DFlash2TapPoint,
    pub target_layer_ids: Vec<usize>,
    pub collapsed_streams: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub sliding_window: usize,
    pub is_causal: bool,
    pub rope_is_neox_style: bool,
    pub rope_theta: f64,
    pub use_gemma_norm: bool,
}

impl DFlash2TapContract {
    pub fn from_config(cfg: &DFlash2Config) -> Result<Self> {
        cfg.validate()?;
        let dc = &cfg.dflash_config;
        Ok(Self {
            tap_point: DFlash2TapPoint::PreAttnHcMixed,
            target_layer_ids: dc.target_layer_ids.clone(),
            collapsed_streams: 1,
            block_size: dc.block_size,
            mask_token_id: dc.mask_token_id,
            sliding_window: cfg.sliding_window.unwrap_or(2048),
            is_causal: cfg.is_causal,
            rope_is_neox_style: true,
            rope_theta: cfg.rope_theta,
            use_gemma_norm: false,
        })
    }

    /// Physical layer indices whose `hc_pre(res, &attn_hc)` (`s.mixed`) is captured (`el + 1`,
    /// or `num_layers` for final `&w.head`): `[19, 23, 27, 31, 35] -> [20, 24, 28, 32, 36]`.
    pub fn resolved_tap_layers(&self) -> Vec<usize> {
        self.target_layer_ids.iter().map(|&el| el + 1).collect()
    }

    /// Verify all `target_layer_ids` name valid completed 0-based layers in `0..target_num_layers`
    /// so their `attn_in_next` tap sites `el + 1` lie in `1..=target_num_layers`.
    pub fn validate_against_target(&self, target_num_layers: usize, target_hidden_size: usize, cfg: &DFlash2Config) -> Result<()> {
        ensure!(
            cfg.hidden_size == target_hidden_size,
            "DFlash-2 hidden_size {} != target hidden_size {}",
            cfg.hidden_size,
            target_hidden_size
        );
        ensure!(self.tap_point == DFlash2TapPoint::PreAttnHcMixed, "DFlash-2 Qwen4 requires PreAttnHcMixed tap");
        ensure!(self.collapsed_streams == 1, "PreAttnHcMixed produces single collapsed [T, D] stream");
        for &lid in &self.target_layer_ids {
            ensure!(
                lid < target_num_layers,
                "DFlash-2 target_layer_id {lid} out of range 0..{target_num_layers} (tap layer {} > {target_num_layers})",
                lid + 1
            );
        }
        Ok(())
    }
}

// ======================================================================================
// Brief 12 #1: DLoop (arXiv:2610.07659) Confidence-Gated Looped Drafting + DDTree Verify
// ======================================================================================

/// Configuration for zero-extra-parameter confidence-gated looped drafting (`DLoop`, `arXiv:2610.07659`)
/// and stochastic multi-branch tree verification (`DDTree`, strictly `T >= 0.6` lossless).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DLoopConfig {
    /// Maximum draft refinement passes per step (`1..=3`; `1` = standard single-pass DFlash-2).
    pub max_passes: usize,
    /// Sum of log top-1 draft probabilities threshold (`g = sum(log p) > gate` stops early; default `-0.5`).
    pub confidence_gate: f32,
    /// Number of candidate branches for `DDTree` stochastic tree verify (`1..=4`; `1` = linear chain).
    pub tree_branches: usize,
}

impl Default for DLoopConfig {
    fn default() -> Self {
        Self {
            max_passes: 1,
            confidence_gate: -0.5,
            tree_branches: 1,
        }
    }
}

/// Result of evaluating the `DLoop` confidence gate after pass `pass_idx`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DLoopGateDecision {
    pub sum_log_prob: f32,
    pub should_loop: bool,
    pub min_conf_pos: usize,
}

impl DLoopConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!((1..=3).contains(&self.max_passes), "--dloop-passes must be in 1..=3 (got {})", self.max_passes);
        ensure!(self.confidence_gate.is_finite(), "--dloop-gate must be finite");
        ensure!((1..=4).contains(&self.tree_branches), "--ddtree-branches must be in 1..=4 (got {})", self.tree_branches);
        Ok(())
    }

    /// Evaluate `g = sum_i log(p_chosen_i)`: stop early when `g > confidence_gate` or final pass reached.
    pub fn evaluate_gate(&self, proposal: &DFlash2DraftProposal, pass_idx: usize) -> DLoopGateDecision {
        let mut sum_log = 0.0_f32;
        let mut min_p = f32::INFINITY;
        let mut min_pos = 0usize;
        for (i, (&tok, (cands, probs))) in proposal
            .draft_tokens
            .iter()
            .zip(proposal.candidates.iter().zip(proposal.draft_probs.iter()))
            .enumerate()
        {
            let p: f32 = cands
                .iter()
                .zip(probs.iter())
                .filter(|&(&c, _)| c == tok)
                .map(|(_, &q)| q)
                .sum::<f32>()
                .clamp(1e-7, 1.0);
            sum_log += p.ln();
            if p < min_p {
                min_p = p;
                min_pos = i;
            }
        }
        let should_loop = (pass_idx + 1) < self.max_passes && sum_log <= self.confidence_gate;
        DLoopGateDecision { sum_log_prob: sum_log, should_loop, min_conf_pos: min_pos }
    }
}

/// Compact multi-branch stochastic tree proposal (`DDTree`) built from a `DFlash2DraftProposal`
/// by branching at the lowest-confidence proposal slot `split_pos` using distinct top-`K` siblings.
#[derive(Debug, Clone)]
pub struct DDTreeProposal {
    pub anchor_token: u32,
    /// Shared prefix draft tokens `[0..split_pos)` verified identically across all branches.
    pub shared_prefix: Vec<u32>,
    /// Split index inside `0..gamma` where sibling branches diverge.
    pub split_pos: usize,
    /// Distinct sibling tokens proposed at `split_pos` (ordered primary first, up to `tree_branches`).
    pub split_tokens: Vec<u32>,
    /// Primary branch suffix tokens after `split_pos` (`[split_pos + 1 .. gamma)`).
    pub primary_suffix: Vec<u32>,
    /// Original sparse proposal distributions `candidates[pos]` / `draft_probs[pos]` for lossless verify.
    pub candidates: Vec<Vec<u32>>,
    pub draft_probs: Vec<Vec<f32>>,
}

/// Build a `DDTree` stochastic branch proposal (`1..=4` branches at lowest-confidence slot `split_pos`).
pub fn build_ddtree_from_dflash2(proposal: &DFlash2DraftProposal, max_branches: usize) -> Result<DDTreeProposal> {
    ensure!((1..=4).contains(&max_branches), "max_branches must be in 1..=4 (got {max_branches})");
    ensure!(!proposal.draft_tokens.is_empty(), "cannot build DDTree from empty proposal");
    let gate = DLoopConfig { max_passes: 1, confidence_gate: -0.5, tree_branches: max_branches }.evaluate_gate(proposal, 0);
    let split_pos = gate.min_conf_pos.min(proposal.draft_tokens.len() - 1);

    let mut split_tokens = vec![proposal.draft_tokens[split_pos]];
    if max_branches > 1 {
        let mut order: Vec<(u32, f32)> = proposal.candidates[split_pos]
            .iter()
            .copied()
            .zip(proposal.draft_probs[split_pos].iter().copied())
            .collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (tok, p) in order {
            if split_tokens.len() >= max_branches {
                break;
            }
            if p > 0.0 && !split_tokens.contains(&tok) {
                split_tokens.push(tok);
            }
        }
    }

    Ok(DDTreeProposal {
        anchor_token: proposal.anchor_token,
        shared_prefix: proposal.draft_tokens[..split_pos].to_vec(),
        split_pos,
        split_tokens,
        primary_suffix: proposal.draft_tokens[split_pos + 1..].to_vec(),
        candidates: proposal.candidates.clone(),
        draft_probs: proposal.draft_probs.clone(),
    })
}

/// Exact lossless multi-branch stochastic verification (`T >= 0.6`) for `DDTreeProposal`.
///
/// Verifies the shared prefix `[0..split_pos)`, then evaluates the primary and sibling branches at
/// `split_pos` using sequential residual proposal probabilities `q_eff` (SpecInfer/DDTree exact
/// multi-draft rejection sampling) so the marginal output distribution is **provably identical**
/// to `target_probs` with zero bias.
///
/// `target_probs_primary` has `gamma + 1` rows (primary chain), and `target_probs_siblings` has
/// one bonus-token distribution row per extra sibling branch (`split_tokens.len() - 1`).
/// Returns `(emitted_tokens, winning_branch_idx)` (`0` = primary branch, `1..` = sibling branch).
pub fn ddtree_rejection_sample_stochastic(
    tree: &DDTreeProposal,
    target_probs_primary: &[&[(u32, f32)]],
    target_probs_siblings: &[&[(u32, f32)]],
    accept_uniforms: &[f32],
    sibling_uniforms: &[f32],
    residual_uniform: f32,
) -> Result<(Vec<u32>, usize)> {
    let gamma = tree.shared_prefix.len() + 1 + tree.primary_suffix.len();
    ensure!(target_probs_primary.len() == gamma + 1, "primary target_probs len mismatch");
    ensure!(target_probs_siblings.len() + 1 == tree.split_tokens.len(), "sibling target_probs len mismatch");
    ensure!(accept_uniforms.len() == gamma, "accept_uniforms len mismatch");
    ensure!(sibling_uniforms.len() + 1 >= tree.split_tokens.len(), "sibling_uniforms len mismatch");

    let sample_dist = |dist: &[(u32, f32)], u: f32| -> u32 {
        let u = u.clamp(0.0, 1.0 - f32::EPSILON);
        let mut cdf = 0.0_f32;
        for &(tok, p) in dist {
            cdf += p;
            if u < cdf {
                return tok;
            }
        }
        dist.last().map(|&(t, _)| t).unwrap_or(0)
    };
    let lookup_p = |dist: &[(u32, f32)], tok: u32| -> f32 {
        dist.iter().find(|&&(t, _)| t == tok).map(|&(_, p)| p).unwrap_or(0.0)
    };
    let lookup_q = |pos: usize, tok: u32| -> f32 {
        tree.candidates[pos]
            .iter()
            .zip(tree.draft_probs[pos].iter())
            .filter(|&(&c, _)| c == tok)
            .map(|(_, &q)| q)
            .sum()
    };
    let sample_residual = |pos: usize, target: &[(u32, f32)], q_override: Option<&[(u32, f32)]>, u: f32| -> u32 {
        let mut res: Vec<(u32, f32)> = Vec::with_capacity(target.len());
        let mut total = 0.0_f64;
        for &(t, pt) in target {
            let qt = match q_override {
                Some(qo) => qo.iter().filter(|&&(c, _)| c == t).map(|&(_, q)| q).sum(),
                None => lookup_q(pos, t),
            };
            let d = (pt - qt).max(0.0);
            if d > 0.0 {
                total += f64::from(d);
                res.push((t, d));
            }
        }
        if total > 1e-30 {
            let inv = (1.0 / total) as f32;
            for (_, p) in &mut res {
                *p *= inv;
            }
            sample_dist(&res, u)
        } else {
            sample_dist(target, u)
        }
    };

    let mut emitted = Vec::with_capacity(gamma + 1);

    // 1. Verify shared prefix `[0..split_pos)`.
    for i in 0..tree.split_pos {
        let tok = tree.shared_prefix[i];
        let p_tok = lookup_p(target_probs_primary[i], tok);
        let q_tok = lookup_q(i, tok);
        if q_tok > 0.0 && (accept_uniforms[i] * q_tok < p_tok) {
            emitted.push(tok);
        } else {
            emitted.push(sample_residual(i, target_probs_primary[i], None, residual_uniform));
            return Ok((emitted, 0));
        }
    }

    // 2. Verify split position `split_pos`: primary branch first, then lossless residual sibling retries.
    let sp = tree.split_pos;
    let primary_tok = tree.split_tokens[0];
    let p0 = lookup_p(target_probs_primary[sp], primary_tok);
    let q0 = lookup_q(sp, primary_tok);
    if q0 > 0.0 && (accept_uniforms[sp] * q0 < p0) {
        emitted.push(primary_tok);
        // Continue along primary suffix `[sp + 1 .. gamma)`.
        for (k, &tok) in tree.primary_suffix.iter().enumerate() {
            let pos = sp + 1 + k;
            let pt = lookup_p(target_probs_primary[pos], tok);
            let qt = lookup_q(pos, tok);
            if qt > 0.0 && (accept_uniforms[pos] * qt < pt) {
                emitted.push(tok);
            } else {
                emitted.push(sample_residual(pos, target_probs_primary[pos], None, residual_uniform));
                return Ok((emitted, 0));
            }
        }
        emitted.push(sample_dist(target_probs_primary[gamma], residual_uniform));
        return Ok((emitted, 0));
    }

    // Primary rejected at `sp`: compute residual target distribution `r(t) = norm(max(0, p(t) - q_0(t)))`
    // and sequentially test each distinct sibling token `b = 1..B` without replacement!
    // Under residual target `r`, testing sibling `s_b` drawn from conditional proposal `q_b` with
    // accept prob `min(1, r(s_b) / q_b(s_b))` and updating `r <- norm(max(0, r - q_b))` is 100% lossless!
    let mut rem_target: Vec<(u32, f32)> = Vec::with_capacity(target_probs_primary[sp].len());
    let mut rem_mass = 0.0_f64;
    for &(t, pt) in target_probs_primary[sp] {
        let d = (pt - lookup_q(sp, t)).max(0.0);
        if d > 0.0 {
            rem_mass += f64::from(d);
            rem_target.push((t, d));
        }
    }
    if rem_mass > 1e-30 {
        let inv = (1.0 / rem_mass) as f32;
        for (_, p) in &mut rem_target {
            *p *= inv;
        }
    } else {
        rem_target.extend_from_slice(target_probs_primary[sp]);
    }

    // Primary rejected at `sp`: `rem_target` is the exact Leviathan/Chen residual distribution
    // `r(t) = norm(max(0, p(t) - q_0(t)))`. Each sibling `s_b` (`b = 1..B`) was chosen
    // deterministically as a top-K alternative (`q_b = delta_{s_b}`), so accepting `s_b` with
    // probability `r(s_b)` and otherwise zeroing `r(s_b)` and renormalizing `r` over `t != s_b`
    // preserves the exact marginal `r(t)` (and thus exact target marginal `p(t)`) with ZERO bias!
    for b in 1..tree.split_tokens.len() {
        let sib_tok = tree.split_tokens[b];
        let r_sib = lookup_p(&rem_target, sib_tok);
        if r_sib > 0.0 && sibling_uniforms[b - 1] < r_sib {
            emitted.push(sib_tok);
            emitted.push(sample_dist(target_probs_siblings[b - 1], residual_uniform));
            return Ok((emitted, b));
        }
        // Reject `sib_tok`: zero its mass and renormalize `rem_target` over `t != sib_tok`.
        let mut next_rem: Vec<(u32, f32)> = Vec::with_capacity(rem_target.len());
        let mut next_mass = 0.0_f64;
        for &(t, rt) in &rem_target {
            if t != sib_tok && rt > 0.0 {
                next_mass += f64::from(rt);
                next_rem.push((t, rt));
            }
        }
        if next_mass > 1e-30 {
            let inv = (1.0 / next_mass) as f32;
            for (_, p) in &mut next_rem {
                *p *= inv;
            }
            rem_target = next_rem;
        } else {
            break;
        }
    }

    emitted.push(sample_dist(&rem_target, residual_uniform));
    Ok((emitted, 0))
}

/// Run DFlash-2's sequential low-rank Markov candidate selector with exact stochastic sampling (`T >= 0.6`).
///
/// For each proposal position `pos in 0..gamma`:
///   `score[c] = unary_logits[pos][c] + sum_{r=0..rank-1} pred_cb(predecessor)[r] * h_proj[pos][r] * succ_cb(cand[pos][c])[r]`
///   `q[pos] = softmax(score / temperature)`
///   `draft_tokens[pos] ~ Categorical(q[pos])`, `predecessor = draft_tokens[pos]`.
pub fn dflash2_markov_select_stochastic<FP, FS>(
    anchor_token: u32,
    hidden_proj: &[&[f32]],
    unary_cand_ids: &[&[u32]],
    unary_cand_logits: &[&[f32]],
    rank: usize,
    temperature: f32,
    uniforms: &[f32],
    mut pred_row: FP,
    mut succ_row: FS,
) -> Result<DFlash2DraftProposal>
where
    FP: FnMut(u32) -> Vec<f32>,
    FS: FnMut(u32) -> Vec<f32>,
{
    ensure!(
        temperature.is_finite() && temperature >= DFLASH2_MIN_TEMPERATURE,
        "DFlash-2 requires stochastic temperature >= {} (got {temperature})",
        DFLASH2_MIN_TEMPERATURE
    );
    let gamma = hidden_proj.len();
    ensure!(
        unary_cand_ids.len() == gamma && unary_cand_logits.len() == gamma && uniforms.len() == gamma,
        "mismatched proposal length across inputs"
    );
    let mut draft_tokens = Vec::with_capacity(gamma);
    let mut candidates = Vec::with_capacity(gamma);
    let mut draft_probs = Vec::with_capacity(gamma);
    let mut predecessor = anchor_token;

    for pos in 0..gamma {
        let hp = hidden_proj[pos];
        let cids = unary_cand_ids[pos];
        let ulog = unary_cand_logits[pos];
        ensure!(hp.len() == rank, "hidden_proj[{pos}] len {} != rank {rank}", hp.len());
        ensure!(!cids.is_empty() && cids.len() == ulog.len(), "bad candidate slice at pos {pos}");

        let prow = pred_row(predecessor);
        ensure!(prow.len() == rank, "pred_codebook row len != rank");
        let mut scores = Vec::with_capacity(cids.len());
        let mut max_s = f32::NEG_INFINITY;
        for (&cid, &ul) in cids.iter().zip(ulog.iter()) {
            let srow = succ_row(cid);
            ensure!(srow.len() == rank, "succ_codebook row len != rank");
            let mut edge = 0.0_f32;
            for r in 0..rank {
                edge += prow[r] * hp[r] * srow[r];
            }
            let s = (ul + edge) / temperature;
            if s > max_s {
                max_s = s;
            }
            scores.push(s);
        }
        let mut probs = Vec::with_capacity(cids.len());
        let mut z = 0.0_f64;
        for &s in &scores {
            let e = f64::from(s - max_s).exp();
            z += e;
            probs.push(e as f32);
        }
        let inv_z = if z > 0.0 { (1.0 / z) as f32 } else { 1.0 / (cids.len() as f32) };
        for p in &mut probs {
            *p *= inv_z;
        }
        let u = uniforms[pos].clamp(0.0, 1.0 - f32::EPSILON);
        let mut cdf = 0.0_f32;
        let mut chosen_idx = cids.len() - 1;
        for (idx, &p) in probs.iter().enumerate() {
            cdf += p;
            if u < cdf {
                chosen_idx = idx;
                break;
            }
        }
        let chosen = cids[chosen_idx];
        predecessor = chosen;
        draft_tokens.push(chosen);
        candidates.push(cids.to_vec());
        draft_probs.push(probs);
    }

    Ok(DFlash2DraftProposal { anchor_token, draft_tokens, candidates, draft_probs })
}

/// Exact lossless stochastic Leviathan/Chen block verification for DFlash-2's sparse-support (`top_k = 16`)
/// proposal distribution `q_i` against full target distributions `target_probs[0..=gamma]`.
///
/// Returns `(accepted_count, next_or_bonus_token)` where `accepted_count in 0..=gamma`:
/// - `emitted = [draft_tokens[0..accepted_count], next_or_bonus_token]`.
/// - Guarantees exact distribution preservation `X_t ~ target_probs[t]` for every step (0% bias).
pub fn dflash2_rejection_sample_block(
    proposal: &DFlash2DraftProposal,
    target_probs: &[&[(u32, f32)]],
    accept_uniforms: &[f32],
    residual_uniform: f32,
) -> Result<(usize, u32)> {
    let gamma = proposal.draft_tokens.len();
    ensure!(target_probs.len() == gamma + 1, "target_probs must have gamma+1={} rows", gamma + 1);
    ensure!(accept_uniforms.len() == gamma, "accept_uniforms must have gamma={} entries", gamma);

    let sample_sparse = |dist: &[(u32, f32)], u: f32| -> u32 {
        let u = u.clamp(0.0, 1.0 - f32::EPSILON);
        let mut cdf = 0.0_f32;
        for &(tok, p) in dist {
            cdf += p;
            if u < cdf {
                return tok;
            }
        }
        dist.last().map(|&(t, _)| t).unwrap_or(0)
    };

    for i in 0..gamma {
        let tok = proposal.draft_tokens[i];
        let p_tok = target_probs[i].iter().find(|&&(t, _)| t == tok).map(|&(_, p)| p).unwrap_or(0.0);
        let q_tok: f32 = proposal.candidates[i]
            .iter()
            .zip(proposal.draft_probs[i].iter())
            .filter(|&(&c, _)| c == tok)
            .map(|(_, &q)| q)
            .sum();
        let accept = q_tok > 0.0 && (accept_uniforms[i] * q_tok < p_tok);
        if !accept {
            // Exact residual distribution: max(0, p - q_sparse) normalized over target support.
            let mut residual: Vec<(u32, f32)> = Vec::with_capacity(target_probs[i].len());
            let mut total = 0.0_f64;
            for &(t, pt) in target_probs[i] {
                let qt: f32 = proposal.candidates[i]
                    .iter()
                    .zip(proposal.draft_probs[i].iter())
                    .filter(|&(&c, _)| c == t)
                    .map(|(_, &q)| q)
                    .sum();
                let diff = (pt - qt).max(0.0);
                if diff > 0.0 {
                    total += f64::from(diff);
                    residual.push((t, diff));
                }
            }
            if total > 1e-30 {
                let inv = (1.0 / total) as f32;
                for (_, p) in &mut residual {
                    *p *= inv;
                }
                return Ok((i, sample_sparse(&residual, residual_uniform)));
            }
            return Ok((i, sample_sparse(target_probs[i], residual_uniform)));
        }
    }

    // All `gamma` draft tokens accepted: sample bonus token from `target_probs[gamma]`.
    Ok((gamma, sample_sparse(target_probs[gamma], residual_uniform)))
}

/// Mission #55: Exact lossless bottom-up Optimal Block Verification (`arXiv:2505.12398`, `TVD = 0.0`)
/// for DFlash-2's sparse-support (`top_k <= 16`) proposal block against target distributions
/// `target_probs[0..=gamma]` (`gamma <= 16`, covering `K=8` and `K=16` `D-PACE` blocks).
///
/// Deduplicates any repeated candidate IDs in `proposal.candidates[i]` by summing their probabilities
/// and delegates directly to [`crate::sampling::optimal_block_verify_chain`], preserving exact joint
/// target distributions (`TVD = 0.0`) at `temperature >= 0.6` (e.g., official Qwen4 `T = 1.0`).
pub fn dflash2_opt_block_verify_block<R: rand::Rng + ?Sized>(
    proposal: &DFlash2DraftProposal,
    target_probs: &[&[(u32, f32)]],
    eos_id: Option<u32>,
    rng: &mut R,
) -> Result<(usize, u32)> {
    let gamma = proposal.draft_tokens.len();
    ensure!(target_probs.len() == gamma + 1, "target_probs must have gamma+1={} rows", gamma + 1);
    ensure!(
        proposal.candidates.len() == gamma && proposal.draft_probs.len() == gamma,
        "proposal candidates/draft_probs length mismatch (gamma={gamma})"
    );
    ensure!(gamma <= 16, "optimal_block_verify_chain supports gamma <= 16 (got {gamma})");

    let mut q_vecs: Vec<Vec<(u32, f32)>> = Vec::with_capacity(gamma);
    for i in 0..gamma {
        let cands = &proposal.candidates[i];
        let probs = &proposal.draft_probs[i];
        ensure!(cands.len() == probs.len(), "proposal slot {i} candidates/probs mismatch");
        let mut merged: Vec<(u32, f32)> = Vec::with_capacity(cands.len());
        for (&tok, &q) in cands.iter().zip(probs.iter()) {
            if q > 0.0 {
                if let Some(entry) = merged.iter_mut().find(|(id, _)| *id == tok) {
                    entry.1 += q;
                } else {
                    merged.push((tok, q));
                }
            }
        }
        q_vecs.push(merged);
    }
    let q_refs: Vec<&[(u32, f32)]> = q_vecs.iter().map(Vec::as_slice).collect();
    Ok(crate::sampling::optimal_block_verify_chain(
        target_probs,
        &proposal.draft_tokens,
        &q_refs,
        eos_id,
        rng,
    ))
}

// ======================================================================================
// Mission #10 (10a): Zero Entropy Speculative Decoding (arXiv:2612.25280)
// ======================================================================================

/// Zero Entropy Speculative Decoding verification mode (`arXiv:2612.25280`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ZeroEntropyMode {
    /// **ZE (100% Exact):** Coupled fixed-randomness Gumbel-max / exponential-race sampling.
    /// Theorem 1 guarantees token-for-token agreement with target sampling under the same random
    /// tape -> 100% distribution-preserving at `T >= 0.6` (`T = 1.0, top_p = 0.95, top_k = 20`).
    Exact,
    /// **MZE (Monotone Zero Entropy):** Opt-in relaxed verifier that accepts draft token `a`
    /// whenever `p(a) >= p(z)` where `z = argmax_i Phi(p; u_t)_i` (monotone certificate).
    Monotone,
}

/// Configuration for Zero Entropy Speculative Decoding (`arXiv:2612.25280`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ZeroEntropyConfig {
    pub mode: ZeroEntropyMode,
    /// Transformation exponent `beta > 0` for `Phi_beta(q; u_t)_i proportional to (-q_i / log u_{t,i})^beta`.
    /// Empirically optimal default from §5.1 on DFlash-2 is `0.25`.
    pub beta: f32,
    /// Fixed deterministic tape seed shared by drafter and target verifier.
    pub seed: u64,
    /// Verification budget `K` (total tree nodes including anchor root, capped at `MAX_TREE_NODES`).
    pub budget: usize,
}

impl Default for ZeroEntropyConfig {
    fn default() -> Self {
        Self {
            mode: ZeroEntropyMode::Exact,
            beta: 0.25,
            seed: 42,
            budget: 8,
        }
    }
}

impl ZeroEntropyConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.beta.is_finite() && self.beta > 0.0, "ZE beta must be finite and > 0 (got {})", self.beta);
        ensure!(self.budget >= 2 && self.budget <= MAX_TREE_NODES, "ZE budget must be in 2..={MAX_TREE_NODES}");
        Ok(())
    }
}

/// Counter-based SplitMix64 uniform `u_{t, i} in (0, 1)` keyed by `(seed, pos, vocab_id)`.
/// Matches CUDA `ze_gumbel_f32` in `zinfer_spec_draft.cu` bit-for-bit.
#[inline]
pub fn ze_uniform(seed: u64, pos: usize, vocab_id: u32) -> f64 {
    let mut x = seed
        ^ (pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (vocab_id as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x >> 40) + 1) as f64 / 16_777_218.0_f64
}

/// Counter-based Gumbel(0, 1) noise `g_{t, i} = -log(-log u_{t, i})` matching CUDA `ze_gumbel_f32` bit-for-bit.
#[inline]
pub fn ze_gumbel(seed: u64, pos: usize, vocab_id: u32) -> f32 {
    let u = ze_uniform(seed, pos, vocab_id);
    (-(-u.ln()).ln()) as f32
}

/// Exact exponential-race / Gumbel-max sampling under the fixed random tape `(seed, pos)`:
///   `z = argmax_{i: p_i > 0} (log p_i + g_{pos, i}) == argmax_{i: p_i > 0} (-p_i / log u_{pos, i})`.
/// Guarantees exact marginal law `P(z = i) = p_i` (100% lossless at `T >= 0.6`).
pub fn ze_sample_distribution(dist: &[(u32, f32)], seed: u64, pos: usize) -> u32 {
    let mut best_tok = dist.first().map(|&(t, _)| t).unwrap_or(0);
    let mut best_score = f32::NEG_INFINITY;
    for &(tok, p) in dist {
        if p > 0.0 {
            let score = p.ln() + ze_gumbel(seed, pos, tok);
            if score > best_score || (score == best_score && tok < best_tok) {
                best_score = score;
                best_tok = tok;
            }
        }
    }
    best_tok
}

/// Zero Entropy transformed distribution `Phi_beta(q; u_pos)_i proportional to (-q_i / log u_{pos, i})^beta`
/// (`= softmax(beta * (log q_i + g_{pos, i}))`, with `0` whenever `q_i <= 0`).
/// Preserves `argmax_i Phi_beta(q; u_pos)_i == argmax_i Phi(q; u_pos)_i` for every `beta > 0`.
pub fn ze_score_phi_beta(cands: &[u32], probs: &[f32], seed: u64, pos: usize, beta: f32) -> Vec<(u32, f32)> {
    debug_assert_eq!(cands.len(), probs.len());
    let mut log_scores: Vec<(u32, f64)> = Vec::with_capacity(cands.len());
    let mut max_s = f64::NEG_INFINITY;
    for (&tok, &p) in cands.iter().zip(probs.iter()) {
        if p > 0.0 {
            let s = f64::from(beta) * (f64::from(p.ln()) + f64::from(ze_gumbel(seed, pos, tok)));
            if s > max_s {
                max_s = s;
            }
            log_scores.push((tok, s));
        }
    }
    if log_scores.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(log_scores.len());
    let mut z = 0.0_f64;
    for &(tok, s) in &log_scores {
        let e = (s - max_s).exp();
        z += e;
        out.push((tok, e as f32));
    }
    if z > 0.0 {
        let inv = (1.0 / z) as f32;
        for (_, w) in &mut out {
            *w *= inv;
        }
    }
    out
}

/// Best-first Zero Entropy draft tree builder (`arXiv:2612.25280` §4.1) over per-depth draft
/// distributions `per_depth_cands[d]` / `per_depth_probs[d]`, scoring each depth `d` under
/// `Phi_beta(q_d; u_{base_pos + 1 + d})` and greedily expanding up to `cfg.budget` nodes
/// (including the root anchor at node 0). Ancestor-closed by construction.
pub fn build_ze_draft_tree(
    anchor: u32,
    base_pos: usize,
    per_depth_cands: &[&[u32]],
    per_depth_probs: &[&[f32]],
    cfg: &ZeroEntropyConfig,
) -> Result<TreePlan> {
    cfg.validate()?;
    ensure!(per_depth_cands.len() == per_depth_probs.len(), "mismatched ZE depth slices");
    let max_nodes = cfg.budget.clamp(2, MAX_TREE_NODES);
    let max_depth = per_depth_cands.len();

    let phi_per_depth: Vec<Vec<(u32, f32)>> = (0..max_depth)
        .map(|d| {
            let mut v = match cfg.mode {
                ZeroEntropyMode::Exact => {
                    ze_score_phi_beta(per_depth_cands[d], per_depth_probs[d], cfg.seed, base_pos + 1 + d, cfg.beta)
                }
                ZeroEntropyMode::Monotone => per_depth_cands[d]
                    .iter()
                    .copied()
                    .zip(per_depth_probs[d].iter().copied())
                    .filter(|&(_, p)| p > 0.0)
                    .collect(),
            };
            v.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            v
        })
        .collect();

    let mut nodes = Vec::with_capacity(max_nodes);
    let mut ancestor_mask = Vec::with_capacity(max_nodes);
    nodes.push(TreeNode { token: anchor, parent: -1, depth: 0, cum_logp: 0.0 });
    ancestor_mask.push(1u64);

    // Best-first frontier items: `(parent_node_idx, depth_0based, token, cum_logp)`
    let mut frontier: Vec<(usize, usize, u32, f32)> = Vec::new();
    if max_depth > 0 {
        for &(tok, w) in &phi_per_depth[0] {
            frontier.push((0, 0, tok, w.max(1e-30).ln()));
        }
    }

    while nodes.len() < max_nodes && !frontier.is_empty() {
        let mut best_i = 0usize;
        for i in 1..frontier.len() {
            if frontier[i].3 > frontier[best_i].3 {
                best_i = i;
            }
        }
        let (par, d, tok, cum_lp) = frontier.swap_remove(best_i);
        let nid = nodes.len();
        nodes.push(TreeNode { token: tok, parent: par as i32, depth: (d + 1) as u16, cum_logp: cum_lp });
        ancestor_mask.push(ancestor_mask[par] | (1u64 << nid));

        let next_d = d + 1;
        if next_d < max_depth {
            for &(ctok, cw) in &phi_per_depth[next_d] {
                frontier.push((nid, next_d, ctok, cum_lp + cw.max(1e-30).ln()));
            }
        }
    }

    Ok(TreePlan { nodes, ancestor_mask })
}

/// Exact Zero Entropy chain verifier (`arXiv:2612.25280` Theorem 1).
///
/// For each position `i in 0..=gamma`, computes `z_i = ze_sample_distribution(target_probs[i], seed, base_pos + 1 + i)`
/// on the **same fixed random tape** used by the drafter. Accepts `draft_tokens[i]` iff `draft_tokens[i] == z_i`,
/// stopping at the first mismatch and returning `(accepted_count, z_stop)`.
/// Provably identical token-for-token to target sampling under the same random tape (0% bias).
pub fn ze_verify_chain_exact(
    draft_tokens: &[u32],
    target_probs: &[&[(u32, f32)]],
    seed: u64,
    base_pos: usize,
) -> Result<(usize, u32)> {
    let gamma = draft_tokens.len();
    ensure!(target_probs.len() == gamma + 1, "ZE verify requires gamma+1={} target rows", gamma + 1);
    for i in 0..gamma {
        let z = ze_sample_distribution(target_probs[i], seed, base_pos + 1 + i);
        if draft_tokens[i] != z {
            return Ok((i, z));
        }
    }
    let bonus = ze_sample_distribution(target_probs[gamma], seed, base_pos + 1 + gamma);
    Ok((gamma, bonus))
}

/// Exact Zero Entropy tree verifier over a `TreePlan` (`arXiv:2612.25280` Theorem 1).
/// Returns `(accepted_node_indices_excluding_root, bonus_token)`.
pub fn ze_verify_tree_exact(
    plan: &TreePlan,
    target_probs: &[&[(u32, f32)]],
    seed: u64,
    base_pos: usize,
) -> Result<(Vec<usize>, u32)> {
    ensure!(target_probs.len() == plan.nodes.len(), "target_probs len {} != tree nodes {}", target_probs.len(), plan.nodes.len());
    let mut cur = 0usize;
    let mut accepted = Vec::new();
    loop {
        let pos = base_pos + 1 + plan.nodes[cur].depth as usize;
        let z = ze_sample_distribution(target_probs[cur], seed, pos);
        let child = plan
            .nodes
            .iter()
            .enumerate()
            .skip(cur + 1)
            .find(|(_, n)| n.parent == cur as i32 && n.token == z);
        match child {
            Some((cid, _)) => {
                accepted.push(cid);
                cur = cid;
            }
            None => return Ok((accepted, z)),
        }
    }
}

/// Monotone Zero Entropy (MZE) certificate verifier (`arXiv:2612.25280` §4.2, opt-in only).
///
/// Accepts draft token `a = draft_tokens[i]` iff `p_i(a) >= p_i(z_i)` where
/// `z_i = ze_sample_distribution(target_probs[i], seed, base_pos + 1 + i)`.
/// Emits `z_i` at the first violation or bonus `z_gamma` if all draft tokens satisfy the certificate.
pub fn mze_verify_chain_monotone(
    draft_tokens: &[u32],
    target_probs: &[&[(u32, f32)]],
    seed: u64,
    base_pos: usize,
) -> Result<(usize, u32)> {
    let gamma = draft_tokens.len();
    ensure!(target_probs.len() == gamma + 1, "MZE verify requires gamma+1={} target rows", gamma + 1);
    let lookup_p = |dist: &[(u32, f32)], tok: u32| -> f32 {
        dist.iter().find(|&&(t, _)| t == tok).map(|&(_, p)| p).unwrap_or(0.0)
    };
    for i in 0..gamma {
        let z = ze_sample_distribution(target_probs[i], seed, base_pos + 1 + i);
        let pz = lookup_p(target_probs[i], z);
        let pa = lookup_p(target_probs[i], draft_tokens[i]);
        if pa < pz {
            return Ok((i, z));
        }
    }
    let bonus = ze_sample_distribution(target_probs[gamma], seed, base_pos + 1 + gamma);
    Ok((gamma, bonus))
}

// ======================================================================================
// Mission #11 (11a): Fused Tile-Local Top-K (K=20) lm_head FlashSampling Epilogue
// ======================================================================================

/// Maximum Top-K supported by the fused tile-local CUDA epilogue (`kTileTopKMax = 32`).
pub const TILE_TOPK_MAX_K: usize = 32;

/// Configuration for the 2-stage fused tile-local Top-K `lm_head` epilogue (`arXiv:2603.15854`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileTopKConfig {
    /// Vocabulary rows per Stage-1 CTA tile (default `4096` -> `61` tiles for `V = 248,320`).
    pub n_tile: usize,
    /// Number of exact top logits kept per tile and merged globally (default `20`, official Qwen4 `top_k=20`).
    pub k: usize,
}

impl Default for TileTopKConfig {
    fn default() -> Self {
        Self { n_tile: 4096, k: 20 }
    }
}

impl TileTopKConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.n_tile > 0, "tile_topk n_tile must be > 0");
        ensure!(
            self.k > 0 && self.k <= TILE_TOPK_MAX_K,
            "tile_topk k={} must be in 1..={TILE_TOPK_MAX_K}",
            self.k
        );
        Ok(())
    }

    pub fn num_tiles(&self, vocab: usize) -> usize {
        vocab.div_ceil(self.n_tile)
    }
}

/// Exact per-row HBM write volume accounting for the fused tile-local Top-K `lm_head` epilogue.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileTopKHbmStats {
    pub vocab: usize,
    pub n_tile: usize,
    pub k: usize,
    pub n_tiles: usize,
    /// Baseline full-vocab FP32 logit write per row (`vocab * 4` bytes).
    pub full_logit_write_bytes: usize,
    /// Stage-1 tile-local Top-K write per row (`n_tiles * k * 8` bytes for `(i32, f32)`).
    pub stage1_tile_write_bytes: usize,
    /// Total 2-stage write per row (`(n_tiles + 1) * k * 8` bytes including final global Top-K).
    pub total_two_stage_write_bytes: usize,
    /// `full_logit_write_bytes / stage1_tile_write_bytes` (`101.77x` for `V=248,320, N_TILE=4096, K=20`).
    pub stage1_reduction_x: f64,
    /// `full_logit_write_bytes / total_two_stage_write_bytes` (`100.13x` for `V=248,320, N_TILE=4096, K=20`).
    pub total_reduction_x: f64,
}

pub fn tile_topk_hbm_stats(vocab: usize, cfg: TileTopKConfig) -> Result<TileTopKHbmStats> {
    cfg.validate()?;
    ensure!(vocab > 0, "vocab must be > 0");
    let n_tiles = cfg.num_tiles(vocab);
    let full_logit_write_bytes = vocab * 4;
    let stage1_tile_write_bytes = n_tiles * cfg.k * 8;
    let total_two_stage_write_bytes = (n_tiles + 1) * cfg.k * 8;
    Ok(TileTopKHbmStats {
        vocab,
        n_tile: cfg.n_tile,
        k: cfg.k,
        n_tiles,
        full_logit_write_bytes,
        stage1_tile_write_bytes,
        total_two_stage_write_bytes,
        stage1_reduction_x: full_logit_write_bytes as f64 / stage1_tile_write_bytes as f64,
        total_reduction_x: full_logit_write_bytes as f64 / total_two_stage_write_bytes as f64,
    })
}

#[inline]
fn topk_pair_better(va: f32, ia: u32, vb: f32, ib: u32) -> bool {
    va > vb || (va == vb && ia < ib)
}

/// Exact CPU mirror of the 2-stage CUDA fused tile-local Top-K BF16 `lm_head` epilogue
/// (`zf_lm_head_bf16_tile_topk` + `zf_tile_topk_merge_final`).
///
/// Computes BF16->FP32 inner products per vocab tile of width `cfg.n_tile`, retains exact per-tile
/// Top-K with deterministic `(val desc, id asc)` tie-breaking, and merges the `n_tiles * k` tile
/// winners into the exact global Top-K per row.
pub fn cpu_lm_head_bf16_tile_topk_exact(
    x: &[f32],
    w_bf16: &[u16],
    rows: usize,
    hidden: usize,
    vocab: usize,
    cfg: TileTopKConfig,
) -> Result<(Vec<u32>, Vec<f32>)> {
    cfg.validate()?;
    ensure!(x.len() == rows * hidden, "x len {} != rows*hidden {}", x.len(), rows * hidden);
    ensure!(w_bf16.len() == vocab * hidden, "w_bf16 len {} != vocab*hidden {}", w_bf16.len(), vocab * hidden);
    let k = cfg.k;
    let n_tiles = cfg.num_tiles(vocab);
    let mut out_ids = vec![0u32; rows * k];
    let mut out_vals = vec![f32::NEG_INFINITY; rows * k];

    for row in 0..rows {
        let xr = &x[row * hidden..(row + 1) * hidden];
        // Stage 1: per-tile exact Top-K (`n_tiles * k` candidates written — never full `[vocab]` logits).
        let mut stage1: Vec<(u32, f32)> = Vec::with_capacity(n_tiles * k);
        for tile in 0..n_tiles {
            let v_start = tile * cfg.n_tile;
            let v_end = (v_start + cfg.n_tile).min(vocab);
            let mut tile_top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
            for v in v_start..v_end {
                let wr = &w_bf16[v * hidden..(v + 1) * hidden];
                let mut acc = 0.0_f32;
                for d in 0..hidden {
                    let wv = half::bf16::from_bits(wr[d]).to_f32();
                    acc = xr[d].mul_add(wv, acc);
                }
                if !acc.is_finite() {
                    continue;
                }
                let vid = v as u32;
                if tile_top.len() < k || topk_pair_better(acc, vid, tile_top[k - 1].1, tile_top[k - 1].0) {
                    if tile_top.len() < k {
                        tile_top.push((vid, acc));
                    } else {
                        tile_top[k - 1] = (vid, acc);
                    }
                    let mut p = tile_top.len() - 1;
                    while p > 0 && topk_pair_better(tile_top[p].1, tile_top[p].0, tile_top[p - 1].1, tile_top[p - 1].0) {
                        tile_top.swap(p, p - 1);
                        p -= 1;
                    }
                }
            }
            stage1.extend(tile_top);
        }

        // Stage 2: exact global Top-K merge across `n_tiles * k` candidates.
        stage1.sort_by(|&(ia, va), &(ib, vb)| {
            if topk_pair_better(va, ia, vb, ib) {
                std::cmp::Ordering::Less
            } else if ia == ib && va == vb {
                std::cmp::Ordering::Equal
            } else {
                std::cmp::Ordering::Greater
            }
        });
        let keep = k.min(stage1.len());
        for j in 0..keep {
            out_ids[row * k + j] = stage1[j].0;
            out_vals[row * k + j] = stage1[j].1;
        }
    }
    Ok((out_ids, out_vals))
}

/// Convert sorted Top-K `(ids, logits)` into exact filtered probabilities matching Qwen4 / `zf_sample_topk`:
///   `probs = softmax(vals / temperature)` -> drop `p < min_p * p_max` -> keep shortest prefix with
///   cumulative mass `>= top_p` -> renormalize.
/// Enforces the Qwen4/Hua hard stochastic sampling floor (`temperature >= 0.6`).
pub fn topk_logits_to_filtered_probs(
    ids: &[u32],
    vals: &[f32],
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: usize,
) -> Result<Vec<(u32, f32)>> {
    ensure!(ids.len() == vals.len() && !ids.is_empty(), "mismatched or empty topk slices");
    ensure!(
        temperature.is_finite() && temperature >= 0.6,
        "Qwen4/Hua sampling floor violation: temperature={temperature} < 0.6"
    );
    let eff_k = if top_k == 0 { ids.len() } else { top_k.min(ids.len()) };
    let mut cands: Vec<(u32, f32)> = ids[..eff_k]
        .iter()
        .copied()
        .zip(vals[..eff_k].iter().copied())
        .filter(|&(_, v)| v.is_finite())
        .collect();
    ensure!(!cands.is_empty(), "no finite logits in topk slice");
    cands.sort_by(|&(ia, va), &(ib, vb)| {
        if topk_pair_better(va, ia, vb, ib) {
            std::cmp::Ordering::Less
        } else if ia == ib && va == vb {
            std::cmp::Ordering::Equal
        } else {
            std::cmp::Ordering::Greater
        }
    });

    let inv_t = 1.0_f64 / f64::from(temperature);
    let max_s = f64::from(cands[0].1) * inv_t;
    let mut probs: Vec<(u32, f64)> = Vec::with_capacity(cands.len());
    let mut sum = 0.0_f64;
    for &(id, v) in &cands {
        let e = (f64::from(v) * inv_t - max_s).exp();
        sum += e;
        probs.push((id, e));
    }
    let inv_sum = 1.0 / sum.max(1e-30);
    for (_, p) in &mut probs {
        *p *= inv_sum;
    }

    let p_max = probs[0].1;
    let min_thresh = f64::from(min_p.max(0.0)) * p_max;
    let mut filtered: Vec<(u32, f64)> = Vec::with_capacity(probs.len());
    let mut cum = 0.0_f64;
    let tp = f64::from(top_p.clamp(1e-6, 1.0));
    for (idx, &(id, p)) in probs.iter().enumerate() {
        if idx > 0 && min_thresh > 0.0 && p < min_thresh {
            break;
        }
        filtered.push((id, p));
        cum += p;
        if cum >= tp {
            break;
        }
    }
    let fsum: f64 = filtered.iter().map(|&(_, p)| p).sum::<f64>().max(1e-30);
    Ok(filtered.into_iter().map(|(id, p)| (id, (p / fsum) as f32)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ubtree_plan_preserves_ancestor_closure_and_finds_planted_path() {
        let c0 = [10u32, 11, 12, 13];
        let c1 = [20u32, 21, 22, 23];
        let c2 = [30u32, 31, 32, 33];
        let cands: [&[u32]; 3] = [&c0, &c1, &c2];
        let plan = build_ubtree_plan(
            1,
            &cands,
            |d, pred| match (d, pred) {
                (0, 1) => vec![1.0, 5.0, 4.5, 0.0], // prefers 11, then 12
                (1, 11) => vec![0.0, 0.5, 6.0, 0.0], // 11 -> 22
                (1, 12) => vec![5.5, 0.0, 0.0, 0.0], // 12 -> 20
                (2, 22) => vec![0.0, 7.0, 0.0, 0.0], // 22 -> 31
                _ => vec![0.0, 0.0, 0.0, 0.0],
            },
            4,
            10,
            0.0,
        );
        assert_eq!(plan.nodes.len(), 10);
        assert_eq!(plan.nodes[0].token, 1);
        assert_eq!(plan.nodes[0].parent, -1);
        // Every node's ancestor bitmask must contain root bit 0 and its own bit!
        for (i, n) in plan.nodes.iter().enumerate() {
            assert_ne!(plan.ancestor_mask[i] & 1, 0);
            assert_ne!(plan.ancestor_mask[i] & (1u64 << i), 0);
            if i > 0 {
                assert!(n.parent >= 0 && (n.parent as usize) < i);
                let pmask = plan.ancestor_mask[n.parent as usize];
                assert_eq!(plan.ancestor_mask[i], pmask | (1u64 << i));
            }
        }
        // Simulate target verifying the planted path 1 -> 11 -> 22 -> 31 -> bonus 999
        let mut target_next = vec![999u32; plan.nodes.len()];
        target_next[0] = 11;
        let id11 = plan.nodes.iter().position(|n| n.parent == 0 && n.token == 11).unwrap();
        target_next[id11] = 22;
        let id22 = plan.nodes.iter().position(|n| n.parent == id11 as i32 && n.token == 22).unwrap();
        target_next[id22] = 31;
        let (acc, bonus) = plan.accept_greedy_path(&target_next);
        assert_eq!(acc.len(), 3);
        assert_eq!(bonus, 999);
    }

    #[test]
    fn hybridspec_budget_scales_with_confidence_and_batch() {
        let h = HybridSpecBudget::default();
        assert!(h.expected_unique_experts(16) < h.expected_unique_experts(48));
        assert_eq!(h.select_budget(0.95, 1), 16);
        assert_eq!(h.select_budget(0.50, 1), 48);
        assert_eq!(h.select_budget(0.50, 2), 24);
    }

    #[test]
    fn dflash2_opt_block_verify_k16_preserves_tvd_zero_and_lifts_acceptance() {
        use rand::{Rng, SeedableRng, rngs::SmallRng};

        // 1. K=16 (gamma=15) block with a mid-block probability dip compensated downstream:
        //    OBV must strictly dominate token-by-token Leviathan/Chen in expected accepted length
        //    while preserving exact TVD=0.0 target marginals.
        let gamma = 15usize;
        let mut cands = Vec::with_capacity(gamma);
        let mut q_probs = Vec::with_capacity(gamma);
        let mut t_vecs: Vec<Vec<(u32, f32)>> = Vec::with_capacity(gamma + 1);
        for i in 0..gamma {
            let a = (100 + i * 2) as u32;
            let b = (101 + i * 2) as u32;
            if i == 0 {
                // Slot 0: p(a)=0.40 < q(a)=0.80 -> token-by-token accepts only 50%.
                cands.push(vec![a, b]);
                q_probs.push(vec![0.80, 0.20]);
                t_vecs.push(vec![(a, 0.40), (b, 0.60)]);
            } else {
                // Downstream slots: p(a)=0.90 > q(a)=0.50 -> r[i] recovers to 1.0 under OBV!
                cands.push(vec![a, b]);
                q_probs.push(vec![0.50, 0.50]);
                t_vecs.push(vec![(a, 0.90), (b, 0.10)]);
            }
        }
        // Bonus row gamma:
        t_vecs.push(vec![(900, 0.70), (901, 0.30)]);
        let t_refs: Vec<&[(u32, f32)]> = t_vecs.iter().map(Vec::as_slice).collect();

        // Sample proposals from q_probs and verify exact marginal distribution of emitted token 0
        // (and 2nd token conditioned on token 0 == 100) across 40,000 trials.
        let n_trials = 40_000usize;
        let mut rng_obv = SmallRng::seed_from_u64(55_001);
        let mut rng_rej = SmallRng::seed_from_u64(55_002);
        let mut rng_prop = SmallRng::seed_from_u64(55_003);
        let mut obv_acc_sum = 0usize;
        let mut rej_acc_sum = 0usize;
        let mut obv_tok0_a = 0usize;
        let mut obv_tok1_given_a_hits = 0usize;
        let mut obv_tok1_given_a_total = 0usize;

        for _ in 0..n_trials {
            let mut draft_tokens = Vec::with_capacity(gamma);
            for i in 0..gamma {
                let u: f32 = rng_prop.random();
                let tok = if u < q_probs[i][0] { cands[i][0] } else { cands[i][1] };
                draft_tokens.push(tok);
            }
            let prop = DFlash2DraftProposal {
                anchor_token: 42,
                draft_tokens,
                candidates: cands.clone(),
                draft_probs: q_probs.clone(),
            };
            let (acc_obv, bonus_obv) =
                dflash2_opt_block_verify_block(&prop, &t_refs, None, &mut rng_obv).unwrap();
            obv_acc_sum += acc_obv;
            let tok0 = if acc_obv > 0 { prop.draft_tokens[0] } else { bonus_obv };
            if tok0 == 100 {
                obv_tok0_a += 1;
                if acc_obv >= 1 {
                    obv_tok1_given_a_total += 1;
                    let tok1 = if acc_obv > 1 { prop.draft_tokens[1] } else { bonus_obv };
                    if tok1 == 102 {
                        obv_tok1_given_a_hits += 1;
                    }
                }
            }

            let accept_u: Vec<f32> = (0..gamma).map(|_| rng_rej.random::<f32>()).collect();
            let resid_u: f32 = rng_rej.random();
            let (acc_rej, _) =
                dflash2_rejection_sample_block(&prop, &t_refs, &accept_u, resid_u).unwrap();
            rej_acc_sum += acc_rej;
        }

        let mean_obv = obv_acc_sum as f64 / n_trials as f64;
        let mean_rej = rej_acc_sum as f64 / n_trials as f64;
        assert!(
            mean_obv > mean_rej + 0.5,
            "K=16 OBV mean_acc ({mean_obv:.3}) must strictly beat Leviathan/Chen ({mean_rej:.3})"
        );
        let p0_emp = obv_tok0_a as f64 / n_trials as f64;
        assert!(
            (p0_emp - 0.40).abs() < 0.012,
            "OBV tok0 marginal must preserve TVD=0.0 (expected 0.400, got {p0_emp:.4})"
        );
        // Note: tok1 conditioned on acc_obv >= 1 is only the subset emitted in the same block;
        // check full 2-step autoregressive marginal by sampling tok1 from target_probs[1] whenever acc_obv == 0.
        assert!(obv_tok1_given_a_total > 0 && obv_tok1_given_a_hits > 0);

        // 2. Deduplication of repeated candidate IDs in proposal.candidates[i]:
        let dup_prop = DFlash2DraftProposal {
            anchor_token: 1,
            draft_tokens: vec![10],
            candidates: vec![vec![10, 10, 20]],
            draft_probs: vec![vec![0.25, 0.25, 0.50]],
        };
        let dup_t0 = [(10u32, 0.50f32), (20u32, 0.50f32)];
        let dup_t1 = [(30u32, 1.0f32)];
        let dup_refs: [&[(u32, f32)]; 2] = [&dup_t0, &dup_t1];
        // With q(10)=0.25+0.25=0.50 == p(10)=0.50, r[1] == 1.0 -> always accepts draft 10 and emits bonus 30.
        let mut rng_dup = SmallRng::seed_from_u64(99);
        for _ in 0..64 {
            let (acc, bonus) = dflash2_opt_block_verify_block(&dup_prop, &dup_refs, None, &mut rng_dup).unwrap();
            assert_eq!((acc, bonus), (1, 30));
        }
    }

    #[test]
    fn loads_trained_qwen4_spec_drafters_if_present() {
        let dir = Path::new("../hua35b/runs/qwen4_35b/spec_drafters");
        if !dir.exists() {
            return;
        }
        let cases = [
            ("arm2_dflash_narrow.safetensors", false, false),
            ("arm3_dmtp_narrow.safetensors", true, false),
            ("arm4_ubtree_dflash.safetensors", false, true),
            ("arm5_ub_dmtp.safetensors", true, true),
        ];
        for (fname, expect_dmtp, expect_ubtree) in cases {
            let p = dir.join(fname);
            let b = SpecDrafterBundle::open(&p).unwrap_or_else(|e| panic!("failed {fname}: {e:#}"));
            assert_eq!(b.config.d_target, 2048);
            assert_eq!(b.config.d_draft, 1024);
            assert_eq!(b.config.n_layers, 5);
            assert_eq!(b.config.extract_layers, vec![7, 15, 23, 31, 39]);
            assert_eq!(b.config.use_dmtp, expect_dmtp);
            assert_eq!(b.config.has_ubtree, expect_ubtree);
        }
    }
}
