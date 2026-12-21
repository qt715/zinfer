//! Mission #43 Pillar 3: TreeSpark (`arXiv:2609.22098`) + Delayed Tree (`arXiv:2602.16994`)
//! speculative decoding over M42 `TreeWY` GDN verification (`ZINFER_TREE_SPEC=0|1`, default `0`).
//!
//! Design invariants:
//! - Strictly `TVD = 0.0` under official stochastic sampling (`T = 1.0, top_p = 0.95, top_k = 20`).
//! - Compact delayed tree (`N <= 8` nodes, `trunk_len in 2..=3`, `branch_k = 2` without-replacement
//!   siblings at the fork) so verify compute stays inside the existing `T <= 8` `TreeWY` GDN /
//!   `zf_attn_tree_paged` envelope with zero `T == 1` touch.
//! - Topological parent array `parent_idx[0..N]` (`parent_idx[0] == -1`, `0 <= parent_idx[j] < j`)
//!   maps 1-to-1 to M42 `zf_gdn_treewy_verify128`'s `tree_parent_idx`, and `ancestor_mask[0..N]`
//!   maps 1-to-1 to `zf_attn_tree_paged`.

use crate::sampling::{optimal_block_verify_chain_with_u, sample_from_probs_with_u};
use anyhow::{Result, ensure};

/// Maximum nodes in a delayed speculative tree (fits in M42 `TreeWY` `T <= 8` single-pass verify).
pub const MAX_DELAYED_TREE_NODES: usize = 8;

/// Parse `ZINFER_TREE_SPEC` (default `false` / opt-in `0`).
pub fn parse_tree_spec_env(val: Option<&str>) -> bool {
    let Some(v) = val else {
        return false;
    };
    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes")
}

/// Static topological descriptor for a delayed speculative tree (`N <= 8`).
///
/// Node `0` is the already-committed root token (`parent_idx[0] == -1`). Nodes `1..trunk_len`
/// form the unbranched high-confidence trunk; node `fork_node = trunk_len - 1` fans out into
/// `branch_k` sibling branches of length `branch_depth`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelayedTreeTopology {
    pub trunk_len: usize,
    pub branch_k: usize,
    pub branch_depth: usize,
    pub num_nodes: usize,
    /// Parent index per node in topological order (`parent_idx[0] == -1`, `0 <= parent_idx[j] < j`).
    /// Directly compatible with M42 `zf_gdn_treewy_verify128`.
    pub parent_idx: Vec<i32>,
    /// Bitmask of ancestors (inclusive of self) per node. Directly compatible with `zf_attn_tree_paged`.
    pub ancestor_mask: Vec<u64>,
    /// Tree depth per node (`depths[0] == 0`).
    pub depths: Vec<usize>,
    /// Direct children of each node.
    pub children: Vec<Vec<usize>>,
}

impl DelayedTreeTopology {
    /// Build a delayed tree topology with `trunk_len` trunk nodes (including root `0`),
    /// `branch_k` sibling branches off node `trunk_len - 1`, and `branch_depth` nodes per branch.
    pub fn build(trunk_len: usize, branch_k: usize, branch_depth: usize) -> Result<Self> {
        ensure!(trunk_len >= 1, "delayed tree requires trunk_len >= 1");
        ensure!(branch_k >= 1, "delayed tree requires branch_k >= 1");
        ensure!(branch_depth >= 1, "delayed tree requires branch_depth >= 1");
        let num_nodes = trunk_len + branch_k * branch_depth;
        ensure!(
            num_nodes <= MAX_DELAYED_TREE_NODES,
            "delayed tree num_nodes={num_nodes} exceeds MAX_DELAYED_TREE_NODES={MAX_DELAYED_TREE_NODES}"
        );

        let mut parent_idx = Vec::with_capacity(num_nodes);
        let mut ancestor_mask = Vec::with_capacity(num_nodes);
        let mut depths = Vec::with_capacity(num_nodes);
        let mut children = vec![Vec::new(); num_nodes];

        // Node 0: committed root.
        parent_idx.push(-1);
        ancestor_mask.push(1u64 << 0);
        depths.push(0);

        // Trunk nodes 1..trunk_len.
        for j in 1..trunk_len {
            let p = j - 1;
            parent_idx.push(p as i32);
            ancestor_mask.push(ancestor_mask[p] | (1u64 << j));
            depths.push(depths[p] + 1);
            children[p].push(j);
        }

        // Delayed fork at `trunk_len - 1`.
        let fork_node = trunk_len - 1;
        for _b in 0..branch_k {
            let mut prev = fork_node;
            for _d in 0..branch_depth {
                let id = parent_idx.len();
                parent_idx.push(prev as i32);
                ancestor_mask.push(ancestor_mask[prev] | (1u64 << id));
                depths.push(depths[prev] + 1);
                children[prev].push(id);
                prev = id;
            }
        }

        Ok(Self {
            trunk_len,
            branch_k,
            branch_depth,
            num_nodes,
            parent_idx,
            ancestor_mask,
            depths,
            children,
        })
    }

    /// Fork node index (`trunk_len - 1`).
    #[inline]
    pub fn fork_node(&self) -> usize {
        self.trunk_len - 1
    }

    /// Collect the linear chain starting from `start_node` (inclusive) down its sole child until a
    /// leaf or fork is reached.
    fn linear_chain_from(&self, start_node: usize) -> Vec<usize> {
        let mut chain = vec![start_node];
        let mut cur = start_node;
        while self.children[cur].len() == 1 {
            cur = self.children[cur][0];
            chain.push(cur);
        }
        chain
    }

    /// Mission #44 Pillar 1: Map a `treespark` node budget (`6..=8`, or `0` for default `6`)
    /// onto its canonical compact delayed tree (`N <= 8`, 2 without-replacement siblings).
    /// Respects optional `ZINFER_TREESPARK_TOPO=trunk,k,depth` override when valid (`N <= 8`).
    pub fn for_budget(budget: usize) -> Self {
        if let Some((t, k, d)) = parse_treespark_topo_env(std::env::var("ZINFER_TREESPARK_TOPO").ok().as_deref())
            && let Ok(topo) = Self::build(t, k, d)
        {
            return topo;
        }
        let (t, k, d) = match budget {
            7 => (3, 2, 2), // N = 7: 3 trunk + 2*2 branches
            8 => (2, 2, 3), // N = 8: 2 trunk + 2*3 branches
            _ => (2, 2, 2), // N = 6 (default): 2 trunk + 2*2 branches
        };
        Self::build(t, k, d).expect("canonical TreeSpark delayed tree topology <= 8")
    }

    /// Maximum depth (`depths.iter().max()`) of this tree.
    #[inline]
    pub fn max_depth(&self) -> usize {
        self.depths.iter().copied().max().unwrap_or(0)
    }

    /// Mission #45 Pillar 3: Canonical compact delayed-tree topologies for `DFlash-2 + TreeSpark`
    /// (`N <= 8`), balancing parallel DFlash-2 `blk_len = max_depth + 1` with without-replacement
    /// sibling branching at the fork. Respects optional `ZINFER_DFLASH2_TREE_TOPO=trunk,k,depth`.
    pub fn for_dflash2_tree(budget: usize) -> Self {
        if let Some((t, k, d)) =
            parse_treespark_topo_env(std::env::var("ZINFER_DFLASH2_TREE_TOPO").ok().as_deref())
            && let Ok(topo) = Self::build(t, k, d)
        {
            return topo;
        }
        let (t, k, d) = match budget {
            3 => (1, 3, 2), // N = 7: root + 3 without-replacement siblings x depth 2 (`blk_len = 3`)
            6 => (2, 2, 2), // N = 6: 2 trunk + 2*2 branches (`blk_len = 4`)
            8 => (2, 2, 3), // N = 8: 2 trunk + 2*3 branches (`blk_len = 5`)
            _ => (1, 2, 3), // N = 7 (default): root + 2 without-replacement siblings x depth 3 (`blk_len = 4`)
        };
        Self::build(t, k, d).expect("canonical DFlash-2 TreeSpark topology <= 8")
    }
}

/// Mission #45 Pillar 1: Maximum packed token rows per single batched TreeSpark verify call
/// (`B=4 x N=8 = 32`, matching `ZF_DORA_FUSED_MAX_M = 32` and `DEFAULT_NVFP4_MOE_GROUP_MIN_T = 32`).
pub const MAX_BATCHED_TREESPARK_TOKENS: usize = 32;

/// Packed multi-slot TreeSpark verify metadata ready for H2D upload to batched CUDA kernels
/// (`zf_ple_tree_conv_residual_batch`, `zf_gdn_tree_conv1d_silu_batch`, `zf_gdn_treewy_verify128`,
/// and `zf_attn_tree_paged_batch`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchedDelayedTreePack {
    pub batch_size: usize,
    pub total_n: usize,
    pub max_n: usize,
    pub slots: Vec<i32>,
    pub base_pos: Vec<i32>,
    pub cu: Vec<i32>,
    /// Strided `[batch_size, max_n]` local parent indices (`parent_idx[b * max_n + local]`).
    pub parents: Vec<i32>,
    pub tokens: Vec<i32>,
    pub rope_pos: Vec<i32>,
    pub ancestor_mask: Vec<u64>,
}

/// Pack `B >= 1` per-slot delayed trees into contiguous device-ready arrays for one batched
/// 40-layer TreeSpark verify pass.
pub fn pack_batched_delayed_trees(
    slots: &[usize],
    base_positions: &[usize],
    rope_deltas: &[i32],
    topos: &[DelayedTreeTopology],
    draft_tokens: &[Vec<u32>],
) -> Result<BatchedDelayedTreePack> {
    let b = slots.len();
    ensure!(b > 0, "pack_batched_delayed_trees requires batch_size >= 1");
    ensure!(
        base_positions.len() == b && rope_deltas.len() == b && topos.len() == b && draft_tokens.len() == b,
        "pack_batched_delayed_trees length mismatch"
    );
    let max_n = topos.iter().map(|t| t.num_nodes).max().unwrap_or(0);
    let total_n: usize = topos.iter().map(|t| t.num_nodes).sum();
    ensure!(max_n >= 1 && max_n <= MAX_DELAYED_TREE_NODES, "invalid tree max_n={max_n}");

    let mut slots_i32 = Vec::with_capacity(b);
    let mut base_pos_i32 = Vec::with_capacity(b);
    let mut cu = Vec::with_capacity(b + 1);
    let mut parents = vec![-1i32; b * max_n];
    let mut tokens = Vec::with_capacity(total_n);
    let mut rope_pos = Vec::with_capacity(total_n);
    let mut ancestor_mask = Vec::with_capacity(total_n);

    cu.push(0);
    for i in 0..b {
        let topo = &topos[i];
        let n_i = topo.num_nodes;
        ensure!(draft_tokens[i].len() == n_i, "slot {} draft_tokens len {} != topo {}", slots[i], draft_tokens[i].len(), n_i);
        slots_i32.push(slots[i] as i32);
        base_pos_i32.push(base_positions[i] as i32);
        parents[i * max_n..i * max_n + n_i].copy_from_slice(&topo.parent_idx);
        for j in 0..n_i {
            tokens.push(draft_tokens[i][j] as i32);
            rope_pos.push(((base_positions[i] + topo.depths[j]) as i32).saturating_add(rope_deltas[i]).max(0));
            ancestor_mask.push(topo.ancestor_mask[j]);
        }
        cu.push(tokens.len() as i32);
    }

    Ok(BatchedDelayedTreePack {
        batch_size: b,
        total_n,
        max_n,
        slots: slots_i32,
        base_pos: base_pos_i32,
        cu,
        parents,
        tokens,
        rope_pos,
        ancestor_mask,
    })
}

/// Parse optional `ZINFER_TREESPARK_TOPO=trunk,k,depth` (e.g. `"2,2,2"`, `"3,2,2"`, `"2,2,3"`).
pub fn parse_treespark_topo_env(val: Option<&str>) -> Option<(usize, usize, usize)> {
    let raw = val?.trim();
    if raw.is_empty() {
        return None;
    }
    let parts: Vec<usize> = raw.split(',').filter_map(|s| s.trim().parse::<usize>().ok()).collect();
    if parts.len() != 3 {
        return None;
    }
    let (t, k, d) = (parts[0], parts[1], parts[2]);
    if t >= 1 && k >= 1 && d >= 1 && t + k * d <= MAX_DELAYED_TREE_NODES {
        Some((t, k, d))
    } else {
        None
    }
}

/// TreeSpark (`arXiv:2609.22098`) without-replacement sibling draft sampler.
///
/// Draws up to `k` distinct siblings `(tok_j, q_tilde_j)` where `q_tilde_j` is the exact
/// renormalized draft distribution conditioned on excluding `{tok_0, ..., tok_{j-1}}`.
pub fn sample_siblings_without_replacement(
    q_probs: &[(u32, f32)],
    k: usize,
    uniforms: &[f32],
) -> Vec<(u32, Vec<(u32, f32)>)> {
    if k == 0 || q_probs.is_empty() {
        return Vec::new();
    }
    let mut picked: Vec<u32> = Vec::with_capacity(k);
    let mut out: Vec<(u32, Vec<(u32, f32)>)> = Vec::with_capacity(k);
    for j in 0..k {
        let mut rem_sum = 0.0f64;
        for &(id, p) in q_probs {
            if p > 0.0 && !picked.contains(&id) {
                rem_sum += p as f64;
            }
        }
        if rem_sum <= 1e-12 {
            break;
        }
        let inv = (1.0 / rem_sum) as f32;
        let mut q_tilde = Vec::with_capacity(q_probs.len().saturating_sub(picked.len()));
        for &(id, p) in q_probs {
            if p > 0.0 && !picked.contains(&id) {
                q_tilde.push((id, p * inv));
            }
        }
        let u = uniforms.get(j).copied().unwrap_or(0.0);
        let tok = sample_from_probs_with_u(&q_tilde, u);
        picked.push(tok);
        out.push((tok, q_tilde));
    }
    out
}

/// Outcome of exact lossless (`TVD = 0.0`) delayed-tree verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeVerifyOutcome {
    /// Accepted tree node indices along the winning path (always starts with root `0`).
    pub accepted_nodes: Vec<usize>,
    /// Accepted draft tokens (nodes after root `0`; length `accepted_nodes.len() - 1`).
    pub accepted_tokens: Vec<u32>,
    /// Final residual or bonus token sampled at the terminal accepted node (`None` iff an accepted
    /// draft token already hit `eos_id`).
    pub bonus_token: Option<u32>,
}

impl TreeVerifyOutcome {
    /// All newly emitted tokens (`accepted_tokens` followed by `bonus_token` if present).
    pub fn emitted_tokens(&self) -> Vec<u32> {
        let mut out = self.accepted_tokens.clone();
        if let Some(b) = self.bonus_token {
            out.push(b);
        }
        out
    }
}

#[inline]
fn lookup_prob(dist: &[(u32, f32)], tok: u32) -> f64 {
    dist.iter().find(|&&(id, _)| id == tok).map_or(0.0, |&(_, p)| p as f64)
}

/// Compute normalized residual `max(0, p - q) / Z` in FP64 -> FP32; returns `(residual, Z)`.
fn normalized_residual(p: &[(u32, f32)], q: &[(u32, f32)]) -> (Vec<(u32, f32)>, f64) {
    let mut z = 0.0f64;
    let mut tmp = Vec::with_capacity(p.len());
    for &(id, pv) in p {
        let qv = lookup_prob(q, id);
        let diff = (pv as f64) - qv;
        if diff > 0.0 {
            tmp.push((id, diff));
            z += diff;
        }
    }
    if z <= 1e-12 {
        return (Vec::new(), 0.0);
    }
    let inv = 1.0 / z;
    let res = tmp.into_iter().map(|(id, d)| (id, (d * inv) as f32)).collect();
    (res, z)
}

/// Exact lossless (`TVD = 0.0`) recursive rejection verification over a `DelayedTreeTopology`
/// with TreeSpark without-replacement sibling proposals.
///
/// - `target_probs[i]`: target distribution for the token *following* node `i` (`len == N`).
/// - `draft_tokens[i]`: drafted token ID at node `i` (`draft_tokens[0]` is the root token).
/// - `draft_probs[i]`: conditional proposal distribution `q_tilde` from which `draft_tokens[i]`
///   was drawn (`draft_probs[0]` unused).
/// - `u_accept[i]`: uniform `[0, 1)` used to test acceptance of node `i`.
/// - `u_bonus`: uniform `[0, 1)` used to sample the final bonus/residual token.
pub fn verify_delayed_tree_recursive_with_u(
    topo: &DelayedTreeTopology,
    target_probs: &[&[(u32, f32)]],
    draft_tokens: &[u32],
    draft_probs: &[&[(u32, f32)]],
    eos_id: Option<u32>,
    u_accept: &[f32],
    u_bonus: f32,
) -> TreeVerifyOutcome {
    let mut accepted_nodes = vec![0usize];
    let mut accepted_tokens = Vec::new();
    let mut cur = 0usize;

    loop {
        let kids = &topo.children[cur];
        let p_base = target_probs.get(cur).copied().unwrap_or(&[]);
        if kids.is_empty() {
            let bonus = if p_base.is_empty() {
                None
            } else {
                Some(sample_from_probs_with_u(p_base, u_bonus))
            };
            return TreeVerifyOutcome {
                accepted_nodes,
                accepted_tokens,
                bonus_token: bonus,
            };
        }

        let mut p_cur_owned: Vec<(u32, f32)> = p_base.to_vec();
        let mut accepted_child: Option<usize> = None;

        for &c in kids {
            let tok = draft_tokens[c];
            let q_c = draft_probs[c];
            let p_tok = lookup_prob(&p_cur_owned, tok);
            let q_tok = lookup_prob(q_c, tok);
            let alpha = if p_tok <= 0.0 {
                0.0
            } else if q_tok <= 0.0 {
                1.0
            } else {
                (p_tok / q_tok).min(1.0)
            };
            let u = u_accept.get(c).copied().unwrap_or(0.0) as f64;
            if alpha >= 1.0 || (alpha > 0.0 && u < alpha) {
                accepted_child = Some(c);
                break;
            }
            let (res, z) = normalized_residual(&p_cur_owned, q_c);
            if z <= 1e-12 {
                break;
            }
            p_cur_owned = res;
        }

        if let Some(c) = accepted_child {
            let tok = draft_tokens[c];
            accepted_nodes.push(c);
            accepted_tokens.push(tok);
            if eos_id == Some(tok) {
                return TreeVerifyOutcome {
                    accepted_nodes,
                    accepted_tokens,
                    bonus_token: None,
                };
            }
            cur = c;
        } else {
            let bonus = if p_cur_owned.is_empty() {
                None
            } else {
                Some(sample_from_probs_with_u(&p_cur_owned, u_bonus))
            };
            return TreeVerifyOutcome {
                accepted_nodes,
                accepted_tokens,
                bonus_token: bonus,
            };
        }
    }
}

/// Exact lossless (`TVD = 0.0`) Traversal Verification (`arXiv:2505.12398` + `TreeSpark`
/// `arXiv:2609.22098` without-replacement siblings) over a `DelayedTreeTopology`.
///
/// Runs bottom-up optimal block verification (`optimal_block_verify_chain_with_u`) along the
/// trunk (`0 -> ... -> fork_node`) and along the accepted sibling's suffix chain, while using
/// exact without-replacement residual rejection across sibling roots at `fork_node`.
/// Strictly dominates `verify_delayed_tree_recursive_with_u` on linear segments while preserving
/// exact `TVD = 0.0`.
pub fn verify_delayed_tree_traversal_with_u(
    topo: &DelayedTreeTopology,
    target_probs: &[&[(u32, f32)]],
    draft_tokens: &[u32],
    draft_probs: &[&[(u32, f32)]],
    eos_id: Option<u32>,
    u_accept: &[f32],
    u_res: &[f32],
) -> TreeVerifyOutcome {
    let mut accepted_nodes = vec![0usize];
    let mut accepted_tokens = Vec::new();
    let fork = topo.fork_node();

    // Stage 1: Bottom-up optimal block verify on the trunk `0 -> 1 -> ... -> fork` (if `fork > 0`).
    if fork > 0 {
        let trunk_nodes: Vec<usize> = (0..=fork).collect();
        let trunk_draft_toks: Vec<u32> = trunk_nodes[1..].iter().map(|&n| draft_tokens[n]).collect();
        let trunk_draft_probs: Vec<&[(u32, f32)]> = trunk_nodes[1..].iter().map(|&n| draft_probs[n]).collect();
        let trunk_target_probs: Vec<&[(u32, f32)]> = trunk_nodes.iter().map(|&n| target_probs[n]).collect();
        let trunk_u_acc: Vec<f32> = trunk_nodes[1..].iter().map(|&n| u_accept.get(n).copied().unwrap_or(0.0)).collect();
        let trunk_u_res: Vec<f32> = trunk_nodes.iter().map(|&n| u_res.get(n).copied().unwrap_or(0.0)).collect();

        // Check if EOS lies inside the trunk so we never inspect past EOS.
        let trunk_eos_pos = eos_id.and_then(|e| trunk_draft_toks.iter().position(|&t| t == e));
        let (acc, bonus) = optimal_block_verify_chain_with_u(
            &trunk_target_probs,
            &trunk_draft_toks,
            &trunk_draft_probs,
            eos_id,
            &trunk_u_acc,
            &trunk_u_res,
        );
        if let Some(e_pos) = trunk_eos_pos {
            // EOS was reached on the trunk: either accepted up to EOS (`acc == e_pos && bonus == eos`)
            // or rejected earlier (`acc <= e_pos`). Never proceed into fork.
            for &n in &trunk_nodes[1..=acc] {
                accepted_nodes.push(n);
                accepted_tokens.push(draft_tokens[n]);
            }
            if acc == e_pos && Some(bonus) == eos_id {
                accepted_nodes.push(trunk_nodes[e_pos + 1]);
                accepted_tokens.push(bonus);
                return TreeVerifyOutcome {
                    accepted_nodes,
                    accepted_tokens,
                    bonus_token: None,
                };
            }
            return TreeVerifyOutcome {
                accepted_nodes,
                accepted_tokens,
                bonus_token: Some(bonus),
            };
        }
        if acc < fork {
            // Stopped on trunk before reaching `fork`: emit exact OBV prefix + residual bonus.
            for &n in &trunk_nodes[1..=acc] {
                accepted_nodes.push(n);
                accepted_tokens.push(draft_tokens[n]);
            }
            return TreeVerifyOutcome {
                accepted_nodes,
                accepted_tokens,
                bonus_token: Some(bonus),
            };
        }
        // Full trunk accepted (`acc == fork`) -> proceed to fork with exact conditional target `target_probs[fork]`.
        for &n in &trunk_nodes[1..=fork] {
            accepted_nodes.push(n);
            accepted_tokens.push(draft_tokens[n]);
        }
    }

    // Stage 2: Exact TreeSpark without-replacement sibling rejection at `fork`.
    let kids = &topo.children[fork];
    let p_fork = target_probs.get(fork).copied().unwrap_or(&[]);
    let u_fork_res = u_res.get(fork).copied().unwrap_or(0.0);
    if kids.is_empty() {
        let bonus = if p_fork.is_empty() {
            None
        } else {
            Some(sample_from_probs_with_u(p_fork, u_fork_res))
        };
        return TreeVerifyOutcome {
            accepted_nodes,
            accepted_tokens,
            bonus_token: bonus,
        };
    }

    let mut p_cur = p_fork.to_vec();
    let mut winning_child: Option<usize> = None;
    for &c in kids {
        let tok = draft_tokens[c];
        let q_c = draft_probs[c];
        let p_tok = lookup_prob(&p_cur, tok);
        let q_tok = lookup_prob(q_c, tok);
        let alpha = if p_tok <= 0.0 {
            0.0
        } else if q_tok <= 0.0 {
            1.0
        } else {
            (p_tok / q_tok).min(1.0)
        };
        let u = u_accept.get(c).copied().unwrap_or(0.0) as f64;
        if alpha >= 1.0 || (alpha > 0.0 && u < alpha) {
            winning_child = Some(c);
            break;
        }
        let (res, z) = normalized_residual(&p_cur, q_c);
        if z <= 1e-12 {
            break;
        }
        p_cur = res;
    }

    let Some(win) = winning_child else {
        let bonus = if p_cur.is_empty() {
            None
        } else {
            Some(sample_from_probs_with_u(&p_cur, u_fork_res))
        };
        return TreeVerifyOutcome {
            accepted_nodes,
            accepted_tokens,
            bonus_token: bonus,
        };
    };

    let win_tok = draft_tokens[win];
    accepted_nodes.push(win);
    accepted_tokens.push(win_tok);
    if eos_id == Some(win_tok) {
        return TreeVerifyOutcome {
            accepted_nodes,
            accepted_tokens,
            bonus_token: None,
        };
    }

    // Stage 3: Bottom-up optimal block verify along the winning sibling's linear suffix chain.
    let suffix = topo.linear_chain_from(win);
    if suffix.len() == 1 {
        let p_win = target_probs.get(win).copied().unwrap_or(&[]);
        let u_win = u_res.get(win).copied().unwrap_or(0.0);
        let bonus = if p_win.is_empty() {
            None
        } else {
            Some(sample_from_probs_with_u(p_win, u_win))
        };
        return TreeVerifyOutcome {
            accepted_nodes,
            accepted_tokens,
            bonus_token: bonus,
        };
    }

    let suf_draft_toks: Vec<u32> = suffix[1..].iter().map(|&n| draft_tokens[n]).collect();
    let suf_draft_probs: Vec<&[(u32, f32)]> = suffix[1..].iter().map(|&n| draft_probs[n]).collect();
    let suf_target_probs: Vec<&[(u32, f32)]> = suffix.iter().map(|&n| target_probs[n]).collect();
    let suf_u_acc: Vec<f32> = suffix[1..].iter().map(|&n| u_accept.get(n).copied().unwrap_or(0.0)).collect();
    let suf_u_res: Vec<f32> = suffix.iter().map(|&n| u_res.get(n).copied().unwrap_or(0.0)).collect();

    let suf_eos_pos = eos_id.and_then(|e| suf_draft_toks.iter().position(|&t| t == e));
    let (acc, bonus) = optimal_block_verify_chain_with_u(
        &suf_target_probs,
        &suf_draft_toks,
        &suf_draft_probs,
        eos_id,
        &suf_u_acc,
        &suf_u_res,
    );
    for &n in &suffix[1..=acc] {
        accepted_nodes.push(n);
        accepted_tokens.push(draft_tokens[n]);
    }
    if let Some(e_pos) = suf_eos_pos
        && acc == e_pos
        && Some(bonus) == eos_id
    {
        accepted_nodes.push(suffix[e_pos + 1]);
        accepted_tokens.push(bonus);
        return TreeVerifyOutcome {
            accepted_nodes,
            accepted_tokens,
            bonus_token: None,
        };
    }
    TreeVerifyOutcome {
        accepted_nodes,
        accepted_tokens,
        bonus_token: Some(bonus),
    }
}
