//! Modern sampler (top-k / min-p / top-p / top-n-sigma / adaptive-p / DRY / penalties /
//! phase-aware temperature / thinking budget / no-tools guard) + llguidance tool grammars.

pub mod dry;
pub mod grammar;
pub mod params;
pub mod sampler;

pub use dry::{DryConfig, compute_dry_penalties};
pub use grammar::{BitmaskOutcome, MaskOutcome, ToolCallMatcher, ToolGrammarRegistry, build_qwen_xml_tools_lark, build_tok_env};
pub use params::{EnvSource, ProcessEnv, SamplingOverrides, SamplingParams, SamplingState, SpecialTokenIds};
pub use sampler::{
    MAX_DRAFT_TOPK, MAX_GPU_TOPK, PenaltyEntry, build_penalties, ctx_penalty_logistic, effective_dry_multiplier,
    effective_temp_and_min_p, optimal_block_verify_chain, optimal_block_verify_chain_with_u, recommended_gpu_topk,
    rejection_sample_spec, sample_from_probs_with_u, sample_from_topk_candidates, sample_next_token,
    topk_candidates_to_probs,
};
