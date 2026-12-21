//! Shared CPU test support: a deterministic [`ModelRunner`] mock that checks the batcher's
//! position / history bookkeeping on every forward, plus the real Qwen4 tokenizer.
#![allow(dead_code)]

use anyhow::{Result, bail, ensure};
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};
use zinfer::model::wsp::WspState;
use zinfer::scheduler::batcher::{Fetch, ForwardOut, LogitsSource, ModelRunner, MtpSeq, RowRequest, RowResult, StepOptions, StepSeq};
use zinfer::scheduler::pool::PoolBackend;
use zinfer::scheduler::radix::CkptBackend;

pub const VOCAB: usize = 248_320;

pub fn tokenizer_path() -> PathBuf {
    if let Ok(p) = std::env::var("ZINFER_TEST_TOKENIZER") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return pb;
        }
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        "../hua35b/models/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json",
        "../models/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json",
    ] {
        let cand = root.join(rel);
        if cand.exists() {
            return cand;
        }
    }
    root.join("../hua35b/models/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json")
}

static TOKENIZER: LazyLock<Arc<tokenizers::Tokenizer>> =
    LazyLock::new(|| Arc::new(tokenizers::Tokenizer::from_file(tokenizer_path()).expect("Qwen4 tokenizer")));

pub fn tokenizer() -> Arc<tokenizers::Tokenizer> {
    TOKENIZER.clone()
}

pub fn encode(text: &str) -> Vec<u32> {
    tokenizer().encode(text, false).unwrap().get_ids().to_vec()
}

/// Observable mock state shared with the test body.
#[derive(Default)]
pub struct MockLog {
    pub forwards: usize,
    pub max_batch_tokens: usize,
    pub max_seqs_in_forward: usize,
    pub loops_seen: Vec<usize>,
    pub wsp_versions: Vec<u64>,
    pub restores: usize,
    pub prefix_restores: Vec<usize>,
    pub ncm_inject_calls: usize,
}

/// "Model": continues any context with `reply` then `<|im_end|>` (the next token follows the longest
/// reply prefix the context ends with). MTP drafts use the same rule but are wrong whenever
/// `(position % wrong_every) == 0`, forcing rejections.
pub struct MockRunner {
    pub reply: Vec<u32>,
    pub im_end: u32,
    pub wrong_every: usize,
    pub prefix_supported: bool,
    pub batched_spec_supported: Option<bool>,
    pub kv_blocks: usize,
    pub max_tokens: usize,
    pub max_seqs: usize,
    pub ncm_p_halt: Option<f32>,
    pub log: Arc<Mutex<MockLog>>,
    history: Vec<Vec<u32>>,
    snapshots: Vec<Vec<u32>>,
    prefix_ranges: Vec<Option<(usize, usize)>>,
    gpu_ckpts: Vec<Vec<u32>>,
    cpu_ckpts: Vec<Vec<u32>>,
    block_tables: Vec<Vec<u32>>,
    logits: Vec<Vec<f32>>,
    draft: Vec<Vec<f32>>,
    last_rows: Vec<u32>,
    draft_ctx: Vec<Vec<u32>>,
}

impl MockRunner {
    /// The model continues any prompt with `reply` followed by `<|im_end|>`.
    pub fn new(reply: &[u32], im_end: u32, max_tokens: usize, max_seqs: usize) -> (Self, Arc<Mutex<MockLog>>) {
        let log = Arc::new(Mutex::new(MockLog::default()));
        let r = Self {
            reply: reply.to_vec(),
            im_end,
            wrong_every: 0,
            prefix_supported: true,
            batched_spec_supported: None,
            kv_blocks: 1024,
            max_tokens,
            max_seqs,
            ncm_p_halt: None,
            log: log.clone(),
            history: vec![Vec::new(); max_seqs],
            snapshots: vec![Vec::new(); max_seqs],
            prefix_ranges: vec![None; max_seqs],
            gpu_ckpts: vec![Vec::new(); 4],
            cpu_ckpts: vec![Vec::new(); 4],
            block_tables: vec![Vec::new(); max_seqs],
            logits: Vec::new(),
            draft: Vec::new(),
            last_rows: Vec::new(),
            draft_ctx: Vec::new(),
        };
        (r, log)
    }

    fn next(&self, ctx: &[u32]) -> u32 {
        (1..=self.reply.len())
            .rev()
            .find(|&j| ctx.ends_with(&self.reply[..j]))
            .map_or(self.reply[0], |j| self.reply.get(j).copied().unwrap_or(self.im_end))
    }

    fn one_hot(&self, t: u32) -> Vec<f32> {
        let mut row = vec![0.0f32; VOCAB];
        row[t as usize] = 10.0;
        // A distinct runner-up so top-k / sampling paths see a real distribution.
        row[(t as usize + 1) % VOCAB] = 4.0;
        row
    }

    fn draft_token(&self, ctx: &[u32], pos: usize) -> u32 {
        let n = self.next(ctx);
        if self.wrong_every > 0 && pos.is_multiple_of(self.wrong_every) { (n + 7) % VOCAB as u32 } else { n }
    }
}

impl CkptBackend for MockRunner {
    fn save_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> {
        self.gpu_ckpts[gpu_slot] = self.history[seq_slot].clone();
        Ok(())
    }
    fn save_prefix_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize, prefix_idx: usize) -> Result<()> {
        let Some((base, len)) = self.prefix_ranges[seq_slot] else { bail!("missing verify prefix") };
        ensure!(prefix_idx + 1 < len, "not a proper verify prefix");
        self.gpu_ckpts[gpu_slot] = self.history[seq_slot][..base + prefix_idx + 1].to_vec();
        Ok(())
    }
    fn demote_gpu_to_cpu(&mut self, gpu_slot: usize, cpu_slot: usize) -> Result<()> {
        self.cpu_ckpts[cpu_slot] = self.gpu_ckpts[gpu_slot].clone();
        Ok(())
    }
    fn restore_from_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> {
        self.history[seq_slot] = self.gpu_ckpts[gpu_slot].clone();
        Ok(())
    }
    fn restore_from_cpu(&mut self, cpu_slot: usize, seq_slot: usize) -> Result<()> {
        self.history[seq_slot] = self.cpu_ckpts[cpu_slot].clone();
        Ok(())
    }
    fn promote_from_seq(&mut self, seq_slot: usize, gpu_slot: usize) -> Result<()> {
        self.gpu_ckpts[gpu_slot] = self.history[seq_slot].clone();
        Ok(())
    }
}

impl PoolBackend for MockRunner {
    fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> Result<()> {
        let bt = &mut self.block_tables[slot];
        ensure!(start <= bt.len(), "block table write leaves a hole");
        if bt.len() < start + blocks.len() {
            bt.resize(start + blocks.len(), u32::MAX);
        }
        bt[start..start + blocks.len()].copy_from_slice(blocks);
        Ok(())
    }
    fn zero_recurrent(&mut self, slot: usize) -> Result<()> {
        self.history[slot].clear();
        Ok(())
    }
}

impl ModelRunner for MockRunner {
    fn max_seqs(&self) -> usize {
        self.max_seqs
    }
    fn max_seq_len(&self) -> usize {
        4096
    }
    fn kv_blocks(&self) -> usize {
        self.kv_blocks
    }
    fn ckpt_capacity(&self) -> (usize, usize) {
        (self.gpu_ckpts.len(), self.cpu_ckpts.len())
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn eos_token_id(&self) -> u32 {
        248_044
    }
    fn max_tokens_per_step(&self) -> usize {
        self.max_tokens
    }
    fn max_logit_rows(&self) -> usize {
        self.max_tokens.min(16)
    }
    fn max_loops(&self) -> usize {
        3
    }
    fn default_loops(&self) -> usize {
        3
    }
    fn has_mtp(&self) -> bool {
        true
    }
    fn has_ncm(&self) -> bool {
        self.ncm_p_halt.is_some()
    }
    fn can_snapshot(&self) -> bool {
        true
    }

    fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> Result<ForwardOut> {
        let total: usize = seqs.iter().map(|s| s.tokens.len()).sum();
        ensure!(total <= self.max_tokens, "forward of {total} tokens exceeds max_tokens");
        let mut out = ForwardOut::default();
        self.logits.clear();
        self.last_rows.clear();
        self.prefix_ranges.fill(None);
        let mut row = 0;
        for s in seqs {
            let h = &self.history[s.slot];
            ensure!(s.start_pos == h.len(), "slot {}: start_pos {} but {} tokens processed", s.slot, s.start_pos, h.len());
            ensure!(s.prev == &h[..], "slot {}: PLE history differs from the processed tokens", s.slot);
            ensure!(self.block_tables[s.slot].len() * 16 >= s.start_pos + s.tokens.len(), "slot {}: KV blocks missing", s.slot);
            if self.prefix_supported && s.all_logits {
                self.prefix_ranges[s.slot] = Some((s.start_pos, s.tokens.len()));
            }
            out.logit_row0.push(self.logits.len());
            out.token_row0.push(row);
            let mut counts = [0;3];
            counts[opts.num_loops.clamp(1,3)-1] = s.tokens.len();
            out.pass_counts.push(counts);
            for (j, &t) in s.tokens.iter().enumerate() {
                self.history[s.slot].push(t);
                if s.all_logits || j + 1 == s.tokens.len() {
                    let mut next = self.next(&self.history[s.slot]);
                    // A sequence-aggregating target can depend on later rows
                    // (e.g. CRAM). Non-causal speculative verification must
                    // not sample an earlier row of this multi-token forward.
                    if !self.batched_spec_supported.unwrap_or(self.prefix_supported) && s.all_logits && j + 1 < s.tokens.len() {
                        next = (next + 1) % VOCAB as u32;
                    }
                    self.logits.push(self.one_hot(next));
                }
                self.last_rows.push(t);
            }
            row += s.tokens.len();
        }
        let mut log = self.log.lock();
        log.forwards += 1;
        log.max_batch_tokens = log.max_batch_tokens.max(total);
        log.max_seqs_in_forward = log.max_seqs_in_forward.max(seqs.len());
        log.loops_seen.push(opts.num_loops);
        Ok(out)
    }
    fn forward_soft_ncm(
        &mut self,
        seqs: &[StepSeq<'_>],
        soft: &[Option<&[(u32, f32)]>],
        ncm_inject: &[bool],
        opts: &StepOptions,
    ) -> Result<ForwardOut> {
        if ncm_inject.iter().any(|&b| b) {
            self.log.lock().ncm_inject_calls += 1;
        }
        self.forward_soft(seqs, soft, opts)
    }
    fn process_logits_with_ncm(
        &mut self,
        src: LogitsSource,
        reqs: &[RowRequest<'_>],
        ncm_slots: &[Option<usize>],
    ) -> Result<Vec<(RowResult, Option<zinfer::scheduler::batcher::ConfidenceStats>, Option<f32>)>> {
        let base = self.process_logits_with_confidence(src, reqs)?;
        let p_halt = self.ncm_p_halt;
        Ok(base
            .into_iter()
            .zip(ncm_slots.iter())
            .map(|((r, c), s)| (r, c, if s.is_some() { p_halt } else { None }))
            .collect())
    }

    fn process_logits(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<RowResult>> {
        let rows = match src {
            LogitsSource::Main => &mut self.logits,
            LogitsSource::Draft => &mut self.draft,
        };
        let mut out = Vec::new();
        for r in reqs {
            let Some(row) = rows.get_mut(r.row) else { bail!("row {} out of range", r.row) };
            for p in r.penalties {
                let l = &mut row[p.id as usize];
                *l = (if *l > 0.0 { *l / p.mul } else { *l * p.mul }) - p.add;
            }
            if let Some(mask) = r.mask {
                for (v, x) in row.iter_mut().enumerate() {
                    if mask[v / 32] >> (v % 32) & 1 == 0 {
                        *x = f32::NEG_INFINITY;
                    }
                }
            }
            let mut order: Vec<usize> = (0..VOCAB).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            out.push(match r.fetch {
                Fetch::Argmax => RowResult::Token(order[0] as u32),
                Fetch::TopK(k) => {
                    RowResult::Candidates(order[..k].iter().map(|&i| i as i32).collect(), order[..k].iter().map(|&i| row[i]).collect())
                }
                Fetch::Sample { k, temperature, uniform, .. } => {
                    if temperature <= 0.0 {
                        RowResult::Token(order[0] as u32)
                    } else {
                        let top = &order[..k];
                        let m = row[top[0]];
                        let w: Vec<f64> = top.iter().map(|&i| (((row[i] - m) / temperature) as f64).exp()).collect();
                        let sum: f64 = w.iter().sum();
                        let mut acc = 0.0;
                        let mut pick = top[0];
                        for (&i, wi) in top.iter().zip(&w) {
                            acc += wi / sum;
                            if (uniform as f64) < acc {
                                pick = i;
                                break;
                            }
                        }
                        RowResult::Token(pick as u32)
                    }
                }
            });
        }
        Ok(out)
    }

    fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> Result<()> {
        self.draft.clear();
        self.draft_ctx.clear();
        for s in seqs {
            ensure!(s.token_row0 + s.next_tokens.len() <= self.last_rows.len(), "MTP rows exceed the last forward");
            let h = &self.history[s.slot];
            ensure!(s.start_pos >= 1 && s.start_pos <= h.len(), "MTP start {} outside the processed context", s.start_pos);
            ensure!(
                self.last_rows[s.token_row0..s.token_row0 + s.next_tokens.len()] ==
                    h[s.start_pos - 1..s.start_pos - 1 + s.next_tokens.len()],
                "MTP residual rows do not match the accepted context"
            );
            let mut ctx = h[..s.start_pos].to_vec();
            ctx.extend_from_slice(s.next_tokens);
            let pos = s.start_pos + s.next_tokens.len() - 1;
            self.draft.push(self.one_hot(self.draft_token(&ctx, pos + 1)));
            self.draft_ctx.push(ctx);
        }
        Ok(())
    }

    fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> Result<()> {
        ensure!(slots.len() == self.draft_ctx.len(), "mtp_step without a matching extend");
        let mut rows = Vec::new();
        for i in 0..slots.len() {
            ensure!(
                positions[i] == self.draft_ctx[i].len(),
                "MTP step position {} != context length {}",
                positions[i],
                self.draft_ctx[i].len()
            );
            self.draft_ctx[i].push(tokens[i]);
            rows.push(self.one_hot(self.draft_token(&self.draft_ctx[i], positions[i] + 1)));
        }
        self.draft = rows;
        Ok(())
    }

    fn snapshot(&mut self, slot: usize) -> Result<()> {
        self.snapshots[slot] = self.history[slot].clone();
        Ok(())
    }

    fn restore(&mut self, slot: usize) -> Result<()> {
        self.history[slot] = self.snapshots[slot].clone();
        self.log.lock().restores += 1;
        Ok(())
    }
    fn can_batched_spec(&self, _opts: &StepOptions) -> bool {
        self.batched_spec_supported.unwrap_or(self.prefix_supported)
    }

    fn can_restore_prefix(&self, _opts: &StepOptions) -> bool {
        self.prefix_supported
    }
    fn restore_prefix(&mut self, slot: usize, accepted_len: usize) -> Result<()> {
        let Some((base, len)) = self.prefix_ranges[slot].take() else { bail!("missing verify prefix") };
        ensure!(accepted_len + 1 < len, "not a proper verify prefix");
        self.history[slot].truncate(base + accepted_len + 1);
        self.log.lock().prefix_restores.push(accepted_len);
        Ok(())
    }
    fn apply_wsp(&mut self, state: &WspState) -> Result<()> {
        self.log.lock().wsp_versions.push(state.version);
        Ok(())
    }

    fn info(&self) -> Value {
        json!({"mock": true, "vocab": VOCAB})
    }
}
