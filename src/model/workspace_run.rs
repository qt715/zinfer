//! Step-local commit_p1 journals and adaptive workspace forward.
use super::*;

impl Engine {
    fn workspace_journal(&self, seqs: &[StepSeq<'_>]) -> Result<Vec<Vec<WorkspaceSpan>>> {
        let ws = self.workspace.as_ref().unwrap();
        let lp = self.loop_cfg.as_ref().unwrap();
        let a = &self.arch;
        let mut blocks = Vec::new();
        let mut start_row = 0;
        for (i,seq) in seqs.iter().enumerate() {
            let first = seq.start_pos / ZF_KV_BLOCK;
            let end = (seq.start_pos + seq.tokens.len()).div_ceil(ZF_KV_BLOCK);
            for logical in first..end {
                let physical = self.block_tables_host[seq.slot*self.max_blocks+logical] as usize;
                // Same slot formula as zf_workspace_remap. Two padding
                // blocks per prior sequence cover partial first/last pages.
                let shadow = self.n_blocks + start_row / ZF_KV_BLOCK + 2*i + logical-first;
                blocks.push((physical,shadow));
            }
            start_row += seq.tokens.len();
        }
        let kb = a.num_kv_heads * unsafe { ffi::zf_kv_k_block_bytes(self.cfg.kv_dtype.code(), a.head_dim as i32) };
        let vb = a.num_kv_heads * unsafe { ffi::zf_kv_v_block_bytes(self.cfg.kv_dtype.code(), a.head_dim as i32) };
        let ib = ZF_KV_BLOCK / a.indexer_compress_ratio * unsafe { ffi::zf_idx_pool_row_bytes(a.indexer_head_dim as i32) };
        let mut offset = 0;
        let mut journals = Vec::with_capacity(lp.core_len());
        let mut copies = Vec::new();
        for layer in lp.core_start..lp.core_end {
            let mut spans = Vec::new();
            let mut push = |persistent: *mut u8, scratch: *mut u8, bytes: usize| -> Result<()> {
                ensure!(offset + bytes <= ws.pre.bytes(), "workspace cache scratch overflow");
                spans.push(WorkspaceSpan { scratch, bytes, offset });
                copies.push((ws.pre.at::<u8>(offset).cast(), persistent.cast_const().cast(), bytes));
                offset += bytes;
                Ok(())
            };
            if let Some(r) = self.slots.gdn_slot(layer, 0) {
                for (persistent, scratch) in [(&self.gdn_conv[r], &ws.conv), (&self.gdn_ssm[r], &ws.ssm)] {
                    for seq in seqs {
                        let off = seq.slot * persistent.stride;
                        push(persistent.pool.at::<u8>(off), scratch.pool.at::<u8>(off), persistent.stride)?;
                    }
                }
            } else {
                let k = self.slots.kv_slot(layer).unwrap();
                for (buf, stride) in [(&self.kv[k].k, kb), (&self.kv[k].v, vb), (&self.kv[k].idx_pool, ib)] {
                    for &(physical,shadow) in &blocks {
                        push(buf.at::<u8>(physical*stride), buf.at::<u8>(shadow*stride), stride)?;
                    }
                }
                let mut regions = vec![(&self.idx_tail[k],&ws.index_tail)];
                if self.cfg.kv_dtype.is_sealkv() {
                    regions.extend([(&self.sealkv_sink[k],ws.sink.as_ref().unwrap()), (&self.sealkv_tail[k],ws.tail.as_ref().unwrap())]);
                }
                for (persistent,scratch) in regions {
                    for seq in seqs {
                        let off = seq.slot * persistent.stride;
                        push(persistent.pool.at::<u8>(off),scratch.pool.at::<u8>(off),persistent.stride)?;
                    }
                }
            }
            journals.push(spans);
        }
        unsafe { self.stream.d2d_batch(&copies)? };
        Ok(journals)
    }

    fn workspace_layer(&self, f: &Fwd, layer: usize, res: *mut f32, spans: &[WorkspaceSpan]) -> Result<()> {
        let ws = self.workspace.as_ref().unwrap();
        let copies: Vec<_> = spans
            .iter()
            .map(|span| (span.scratch.cast(), ws.pre.at::<u8>(span.offset).cast_const().cast(), span.bytes))
            .collect();
        unsafe { self.stream.d2d_batch(&copies)? };
        self.layer(&self.w.layers[layer], res, f, self.slots.gdn_slot(layer, 0),
            self.slots.kv_slot(layer), KvRoundMode::WorkspacePreview, (ptr::null(), ptr::null()))
    }

    pub(super) fn launch_workspace(&self, f: &Fwd, seqs: &[StepSeq<'_>], total: usize, opts: &StepOptions) -> Result<Vec<[usize; 3]>> {
        let a = &self.arch;
        let ws = self.workspace.as_ref().unwrap();
        let w = self.w.workspace.as_ref().unwrap();
        let lp = self.loop_cfg.as_ref().unwrap();
        let st = self.stream.raw();
        let res = self.s.res.as_ptr::<f32>();
        let t = f.t;
        let (d,hc,hcd) = (a.hidden_size,a.hc_count,a.hc_dim());
        let null_gates = (ptr::null(), ptr::null());
        let base_layer = |layer| -> Result<()> {
            let lw = &self.w.layers[layer];
            if a.is_ple_layer(layer) { self.ple_block(lw, res, f)?; }
            self.layer(lw, res, f, self.slots.gdn_slot(layer, 0), self.slots.kv_slot(layer), KvRoundMode::Commit, null_gates)?;
            self.overrefusal(res, layer, t)
        };
        self.embed_input(f, hc, res)?;
        if f.ncm_active {
            if let Some(ncm) = &self.ncm {
                ncm.inject_latent(res, f.token_slot, f.t, hc, &self.stream, &self.blas)?;
            }
        }
        for layer in 0..lp.core_start { base_layer(layer)?; }
        self.copy_res(ws.anchor.as_ptr(), res, t)?;
        let journal = self.workspace_journal(seqs)?;
        for layer in lp.core_start..lp.core_end { base_layer(layer)?; }
        let use_entropy_probe = opts.halt_mode == HaltMode::EntropyProbe;
        let adaptive = opts.halt_mode == HaltMode::Syndrome || use_entropy_probe;
        let mut passes = vec![total; t];
        let mut prev = ws.p0.as_ptr::<f32>();
        let mut executed = 1;
        self.copy_res(prev, res, t)?;
        let mut preview = *f;
        preview.save_spec_prefixes = false;
        for p in 1..total {
            let (syn, tau) = if p == 1 { (&ws.syndrome0,opts.tau_p1) } else { (&ws.syndrome1,opts.tau_p2) };
            if adaptive {
                if use_entropy_probe {
                    w.entropy_probe(a, &self.stream, res, t, syn.as_ptr())?;
                } else {
                    k!(zf_workspace_syndrome(res, t as i32, hc as i32, d as i32, syn.as_ptr(), st));
                }
                unsafe { self.stream.d2h(ws.host.as_ptr().cast(), syn.ptr(), t*4)? };
                self.stream.synchronize()?;
                for (i, &s) in ws.host.as_slice()[..t].iter().enumerate() {
                    if passes[i] == total && s <= tau { passes[i] = p; }
                }
                // An entirely halted batch never launches another core.
                if passes.iter().all(|&n| n <= p) { break; }
            }
            if p == 1 {
                unsafe { self.stream.d2d(ws.block_tables.ptr(), self.block_tables.ptr(), self.block_tables.bytes())? };
                k!(zf_workspace_remap(f.cu, f.token_seq, f.token_slot, f.positions, t as i32, self.max_blocks as i32,
                    self.n_blocks as i32, ws.block_tables.as_ptr(), ws.slot_mapping.as_ptr(), st));
            }
            w.entry(a, &self.stream, &self.blas, &ws.operators, res, ws.anchor.as_ptr(), prev, t, p, total)?;
            for layer in lp.core_start..lp.core_end {
                // Reference vLLM applies each tap before its physical layer.
                w.mix(a, &self.stream, &self.blas, &ws.operators, layer, res, prev, t, p, total)?;
                self.workspace_layer(&preview, layer, res, &journal[layer-lp.core_start])?;
                self.overrefusal(res, layer, t)?;
            }
            executed += 1;
            if p == 1 && total == 3 {
                prev = ws.p1.as_ptr();
                self.copy_res(prev, res, t)?;
            }
        }
        if adaptive && executed > 1 {
            // Do not blend an early token into a later workspace pass, as that
            // would change the later pass's causal activations for its neighbors.
            if executed == 3 { k!(zf_workspace_select(res, ws.p1.as_ptr(), ws.syndrome1.as_ptr(), opts.tau_p2, t as i32, hcd as i32, st)); }
            k!(zf_workspace_select(res, ws.p0.as_ptr(), ws.syndrome0.as_ptr(), opts.tau_p1, t as i32, hcd as i32, st));
        }
        let omega = opts.loop_cd_omega.unwrap_or(ws.loop_cd_omega);
        if executed >= 2 && omega != 0.0 {
            // The preview exits are selected before contrast, and pass-1-only
            // tokens bypass the operation even in a mixed adaptive batch.
            let syndrome = if adaptive { ws.syndrome0.as_ptr() } else { ptr::null() };
            k!(zf_workspace_contrast(res, ws.p0.as_ptr(), syndrome, opts.tau_p1, omega, t as i32, hc as i32, d as i32, st));
        }
        for layer in lp.core_end..a.num_layers() { base_layer(layer)?; }
        if let Some((sa,sb,rank,alpha)) = &self.steering {
            k!(zf_wsp_steer(res, sa.ptr(), sb.ptr(), *rank as i32, *alpha, t as i32, hc as i32, d as i32, st));
        }
        self.head(res, f.logit_rows, f.rows, f.t, &self.w.head, self.s.logits.as_ptr())?;
        let mut offset = 0;
        Ok(seqs.iter().map(|seq| {
            let mut out = [0; 3];
            for &p in &passes[offset..offset+seq.tokens.len()] { out[p-1] += 1; }
            offset += seq.tokens.len();
            out
        }).collect())
    }
}
