#!/usr/bin/env python3
"""Export Qwen4/Hua HF checkpoints to Zinfer's group-128 safetensors bundle."""
import argparse
import json
import re
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

DTYPES = {"BF16": "<u2", "F32": "<f4", "F16": "<f2", "I64": "<i8", "I32": "<i4", "I8": "i1", "U8": "u1", "U32": "<u4"}
PREFIX = "model.language_model."
CHUNK_ROWS = 4096


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


class Checkpoint:
    def __init__(self, root):
        self.root = Path(root)
        self.config = read_json(self.root / "config.json")
        self.index = read_json(self.root / "model.safetensors.index.json")["weight_map"]
        self.headers = {}

    def info(self, name):
        path = self.root / self.index[name]
        if path not in self.headers:
            with path.open("rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                self.headers[path] = (8 + size, json.loads(f.read(size)))
        base, header = self.headers[path]
        return path, base, header[name]

    def array(self, name):
        path, base, t = self.info(name)
        return np.memmap(path, mode="r", dtype=DTYPES[t["dtype"]], offset=base+t["data_offsets"][0], shape=tuple(t["shape"]))

    def shape(self, name):
        return self.info(name)[2]["shape"]

    def floats(self, name):
        return to_f32(self.array(name), self.info(name)[2]["dtype"])


def to_f32(a, dtype):
    if dtype == "BF16":
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32, copy=False)


def bf16_bits(a):
    bits = np.asarray(a, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype('<u2')


def engram_names(ckpt, layer):
    prefix = PREFIX + f"layers.{layer}.ple.ple_embedding."
    pattern = re.compile(re.escape(prefix) + r"ngram_embedding\.shard_(\d+)\.weight$")
    shards = sorted((int(match[1]), k) for k in ckpt.index if (match := pattern.fullmatch(k)))
    if [i for i, _ in shards] != list(range(len(shards))):
        raise ValueError("PLE shard indices must be contiguous from zero")
    return prefix, [k for _, k in shards]


def architecture(ckpt):
    cfg = ckpt.config
    c = cfg.get("text_config", cfg)
    rope = c.get("rope_parameters", c)
    hd = c["head_dim"]
    layer_ids = c.get("ple_layer_ids", [])
    if len(layer_ids) > 1:
        raise ValueError("Zinfer supports one PLE layer")
    p = layer_ids[0]-1 if layer_ids else None
    ple = None
    if p is not None:
        prefix, shards = engram_names(ckpt, p)
        shapes = [ckpt.shape(k) for k in shards]
        if len(shards) != c["split_ngram_parts"] or not shapes or any(len(s) != 2 or s[1] != shapes[0][1] for s in shapes):
            raise ValueError("invalid PLE shard geometry")
        ple = dict(ngram_size=c["ngram_size"], heads_per_ngram=c["heads_per_ngram"], head_dim=shapes[0][1],
                   conv_kernel=c["ple_conv_kernel_size"], multipliers=ckpt.array(prefix+"layer_multipliers").tolist(),
                   head_offsets=ckpt.array(prefix+"ngram_heads_offsets").tolist(), head_vocab_sizes=ckpt.array(prefix+"ngram_heads_vocab_sizes").tolist(),
                   rows=sum(s[0] for s in shapes), shards=len(shards))
    return dict(hidden_size=c["hidden_size"], hc_count=c["hc_count"], hc_low_rank=c["hc_lowrank"], vocab_size=c["vocab_size"],
                rms_eps=c["rms_norm_eps"], rope_theta=rope["rope_theta"], rotary_dim=int(hd*rope.get("partial_rotary_factor", c.get("partial_rotary_factor", 1))),
                head_dim=hd, num_q_heads=c["num_attention_heads"], num_kv_heads=c["num_key_value_heads"], indexer_heads=c["indexer_n_heads"],
                indexer_head_dim=c["indexer_head_dim"], indexer_compress_ratio=c["indexer_compress_ratio"], indexer_budget=c["indexer_budget"],
                linear_k_heads=c["linear_num_key_heads"], linear_v_heads=c["linear_num_value_heads"], linear_k_dim=c["linear_key_head_dim"],
                linear_v_dim=c["linear_value_head_dim"], conv_kernel=c["linear_conv_kernel_dim"], num_experts=c["num_experts"], experts_per_tok=c["num_experts_per_tok"],
                moe_intermediate=c["moe_intermediate_size"], shared_intermediate=c["shared_expert_intermediate_size"], layer_types=c["layer_types"],
                ple_layer=p, ple=ple, mtp_layers=c.get("mtp_num_hidden_layers", c.get("mtp", {}).get("num_hidden_layers", 0)),
                eos_token_id=c["eos_token_id"], image_token_id=cfg.get("image_token_id"))


def mixer_specs(dst, src, inject=False):
    yield dst+".norm.weight", (src+".hc_norm.weight",), "float"
    down = (src+".input_mix_weight_down.weight",)
    if inject:
        down += (src+".block_inject_weight.weight",)
    yield dst+(".down_inject" if inject else ".down"), down, "linear"
    yield dst+".up", (src+".input_mix_weight_up.weight",), "linear"


def layer_specs(dst, src, kind, ple=False):
    for n in ("attn", "mlp"):
        yield from mixer_specs(dst+f".{n}_hc", src+f".{n}_hyper_connection", True)

    def spec(to, *fr, mode="linear"):
        return dst+"."+to, tuple(src+"."+x for x in fr), mode

    yield spec("mlp.router", "mlp.gate.weight")
    yield spec("mlp.experts.gate_up", "mlp.experts.gate_up_proj")
    yield spec("mlp.experts.down", "mlp.experts.down_proj")
    yield spec("mlp.shared.gate_up", "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight")
    yield spec("mlp.shared.down", "mlp.shared_expert.down_proj.weight")
    yield spec("mlp.shared_gate", "mlp.shared_expert_gate.weight")
    if kind == "linear_attention":
        yield spec("linear_attn.in_qkvz", "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight")
        yield spec("linear_attn.in_ba", "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight")
        yield spec("linear_attn.out_proj", "linear_attn.out_proj.weight")
        yield spec("linear_attn.conv1d.weight", "linear_attn.conv1d.weight", mode="conv")
        for n in ("A_log", "dt_bias", "norm.weight"):
            yield spec("linear_attn."+n.removesuffix(".weight")+".weight", "linear_attn."+n, mode="float")
    elif kind == "full_attention":
        yield spec("self_attn.q_proj", "self_attn.q_proj.weight")
        yield spec("self_attn.kv_proj", "self_attn.k_proj.weight", "self_attn.v_proj.weight")
        yield spec("self_attn.o_proj", "self_attn.o_proj.weight")
        yield spec("self_attn.indexer.qk_proj", "self_attn.indexer.index_qk_proj.weight")
        for n in ("q", "k"):
            yield spec(f"self_attn.{n}_norm.weight", f"self_attn.{n}_norm.weight", mode="float")
            yield spec(f"self_attn.indexer.{n}_norm.weight", f"self_attn.indexer.{n}_layernorm.weight", mode="float")
    else:
        raise ValueError(f"unsupported layer kind {kind}")
    if ple:
        for n in ("key_proj", "value_proj"):
            yield spec("ple."+n, "ple."+n+".weight")
        for n in ("norm_key", "norm_query", "norm_conv"):
            yield spec("ple."+n+".weight", "ple."+n+".weight", mode="float")
        yield spec("ple.conv1d.weight", "ple.conv1d.weight", mode="conv")


def tensor_specs(a):
    yield "embed_tokens", (PREFIX+"embed_tokens.weight",), "linear"
    yield "lm_head", ("lm_head.weight",), "linear"
    yield from mixer_specs("hc_head", PREFIX+"hyper_connection_mixer")
    for i, kind in enumerate(a["layer_types"]):
        yield from layer_specs(f"layers.{i}", PREFIX+f"layers.{i}", kind, i == a["ple_layer"])
    if a["mtp_layers"]:
        for n in ("fc_embedding", "fc_hidden"):
            yield "mtp."+n, ("mtp."+n+".weight",), "linear"
        for n in ("pre_fc_norm_embedding", "pre_fc_norm_hidden"):
            yield "mtp."+n+".weight", ("mtp."+n+".weight",), "float"
        yield from mixer_specs("mtp.hc_head", "mtp.hyper_connection_mixer")
        yield from layer_specs("mtp.layer", "mtp.layers.0", "full_attention")


def source_tensor(ckpt, names, mode):
    if len(names) == 1:
        data = ckpt.array(names[0])
        dtype = ckpt.info(names[0])[2]["dtype"]
    else:
        dtypes = [ckpt.info(name)[2]["dtype"] for name in names]
        if len(set(dtypes)) == 1:
            dtype = dtypes[0]
            data = np.concatenate([ckpt.array(name) for name in names], axis=0)
        else:
            data = np.concatenate([ckpt.floats(name) for name in names], axis=0)
            dtype = "F32"
    if mode == "conv" and data.ndim == 3:
        data = data.squeeze(1)
    return data, dtype


def weight_kind(name, shape, recipe, rco_bits=None):
    n, k = shape[-2:]
    if k % 128 or n < 128 or name.endswith("mlp.router"):
        return "BF16"
    if name == "embed_tokens":
        return "U8" if recipe in ("duorate_12gb", "duorate_16gb") else "BF16"
    if name == "lm_head":
        return "U8" if recipe == "duorate_12gb" else "BF16"
    if rco_bits is not None and name in rco_bits:
        return {2: "I8", 3: "U32", 4: "U8"}[int(rco_bits[name])]
    if recipe == "duorate_12gb":
        if "_hc." in name or ".ple." in name:
            return "BF16"
        if name.startswith("mtp.layer.mlp.experts."):
            return "U32"
        if ".mlp.experts." in name and name.startswith("layers."):
            l = int(name.split(".")[1])
            return "U32" if (name.endswith(".down") and (l < 4 or l >= 36)) else "I8"
        return "U8"
    if recipe == "duorate_16gb":
        if "_hc." in name or ".ple." in name:
            return "BF16"
        if name.startswith("mtp.layer.mlp.experts."):
            return "U32"
        if ".mlp.experts." in name and name.startswith("layers."):
            l = int(name.split(".")[1])
            if name.endswith(".down"):
                return "U8" if (l < 4 or l >= 36) else "U32"
            return "U32" if (l < 4 or l >= 36) else "I8"
        return "U8"
    if recipe in ("duorate_22gb", "duorate_24gb"):
        # Strict <=23 GiB VRAM w/ 1M SealKV-3: W4 dense + RCO/DuoRate W3/W4 experts; BF16 HC/PLE mixers.
        if "_hc." in name or ".ple." in name:
            return "BF16"
        if name.endswith("mlp.experts.gate_up") and name.startswith("layers.") and 4 <= int(name.split(".")[1]) < 36:
            return "U32"
        return "U8"
    if recipe in ("duorate_hq_bf16", "duorate_w4_hq", "duorate_32gb") and (name.startswith("mtp.") or ".mlp.experts." not in name):
        return "BF16"
    if recipe in ("duorate_w3_w4", "duorate_hq_bf16"):
        # High-precision BF16 attn/GDN/shared/HC/PLE/MTP (~20.3 GiB weights, ~24.8 GiB VRAM).
        if (
            ".self_attn." in name
            or ".linear_attn." in name
            or ".mlp.shared." in name
            or "_hc." in name
            or ".ple." in name
            or name.startswith("mtp.")
        ):
            return "BF16"
        if name.endswith("mlp.experts.gate_up") and name.startswith("layers.") and 4 <= int(name.split(".")[1]) < 36:
            return "U32"
    return "U8"


def _hessian_for_tensor(name, shape, hess):
    if hess is None:
        return None
    if name == "lm_head" and "h_lm_head" in hess:
        return hess["h_lm_head"]
    if not name.startswith("layers."):
        return None
    l = int(name.split(".")[1])
    if name.endswith("mlp.experts.gate_up") and "h_moe_gate_up" in hess:
        return hess["h_moe_gate_up"][l]
    if name.endswith("mlp.experts.down") and "h_moe_down" in hess:
        # [E, 512] -> broadcast across output dim N=2048 -> [E, N, 512]
        return hess["h_moe_down"][l][:, None, :].expand(-1, shape[-2], -1)
    if name.endswith("mlp.shared.gate_up") and "h_moe_gate_up" in hess:
        return hess["h_moe_gate_up"][l]
    if (
        name.endswith("linear_attn.in_qkvz")
        or name.endswith("self_attn.q_proj")
        or name.endswith("self_attn.kv_proj")
        or name.endswith("self_attn.indexer.qk_proj")
    ) and "h_attn_in" in hess:
        return hess["h_attn_in"][l]
    if (name.endswith("linear_attn.out_proj") or name.endswith("self_attn.o_proj")) and "h_out_in" in hess:
        return hess["h_out_in"][l]
    return None


def quantize_gpu_gsq(data, dtype, kind, h_diag=None, gsq_iters=6):
    """GPU-accelerated importance-weighted multi-start GSQ + wire bit-packing (U8=W4, U32=W3, I8=W2 centered)."""
    import torch

    device = torch.device("cuda:0")
    k = data.shape[-1]
    ng = k // 128
    width = k // 2 if kind == "U8" else (k // 4 if kind == "I8" else k // 32 * 3)
    rows = data.reshape(-1, k)
    n_rows = len(rows)
    packed = np.empty((n_rows, width), DTYPES[kind])
    scales = np.empty((n_rows, ng), np.float16)

    # Process up to 65536 rows/chunk on GPU (~512 MiB peak)
    chunk_rows = 32768 if k <= 2048 else 16384
    h_flat = None
    if h_diag is not None:
        if h_diag.ndim == 1:
            h_flat = h_diag.float().to(device).view(1, ng, 128).clamp_min(1e-8)
        else:
            h_flat = h_diag.float().reshape(n_rows, ng, 128)

    with torch.no_grad():
        for start in range(0, n_rows, chunk_rows):
            stop = min(start + chunk_rows, n_rows)
            raw = np.array(rows[start:stop], copy=True)
            if dtype == "BF16":
                wf = torch.from_numpy(raw.view(np.uint16)).view(torch.bfloat16).to(device, dtype=torch.float32)
            else:
                wf = torch.from_numpy(to_f32(raw, dtype)).to(device, dtype=torch.float32)
            wf = wf.reshape(-1, ng, 128)
            hf = None if h_flat is None else (h_flat if h_flat.shape[0] == 1 else h_flat[start:stop].to(device).clamp_min(1e-8))

            rms = wf.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)
            amax = wf.abs().amax(dim=-1).clamp_min(1e-8)

            if kind == "I8":
                cands = [rms * 0.42, rms * 0.50, rms * 0.60, rms * 0.72, amax * (0.60 / 3.0), amax * (0.80 / 3.0), amax * (1.00 / 3.0)]
                def snap_q(x, s):
                    u = torch.floor((x / s.clamp_min(1e-8).unsqueeze(-1) + 4.0) * 0.5).clamp(0.0, 3.0)
                    return u * 2.0 - 3.0
            elif kind == "U32":
                cands = [rms * 0.52, rms * 0.62, amax * (0.72 / 3.0), amax * (0.84 / 3.0), amax * (0.94 / 3.0), amax * (1.00 / 3.0)]
                def snap_q(x, s):
                    return torch.round(x / s.clamp_min(1e-8).unsqueeze(-1)).clamp(-4.0, 3.0)
            else:
                cands = [amax * (0.80 / 7.0), amax * (0.88 / 7.0), amax * (0.94 / 7.0), amax * (1.00 / 7.0)]
                def snap_q(x, s):
                    return torch.round(x / s.clamp_min(1e-8).unsqueeze(-1)).clamp(-8.0, 7.0)

            best_s = torch.zeros_like(cands[0])
            best_err = torch.full_like(cands[0], float("inf"))
            for sc in cands:
                s_f16 = sc.to(torch.float16).float().clamp_min(1e-8)
                q = snap_q(wf, s_f16)
                diff2 = (wf - q * s_f16.unsqueeze(-1)).pow(2)
                err = (diff2 * hf).sum(dim=-1) if hf is not None else diff2.sum(dim=-1)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_s = torch.where(better, s_f16, best_s)

            s = best_s
            for _ in range(gsq_iters):
                q = snap_q(wf, s)
                if hf is not None:
                    num = (hf * wf * q).sum(dim=-1)
                    den = (hf * q * q).sum(dim=-1).clamp_min(1e-12)
                else:
                    num = (wf * q).sum(dim=-1)
                    den = (q * q).sum(dim=-1).clamp_min(1e-12)
                s_new = (num / den).clamp_min(1e-8).to(torch.float16).float()
                s = torch.where(den > 1e-10, s_new, s)

            zero_grp = wf.abs().amax(dim=-1) == 0
            s_out = torch.where(zero_grp, torch.zeros_like(s), s).to(torch.float16)
            s_use = s_out.float().clamp_min(1e-8)
            scales[start:stop] = s_out.cpu().numpy()

            if kind == "I8":
                u = torch.floor((wf / s_use.unsqueeze(-1) + 4.0) * 0.5).clamp(0.0, 3.0).to(torch.uint8).reshape(-1, k // 4, 4)
                b = u[:, :, 0] | (u[:, :, 1] << 2) | (u[:, :, 2] << 4) | (u[:, :, 3] << 6)
                packed[start:stop] = b.cpu().numpy().view(np.int8)
            elif kind == "U8":
                q = torch.round(wf / s_use.unsqueeze(-1)).clamp(-8.0, 7.0).to(torch.int8).reshape(-1, k)
                u = q.to(torch.uint8) & 15
                packed[start:stop] = (u[:, ::2] | (u[:, 1::2] << 4)).cpu().numpy()
            else:
                # U32: 32 x 3-bit signed values (+4 -> 0..7) packed into 3 uint32 words
                u = (torch.round(wf / s_use.unsqueeze(-1)).clamp(-4.0, 3.0).to(torch.int32) + 4).reshape(-1, k // 32, 32)
                w0 = torch.zeros(u.shape[:-1], dtype=torch.int64, device=device)
                w1 = torch.zeros_like(w0)
                w2 = torch.zeros_like(w0)
                for i in range(32):
                    word, bit = divmod(i * 3, 32)
                    ui = u[..., i].to(torch.int64)
                    if word == 0:
                        w0 |= (ui << bit) & 0xFFFFFFFF
                        if bit > 29:
                            w1 |= ui >> (32 - bit)
                    elif word == 1:
                        w1 |= (ui << bit) & 0xFFFFFFFF
                        if bit > 29:
                            w2 |= ui >> (32 - bit)
                    else:
                        w2 |= (ui << bit) & 0xFFFFFFFF
                words = torch.stack([w0, w1, w2], dim=-1).to(torch.uint32).reshape(-1, width)
                packed[start:stop] = words.cpu().numpy()
            del wf, s_out, s_use
        torch.cuda.empty_cache()
    return packed.reshape(*data.shape[:-1], width), scales.reshape(*data.shape[:-1], ng)


def quantize(data, dtype, kind, clip_mse=False, use_gsq=False, h_diag=None, gsq_iters=6):
    if use_gsq:
        try:
            import torch
            if torch.cuda.is_available():
                return quantize_gpu_gsq(data, dtype, kind, h_diag=h_diag, gsq_iters=gsq_iters)
        except ImportError:
            pass
    k = data.shape[-1]
    width = k // 2 if kind == "U8" else (k // 4 if kind == "I8" else k // 32 * 3)
    rows = data.reshape(-1, k)
    packed = np.empty((len(rows), width), DTYPES[kind])
    scales = np.empty((len(rows), k // 128), np.float16)
    qmax = 7 if kind == "U8" else 3
    for start in range(0, len(rows), CHUNK_ROWS):
        stop = min(start + CHUNK_ROWS, len(rows))
        block = to_f32(rows[start:stop], dtype).reshape(-1, k // 128, 128)
        if kind == "I8":
            # Centered odd-integer 2-bit grid q = 2u - 3 in {-3, -1, +1, +3} with 4-iter optimal F16 scale.
            amax = np.max(np.abs(block), axis=-1)
            s = np.where(amax == 0, 1.0, amax / 3.0).astype(np.float32)
            for _ in range(4):
                inv = np.where(s > 0, 1.0 / s, 0.0)[..., None]
                u = np.clip(np.rint((block * inv + 3.0) * 0.5), 0, 3).astype(np.int32)
                qv = (u * 2 - 3).astype(np.float32)
                num = np.sum(block * qv, axis=-1)
                den = np.sum(qv * qv, axis=-1)
                s_new = np.where((den > 0) & (num > 0), (num / np.maximum(den, 1e-12)).astype(np.float16).astype(np.float32), s)
                s = s_new
            s_f16 = np.where(amax == 0, 0.0, s).astype(np.float16)
            scales[start:stop] = s_f16
            inv = np.where(s_f16.astype(np.float32) > 0, 1.0 / s_f16.astype(np.float32), 0.0)[..., None]
            u = np.clip(np.rint((block * inv + 3.0) * 0.5), 0, 3).astype(np.uint8).reshape(-1, k // 4, 4)
            b = u[:, :, 0] | (u[:, :, 1] << 2) | (u[:, :, 2] << 4) | (u[:, :, 3] << 6)
            packed[start:stop] = b.view(np.int8)
            continue
        scale = np.max(np.abs(block), axis=-1) / qmax
        scales[start:stop] = scale
        q = np.rint(block / np.where(scale == 0, 1, scale)[..., None]).clip(-qmax - 1, qmax).astype(np.int8)
        if clip_mse:
            # Score the actual FP16 wire representation, including the original
            # absmax codes as a candidate so clipping cannot worsen group MSE.
            best_scale = scales[start:stop].astype(np.float32)
            error = np.mean((block - q * best_scale[..., None]) ** 2, axis=-1)
            for alpha in (1.00, 0.96, 0.92, 0.88, 0.84, 0.80):
                candidate = (alpha * scale).astype(np.float16).astype(np.float32)
                trial = np.rint(block / np.where(candidate == 0, 1, candidate)[..., None]).clip(-qmax - 1, qmax).astype(np.int8)
                mse = np.mean((block - trial * candidate[..., None]) ** 2, axis=-1)
                better = mse < error
                q[better] = trial[better]
                best_scale[better] = candidate[better]
                error[better] = mse[better]
            scales[start:stop] = best_scale
        if kind == "U8":
            u = q.reshape(-1, k).astype(np.uint8) & 15
            packed[start:stop] = u[:, ::2] | (u[:, 1::2] << 4)
        else:
            # Pack groups of 32 as three little-endian words, including the two crossing fields.
            u = (q.reshape(-1, k // 32, 32) + 4).astype(np.uint32)
            words = np.zeros((*u.shape[:-1], 3), np.uint32)
            for i in range(32):
                word, bit = divmod(i * 3, 32)
                words[..., word] |= u[..., i] << bit
                if bit > 29:
                    words[..., word + 1] |= u[..., i] >> (32 - bit)
            packed[start:stop] = words.reshape(-1, width)
    return packed.reshape(*data.shape[:-1], width), scales.reshape(*data.shape[:-1], k // 128)

class ShardWriter:
    """Stage payloads on disk: no shard-sized Python byte buffer or retained tensor list."""
    def __init__(self, dest, cap):
        self.dest = dest
        self.cap = cap
        self.files = []
        self.header = {}
        self.payload = tempfile.TemporaryFile(dir=dest)

    def add(self, name, data, dtype):
        data = np.asarray(data, dtype=DTYPES[dtype])
        if not data.flags.c_contiguous:
            data = np.ascontiguousarray(data)
        offset = self.payload.tell()
        if offset and offset+data.nbytes > self.cap:
            self.flush()
            offset = 0
        self.header[name] = dict(dtype=dtype, shape=list(data.shape), data_offsets=[offset, offset+data.nbytes])
        data.tofile(self.payload)

    def flush(self):
        if not self.header:
            return
        path = self.dest/f"zinfer_weights-{len(self.files)+1:05d}.safetensors"
        hdr = json.dumps(self.header, separators=(",", ":")).encode()
        hdr += b" "*((-len(hdr)) % 8)
        self.payload.seek(0)
        with path.open('wb') as output:
            output.write(struct.pack('<Q', len(hdr)))
            output.write(hdr)
            shutil.copyfileobj(self.payload, output, 8*1024*1024)
        self.files.append(path)
        self.header.clear()
        self.payload.seek(0)
        self.payload.truncate(0)

    def finish(self):
        self.flush()
        self.payload.close()
        names = []
        for i, path in enumerate(self.files, 1):
            name = f"zinfer_weights-{i:05d}-of-{len(self.files):05d}.safetensors"
            path.rename(self.dest/name)
            names.append(name)
        return names


def export_engram(ckpt, a, dest):
    dest.mkdir(exist_ok=True)
    _, shards = engram_names(ckpt, a["ple_layer"])
    entries = []
    for i, name in enumerate(shards):
        data = ckpt.array(name)
        dtype = ckpt.info(name)[2]["dtype"]
        q = np.empty(data.shape, np.int8)
        scale = np.empty(len(data), np.float16)
        for start in range(0, len(data), CHUNK_ROWS):
            stop = min(start+CHUNK_ROWS, len(data))
            block = to_f32(data[start:stop], dtype)
            s = np.max(np.abs(block), axis=-1)/127
            q[start:stop] = np.rint(block/np.where(s == 0, 1, s)[:, None]).clip(-127, 127).astype(np.int8)
            scale[start:stop] = s
        file = f"shard_{i:03d}.safetensors"
        save_file({"q": q, "scale": scale}, dest/file)
        entries.append(dict(file=file, rows=len(data)))
    write_json(dest/"ple_meta.json", dict(rows=a["ple"]["rows"], head_dim=a["ple"]["head_dim"], shards=entries))

def reuse_engram(source, a, dest):
    source = source.resolve(strict=True)
    if not (source/"ple_meta.json").is_file() and (source/"ple_engram").is_dir():
        source = (source/"ple_engram").resolve(strict=True)
    meta = read_json(source/"ple_meta.json")
    if (meta["rows"], meta["head_dim"]) != (a["ple"]["rows"], a["ple"]["head_dim"]):
        raise ValueError("reused PLE engram geometry differs from checkpoint")
    if sum(s["rows"] for s in meta["shards"]) != meta["rows"] or not all(
        (source/s["file"]).is_file() for s in meta["shards"]
    ):
        raise ValueError("reused PLE engram has missing or inconsistent shards")
    dest.symlink_to(source, target_is_directory=True)



def export(args):
    ckpt = Checkpoint(args.checkpoint)
    a = architecture(ckpt)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    if any((dest/name).exists() for name in ("zinfer_meta.json", "zenfer_meta.json")):
        raise FileExistsError(f"a bundle already exists in {dest}")
    if args.shard_gb <= 0:
        raise ValueError("--shard-gb must be positive")
    clip_mse = args.clip_mse if args.clip_mse is not None else args.recipe in ("duorate_w4_hq", "duorate_32gb")
    use_gsq = bool(args.gsq)
    rco_bits = None
    if args.rco_plan is not None:
        plan_doc = read_json(args.rco_plan)
        plans = plan_doc.get("plans", {})
        if args.recipe in plans:
            rco_bits = plans[args.recipe]["tensor_bits"]
        elif "tensor_bits" in plan_doc:
            rco_bits = plan_doc["tensor_bits"]
        else:
            raise ValueError(f"recipe {args.recipe!r} not found in RCO plan {args.rco_plan}")
    hess = None
    if args.gsq_hessian is not None:
        from safetensors.torch import load_file
        hess = load_file(str(args.gsq_hessian))
    writer = ShardWriter(dest, int(args.shard_gb * 1024**3))
    for name, names, mode in tensor_specs(a):
        data, dtype = source_tensor(ckpt, names, mode)
        if mode in ("float", "conv"):
            writer.add(name, to_f32(data, dtype), "F32")
        else:
            kind = "BF16" if mode == "bf16" else weight_kind(name, data.shape, args.recipe, rco_bits=rco_bits)
            if kind == "BF16":
                writer.add(name if mode == "bf16" else name+".weight", data if dtype == "BF16" else bf16_bits(to_f32(data, dtype)), "BF16")
            else:
                h_diag = _hessian_for_tensor(name, data.shape, hess)
                q, scales = quantize(data, dtype, kind, clip_mse=clip_mse, use_gsq=use_gsq, h_diag=h_diag, gsq_iters=args.gsq_iters)
                writer.add(name+".qweight", q, kind)
                writer.add(name+".scales", scales, "F16")
                del q, scales
        del data
    files = writer.finish()
    sidecars = {}
    if a["ple"]:
        if args.reuse_engram is not None:
            reuse_engram(args.reuse_engram, a, dest/"ple_engram")
        else:
            export_engram(ckpt, a, dest/"ple_engram")
        sidecars["ple_engram"] = "ple_engram"
    for key, arg, filename in [("loop_modules", args.loop_modules, "hua35b_loop_modules.safetensors"),
                               ("loop_config", args.loop_config, "loop_config.json"), ("overrefusal", args.overrefusal, "overrefusal.safetensors")]:
        source = arg or ckpt.root/filename
        if source.is_file():
            shutil.copy2(source, dest/filename)
            sidecars[key] = filename
        elif arg:
            raise FileNotFoundError(source)
    if ("loop_config" in sidecars) != ("loop_modules" in sidecars):
        raise ValueError("loop_config and loop_modules must be supplied together")
    tokenizer = args.tokenizer or ckpt.root/"tokenizer-compat"
    if not tokenizer.is_dir() and args.tokenizer is None:
        tokenizer = ckpt.root
    if (tokenizer/"tokenizer.json").is_file():
        target = dest/"tokenizer"
        target.mkdir(exist_ok=True)
        for path in tokenizer.iterdir():
            if path.is_file() and path.suffix in (".json", ".jinja", ".txt", ".model") and path.name not in ("config.json", "model.safetensors.index.json", "loop_config.json"):
                shutil.copy2(path, target/path.name)
        sidecars["tokenizer"] = "tokenizer/tokenizer.json"
    elif args.tokenizer:
        raise FileNotFoundError(tokenizer/"tokenizer.json")

    gen_defaults = {"default_max_tokens": 131072, "max_output_tokens": 262144}
    tc = ckpt.config.get("text_config", ckpt.config)
    if isinstance(tc.get("max_position_embeddings"), int) and tc["max_position_embeddings"] > 0:
        gen_defaults["max_position_embeddings"] = tc["max_position_embeddings"]
    gc_path = ckpt.root / "generation_config.json"
    if gc_path.is_file():
        shutil.copy2(gc_path, dest / "generation_config.json")
        gc = read_json(gc_path)
        for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty"):
            if gc.get(k) is not None:
                gen_defaults[k] = gc[k]
        if isinstance(gc.get("max_new_tokens"), int) and gc["max_new_tokens"] > 0:
            gen_defaults["default_max_tokens"] = gc["max_new_tokens"]
        eos = gc.get("eos_token_id")
        if isinstance(eos, int):
            gen_defaults["eos_token_ids"] = [eos]
        elif isinstance(eos, list) and all(isinstance(x, int) for x in eos):
            gen_defaults["eos_token_ids"] = eos

    write_json(dest/"zinfer_meta.json", dict(format="zinfer-bundle", version=1, model_name=args.model_name or ckpt.root.name,
                                             arch=a, quant=dict(recipe=args.recipe, group_size=128, clip_mse=clip_mse or use_gsq), weights=files, sidecars=sidecars,
                                             generation_defaults=gen_defaults))
    print(f"Exported {len(files)} weight shards to {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--recipe",
        choices=["w4_g128", "duorate_12gb", "duorate_16gb", "duorate_22gb", "duorate_24gb", "duorate_32gb", "duorate_w3_w4", "duorate_hq_bf16", "duorate_w4_hq"],
        default="duorate_24gb",
    )
    parser.add_argument("--clip-mse", action=argparse.BooleanOptionalAction, default=None, help="MSE-optimal group clipping (default on for duorate_w4_hq/duorate_32gb)")
    parser.add_argument("--gsq", action="store_true", help="GPU-accelerated importance-weighted GSQ quantization")
    parser.add_argument("--gsq-hessian", type=Path, help="safetensors file of diagonal activation second-moments from calibrate_gsq_rco.py")
    parser.add_argument("--gsq-iters", type=int, default=6)
    parser.add_argument("--rco-plan", type=Path, help="rco_plans.json from calibrate_gsq_rco.py for per-layer RCO bit allocation")
    parser.add_argument("--reuse-engram", type=Path, help="existing ple_engram directory or bundle containing it")
    parser.add_argument("--shard-gb", type=float, default=4)
    parser.add_argument("--loop-modules", type=Path)
    parser.add_argument("--loop-config", type=Path)
    parser.add_argument("--overrefusal", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="directory containing tokenizer.json and companion files")
    parser.add_argument("--model-name")
    export(parser.parse_args())


if __name__ == "__main__":
    main()
