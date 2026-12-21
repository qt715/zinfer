#!/usr/bin/env python3
"""Lossless streaming exporter: NVIDIA ModelOpt NVFP4 (Qwen4-35B-A3B-NVFP4) -> zinfer native NVFP4 bundle.

Zero re-quantization:
- Routed MoE experts (layers.{0..39}.mlp.experts.{0..255}):
  - Packed E2M1 nibbles (U8) and per-16 FP8 E4M3 block scales copied verbatim into fused expert stacks:
    - gate_up.qweight [E, 2*I, D/2] U8, gate_up.scales [E, 2*I, D/16] F8_E4M3, gate_up.scale2 [E, 2] F32
    - down.qweight    [E, D, I/2]   U8, down.scales    [E, D, I/16]   F8_E4M3, down.scale2    [E]    F32
  - Distinct per-half FP32 scale2 scalars preserve exact ModelOpt gate/up quantization with zero rescaling loss.
- PLE n-gram embedding (128 shards x F8_E4M3 + shared weight_scale):
  - Copied verbatim as native FP8 E4M3 shards into ple_engram/ (no I8 re-quantization).
- All dense layers, attention, GDN, HC mixers, shared experts, embed_tokens, lm_head, and fused BF16 MTP experts:
  - Copied verbatim as BF16 / F32.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import time
from pathlib import Path

import numpy as np

PREFIX = "model.language_model."
DTYPES = {
    "BF16": "<u2",
    "F32": "<f4",
    "F16": "<f2",
    "F8_E4M3": "u1",
    "I64": "<i8",
    "I32": "<i4",
    "I8": "i1",
    "U8": "u1",
    "U32": "<u4",
}
DTYPE_BYTES = {
    "BF16": 2,
    "F32": 4,
    "F16": 2,
    "F8_E4M3": 1,
    "I64": 8,
    "I32": 4,
    "I8": 1,
    "U8": 1,
    "U32": 4,
}


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


class SafetensorsReader:
    """Zero-dependency random-access safetensors reader supporting F8_E4M3, BF16, F32, U8, I64."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.config = read_json(self.root / "config.json")
        self.index = read_json(self.root / "model.safetensors.index.json")["weight_map"]
        self._headers = {}
        self._files = {}

    def close(self):
        for f in self._files.values():
            f.close()
        self._files.clear()

    def _open(self, rel: str):
        if rel not in self._files:
            p = self.root / rel
            f = p.open("rb")
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
            self._headers[rel] = (8 + hdr_len, hdr)
            self._files[rel] = f
        return self._files[rel], self._headers[rel][0], self._headers[rel][1]

    def has(self, name: str) -> bool:
        return name in self.index

    def info(self, name: str):
        rel = self.index[name]
        f, base, hdr = self._open(rel)
        t = hdr[name]
        return f, base, t["dtype"], tuple(t["shape"]), t["data_offsets"]

    def raw_bytes(self, name: str) -> tuple[bytes, str, tuple[int, ...]]:
        f, base, dtype, shape, (s, e) = self.info(name)
        f.seek(base + s)
        buf = f.read(e - s)
        if len(buf) != e - s:
            raise IOError(f"short read on {name}: expected {e - s}, got {len(buf)}")
        return buf, dtype, shape

    def array(self, name: str) -> tuple[np.ndarray, str]:
        buf, dtype, shape = self.raw_bytes(name)
        arr = np.frombuffer(buf, dtype=DTYPES[dtype]).reshape(shape)
        return arr, dtype

    def floats(self, name: str) -> np.ndarray:
        arr, dtype = self.array(name)
        if dtype == "BF16":
            return (arr.astype(np.uint32) << 16).view(np.float32)
        return arr.astype(np.float32, copy=False)


def write_safetensors_raw(path: Path, tensors: list[tuple[str, str, tuple[int, ...], bytes | memoryview]], metadata=None):
    """Write a safetensors file directly from raw byte buffers (supports F8_E4M3, BF16, F32, U8)."""
    header = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    for name, dtype, shape, buf in tensors:
        nbytes = len(buf)
        expected = int(np.prod(shape, dtype=np.int64)) * DTYPE_BYTES[dtype]
        if nbytes != expected:
            raise ValueError(f"{name}: byte len {nbytes} != shape {shape} * {dtype} ({expected})")
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, buf in tensors:
            f.write(buf)
    os.replace(tmp, path)


class RawShardWriter:
    """Streaming safetensors shard writer supporting F8_E4M3, BF16, F32, U8."""

    def __init__(self, dest: Path, max_bytes: int):
        self.dest = dest
        self.max_bytes = max_bytes
        self.pending: list[tuple[str, str, tuple[int, ...], bytes | memoryview]] = []
        self.pending_bytes = 0
        self.files: list[str] = []

    def add(self, name: str, dtype: str, shape: tuple[int, ...], buf: bytes | memoryview):
        nbytes = len(buf)
        if self.pending and self.pending_bytes + nbytes > self.max_bytes:
            self.flush()
        self.pending.append((name, dtype, shape, buf))
        self.pending_bytes += nbytes

    def flush(self):
        if not self.pending:
            return
        fname = f"weights-{len(self.files) + 1:05d}.safetensors"
        write_safetensors_raw(self.dest / fname, self.pending)
        self.files.append(fname)
        self.pending.clear()
        self.pending_bytes = 0

    def finish(self) -> list[str]:
        self.flush()
        total = len(self.files)
        renamed = []
        for idx, old in enumerate(self.files, 1):
            new = f"weights-{idx:05d}-of-{total:05d}.safetensors"
            os.replace(self.dest / old, self.dest / new)
            renamed.append(new)
        return renamed


def engram_names(ckpt: SafetensorsReader, layer: int):
    prefix = PREFIX + f"layers.{layer}.ple.ple_embedding."
    pat = re.compile(re.escape(prefix) + r"ngram_embedding\.shard_(\d+)\.weight$")
    shards = sorted((int(m[1]), k) for k in ckpt.index if (m := pat.fullmatch(k)))
    if [i for i, _ in shards] != list(range(len(shards))):
        raise ValueError("PLE shard indices must be contiguous from zero")
    return prefix, [k for _, k in shards]


def build_architecture(ckpt: SafetensorsReader) -> dict:
    cfg = ckpt.config
    c = cfg.get("text_config", cfg)
    rope = c.get("rope_parameters", c)
    hd = c["head_dim"]
    layer_ids = c.get("ple_layer_ids", [])
    if len(layer_ids) > 1:
        raise ValueError("zinfer supports at most one PLE layer")
    p = layer_ids[0] - 1 if layer_ids else None
    ple = None
    if p is not None:
        prefix, shards = engram_names(ckpt, p)
        shapes = [ckpt.info(k)[3] for k in shards]
        if len(shards) != c["split_ngram_parts"] or not shapes or any(len(s) != 2 or s[1] != shapes[0][1] for s in shapes):
            raise ValueError("invalid PLE shard geometry")
        ple = dict(
            ngram_size=c["ngram_size"],
            heads_per_ngram=c["heads_per_ngram"],
            head_dim=shapes[0][1],
            conv_kernel=c["ple_conv_kernel_size"],
            multipliers=ckpt.array(prefix + "layer_multipliers")[0].tolist(),
            head_offsets=ckpt.array(prefix + "ngram_heads_offsets")[0].tolist(),
            head_vocab_sizes=ckpt.array(prefix + "ngram_heads_vocab_sizes")[0].tolist(),
            rows=sum(s[0] for s in shapes),
            shards=len(shards),
        )
    return dict(
        hidden_size=c["hidden_size"],
        hc_count=c["hc_count"],
        hc_low_rank=c["hc_lowrank"],
        vocab_size=c["vocab_size"],
        rms_eps=c["rms_norm_eps"],
        rope_theta=rope["rope_theta"],
        rotary_dim=int(hd * rope.get("partial_rotary_factor", c.get("partial_rotary_factor", 1))),
        head_dim=hd,
        num_q_heads=c["num_attention_heads"],
        num_kv_heads=c["num_key_value_heads"],
        indexer_heads=c["indexer_n_heads"],
        indexer_head_dim=c["indexer_head_dim"],
        indexer_compress_ratio=c["indexer_compress_ratio"],
        indexer_budget=c["indexer_budget"],
        linear_k_heads=c["linear_num_key_heads"],
        linear_v_heads=c["linear_num_value_heads"],
        linear_k_dim=c["linear_key_head_dim"],
        linear_v_dim=c["linear_value_head_dim"],
        conv_kernel=c["linear_conv_kernel_dim"],
        num_experts=c["num_experts"],
        experts_per_tok=c["num_experts_per_tok"],
        moe_intermediate=c["moe_intermediate_size"],
        shared_intermediate=c["shared_expert_intermediate_size"],
        layer_types=c["layer_types"],
        ple_layer=p,
        ple=ple,
        mtp_layers=c.get("mtp_num_hidden_layers", c.get("mtp", {}).get("num_hidden_layers", 0)),
        eos_token_id=c["eos_token_id"],
        image_token_id=cfg.get("image_token_id"),
    )


def bf16_bytes(arr_f32: np.ndarray) -> bytes:
    bits = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    out = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
    return out.tobytes()


def _strip_dora_prefix(name: str) -> str:
    for p in ("base_model.model.", "model.language_model.", "language_model.", "model."):
        if name.startswith(p):
            name = name[len(p):]
    return name


def _decode_bf16_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
    bits = u16.astype(np.uint32) << 16
    return bits.view("<f4").copy()


def _read_single_safetensors(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray], str]:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    hlen = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    meta = header.pop("__metadata__", {}) or {}
    base = 8 + hlen
    tensors: dict[str, np.ndarray] = {}
    for k, info in header.items():
        s, e = info["data_offsets"]
        dt = info["dtype"]
        shape = tuple(info["shape"])
        buf = raw[base + s : base + e]
        if dt == "BF16":
            arr = _decode_bf16_to_f32(buf, shape)
        elif dt == "F32":
            arr = np.frombuffer(buf, dtype="<f4").reshape(shape).copy()
        elif dt == "F16":
            arr = np.frombuffer(buf, dtype="<f2").reshape(shape).astype("<f4")
        else:
            raise ValueError(f"unsupported dtype {dt} for DoRA delta tensor {k} in {path}")
        tensors[k] = arr
    return meta, tensors, sha


class DoraDeltaFolder:
    """Exact FP32 dense-linear folder for DoRA / LoRA delta sidecars (Brief 10).

    - Supports both pure additive low-rank `(lora_A, lora_B)` and full DoRA
      `(lora_A, lora_B, lora_magnitude_vector / dora_scale / weight_m_wdecomp)`.
    - Strictly refuses any tensor targeting NVFP4 routed experts (`mlp.experts.*`).
    - Folds in FP32 and rounds ONCE back to BF16 (zero double-rounding, zero expert touch).
    """

    def __init__(self, path: Path, expected_base_sha: str | None = None):
        self.path = path
        meta, tensors, self.sha256 = _read_single_safetensors(path)
        self.base_model_sha: str | None = (meta.get("base_model_sha") or "").strip() or None
        if expected_base_sha and self.base_model_sha and expected_base_sha != self.base_model_sha:
            raise ValueError(
                f"DoRA delta base_model_sha mismatch: sidecar expects {self.base_model_sha!r}, "
                f"bundle specifies {expected_base_sha!r}"
            )
        global_scale = float(meta["scale"]) if "scale" in meta else (float(meta["lora_scale"]) if "lora_scale" in meta else None)
        global_alpha = float(meta["lora_alpha"]) if "lora_alpha" in meta else (float(meta["alpha"]) if "alpha" in meta else None)

        entries: dict[str, dict[str, object]] = {}
        for name, arr in tensors.items():
            norm = _strip_dora_prefix(name)
            if ".mlp.experts." in norm or "experts.gate_up" in norm or "experts.down" in norm:
                raise ValueError(
                    f"DoRA delta {path} touches NVFP4 routed experts ({name!r}); Brief 10 strictly forbids touching routed experts"
                )
            matched = False
            for suf, field in (
                (".lora_A.weight", "a"),
                (".lora_a.weight", "a"),
                (".lora_A", "a"),
                (".lora_a", "a"),
                (".lora_B.weight", "b"),
                (".lora_b.weight", "b"),
                (".lora_B", "b"),
                (".lora_b", "b"),
                (".lora_magnitude_vector", "m"),
                (".dora_scale", "m"),
                (".dora_mag", "m"),
                (".weight_m_wdecomp", "m"),
                (".scale", "scale"),
                (".lora_scale", "scale"),
            ):
                if norm.endswith(suf):
                    mod = norm[: -len(suf)]
                    entries.setdefault(mod, {})[field] = arr
                    matched = True
                    break
            if not matched:
                raise ValueError(f"unexpected tensor {name!r} in DoRA delta {path}")

        if not entries:
            raise ValueError(f"DoRA delta {path} contains no adapter modules")

        self.modules: dict[str, tuple[np.ndarray, np.ndarray, float, np.ndarray | None]] = {}
        for mod, e in entries.items():
            if "a" not in e or "b" not in e:
                raise ValueError(f"DoRA module {mod!r} missing lora_A or lora_B")
            a = e["a"]
            b = e["b"]
            assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
                raise ValueError(f"DoRA module {mod!r} rank mismatch: A={a.shape}, B={b.shape}")
            rank = a.shape[0]
            if "scale" in e:
                sc_arr = e["scale"]
                assert isinstance(sc_arr, np.ndarray)
                scale = float(sc_arr.reshape(-1)[0])
            elif global_scale is not None:
                scale = global_scale
            elif global_alpha is not None:
                scale = global_alpha / float(rank)
            else:
                scale = 1.0
            mag = e.get("m")
            if mag is not None:
                assert isinstance(mag, np.ndarray)
                mag = mag.reshape(-1).astype("<f4")
                if mag.shape[0] != b.shape[0]:
                    raise ValueError(f"DoRA magnitude shape {mag.shape} != out_dim {b.shape[0]} for {mod!r}")
            self.modules[mod] = (a, b, scale, mag)
        self.consumed: set[str] = set()

    def fold_matrix_f32(self, w0: np.ndarray, mod_key: str) -> np.ndarray:
        entry = self.modules.get(mod_key)
        if entry is None:
            return w0
        a, b, scale, mag = entry
        if w0.shape != (b.shape[0], a.shape[1]):
            raise ValueError(f"DoRA fold shape mismatch for {mod_key!r}: W0={w0.shape}, delta=({b.shape[0]}, {a.shape[1]})")
        self.consumed.add(mod_key)
        if scale == 0.0 and mag is None:
            return w0
        v = w0.astype("<f4", copy=True)
        if scale != 0.0:
            v += np.float32(scale) * (b @ a)
        if mag is not None:
            norms = np.linalg.norm(v, axis=1, keepdims=True)
            norms = np.maximum(norms, np.float32(1e-12))
            v = (mag[:, None] / norms) * v
        return v

    def has_any_for(self, dst: str, src_names: tuple[str, ...]) -> bool:
        if dst in self.modules:
            return True
        for s in src_names:
            mod = _strip_dora_prefix(s)
            if mod.endswith(".weight"):
                mod = mod[: -len(".weight")]
            if mod in self.modules:
                return True
        return False

    def verify_all_consumed(self):
        unconsumed = sorted(set(self.modules.keys()) - self.consumed)
        if unconsumed:
            raise ValueError(f"DoRA delta {self.path} had {len(unconsumed)} unconsumed modules (first 5: {unconsumed[:5]})")


def emit_dense_linear(
    writer: RawShardWriter,
    ckpt: SafetensorsReader,
    dst: str,
    src_names: tuple[str, ...],
    dora: DoraDeltaFolder | None = None,
):
    if dora is not None and dora.has_any_for(dst, src_names):
        parts = []
        for s in src_names:
            w = ckpt.floats(s)
            mod = _strip_dora_prefix(s)
            if mod.endswith(".weight"):
                mod = mod[: -len(".weight")]
            w = dora.fold_matrix_f32(w, mod)
            parts.append(w)
        fused = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        fused = dora.fold_matrix_f32(fused, dst)
        writer.add(dst + ".weight", "BF16", fused.shape, bf16_bytes(fused))
        return

    if len(src_names) == 1:
        buf, dtype, shape = ckpt.raw_bytes(src_names[0])
        if dtype == "BF16":
            writer.add(dst + ".weight", "BF16", shape, buf)
        elif dtype == "F32":
            writer.add(dst + ".weight", "BF16", shape, bf16_bytes(np.frombuffer(buf, dtype="<f4").reshape(shape)))
        else:
            raise ValueError(f"unexpected dtype {dtype} for dense linear {src_names[0]}")
    else:
        arrs = []
        dtypes = []
        for s in src_names:
            a, d = ckpt.array(s)
            arrs.append(a)
            dtypes.append(d)
        if all(d == "BF16" for d in dtypes):
            cat = np.ascontiguousarray(np.concatenate(arrs, axis=0))
            writer.add(dst + ".weight", "BF16", cat.shape, cat.tobytes())
        else:
            cat = np.concatenate([ckpt.floats(s) for s in src_names], axis=0)
            writer.add(dst + ".weight", "BF16", cat.shape, bf16_bytes(cat))


def emit_f32_tensor(writer: RawShardWriter, ckpt: SafetensorsReader, dst: str, src: str, squeeze_conv=False):
    arr = ckpt.floats(src)
    if squeeze_conv and arr.ndim == 3:
        arr = arr.squeeze(1)
    arr = np.ascontiguousarray(arr, dtype="<f4")
    writer.add(dst, "F32", arr.shape, arr.tobytes())


def emit_mixer(writer: RawShardWriter, ckpt: SafetensorsReader, dst: str, src: str, inject: bool):
    emit_f32_tensor(writer, ckpt, dst + ".norm.weight", src + ".hc_norm.weight")
    down_srcs = (src + ".input_mix_weight_down.weight",)
    if inject:
        down_srcs += (src + ".block_inject_weight.weight",)
    emit_dense_linear(writer, ckpt, dst + (".down_inject" if inject else ".down"), down_srcs)
    emit_dense_linear(writer, ckpt, dst + ".up", (src + ".input_mix_weight_up.weight",))


def emit_nvfp4_experts(writer: RawShardWriter, ckpt: SafetensorsReader, dst_prefix: str, src_prefix: str, n_experts: int, d: int, inter: int):
    # Pack unpacked per-expert ModelOpt NVFP4 weights into fused zinfer expert stacks with ZERO rescaling loss.
    gu_q = np.empty((n_experts, 2 * inter, d // 2), dtype=np.uint8)
    gu_s = np.empty((n_experts, 2 * inter, d // 16), dtype=np.uint8)
    gu_s2 = np.empty((n_experts, 2), dtype="<f4")

    dn_q = np.empty((n_experts, d, inter // 2), dtype=np.uint8)
    dn_s = np.empty((n_experts, d, inter // 16), dtype=np.uint8)
    dn_s2 = np.empty((n_experts,), dtype="<f4")

    for e in range(n_experts):
        ep = f"{src_prefix}.mlp.experts.{e}"
        gw, gdt, gsh = ckpt.raw_bytes(f"{ep}.gate_proj.weight")
        gs, gsdt, gssh = ckpt.raw_bytes(f"{ep}.gate_proj.weight_scale")
        gs2, gs2dt, _ = ckpt.raw_bytes(f"{ep}.gate_proj.weight_scale_2")
        uw, udt, ush = ckpt.raw_bytes(f"{ep}.up_proj.weight")
        us, usdt, ussh = ckpt.raw_bytes(f"{ep}.up_proj.weight_scale")
        us2, us2dt, _ = ckpt.raw_bytes(f"{ep}.up_proj.weight_scale_2")
        dw, ddt, dsh = ckpt.raw_bytes(f"{ep}.down_proj.weight")
        ds, dsdt, dssh = ckpt.raw_bytes(f"{ep}.down_proj.weight_scale")
        ds2, ds2dt, _ = ckpt.raw_bytes(f"{ep}.down_proj.weight_scale_2")

        assert (gdt, gsdt, gs2dt) == ("U8", "F8_E4M3", "F32"), f"{ep}.gate_proj unexpected dtypes"
        assert (udt, usdt, us2dt) == ("U8", "F8_E4M3", "F32"), f"{ep}.up_proj unexpected dtypes"
        assert (ddt, dsdt, ds2dt) == ("U8", "F8_E4M3", "F32"), f"{ep}.down_proj unexpected dtypes"
        assert gsh == (inter, d // 2) and ush == (inter, d // 2) and dsh == (d, inter // 2)
        assert gssh == (inter, d // 16) and ussh == (inter, d // 16) and dssh == (d, inter // 16)

        gu_q[e, :inter, :] = np.frombuffer(gw, dtype=np.uint8).reshape(inter, d // 2)
        gu_q[e, inter:, :] = np.frombuffer(uw, dtype=np.uint8).reshape(inter, d // 2)
        gu_s[e, :inter, :] = np.frombuffer(gs, dtype=np.uint8).reshape(inter, d // 16)
        gu_s[e, inter:, :] = np.frombuffer(us, dtype=np.uint8).reshape(inter, d // 16)
        gu_s2[e, 0] = struct.unpack("<f", gs2)[0]
        gu_s2[e, 1] = struct.unpack("<f", us2)[0]

        dn_q[e, :, :] = np.frombuffer(dw, dtype=np.uint8).reshape(d, inter // 2)
        dn_s[e, :, :] = np.frombuffer(ds, dtype=np.uint8).reshape(d, inter // 16)
        dn_s2[e] = struct.unpack("<f", ds2)[0]

    writer.add(f"{dst_prefix}.mlp.experts.gate_up.qweight", "U8", gu_q.shape, memoryview(gu_q).cast("B"))
    writer.add(f"{dst_prefix}.mlp.experts.gate_up.scales", "F8_E4M3", gu_s.shape, memoryview(gu_s).cast("B"))
    writer.add(f"{dst_prefix}.mlp.experts.gate_up.scale2", "F32", gu_s2.shape, memoryview(gu_s2).cast("B"))
    writer.add(f"{dst_prefix}.mlp.experts.down.qweight", "U8", dn_q.shape, memoryview(dn_q).cast("B"))
    writer.add(f"{dst_prefix}.mlp.experts.down.scales", "F8_E4M3", dn_s.shape, memoryview(dn_s).cast("B"))
    writer.add(f"{dst_prefix}.mlp.experts.down.scale2", "F32", dn_s2.shape, memoryview(dn_s2).cast("B"))


def emit_layer(
    writer: RawShardWriter,
    ckpt: SafetensorsReader,
    dst: str,
    src: str,
    kind: str,
    a: dict,
    ple: bool,
    fused_bf16_experts: bool,
    dora: DoraDeltaFolder | None = None,
):
    emit_mixer(writer, ckpt, f"{dst}.attn_hc", f"{src}.attn_hyper_connection", True)
    emit_mixer(writer, ckpt, f"{dst}.mlp_hc", f"{src}.mlp_hyper_connection", True)

    emit_dense_linear(writer, ckpt, f"{dst}.mlp.router", (f"{src}.mlp.gate.weight",))
    if fused_bf16_experts:
        emit_dense_linear(writer, ckpt, f"{dst}.mlp.experts.gate_up", (f"{src}.mlp.experts.gate_up_proj",))
        emit_dense_linear(writer, ckpt, f"{dst}.mlp.experts.down", (f"{src}.mlp.experts.down_proj",))
    else:
        # Brief 10 hard invariant: NVFP4 routed experts are NEVER dequantized or touched by DoRA folding.
        emit_nvfp4_experts(writer, ckpt, dst, src, a["num_experts"], a["hidden_size"], a["moe_intermediate"])
    emit_dense_linear(writer, ckpt, f"{dst}.mlp.shared.gate_up", (f"{src}.mlp.shared_expert.gate_proj.weight", f"{src}.mlp.shared_expert.up_proj.weight"), dora=dora)
    emit_dense_linear(writer, ckpt, f"{dst}.mlp.shared.down", (f"{src}.mlp.shared_expert.down_proj.weight",), dora=dora)
    emit_dense_linear(writer, ckpt, f"{dst}.mlp.shared_gate", (f"{src}.mlp.shared_expert_gate.weight",))

    if kind == "linear_attention":
        emit_dense_linear(writer, ckpt, f"{dst}.linear_attn.in_qkvz", (f"{src}.linear_attn.in_proj_qkv.weight", f"{src}.linear_attn.in_proj_z.weight"), dora=dora)
        emit_dense_linear(writer, ckpt, f"{dst}.linear_attn.in_ba", (f"{src}.linear_attn.in_proj_b.weight", f"{src}.linear_attn.in_proj_a.weight"))
        emit_dense_linear(writer, ckpt, f"{dst}.linear_attn.out_proj", (f"{src}.linear_attn.out_proj.weight",), dora=dora)
        emit_f32_tensor(writer, ckpt, f"{dst}.linear_attn.conv1d.weight", f"{src}.linear_attn.conv1d.weight", squeeze_conv=True)
        emit_f32_tensor(writer, ckpt, f"{dst}.linear_attn.A_log.weight", f"{src}.linear_attn.A_log")
        emit_f32_tensor(writer, ckpt, f"{dst}.linear_attn.dt_bias.weight", f"{src}.linear_attn.dt_bias")
        emit_f32_tensor(writer, ckpt, f"{dst}.linear_attn.norm.weight", f"{src}.linear_attn.norm.weight")
    elif kind == "full_attention":
        emit_dense_linear(writer, ckpt, f"{dst}.self_attn.q_proj", (f"{src}.self_attn.q_proj.weight",), dora=dora)
        emit_dense_linear(writer, ckpt, f"{dst}.self_attn.kv_proj", (f"{src}.self_attn.k_proj.weight", f"{src}.self_attn.v_proj.weight"), dora=dora)
        emit_dense_linear(writer, ckpt, f"{dst}.self_attn.o_proj", (f"{src}.self_attn.o_proj.weight",), dora=dora)
        emit_dense_linear(writer, ckpt, f"{dst}.self_attn.indexer.qk_proj", (f"{src}.self_attn.indexer.index_qk_proj.weight",))
        for n in ("q", "k"):
            emit_f32_tensor(writer, ckpt, f"{dst}.self_attn.{n}_norm.weight", f"{src}.self_attn.{n}_norm.weight")
            emit_f32_tensor(writer, ckpt, f"{dst}.self_attn.indexer.{n}_norm.weight", f"{src}.self_attn.indexer.{n}_layernorm.weight")
    else:
        raise ValueError(f"unsupported layer kind {kind}")

    if ple:
        emit_dense_linear(writer, ckpt, f"{dst}.ple.key_proj", (f"{src}.ple.key_proj.weight",))
        emit_dense_linear(writer, ckpt, f"{dst}.ple.value_proj", (f"{src}.ple.value_proj.weight",))
        for n in ("norm_key", "norm_query", "norm_conv"):
            emit_f32_tensor(writer, ckpt, f"{dst}.ple.{n}.weight", f"{src}.ple.{n}.weight")
        emit_f32_tensor(writer, ckpt, f"{dst}.ple.conv1d.weight", f"{src}.ple.conv1d.weight", squeeze_conv=True)


def export_fp8_engram(ckpt: SafetensorsReader, a: dict, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    prefix, shards = engram_names(ckpt, a["ple_layer"])
    ws_key = prefix + "ngram_embedding.weight_scale"
    ws_raw, ws_dt, _ = ckpt.raw_bytes(ws_key)
    assert ws_dt == "F32", f"expected F32 PLE weight_scale, got {ws_dt}"
    weight_scale = struct.unpack("<f", ws_raw[:4])[0]

    entries = []
    for i, key in enumerate(shards):
        raw, dt, shape = ckpt.raw_bytes(key)
        assert dt == "F8_E4M3", f"expected F8_E4M3 PLE shard {key}, got {dt}"
        fname = f"shard_{i:03d}.safetensors"
        write_safetensors_raw(dest / fname, [("q", "F8_E4M3", shape, raw)])
        entries.append({"file": fname, "rows": shape[0]})
    write_json(
        dest / "ple_meta.json",
        {
            "rows": a["ple"]["rows"],
            "head_dim": a["ple"]["head_dim"],
            "dtype": "f8_e4m3",
            "weight_scale": weight_scale,
            "shards": entries,
        },
    )


def reuse_engram(source: Path, a: dict, dest: Path):
    source = source.resolve(strict=True)
    if not (source / "ple_meta.json").is_file() and (source / "ple_engram").is_dir():
        source = (source / "ple_engram").resolve(strict=True)
    meta = read_json(source / "ple_meta.json")
    if (meta["rows"], meta["head_dim"]) != (a["ple"]["rows"], a["ple"]["head_dim"]):
        raise ValueError("reused PLE engram geometry differs from checkpoint")
    dest.symlink_to(source, target_is_directory=True)


def export_vision_sidecar(ckpt: SafetensorsReader, dest: Path) -> Path | None:
    """Export model.visual.* BF16 ViT weights to standalone zinfer vision.safetensors (exact parity)."""
    vis_prefix = "model.visual."
    vis_keys = sorted(k for k in ckpt.index if k.startswith(vis_prefix))
    if not vis_keys:
        return None
    tensors: list[tuple[str, str, tuple[int, ...], bytes | memoryview]] = []
    for k in vis_keys:
        out_name = k[len(vis_prefix):]
        # Match zinfer/src/model/vision.rs & existing vision.safetensors schema:
        # biases and LayerNorm weights are stored as lossless F32, matrix weights stay verbatim BF16.
        if out_name.endswith(".bias") or ".norm" in out_name:
            arr_f32 = np.ascontiguousarray(ckpt.floats(k), dtype="<f4")
            tensors.append((out_name, "F32", arr_f32.shape, memoryview(arr_f32).cast("B")))
        else:
            raw, dt, shape = ckpt.raw_bytes(k)
            if dt not in ("BF16", "F32"):
                raise ValueError(f"unexpected vision tensor dtype {dt} for {k}")
            tensors.append((out_name, dt, shape, raw))
    out_path = dest / "vision.safetensors"
    write_safetensors_raw(out_path, tensors)
    return out_path


def export(args):
    t0 = time.time()
    ckpt = SafetensorsReader(args.checkpoint)
    try:
        dest = args.output
        dest.mkdir(parents=True, exist_ok=True)
        if args.vision_only:
            vpath = export_vision_sidecar(ckpt, dest)
            if vpath is None:
                raise ValueError(f"checkpoint {args.checkpoint} contains no model.visual.* tensors")
            meta_path = dest / "zinfer_meta.json"
            if meta_path.is_file():
                meta = read_json(meta_path)
                meta.setdefault("sidecars", {})["vision"] = "vision.safetensors"
                write_json(meta_path, meta)
            print(
                f"[{time.time() - t0:6.1f}s] Exported vision sidecar ({vpath.stat().st_size / 1024**2:.1f} MiB) -> {vpath}",
                flush=True,
            )
            return

        a = build_architecture(ckpt)
        if any((dest / n).exists() for n in ("zinfer_meta.json", "zenfer_meta.json")):
            raise FileExistsError(f"bundle already exists in {dest}")

        dora: DoraDeltaFolder | None = None
        if args.dora_delta is not None:
            dora = DoraDeltaFolder(args.dora_delta, expected_base_sha=args.base_model_sha)
            print(
                f"[{time.time() - t0:6.1f}s] loaded DoRA delta sidecar ({len(dora.modules)} modules, sha256={dora.sha256[:12]}) -> exact FP32 dense fold",
                flush=True,
            )

        writer = RawShardWriter(dest, int(args.shard_gb * 1024**3))
        emit_dense_linear(writer, ckpt, "embed_tokens", (PREFIX + "embed_tokens.weight",))
        emit_dense_linear(writer, ckpt, "lm_head", ("lm_head.weight",))
        emit_mixer(writer, ckpt, "hc_head", PREFIX + "hyper_connection_mixer", False)

        for i, kind in enumerate(a["layer_types"]):
            fused = ckpt.has(f"{PREFIX}layers.{i}.mlp.experts.gate_up_proj")
            emit_layer(
                writer,
                ckpt,
                f"layers.{i}",
                f"{PREFIX}layers.{i}",
                kind,
                a,
                i == a["ple_layer"],
                fused_bf16_experts=fused,
                dora=dora,
            )
            if (i + 1) % 8 == 0 or i + 1 == len(a["layer_types"]):
                print(f"[{time.time() - t0:6.1f}s] exported trunk layer {i + 1}/{len(a['layer_types'])}", flush=True)

        if dora is not None:
            dora.verify_all_consumed()
            print(f"[{time.time() - t0:6.1f}s] folded all {len(dora.consumed)} DoRA dense modules in FP32 (0 routed experts touched)", flush=True)

        if a["mtp_layers"]:
            for n in ("fc_embedding", "fc_hidden"):
                emit_dense_linear(writer, ckpt, f"mtp.{n}", (f"mtp.{n}.weight",))
            for n in ("pre_fc_norm_embedding", "pre_fc_norm_hidden"):
                emit_f32_tensor(writer, ckpt, f"mtp.{n}.weight", f"mtp.{n}.weight")
            emit_mixer(writer, ckpt, "mtp.hc_head", "mtp.hyper_connection_mixer", False)
            mtp_fused = ckpt.has("mtp.layers.0.mlp.experts.gate_up_proj")
            emit_layer(writer, ckpt, "mtp.layer", "mtp.layers.0", "full_attention", a, False, fused_bf16_experts=mtp_fused)
            print(f"[{time.time() - t0:6.1f}s] exported MTP layer (fused_bf16={mtp_fused})", flush=True)

        files = writer.finish()

        sidecars = {}
        if a["ple"]:
            if args.reuse_engram is not None:
                reuse_engram(args.reuse_engram, a, dest / "ple_engram")
            else:
                print(f"[{time.time() - t0:6.1f}s] exporting native FP8 E4M3 PLE engram ({a['ple']['shards']} shards)...", flush=True)
                export_fp8_engram(ckpt, a, dest / "ple_engram")
            sidecars["ple_engram"] = "ple_engram"

        if args.export_vision:
            vpath = export_vision_sidecar(ckpt, dest)
            if vpath is not None:
                sidecars["vision"] = "vision.safetensors"
                print(
                    f"[{time.time() - t0:6.1f}s] exported vision sidecar ({vpath.stat().st_size / 1024**2:.1f} MiB) -> {vpath}",
                    flush=True,
                )

        tokenizer = args.tokenizer or (ckpt.root / "tokenizer-compat")
        if not tokenizer.is_dir() and args.tokenizer is None:
            tokenizer = ckpt.root
        if (tokenizer / "tokenizer.json").is_file():
            target = dest / "tokenizer"
            target.mkdir(exist_ok=True)
            for path in tokenizer.iterdir():
                if path.is_file() and path.suffix in (".json", ".jinja", ".txt", ".model") and path.name not in ("config.json", "model.safetensors.index.json", "loop_config.json"):
                    shutil.copy2(path, target / path.name)
            sidecars["tokenizer"] = "tokenizer/tokenizer.json"

        for cfg_name in ("config.json", "generation_config.json", "hf_quant_config.json"):
            src_cfg = ckpt.root / cfg_name
            if src_cfg.is_file():
                shutil.copy2(src_cfg, dest / cfg_name)

        # Preserve official upstream HF config & generation_config defaults verbatim.
        gen_defaults = {"default_max_tokens": 131072, "max_output_tokens": 262144}
        tc = ckpt.config.get("text_config", ckpt.config)
        if isinstance(tc.get("max_position_embeddings"), int) and tc["max_position_embeddings"] > 0:
            gen_defaults["max_position_embeddings"] = tc["max_position_embeddings"]
        gc_path = ckpt.root / "generation_config.json"
        if gc_path.is_file():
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

        meta_obj = {
            "format": "zinfer-bundle",
            "version": 1,
            "model_name": args.model_name or ckpt.root.name,
            "arch": a,
            "quant": {"recipe": "nvfp4", "group_size": 16},
            "weights": files,
            "sidecars": sidecars,
            "generation_defaults": gen_defaults,
            "dora_folded": bool(dora is not None),
        }
        base_sha = args.base_model_sha or (dora.base_model_sha if dora is not None else None)
        if base_sha:
            meta_obj["base_model_sha"] = base_sha
        if dora is not None:
            meta_obj["dora_delta_sha"] = dora.sha256

        write_json(dest / "zinfer_meta.json", meta_obj)
        print(f"[{time.time() - t0:6.1f}s] Exported native NVFP4 zinfer bundle ({len(files)} shards) -> {dest}", flush=True)
    finally:
        ckpt.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path, help="HF ModelOpt NVFP4 checkpoint directory")
    p.add_argument("output", type=Path, help="Destination zinfer NVFP4 bundle directory")
    p.add_argument("--shard-gb", type=float, default=4.5, help="Max weight shard size in GiB")
    p.add_argument("--reuse-engram", type=Path, help="Optional existing ple_engram dir to symlink")
    p.add_argument("--tokenizer", type=Path, help="Optional tokenizer directory override")
    p.add_argument("--model-name", type=str, help="Override bundle model_name")
    p.add_argument(
        "--dora-delta",
        type=Path,
        help="Optional BF16 DoRA/LoRA delta .safetensors to fold in FP32 into the 250 dense linears only (0 routed expert touch)",
    )
    p.add_argument(
        "--base-model-sha",
        type=str,
        help="Optional base checkpoint SHA pinned into zinfer_meta.json and verified against --dora-delta metadata",
    )
    p.add_argument(
        "--export-vision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export model.visual.* to vision.safetensors alongside the bundle (default: true)",
    )
    p.add_argument(
        "--vision-only",
        action="store_true",
        help="Export only vision.safetensors into an existing bundle directory and update zinfer_meta.json",
    )
    export(p.parse_args())


if __name__ == "__main__":
    main()
