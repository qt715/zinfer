#!/usr/bin/env python3
"""Brief 12 #4 — KV-Surgeon (arXiv:2610.25933) offline pinned-prefix KV compaction CLI.

Compacts captured QSA layer K/V caches (`[N, Hkv, D]`) against representative reference queries
(`Q_ref [M, Hkv, D]`) into a `zinfer`-loadable `.safetensors` sidecar (`--kv-surgeon-sidecar`)
with closed-form softmax log-mass bias (`log_beta`) and compensated values (`v_comp`).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


KV_SURGEON_FORMAT = "zinfer_kv_surgeon_v1"


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even FP32 -> BF16 raw little-endian bytes (matches Rust `half::bf16`)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    # Round-to-nearest-even on the low 16 bits
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    bf16_u16 = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    return bf16_u16.tobytes()


def compact_qsa_layer_np(
    keys: np.ndarray,
    values: np.ndarray,
    q_ref: np.ndarray,
    target_kept_tokens: int,
    min_sink_tokens: int = 4,
    mass_eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compact one QSA layer `[N, Hkv, D]` -> `(kept_pos[K], k_kept[K,H,D], v_comp[K,H,D], log_beta[K,H])`."""
    keys = np.asarray(keys, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    q_ref = np.asarray(q_ref, dtype=np.float32)
    orig_n, n_kv_heads, head_dim = keys.shape
    assert values.shape == (orig_n, n_kv_heads, head_dim)
    assert q_ref.ndim == 3 and q_ref.shape[1:] == (n_kv_heads, head_dim)

    keep_k = max(1, min(int(target_kept_tokens), orig_n))
    sink_k = min(int(min_sink_tokens), keep_k)
    inv_sqrt_d = 1.0 / math.sqrt(head_dim)

    # Attention mass w[t, h] averaged across reference queries
    # logits: [M, Hkv, N]
    logits = np.einsum("mhd,nhd->mhn", q_ref, keys) * inv_sqrt_d
    logits -= logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits.astype(np.float64))
    probs /= probs.sum(axis=-1, keepdims=True)
    mass = np.maximum(probs.mean(axis=0).T, mass_eps)  # [N, Hkv]

    v_norm2 = np.sum(values.astype(np.float64) ** 2, axis=-1)  # [N, Hkv]
    token_scores = np.sum((mass ** 2) * (v_norm2 + 1e-6), axis=-1)  # [N]

    kept_mask = np.zeros(orig_n, dtype=bool)
    kept_mask[:sink_k] = True
    rem_k = keep_k - sink_k
    if rem_k > 0:
        cand_idx = np.arange(sink_k, orig_n)
        order = np.argsort(-token_scores[cand_idx], kind="stable")
        kept_mask[cand_idx[order[:rem_k]]] = True

    kept_positions = np.nonzero(kept_mask)[0].astype(np.uint32)
    k_kept = keys[kept_positions].copy()  # [K, Hkv, D]
    orig_kept_mass = mass[kept_positions].copy()  # [K, Hkv]
    acc_mass = orig_kept_mass.copy()
    acc_v = orig_kept_mass[:, :, None] * values[kept_positions].astype(np.float64)

    # Absorb removed tokens into highest-cosine kept key per head
    pruned_positions = np.nonzero(~kept_mask)[0]
    if pruned_positions.size > 0:
        for h in range(n_kv_heads):
            kk = k_kept[:, h, :]  # [K, D]
            kk_norm = np.maximum(np.linalg.norm(kk, axis=-1, keepdims=True), 1e-6)
            kk_unit = kk / kk_norm
            kr = keys[pruned_positions, h, :]  # [R, D]
            kr_norm = np.maximum(np.linalg.norm(kr, axis=-1, keepdims=True), 1e-6)
            cos = (kr / kr_norm) @ kk_unit.T  # [R, K]
            best_j = np.argmax(cos, axis=-1)  # [R]
            for r_local, j in enumerate(best_j):
                t = int(pruned_positions[r_local])
                w_rem = float(mass[t, h])
                acc_mass[j, h] += w_rem
                acc_v[j, h, :] += w_rem * values[t, h, :].astype(np.float64)

    log_beta = np.log(np.maximum(acc_mass, mass_eps) / np.maximum(orig_kept_mass, mass_eps)).astype(np.float32)
    v_comp = (acc_v / np.maximum(acc_mass[:, :, None], mass_eps)).astype(np.float32)
    return kept_positions, k_kept, v_comp, log_beta


def write_kv_surgeon_safetensors(
    out_path: Path,
    layers: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    orig_tokens: int,
    prefix_token_hash: int,
    base_model_sha: str = "",
) -> None:
    """Write a `zinfer_kv_surgeon_v1` `.safetensors` sidecar directly loadable by Rust `KvSurgeonSidecar`."""
    assert len(layers) >= 1
    compacted_tokens, n_kv_heads, head_dim = layers[0][1].shape
    header: Dict[str, object] = {
        "__metadata__": {
            "format": KV_SURGEON_FORMAT,
            "base_model_sha": base_model_sha,
            "prefix_token_hash": str(int(prefix_token_hash)),
            "orig_tokens": str(int(orig_tokens)),
            "compacted_tokens": str(int(compacted_tokens)),
            "num_qsa_layers": str(len(layers)),
            "n_kv_heads": str(int(n_kv_heads)),
            "head_dim": str(int(head_dim)),
        }
    }
    chunks: List[bytes] = []
    offset = 0

    def add_tensor(name: str, dtype: str, shape: List[int], raw: bytes) -> None:
        nonlocal offset
        start = offset
        end = start + len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}
        chunks.append(raw)
        offset = end

    for l, (kept_pos, k_kept, v_comp, log_beta) in enumerate(layers):
        add_tensor(f"layers.{l}.kept_positions", "U32", [compacted_tokens], np.ascontiguousarray(kept_pos, dtype="<u4").tobytes())
        add_tensor(f"layers.{l}.k", "BF16", [compacted_tokens, n_kv_heads, head_dim], _f32_to_bf16_bytes(k_kept))
        add_tensor(f"layers.{l}.v_comp", "BF16", [compacted_tokens, n_kv_heads, head_dim], _f32_to_bf16_bytes(v_comp))
        add_tensor(f"layers.{l}.log_beta", "F32", [compacted_tokens, n_kv_heads], np.ascontiguousarray(log_beta, dtype="<f4").tobytes())

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def main() -> None:
    ap = argparse.ArgumentParser(description="KV-Surgeon offline pinned-prefix KV compaction tool.")
    ap.add_argument("--input-npz", type=Path, required=True, help="Input .npz containing k_l{i}, v_l{i}, q_l{i} arrays")
    ap.add_argument("--output", type=Path, required=True, help="Output .safetensors KV-Surgeon sidecar path")
    ap.add_argument("--target-tokens", type=int, required=True, help="Compacted KV slots per QSA layer")
    ap.add_argument("--min-sinks", type=int, default=4, help="Initial attention sink tokens preserved verbatim")
    ap.add_argument("--prefix-hash", type=int, default=0, help="u64 hash of pinned prefix token IDs")
    ap.add_argument("--base-sha", type=str, default="", help="Optional base model SHA for sidecar validation")
    args = ap.parse_args()

    data = np.load(args.input_npz)
    num_layers = 0
    while f"k_l{num_layers}" in data:
        num_layers += 1
    if num_layers == 0:
        raise SystemExit("No k_l0.. arrays found in input .npz")

    orig_tokens = int(data["k_l0"].shape[0])
    compacted = []
    for l in range(num_layers):
        compacted.append(
            compact_qsa_layer_np(
                data[f"k_l{l}"],
                data[f"v_l{l}"],
                data[f"q_l{l}"],
                target_kept_tokens=args.target_tokens,
                min_sink_tokens=args.min_sinks,
            )
        )
    write_kv_surgeon_safetensors(
        args.output,
        compacted,
        orig_tokens=orig_tokens,
        prefix_token_hash=args.prefix_hash,
        base_model_sha=args.base_sha,
    )
    print(
        f"[kv_surgeon] compacted {num_layers} QSA layers: {orig_tokens} -> {args.target_tokens} tokens "
        f"({orig_tokens / max(1, args.target_tokens):.1f}x) -> {args.output}"
    )


if __name__ == "__main__":
    main()
