"""Unit tests for KV-Surgeon offline compaction tool (`tools/kv_surgeon_compact.py`)."""

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from zinfer.tools.kv_surgeon_compact import (
    KV_SURGEON_FORMAT,
    compact_qsa_layer_np,
    write_kv_surgeon_safetensors,
)


def _eval_attn_mse(q: np.ndarray, k_full: np.ndarray, v_full: np.ndarray, k_c: np.ndarray, v_c: np.ndarray, log_beta: np.ndarray | None) -> float:
    d = q.shape[-1]
    inv = 1.0 / math.sqrt(d)
    lf = np.einsum("mhd,nhd->mhn", q, k_full) * inv
    lf -= lf.max(axis=-1, keepdims=True)
    pf = np.exp(lf)
    pf /= pf.sum(axis=-1, keepdims=True)
    o_full = np.einsum("mhn,nhd->mhd", pf, v_full)

    lc = np.einsum("mhd,khd->mhk", q, k_c) * inv
    if log_beta is not None:
        lc = lc + log_beta.T[None, :, :]
    lc -= lc.max(axis=-1, keepdims=True)
    pc = np.exp(lc)
    pc /= pc.sum(axis=-1, keepdims=True)
    o_comp = np.einsum("mhk,khd->mhd", pc, v_c)
    return float(np.mean((o_full - o_comp) ** 2))


class TestKvSurgeon(unittest.TestCase):
    def test_compensation_beats_naive_eviction_at_10x_and_writes_valid_safetensors(self) -> None:
        rng = np.random.default_rng(2026)
        orig_n, hkv, d, n_q = 160, 2, 32, 12
        # Clustered keys + diverse values (realistic pinned system/docs KV manifold)
        centers = rng.normal(0.0, 1.0, size=(8, hkv, d)).astype(np.float32)
        assign = np.arange(orig_n) % 8
        keys = centers[assign] + rng.normal(0.0, 0.08, size=(orig_n, hkv, d)).astype(np.float32)
        values = rng.normal(0.0, 1.0, size=(orig_n, hkv, d)).astype(np.float32)
        q_ref = rng.normal(0.0, 0.7, size=(n_q, hkv, d)).astype(np.float32)

        kept_pos, k_kept, v_comp, log_beta = compact_qsa_layer_np(
            keys, values, q_ref, target_kept_tokens=16, min_sink_tokens=4
        )
        self.assertEqual(kept_pos.shape, (16,))
        self.assertTrue(np.all(kept_pos[:4] == np.array([0, 1, 2, 3], dtype=np.uint32)))
        self.assertTrue(np.all(np.isfinite(v_comp)))
        self.assertTrue(np.all(np.isfinite(log_beta)))
        self.assertTrue(np.all(log_beta >= -1e-6))

        mse_naive = _eval_attn_mse(q_ref, keys, values, k_kept, values[kept_pos], None)
        mse_surgeon = _eval_attn_mse(q_ref, keys, values, k_kept, v_comp, log_beta)
        self.assertLess(mse_surgeon, mse_naive * 0.5, f"expected >=2x MSE cut: surgeon={mse_surgeon} naive={mse_naive}")

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pinned_omp.safetensors"
            write_kv_surgeon_safetensors(
                out,
                [(kept_pos, k_kept, v_comp, log_beta)],
                orig_tokens=orig_n,
                prefix_token_hash=0xDEADBEEF1234,
                base_model_sha="sha_test_qwen4",
            )
            raw = out.read_bytes()
            hdr_len = struct.unpack("<Q", raw[:8])[0]
            hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
            self.assertEqual(hdr["__metadata__"]["format"], KV_SURGEON_FORMAT)
            self.assertEqual(hdr["__metadata__"]["orig_tokens"], "160")
            self.assertEqual(hdr["__metadata__"]["compacted_tokens"], "16")
            self.assertEqual(hdr["layers.0.k"]["dtype"], "BF16")
            self.assertEqual(hdr["layers.0.v_comp"]["dtype"], "BF16")
            self.assertEqual(hdr["layers.0.log_beta"]["dtype"], "F32")
            self.assertEqual(hdr["layers.0.kept_positions"]["dtype"], "U32")


if __name__ == "__main__":
    unittest.main()
