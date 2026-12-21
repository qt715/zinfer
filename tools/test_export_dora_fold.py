#!/usr/bin/env python3
"""Deterministic CPU unit tests for exact FP32 DoRA dense-fold in export_nvfp4_bundle.py."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
import numpy as np

TOOL_PATH = Path(__file__).resolve().parent / "export_nvfp4_bundle.py"
spec = importlib.util.spec_from_file_location("export_nvfp4_bundle", TOOL_PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def _f32_to_bf16_roundtrip(x: np.ndarray) -> np.ndarray:
    raw = mod.bf16_bytes(x)
    return mod._decode_bf16_to_f32(raw, x.shape)


class TestExportDoraFold(unittest.TestCase):
    def test_additive_lora_fold_and_single_round_bf16_parity(self):
        rng = np.random.default_rng(1234)
        out_dim, in_dim, rank = 64, 32, 8
        w0 = rng.standard_normal((out_dim, in_dim)).astype(np.float32) * 0.1
        a = _f32_to_bf16_roundtrip(rng.standard_normal((rank, in_dim)).astype(np.float32) * 0.05)
        b = _f32_to_bf16_roundtrip(rng.standard_normal((out_dim, rank)).astype(np.float32) * 0.05)
        alpha = 16.0  # scale = 16 / 8 = 2.0

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "delta.safetensors"
            mod.write_safetensors_raw(
                p,
                [
                    ("model.layers.3.self_attn.q_proj.lora_A.weight", "BF16", a.shape, mod.bf16_bytes(a)),
                    ("model.layers.3.self_attn.q_proj.lora_B.weight", "BF16", b.shape, mod.bf16_bytes(b)),
                ],
                metadata={"lora_alpha": str(alpha), "base_model_sha": "abc123"},
            )
            folder = mod.DoraDeltaFolder(p, expected_base_sha="abc123")
            folded = folder.fold_matrix_f32(w0, "layers.3.self_attn.q_proj")
            folder.verify_all_consumed()

            expected = w0 + np.float32(alpha / rank) * (b @ a)
            np.testing.assert_allclose(folded, expected, rtol=1e-6, atol=1e-6)

            # Verify base_model_sha mismatch is rejected.
            with self.assertRaises(ValueError):
                mod.DoraDeltaFolder(p, expected_base_sha="wrong_sha")

    def test_full_dora_magnitude_vector_exact_fp32_fold(self):
        rng = np.random.default_rng(5678)
        out_dim, in_dim, rank = 48, 24, 4
        w0 = rng.standard_normal((out_dim, in_dim)).astype(np.float32) * 0.2
        a = _f32_to_bf16_roundtrip(rng.standard_normal((rank, in_dim)).astype(np.float32) * 0.03)
        b = _f32_to_bf16_roundtrip(rng.standard_normal((out_dim, rank)).astype(np.float32) * 0.03)
        m = np.abs(rng.standard_normal((out_dim,)).astype(np.float32)) + 0.5
        scale = 0.5

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dora_full.safetensors"
            mod.write_safetensors_raw(
                p,
                [
                    ("model.layers.0.linear_attn.out_proj.lora_A.weight", "BF16", a.shape, mod.bf16_bytes(a)),
                    ("model.layers.0.linear_attn.out_proj.lora_B.weight", "BF16", b.shape, mod.bf16_bytes(b)),
                    ("model.layers.0.linear_attn.out_proj.lora_magnitude_vector", "F32", m.shape, m.astype("<f4").tobytes()),
                ],
                metadata={"scale": str(scale)},
            )
            folder = mod.DoraDeltaFolder(p)
            folded = folder.fold_matrix_f32(w0, "layers.0.linear_attn.out_proj")
            folder.verify_all_consumed()

            v = w0 + np.float32(scale) * (b @ a)
            norms = np.maximum(np.linalg.norm(v, axis=1, keepdims=True), np.float32(1e-12))
            expected = (m[:, None] / norms) * v
            np.testing.assert_allclose(folded, expected, rtol=1e-6, atol=1e-6)
            # Row norms after exact FP32 DoRA fold must match m.
            np.testing.assert_allclose(np.linalg.norm(folded, axis=1), m, rtol=1e-5, atol=1e-5)

    def test_rejects_routed_experts_tensors(self):
        a = np.zeros((4, 16), dtype=np.float32)
        b = np.zeros((16, 4), dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad_experts.safetensors"
            mod.write_safetensors_raw(
                p,
                [
                    ("model.layers.0.mlp.experts.0.down_proj.lora_A.weight", "BF16", a.shape, mod.bf16_bytes(a)),
                    ("model.layers.0.mlp.experts.0.down_proj.lora_B.weight", "BF16", b.shape, mod.bf16_bytes(b)),
                ],
            )
            with self.assertRaises(ValueError) as ctx:
                mod.DoraDeltaFolder(p)
            self.assertIn("routed experts", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
