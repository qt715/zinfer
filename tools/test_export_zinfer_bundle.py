import tempfile
import unittest
from pathlib import Path

import numpy as np

from export_zinfer_bundle import quantize, reuse_engram, weight_kind, write_json


def mse(weights, clip):
    packed, scales = quantize(weights, "F32", "U8", clip_mse=clip)
    lo, hi = packed & 15, packed >> 4
    q = np.stack([lo, hi], axis=-1).reshape(weights.shape).astype(np.int8)
    q[q >= 8] -= 16
    decoded = q.reshape(*scales.shape, 128) * scales.astype(np.float32)[..., None]
    return np.mean((weights.reshape(decoded.shape) - decoded) ** 2, axis=-1)


class ExportTest(unittest.TestCase):
    def test_clip_mse(self):
        rng = np.random.default_rng(301)
        random = rng.normal(size=(512, 256)).astype(np.float32)
        outliers = random.copy()
        outliers[:, ::128] *= 8
        for label, weights in [("random", random), ("outlier", outliers)]:
            naive, clipped = mse(weights, False), mse(weights, True)
            self.assertTrue(np.all(clipped <= naive))
            self.assertLess(clipped.mean(), naive.mean())
            print(f"{label}: MSE {naive.mean():.8f} -> {clipped.mean():.8f} ({1 - clipped.mean()/naive.mean():.2%} reduction)")
        self.assertEqual(mse(np.zeros((1, 128), np.float32), True).item(), 0.0)

    def test_all_experts_w4_hq(self):
        for layer in range(40):
            for projection in ("gate_up", "down"):
                self.assertEqual(weight_kind(f"layers.{layer}.mlp.experts.{projection}", (256, 1024, 2048), "duorate_w4_hq"), "U8")
            for name in ("self_attn.q_proj", "linear_attn.in_proj", "mlp.shared.gate_up", "mlp.shared_gate", "mlp.router", "attn_hc.down", "ple.proj"):
                self.assertEqual(weight_kind(f"layers.{layer}.{name}", (512, 2048), "duorate_w4_hq"), "BF16")
        for name in ("embed_tokens", "lm_head", "mtp.layer.mlp.experts.gate_up"):
            self.assertEqual(weight_kind(name, (512, 2048), "duorate_w4_hq"), "BF16")

    def test_reuse_engram(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source" / "ple_engram"
            source.mkdir(parents=True)
            (source / "shard.safetensors").write_bytes(b"shard")
            write_json(source / "ple_meta.json", {"rows": 2, "head_dim": 128, "shards": [{"file": "shard.safetensors", "rows": 2}]})
            dest = root / "reuse"
            reuse_engram(source.parent, {"ple": {"rows": 2, "head_dim": 128}}, dest)
            self.assertTrue(dest.is_symlink())
            self.assertEqual(dest.readlink(), source.resolve())
            self.assertEqual((dest / "shard.safetensors").read_bytes(), b"shard")


if __name__ == "__main__":
    unittest.main()
