"""Unit & mock-HTTP tests for zinfer_sdk (Spotlight, Rerank, Embeddings, Decisions, StateProbe, CUA Policy)."""

from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zinfer_sdk import (  # noqa: E402
    LatentActionabilitySignals,
    SpatialHotspot,
    ZeroDecodeCuaPolicy,
    ZinferClient,
)


class _MockZinferHandler(BaseHTTPRequestHandler):
    calls: list[tuple[str, dict]] = []
    next_action: str = "click"
    next_actionable: bool = True

    def log_message(self, fmt: str, *args: object) -> None:
        return

    def _send(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send(200, {"status": "ok", "spotlight": True, "rerank": True, "state_probe": True})
        else:
            self._send(404, {"detail": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.__class__.calls.append((self.path, body))

        if self.path == "/v1/spotlight":
            n = len(body.get("lines") or (body.get("text") or "").split("\n") or ["a"])
            scores = [0.1] * n
            if n > 1:
                scores[1] = 1.0
            self._send(
                200,
                {
                    "object": "spotlight",
                    "model": "hua-35b",
                    "depth": str(body.get("depth", "low")),
                    "signal": str(body.get("signal", "attn")),
                    "layers_run": 12,
                    "total_layers": 40,
                    "scores": scores,
                    "raw_scores": [s * 0.25 for s in scores],
                    "results": [{"query_index": 0, "query": body.get("query", ""), "scores": scores, "raw_scores": scores, "top_k": []}],
                    "folded": {
                        "kept_indices": [1],
                        "folded_ranges": [{"start_index": 0, "end_index": 0, "count": 1}, {"start_index": 2, "end_index": n - 1, "count": max(0, n - 2)}],
                        "kept_tokens": 10,
                        "total_tokens": 40,
                        "reduction_pct": 75.0,
                    },
                    "usage": {"input_tokens": 50, "context_tokens": 40, "output_tokens": 0},
                    "timings": {"prefill_ms": 8.4, "score_ms": 1.9},
                },
            )
        elif self.path == "/v1/rerank":
            docs = body.get("documents", [])
            self._send(
                200,
                {
                    "object": "list",
                    "model": "hua-35b",
                    "depth": "low",
                    "signal": "attn",
                    "layers_run": 12,
                    "total_layers": 40,
                    "results": [
                        {"index": 1, "relevance_score": 1.0, "raw_score": 0.4, "document": {"text": docs[1]}} if body.get("return_documents") else {"index": 1, "relevance_score": 1.0, "raw_score": 0.4},
                        {"index": 0, "relevance_score": 0.2, "raw_score": 0.08, "document": {"text": docs[0]}} if body.get("return_documents") else {"index": 0, "relevance_score": 0.2, "raw_score": 0.08},
                    ],
                    "usage": {"input_tokens": 60, "output_tokens": 0},
                    "timings": {"prefill_ms": 9.1, "score_ms": 1.2},
                },
            )
        elif self.path == "/v1/embeddings":
            self._send(
                200,
                {
                    "object": "list",
                    "model": "hua-35b",
                    "mode": "concept",
                    "space_id": "ncm_target_encoder",
                    "dimensions": 4,
                    "layers_run": 40,
                    "data": [
                        {"object": "embedding", "index": 0, "embedding": [1.0, 0.0, 0.0, 0.0], "zlc1": {"v": 1, "id": "lc_test"}},
                        {"object": "embedding", "index": 1, "embedding": [0.0, 1.0, 0.0, 0.0]},
                    ],
                    "usage": {"prompt_tokens": 12, "total_tokens": 12, "output_tokens": 0},
                    "timings": {"prefill_ms": 11.2},
                },
            )
        elif self.path == "/v1/state/probe":
            self._send(
                200,
                {
                    "object": "state_probe",
                    "model": "hua-35b",
                    "layers_run": 12,
                    "total_layers": 40,
                    "spotlight": {
                        "object": "spotlight",
                        "model": "hua-35b",
                        "depth": "low",
                        "signal": "attn",
                        "layers_run": 12,
                        "total_layers": 40,
                        "scores": [],
                        "raw_scores": [],
                        "results": [],
                        "vision_heatmaps": [
                            {
                                "image_index": 0,
                                "grid_h": 4,
                                "grid_w": 4,
                                "scores": [0.1] * 16,
                                "top_points": [
                                    {"x": 0.75, "y": 0.25, "box_xyxy": [0.5, 0.0, 1.0, 0.5], "row": 1, "col": 3, "score": 1.0, "raw_score": 0.42}
                                ],
                            }
                        ],
                        "usage": {"input_tokens": 128, "context_tokens": 100, "output_tokens": 0},
                        "timings": {"prefill_ms": 12.0, "score_ms": 2.0},
                    },
                    "decision": {
                        "answers": {
                            "actionable": {"answer": self.__class__.next_actionable, "probability": 0.94},
                            "action": {"answer": self.__class__.next_action, "probability": 0.91},
                        },
                        "timings": {"prefill_ms": 14.0, "head_ms": 1.1},
                    },
                    "embedding": {"space_id": "ncm_target_encoder", "dimensions": 4, "vector": [1.0, 0.0, 0.0, 0.0], "zlc1": {"v": 1, "id": "lc_1"}},
                    "latent_signals": {
                        "halt_logit": 1.8,
                        "halt_prob": 0.858,
                        "drift_energy": 0.12,
                        "surprise_energy": 0.35,
                        "ebm_energy": -0.4,
                        "cram_energy": -0.2,
                    },
                    "usage": {"input_tokens": 128, "output_tokens": 0},
                    "timings": {"prefill_ms": 12.0, "total_ms": 15.1},
                },
            )
        elif self.path == "/v1/chat/completions":
            self._send(
                200,
                {
                    "choices": [{"message": {"role": "assistant", "content": "hello@example.com"}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 4},
                },
            )
        else:
            self._send(404, {"detail": "unknown path"})


class ZinferSdkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = HTTPServer(("127.0.0.1", 0), _MockZinferHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.client = ZinferClient(f"http://127.0.0.1:{cls.port}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self) -> None:
        _MockZinferHandler.calls.clear()
        _MockZinferHandler.next_action = "click"
        _MockZinferHandler.next_actionable = True

    def test_spotlight_rerank_and_embeddings(self) -> None:
        lines = ["import os", "future.result(timeout=GLOB_TIMEOUT)", "return ok"]
        spot = self.client.spotlight(lines=lines, query="timeout bug", fold_budget_tokens=16)
        self.assertEqual(spot.layers_run, 12)
        self.assertEqual(spot.usage["output_tokens"], 0)
        rendered = spot.render_folded(lines)
        self.assertIn("GLOB_TIMEOUT", rendered)
        self.assertIn("folded", rendered)

        rr = self.client.rerank("timeout", ["doc a", "doc b"], return_documents=True)
        self.assertEqual(rr.results[0].index, 1)
        self.assertEqual(rr.results[0].text, "doc b")

        emb = self.client.embed(["a", "b"], mode="concept", return_zlc1=True)
        self.assertEqual(emb.mode, "concept")
        self.assertAlmostEqual(emb.data[0].cosine(emb.data[1]), 0.0, places=5)
        self.assertIsNotNone(emb.data[0].zlc1)

    def test_zero_decode_cua_policy_avoids_text_decode_for_click(self) -> None:
        policy = ZeroDecodeCuaPolicy(self.client, depth="low")
        act = policy.step(goal="Click Submit", image=b"\x89PNG\r\n\x1a\n", screen_size=(1920, 1080))
        self.assertEqual(act.action, "click")
        self.assertTrue(act.actionable)
        self.assertFalse(act.used_text_decode)
        self.assertEqual(act.click_px, (1440, 270))
        self.assertEqual([p for p, _ in _MockZinferHandler.calls], ["/v1/state/probe"])

    def test_zero_decode_cua_policy_escalates_only_for_type_text(self) -> None:
        _MockZinferHandler.next_action = "type_text"
        policy = ZeroDecodeCuaPolicy(self.client, depth="low")
        act = policy.step(goal="Type user email", image=b"\x89PNG\r\n\x1a\n", screen_size=(1920, 1080))
        self.assertEqual(act.action, "type_text")
        self.assertTrue(act.used_text_decode)
        self.assertEqual(act.text_payload, "hello@example.com")
        self.assertEqual([p for p, _ in _MockZinferHandler.calls], ["/v1/state/probe", "/v1/chat/completions"])

    def test_spatial_hotspot_and_latent_signals(self) -> None:
        hs = SpatialHotspot(x=0.5, y=0.5, box_xyxy=(0.25, 0.25, 0.75, 0.75), row=1, col=1, score=1.0, raw_score=0.5)
        self.assertEqual(hs.to_pixels(1000, 800), (500, 400))
        self.assertEqual(hs.box_pixels(1000, 800), (250, 200, 750, 600))
        sig = LatentActionabilitySignals(1.5, 0.82, 0.1, 0.4, -0.2, -0.1)
        self.assertTrue(sig.is_actionable())
        self.assertFalse(sig.is_actionable(max_surprise=0.2))


if __name__ == "__main__":
    unittest.main()
