"""Typed response models for zinfer's Zero-Decode Internal-State APIs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SpatialHotspot:
    """Normalized [0, 1] spatial attention peak over a vision patch grid."""

    x: float
    y: float
    box_xyxy: tuple[float, float, float, float]
    row: int
    col: int
    score: float
    raw_score: float

    def to_pixels(self, width: int, height: int) -> tuple[int, int]:
        """Convert normalized center (x, y) to integer pixel coordinates."""
        px = max(0, min(width - 1, int(round(self.x * width))))
        py = max(0, min(height - 1, int(round(self.y * height))))
        return px, py

    def box_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.box_xyxy
        return (
            max(0, min(width, int(round(x1 * width)))),
            max(0, min(height, int(round(y1 * height)))),
            max(0, min(width, int(round(x2 * width)))),
            max(0, min(height, int(round(y2 * height)))),
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SpatialHotspot:
        b = d.get("box_xyxy") or [0.0, 0.0, 0.0, 0.0]
        return cls(
            x=float(d["x"]),
            y=float(d["y"]),
            box_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
            row=int(d["row"]),
            col=int(d["col"]),
            score=float(d["score"]),
            raw_score=float(d.get("raw_score", d["score"])),
        )


@dataclass(frozen=True)
class VisionHeatmap:
    image_index: int
    grid_h: int
    grid_w: int
    scores: list[float]
    top_points: list[SpatialHotspot]

    @property
    def top_click(self) -> SpatialHotspot | None:
        return self.top_points[0] if self.top_points else None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> VisionHeatmap:
        return cls(
            image_index=int(d.get("image_index", 0)),
            grid_h=int(d["grid_h"]),
            grid_w=int(d["grid_w"]),
            scores=[float(x) for x in d.get("scores", [])],
            top_points=[SpatialHotspot.from_dict(p) for p in d.get("top_points", [])],
        )


@dataclass(frozen=True)
class FoldedRange:
    start_index: int
    end_index: int
    count: int


@dataclass(frozen=True)
class FoldedOutput:
    kept_indices: list[int]
    folded_ranges: list[FoldedRange]
    kept_tokens: int
    total_tokens: int
    reduction_pct: float

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FoldedOutput:
        return cls(
            kept_indices=[int(i) for i in d.get("kept_indices", [])],
            folded_ranges=[
                FoldedRange(int(r["start_index"]), int(r["end_index"]), int(r["count"]))
                for r in d.get("folded_ranges", [])
            ],
            kept_tokens=int(d.get("kept_tokens", 0)),
            total_tokens=int(d.get("total_tokens", 0)),
            reduction_pct=float(d.get("reduction_pct", 0.0)),
        )


@dataclass(frozen=True)
class SpotlightQueryResult:
    query_index: int
    query: str
    scores: list[float]
    raw_scores: list[float]
    top_k: list[dict[str, Any]]
    vision_heatmaps: list[VisionHeatmap] = field(default_factory=list)
    token_scores: list[float] | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SpotlightQueryResult:
        return cls(
            query_index=int(d.get("query_index", 0)),
            query=str(d.get("query", "")),
            scores=[float(x) for x in d.get("scores", [])],
            raw_scores=[float(x) for x in d.get("raw_scores", [])],
            top_k=list(d.get("top_k", [])),
            vision_heatmaps=[VisionHeatmap.from_dict(v) for v in d.get("vision_heatmaps", [])],
            token_scores=[float(x) for x in d["token_scores"]] if "token_scores" in d and d["token_scores"] is not None else None,
        )


@dataclass(frozen=True)
class SpotlightResult:
    model: str
    depth: str
    signal: str
    layers_run: int
    total_layers: int
    scores: list[float]
    raw_scores: list[float]
    results: list[SpotlightQueryResult]
    vision_heatmaps: list[VisionHeatmap]
    folded: FoldedOutput | None
    usage: dict[str, int]
    timings: dict[str, float]
    per_head_scores: list[dict[str, Any]] | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def top_click(self, image_index: int = 0) -> SpatialHotspot | None:
        if 0 <= image_index < len(self.vision_heatmaps):
            return self.vision_heatmaps[image_index].top_click
        return None

    def render_folded(self, lines: list[str]) -> str:
        """Render lines with folded spans collapsed into compact omission markers."""
        if self.folded is None:
            return "\n".join(lines)
        kept = set(self.folded.kept_indices)
        fold_by_start = {r.start_index: r for r in self.folded.folded_ranges}
        out: list[str] = []
        i = 0
        while i < len(lines):
            if i in kept:
                out.append(lines[i])
                i += 1
            elif i in fold_by_start:
                fr = fold_by_start[i]
                out.append(f"... [{fr.start_index + 1}-{fr.end_index + 1}: {fr.count} lines folded]")
                i = fr.end_index + 1
            else:
                i += 1
        return "\n".join(out)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SpotlightResult:
        return cls(
            model=str(d.get("model", "")),
            depth=str(d.get("depth", "low")),
            signal=str(d.get("signal", "attn")),
            layers_run=int(d.get("layers_run", 0)),
            total_layers=int(d.get("total_layers", 0)),
            scores=[float(x) for x in d.get("scores", [])],
            raw_scores=[float(x) for x in d.get("raw_scores", [])],
            results=[SpotlightQueryResult.from_dict(r) for r in d.get("results", [])],
            vision_heatmaps=[VisionHeatmap.from_dict(v) for v in d.get("vision_heatmaps", [])],
            folded=FoldedOutput.from_dict(d["folded"]) if d.get("folded") else None,
            usage={k: int(v) for k, v in (d.get("usage") or {}).items()},
            timings={k: float(v) for k, v in (d.get("timings") or {}).items()},
            per_head_scores=d.get("per_head_scores"),
            raw=d,
        )


@dataclass(frozen=True)
class RerankHit:
    index: int
    relevance_score: float
    raw_score: float
    text: str | None = None


@dataclass(frozen=True)
class RerankResult:
    model: str
    depth: str
    signal: str
    layers_run: int
    total_layers: int
    results: list[RerankHit]
    usage: dict[str, int]
    timings: dict[str, float]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RerankResult:
        hits = []
        for r in d.get("results", []):
            doc = r.get("document")
            text = doc.get("text") if isinstance(doc, dict) else None
            hits.append(
                RerankHit(
                    index=int(r["index"]),
                    relevance_score=float(r["relevance_score"]),
                    raw_score=float(r.get("raw_score", r["relevance_score"])),
                    text=text,
                )
            )
        return cls(
            model=str(d.get("model", "")),
            depth=str(d.get("depth", "low")),
            signal=str(d.get("signal", "attn")),
            layers_run=int(d.get("layers_run", 0)),
            total_layers=int(d.get("total_layers", 0)),
            results=hits,
            usage={k: int(v) for k, v in (d.get("usage") or {}).items()},
            timings={k: float(v) for k, v in (d.get("timings") or {}).items()},
        )


@dataclass(frozen=True)
class EmbeddingItem:
    index: int
    vector: list[float]
    zlc1: dict[str, Any] | None = None

    def cosine(self, other: EmbeddingItem | list[float]) -> float:
        ov = other.vector if isinstance(other, EmbeddingItem) else other
        if len(self.vector) != len(ov):
            raise ValueError(f"dimension mismatch: {len(self.vector)} vs {len(ov)}")
        dot = sum(a * b for a, b in zip(self.vector, ov))
        na = math.sqrt(sum(a * a for a in self.vector))
        nb = math.sqrt(sum(b * b for b in ov))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)


@dataclass(frozen=True)
class EmbeddingResult:
    model: str
    mode: str
    space_id: str
    dimensions: int
    layers_run: int
    data: list[EmbeddingItem]
    usage: dict[str, int]
    timings: dict[str, float]

    @property
    def vectors(self) -> list[list[float]]:
        return [it.vector for it in self.data]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EmbeddingResult:
        items = [
            EmbeddingItem(
                index=int(it.get("index", i)),
                vector=[float(x) for x in it.get("embedding", [])],
                zlc1=it.get("zlc1"),
            )
            for i, it in enumerate(d.get("data", []))
        ]
        return cls(
            model=str(d.get("model", "")),
            mode=str(d.get("mode", "")),
            space_id=str(d.get("space_id", "")),
            dimensions=int(d.get("dimensions", len(items[0].vector) if items else 0)),
            layers_run=int(d.get("layers_run", 0)),
            data=items,
            usage={k: int(v) for k, v in (d.get("usage") or {}).items()},
            timings={k: float(v) for k, v in (d.get("timings") or {}).items()},
        )


@dataclass(frozen=True)
class DecisionResult:
    model: str
    answers: Any
    usage: dict[str, int]
    timings: dict[str, float]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DecisionResult:
        return cls(
            model=str(d.get("model", "")),
            answers=d.get("answers"),
            usage={k: int(v) for k, v in (d.get("usage") or {}).items()},
            timings={k: float(v) for k, v in (d.get("timings") or {}).items()},
        )


@dataclass(frozen=True)
class LatentActionabilitySignals:
    halt_logit: float
    halt_prob: float
    drift_energy: float
    surprise_energy: float
    ebm_energy: float
    cram_energy: float

    def is_actionable(self, *, min_halt_prob: float = 0.55, max_surprise: float = 1.5) -> bool:
        """Heuristic readiness check: high concept-halt certainty and low surprise energy."""
        return self.halt_prob >= min_halt_prob and self.surprise_energy <= max_surprise

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LatentActionabilitySignals:
        return cls(
            halt_logit=float(d["halt_logit"]),
            halt_prob=float(d["halt_prob"]),
            drift_energy=float(d["drift_energy"]),
            surprise_energy=float(d["surprise_energy"]),
            ebm_energy=float(d["ebm_energy"]),
            cram_energy=float(d["cram_energy"]),
        )


@dataclass(frozen=True)
class StateProbeResult:
    model: str
    layers_run: int
    total_layers: int
    spotlight: SpotlightResult | None
    decision: dict[str, Any] | None
    embedding: EmbeddingItem | None
    embedding_space: str | None
    latent_signals: LatentActionabilitySignals | None
    usage: dict[str, int]
    timings: dict[str, float]
    raw: dict[str, Any] = field(default_factory=dict)

    def top_click(self, image_index: int = 0) -> SpatialHotspot | None:
        return self.spotlight.top_click(image_index) if self.spotlight else None

    def answer(self, key: str, default: Any = None) -> Any:
        if not self.decision:
            return default
        ans = self.decision.get("answers")
        if isinstance(ans, dict):
            val = ans.get(key, default)
            if isinstance(val, dict) and "answer" in val:
                return val["answer"]
            return val
        return default

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StateProbeResult:
        emb_raw = d.get("embedding")
        emb_item = None
        emb_space = None
        if isinstance(emb_raw, dict):
            emb_space = emb_raw.get("space_id")
            emb_item = EmbeddingItem(
                index=0,
                vector=[float(x) for x in emb_raw.get("vector", [])],
                zlc1=emb_raw.get("zlc1"),
            )
        return cls(
            model=str(d.get("model", "")),
            layers_run=int(d.get("layers_run", 0)),
            total_layers=int(d.get("total_layers", 0)),
            spotlight=SpotlightResult.from_dict(d["spotlight"]) if d.get("spotlight") else None,
            decision=d.get("decision"),
            embedding=emb_item,
            embedding_space=emb_space,
            latent_signals=LatentActionabilitySignals.from_dict(d["latent_signals"]) if d.get("latent_signals") else None,
            usage={k: int(v) for k, v in (d.get("usage") or {}).items()},
            timings={k: float(v) for k, v in (d.get("timings") or {}).items()},
            raw=d,
        )
