"""Zero-dependency HTTP client for zinfer's all-in-one Zero-Decode & Generation APIs."""

from __future__ import annotations

import base64
import json
import mimetypes
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

from .types import (
    DecisionResult,
    EmbeddingResult,
    RerankResult,
    SpotlightResult,
    StateProbeResult,
)


class ZinferError(RuntimeError):
    """Raised when the zinfer server returns an HTTP error."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"zinfer HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


def _encode_image_input(image: str | Path | bytes) -> str:
    if isinstance(image, bytes):
        return "data:image/png;base64," + base64.b64encode(image).decode("ascii")
    if isinstance(image, Path):
        mime, _ = mimetypes.guess_type(str(image))
        mime = mime or "image/png"
        return f"data:{mime};base64," + base64.b64encode(image.read_bytes()).decode("ascii")
    s = str(image)
    if s.startswith(("data:", "file://")) or not Path(s).is_file():
        return s
    p = Path(s)
    mime, _ = mimetypes.guess_type(str(p))
    mime = mime or "image/png"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


class ZinferClient:
    """All-in-one client for zinfer: Spotlight, Rerank, Embeddings, Decisions, StateProbe, and Chat."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8089",
        *,
        model: str | None = None,
        timeout: float = 120.0,
        api_key: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.api_key = api_key

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(body).get("detail", body)
            except Exception:
                detail = body
            raise ZinferError(exc.code, str(detail)) from exc

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def spotlight(
        self,
        *,
        lines: Sequence[str] | None = None,
        text: str | None = None,
        chunks: Sequence[str | dict[str, Any]] | None = None,
        turns: Sequence[dict[str, str]] | None = None,
        query: str | None = None,
        queries: Sequence[str] | None = None,
        name: str | None = None,
        depth: str | int = "low",
        signal: str = "attn",
        pool: str = "max_plus_mean",
        fold_budget_tokens: int | None = None,
        context_lines: int = 1,
        image: str | Path | bytes | None = None,
        images: Sequence[str | Path | bytes] | None = None,
        top_k_vision_points: int = 5,
        return_token_scores: bool = False,
        return_per_head: bool = False,
    ) -> SpotlightResult:
        """Zero-decode attention highlighting over lines, chunks, turns, or images."""
        body: dict[str, Any] = {
            "depth": depth,
            "signal": signal,
            "pool": pool,
            "context_lines": context_lines,
            "top_k_vision_points": top_k_vision_points,
            "return_token_scores": return_token_scores,
            "return_per_head": return_per_head,
        }
        if self.model:
            body["model"] = self.model
        if name is not None:
            body["name"] = name
        if lines is not None:
            body["lines"] = list(lines)
        elif text is not None:
            body["text"] = text
        elif chunks is not None:
            body["chunks"] = list(chunks)
        elif turns is not None:
            body["turns"] = list(turns)
        if queries is not None:
            body["queries"] = list(queries)
        elif query is not None:
            body["query"] = query
        if fold_budget_tokens is not None:
            body["fold_budget_tokens"] = fold_budget_tokens
        if image is not None:
            body["image"] = _encode_image_input(image)
        if images is not None:
            body["images"] = [_encode_image_input(im) for im in images]
        return SpotlightResult.from_dict(self._request("POST", "/v1/spotlight", body))

    def spotlight_image(
        self,
        image: str | Path | bytes,
        query: str,
        *,
        depth: str | int = "low",
        signal: str = "attn",
        top_k: int = 5,
    ) -> SpotlightResult:
        """Zero-decode spatial grounding over a screenshot/image -> normalized (x, y) hotspots."""
        return self.spotlight(
            image=image,
            query=query,
            name="screenshot",
            depth=depth,
            signal=signal,
            top_k_vision_points=top_k,
        )

    def rerank(
        self,
        query: str,
        documents: Sequence[str | dict[str, Any]],
        *,
        top_n: int | None = None,
        depth: str | int = "low",
        signal: str = "attn",
        pool: str = "max_plus_mean",
        return_documents: bool = False,
    ) -> RerankResult:
        """One-pass cross-chunk reranker built on Spotlight (0 output tokens)."""
        body: dict[str, Any] = {
            "query": query,
            "documents": list(documents),
            "depth": depth,
            "signal": signal,
            "pool": pool,
            "return_documents": return_documents,
        }
        if self.model:
            body["model"] = self.model
        if top_n is not None:
            body["top_n"] = top_n
        return RerankResult.from_dict(self._request("POST", "/v1/rerank", body))

    def embed(
        self,
        inputs: str | Sequence[str] | Sequence[int],
        *,
        mode: str = "auto",
        stop_layer: int | None = None,
        dimensions: int | None = None,
        return_zlc1: bool = False,
        zlc1_format: str = "q4rht",
    ) -> EmbeddingResult:
        """Shared-backbone embeddings (contrastive sidecar, NCM concept space, or hidden pool)."""
        body: dict[str, Any] = {
            "input": inputs if isinstance(inputs, str) else list(inputs),
            "mode": mode,
            "return_zlc1": return_zlc1,
            "zlc1_format": zlc1_format,
        }
        if self.model:
            body["model"] = self.model
        if stop_layer is not None:
            body["stop_layer"] = stop_layer
        if dimensions is not None:
            body["dimensions"] = dimensions
        return EmbeddingResult.from_dict(self._request("POST", "/v1/embeddings", body))

    def decide(
        self,
        state: Any,
        questions: dict[str, Any] | Sequence[dict[str, Any]],
        *,
        openai_format: bool = False,
    ) -> DecisionResult:
        """SystemOne / Jev typed joint schema decisions (0 output tokens)."""
        if openai_format or isinstance(questions, Sequence):
            body: dict[str, Any] = {"input": state, "questions": list(questions)}
            path = "/v1/decisions"
        else:
            body = {"state": state, "questions": questions}
            path = "/v1/systemone"
        if self.model:
            body["model"] = self.model
        return DecisionResult.from_dict(self._request("POST", path, body))

    def probe(
        self,
        *,
        lines: Sequence[str] | None = None,
        text: str | None = None,
        chunks: Sequence[str | dict[str, Any]] | None = None,
        turns: Sequence[dict[str, str]] | None = None,
        query: str | None = None,
        queries: Sequence[str] | None = None,
        image: str | Path | bytes | None = None,
        images: Sequence[str | Path | bytes] | None = None,
        state: Any = None,
        questions: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
        include_embedding: bool = True,
        embed_mode: str = "auto",
        embed_dimensions: int | None = None,
        return_zlc1: bool = False,
        include_latent_signals: bool = True,
        depth: str | int = "low",
        signal: str = "attn",
        fold_budget_tokens: int | None = None,
        plugins: Sequence[str] | None = None,
        plugin_params: dict[str, Any] | str | None = None,
    ) -> StateProbeResult:
        """Unified single-pass Zero-Decode State Probe (Spotlight + Decision + Embedding + Latent Signals + Plugins)."""
        body: dict[str, Any] = {
            "depth": depth,
            "signal": signal,
            "include_embedding": include_embedding,
            "embed_mode": embed_mode,
            "return_zlc1": return_zlc1,
            "include_latent_signals": include_latent_signals,
        }
        if self.model:
            body["model"] = self.model
        if lines is not None:
            body["lines"] = list(lines)
        elif text is not None:
            body["text"] = text
        elif chunks is not None:
            body["chunks"] = list(chunks)
        elif turns is not None:
            body["turns"] = list(turns)
        if queries is not None:
            body["queries"] = list(queries)
        elif query is not None:
            body["query"] = query
        if image is not None:
            body["image"] = _encode_image_input(image)
        if images is not None:
            body["images"] = [_encode_image_input(im) for im in images]
        if state is not None:
            body["state"] = state
        if questions is not None:
            body["questions"] = questions if isinstance(questions, dict) else list(questions)
        if embed_dimensions is not None:
            body["embed_dimensions"] = embed_dimensions
        if fold_budget_tokens is not None:
            body["fold_budget_tokens"] = fold_budget_tokens
        if plugins is not None:
            body["plugins"] = list(plugins)
        if plugin_params is not None:
            body["plugin_params"] = plugin_params
        return StateProbeResult.from_dict(self._request("POST", "/v1/state/probe", body))

    def plugins(self) -> list[dict[str, Any]]:
        """List C ABI plugins loaded inside the zinfer GPU worker."""
        return list(self._request("GET", "/v1/plugins").get("plugins", []))

    def invoke_plugin(
        self,
        name: str,
        *,
        lines: Sequence[str] | None = None,
        text: str | None = None,
        query: str | None = None,
        image: str | Path | bytes | None = None,
        depth: str | int = "low",
        stop_layer: int | None = None,
        include_hidden: bool = True,
        include_embedding: bool = False,
        params: dict[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """Invoke a loaded C ABI zero-decode plugin directly on the engine's GPU stream."""
        body: dict[str, Any] = {
            "depth": depth,
            "include_hidden": include_hidden,
            "include_embedding": include_embedding,
        }
        if lines is not None:
            body["lines"] = list(lines)
        elif text is not None:
            body["text"] = text
        if query is not None:
            body["query"] = query
        if image is not None:
            body["image"] = _encode_image_input(image)
        if stop_layer is not None:
            body["stop_layer"] = stop_layer
        if params is not None:
            body["params"] = params
        return self._request("POST", f"/v1/plugins/{name}", body)

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float = 1.0,
        top_p: float = 0.95,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Fallback to autoregressive text generation only when free text is actually required."""
        body: dict[str, Any] = {
            "model": self.model or "hua-35b",
            "messages": list(messages),
            "temperature": temperature,
            "top_p": top_p,
        }
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if extra_body:
            body.update(extra_body)
        return self._request("POST", "/v1/chat/completions", body)
