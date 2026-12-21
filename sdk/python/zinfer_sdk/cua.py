"""Composable Zero-Decode CUA / Agent Step Policy ("text only where text is needed")."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .client import ZinferClient
from .types import SpatialHotspot, StateProbeResult

ActionKind = Literal["click", "double_click", "scroll_down", "scroll_up", "type_text", "wait", "done", "escalate_text"]

DEFAULT_CUA_QUESTIONS: dict[str, Any] = {
    "actionable": {
        "type": "noul",
        "question": "Is the target UI element clearly visible and ready for an immediate non-text action?",
    },
    "action": {
        "type": "choice",
        "question": "Which single next GUI action advances the goal?",
        "criteria": {
            "click": "Single-click the highlighted UI control",
            "double_click": "Double-click the highlighted item",
            "scroll_down": "Scroll down to reveal more content",
            "scroll_up": "Scroll up to reveal earlier content",
            "type_text": "Need to synthesize and type text into the focused field",
            "wait": "Wait for loading or animation to settle",
            "done": "Goal is already satisfied",
        },
    },
}


@dataclass(frozen=True)
class ZeroDecodeAction:
    """Action emitted directly from internal model states without decoding tokens when possible."""

    action: ActionKind
    actionable: bool
    used_text_decode: bool
    click_norm: tuple[float, float] | None
    click_px: tuple[int, int] | None
    hotspot: SpatialHotspot | None
    text_payload: str | None
    probe: StateProbeResult


class ZeroDecodeCuaPolicy:
    """Drives a CUA step from internal attention + decision + latent actionability states.

    - Non-text actions (`click`, `double_click`, `scroll_*`, `wait`, `done`) execute with
      **0 output tokens** using Spatial Spotlight for `(x, y)` and SystemOne / NCM signals for
      action selection & readiness.
    - Falls back to autoregressive `/v1/chat/completions` ONLY when `action == "type_text"` or
      when the state is marked non-actionable / uncertain.
    """

    def __init__(
        self,
        client: ZinferClient,
        *,
        depth: str | int = "low",
        min_hotspot_score: float = 0.05,
        min_halt_prob: float = 0.55,
        max_surprise: float = 1.5,
        use_decision_sidecar: bool = True,
    ) -> None:
        self.client = client
        self.depth = depth
        self.min_hotspot_score = min_hotspot_score
        self.min_halt_prob = min_halt_prob
        self.max_surprise = max_surprise
        self.use_decision_sidecar = use_decision_sidecar

    def step(
        self,
        *,
        goal: str,
        image: str | Path | bytes,
        screen_size: tuple[int, int] | None = None,
        ax_lines: list[str] | None = None,
        questions: dict[str, Any] | None = None,
        allow_text_fallback: bool = True,
    ) -> ZeroDecodeAction:
        probe = self.client.probe(
            image=image,
            lines=ax_lines,
            query=goal,
            state={"goal": goal, "ax_count": len(ax_lines) if ax_lines else 0},
            questions=(questions or DEFAULT_CUA_QUESTIONS) if self.use_decision_sidecar else None,
            include_embedding=True,
            return_zlc1=True,
            include_latent_signals=True,
            depth=self.depth,
        )
        hotspot = probe.top_click(0)
        dec_actionable = probe.answer("actionable")
        dec_action = probe.answer("action")

        latent_ok = (
            probe.latent_signals.is_actionable(min_halt_prob=self.min_halt_prob, max_surprise=self.max_surprise)
            if probe.latent_signals is not None
            else True
        )
        hotspot_ok = hotspot is not None and hotspot.raw_score >= self.min_hotspot_score

        if isinstance(dec_actionable, bool):
            actionable = dec_actionable and latent_ok
        else:
            actionable = hotspot_ok and latent_ok

        action: ActionKind
        if isinstance(dec_action, str) and dec_action in (
            "click",
            "double_click",
            "scroll_down",
            "scroll_up",
            "type_text",
            "wait",
            "done",
        ):
            action = dec_action  # type: ignore[assignment]
        elif actionable and hotspot is not None:
            action = "click"
        else:
            action = "escalate_text"

        click_norm = (hotspot.x, hotspot.y) if hotspot is not None else None
        click_px = hotspot.to_pixels(*screen_size) if (hotspot is not None and screen_size is not None) else None

        # Only decode text when free text is genuinely needed.
        if action in ("type_text", "escalate_text") and allow_text_fallback:
            reply = self.client.chat(
                [
                    {"role": "system", "content": "Return only the exact text or concise instruction required for the UI step."},
                    {"role": "user", "content": f"Goal: {goal}\nAction mode: {action}"},
                ],
                max_tokens=256,
            )
            msg = ((reply.get("choices") or [{}])[0].get("message") or {}).get("content", "")
            return ZeroDecodeAction(
                action=action,
                actionable=actionable,
                used_text_decode=True,
                click_norm=click_norm,
                click_px=click_px,
                hotspot=hotspot,
                text_payload=str(msg),
                probe=probe,
            )

        return ZeroDecodeAction(
            action=action,
            actionable=actionable,
            used_text_decode=False,
            click_norm=click_norm,
            click_px=click_px,
            hotspot=hotspot,
            text_payload=None,
            probe=probe,
        )
