"""Module docstring."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from gga_agent.utils.logging import get_logger

__all__ = ["ParsedActionFeedback", "ParsedBrief", "TextAdapter"]

_LOG = get_logger(__name__)


@dataclass(frozen=True)
class ParsedBrief:
    """Normalised game brief.

    Attributes:
    ----------
    description:
        One-paragraph description of the objective.
    controls:
        Mapping of key name to action description (may be empty).
    remaining_s:
        Remaining game time in seconds, if provided.
    viewport:
        ``(width, height)`` of the game viewport, if provided.
    raw:
        The original ``obs.info`` payload, retained for debugging.
    """

    description: str = ""
    controls: Mapping[str, str] = field(default_factory=dict)
    remaining_s: float | None = None
    viewport: tuple[int, int] | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class ParsedActionFeedback:
    """Normalised ``obs.last_action`` payload.

    Attributes:
    ----------
    tool:
        Tool used in the previous reply, if any.
    params:
        Parameters supplied with the previous reply.
    refused:
        Whether the previous reply was refused by the harness.
    reason:
        Human-readable refusal reason, if any.
    raw:
        The original payload, retained for debugging.
    """

    tool: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    refused: bool = False
    reason: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class TextAdapter:
    """Parse ``obs.info`` and ``obs.last_action`` into compact structures.

    The adapter is stateless between games: call :meth:`reset` when
    ``obs.elapsed_s`` drops back near zero.
    """

    _last_brief: ParsedBrief = field(default_factory=ParsedBrief, init=False, repr=False)
    _last_feedback: ParsedActionFeedback = field(
        default_factory=ParsedActionFeedback, init=False, repr=False
    )

    def reset(self) -> None:
        """Clear cached brief and feedback for a new game."""
        self._last_brief = ParsedBrief()
        self._last_feedback = ParsedActionFeedback()

    def adapt(self, obs: Any) -> tuple[ParsedBrief, ParsedActionFeedback]:
        """Parse the brief and last-action feedback from a raw observation.

        Parameters
        ----------
        obs:
            Raw observation with optional ``info`` and ``last_action`` attributes.

        Returns:
        -------
        tuple[ParsedBrief, ParsedActionFeedback]
            Normalised brief and feedback. Missing fields fall back to defaults.
        """
        brief = self._parse_brief(getattr(obs, "info", None))
        feedback = self._parse_feedback(getattr(obs, "last_action", None))
        self._last_brief = brief
        self._last_feedback = feedback
        if brief.controls:
            _LOG.debug("parsed %d control entries", len(brief.controls))
        return brief, feedback

    def to_prompt(self, brief: ParsedBrief, feedback: ParsedActionFeedback | None = None) -> str:
        """Render a brief (and optional feedback) as a compact prompt string.

        Parameters
        ----------
        brief:
            Parsed game brief.
        feedback:
            Optional last-action feedback to include as a short note.

        Returns:
        -------
        str
            Prompt-ready description. Empty fields are omitted.
        """
        parts: list[str] = []
        if brief.description:
            parts.append(f"Objective: {brief.description.strip()}")
        if brief.controls:
            controls = "; ".join(f"{k}={v}" for k, v in sorted(brief.controls.items()))
            parts.append(f"Controls: {controls}")
        if brief.remaining_s is not None:
            parts.append(f"Time remaining: {brief.remaining_s:.1f}s")
        if brief.viewport is not None:
            w, h = brief.viewport
            parts.append(f"Viewport: {w}x{h}")
        if feedback is not None and feedback.refused:
            parts.append(f"Last action refused: {feedback.reason or 'unknown reason'}")
        return "\n".join(parts)

    def _parse_brief(self, info: Any) -> ParsedBrief:
        if not isinstance(info, Mapping):
            return ParsedBrief()
        description = str(info.get("description", "") or "")
        controls_raw = info.get("controls", {}) or {}
        controls: dict[str, str] = {}
        if isinstance(controls_raw, Mapping):
            for k, v in controls_raw.items():
                controls[str(k)] = str(v)
        remaining = info.get("remaining_s")
        remaining_s = float(remaining) if isinstance(remaining, (int, float)) else None
        width = info.get("width")
        height = info.get("height")
        viewport = (
            (int(width), int(height))
            if isinstance(width, (int, float)) and isinstance(height, (int, float))
            else None
        )
        return ParsedBrief(
            description=description,
            controls=controls,
            remaining_s=remaining_s,
            viewport=viewport,
            raw=dict(info),
        )

    def _parse_feedback(self, last_action: Any) -> ParsedActionFeedback:
        if not isinstance(last_action, Mapping):
            return ParsedActionFeedback()
        tool = last_action.get("tool")
        params = last_action.get("params", {}) or {}
        if "refused" in last_action:
            refused = bool(last_action.get("refused", False))
        elif "ok" in last_action:
            refused = not bool(last_action.get("ok", True))
        else:
            refused = False
        reason = last_action.get("reason") or last_action.get("error")
        return ParsedActionFeedback(
            tool=str(tool) if tool is not None else None,
            params=dict(params) if isinstance(params, Mapping) else {},
            refused=refused,
            reason=str(reason) if reason is not None else None,
            raw=dict(last_action),
        )
