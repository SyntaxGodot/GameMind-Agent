"""Module docstring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = ["CanonicalAction", "IntentName"]

IntentName = Literal[
    "noop",
    "click",
    "move",
    "drag",
    "scroll",
    "press_key",
    "hold_keys",
    "key_down",
    "key_up",
    "wait",
    "sequence",
]


@dataclass(frozen=True)
class CanonicalAction:
    """Tool-agnostic action produced by a policy.

    Attributes:
    ----------
    intent:
        High-level intent matching one of the 11 harness tools (or ``"noop"``
        for the harness ``skip`` tool).
    x, y:
        Screen coordinates for pointer intents. Bounded to the viewport by the
        harness on receipt.
    end_x, end_y:
        End coordinates for ``drag``.
    keys:
        Keys involved in keyboard intents. A single key for ``press_key`` /
        ``key_down`` / ``key_up``, multiple for ``hold_keys``.
    duration_ms:
        Duration for ``wait``; optional total duration for ``sequence``.
    steps:
        Ordered program of ``(delay_ms, tool, params)`` tuples for ``sequence``.
    meta:
        Free-form metadata for logging/tracing; never sent to the harness.
    """

    intent: IntentName = "noop"
    x: int | None = None
    y: int | None = None
    end_x: int | None = None
    end_y: int | None = None
    keys: tuple[str, ...] = ()
    duration_ms: int | None = None
    steps: tuple[tuple[int, str, dict[str, Any]], ...] = ()
    meta: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    def is_noop(self) -> bool:
        """Return whether this action changes nothing (``skip``)."""
        return self.intent == "noop"

    @classmethod
    def noop(cls) -> CanonicalAction:
        """Return the canonical no-op (``skip``)."""
        return cls(intent="noop")
