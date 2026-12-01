"""Module docstring."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from gga_agent.actions.base import CanonicalAction
from gga_agent.utils.logging import get_logger

__all__ = ["EpisodicMemory", "MemoryEntry", "ReflectiveMemory"]

_LOG = get_logger(__name__)


@dataclass(frozen=True)
class MemoryEntry:
    """One step recorded by the episodic memory.

    Attributes:
    ----------
    step:
        Monotonic step index within the game.
    prompt:
        Compact prompt string from the observation.
    action_summary:
        Short textual description of the action taken.
    refused:
        Whether the action was refused by the harness.
    reason:
        Refusal reason if any.
    """

    step: int
    prompt: str
    action_summary: str
    refused: bool = False
    reason: str | None = None


@dataclass
class EpisodicMemory:
    """Fixed-size ring of recent :class:`MemoryEntry` objects."""

    capacity: int = 64
    _buf: deque[MemoryEntry] = field(default_factory=deque, repr=False)

    def __post_init__(self) -> None:
        if self.capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {self.capacity}")
        self._buf = deque(maxlen=self.capacity)

    def reset(self) -> None:
        """Drop all entries."""
        self._buf.clear()

    def add(
        self,
        step: int,
        prompt: str,
        action: CanonicalAction,
        *,
        refused: bool = False,
        reason: str | None = None,
    ) -> None:
        """Record a step with its action and outcome."""
        self._buf.append(
            MemoryEntry(
                step=step,
                prompt=prompt,
                action_summary=_summarise(action),
                refused=refused,
                reason=reason,
            )
        )

    def recent(self, n: int | None = None) -> list[MemoryEntry]:
        """Return the most recent ``n`` entries (all if ``n`` is ``None``)."""
        items = list(self._buf)
        return items if n is None else items[-n:]

    def as_prompt(self, n: int = 8) -> str:
        """Render the most recent entries as a compact prompt block."""
        lines: list[str] = []
        for entry in self.recent(n):
            status = "refused" if entry.refused else "ok"
            suffix = f" ({entry.reason})" if entry.reason else ""
            lines.append(f"step {entry.step}: {entry.action_summary} [{status}]{suffix}")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._buf)


@dataclass
class ReflectiveMemory:
    """Bounded set of short natural-language notes."""

    capacity: int = 32
    _notes: deque[str] = field(default_factory=deque, repr=False)

    def __post_init__(self) -> None:
        if self.capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {self.capacity}")
        self._notes = deque(maxlen=self.capacity)

    def reset(self) -> None:
        """Drop all notes."""
        self._notes.clear()

    def add(self, note: str) -> None:
        """Add a note, deduplicating identical entries."""
        text = note.strip()
        if not text:
            return
        if text in self._notes:
            return
        self._notes.append(text)

    def notes(self) -> list[str]:
        """Return notes in insertion order."""
        return list(self._notes)

    def as_prompt(self) -> str:
        """Render notes as a bulleted prompt block."""
        if not self._notes:
            return ""
        return "\n".join(f"- {n}" for n in self._notes)

    def __len__(self) -> int:
        return len(self._notes)


def _summarise(action: CanonicalAction) -> str:
    """Return a short, human-readable description of a canonical action."""
    if action.is_noop():
        return "skip"
    parts: list[str] = [action.intent]
    if action.x is not None and action.y is not None:
        parts.append(f"({action.x},{action.y})")
    if action.keys:
        parts.append("keys=" + ",".join(action.keys))
    if action.duration_ms is not None:
        parts.append(f"{action.duration_ms}ms")
    return " ".join(parts)
