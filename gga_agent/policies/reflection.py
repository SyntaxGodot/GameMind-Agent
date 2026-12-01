"""Module docstring."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from gga_agent.policies.memory import EpisodicMemory, ReflectiveMemory
from gga_agent.utils.logging import get_logger

__all__ = ["ReflectionConfig", "ReflectionLoop"]

_LOG = get_logger(__name__)

ReflectionFn = Callable[[str, EpisodicMemory], list[str]]


@dataclass(frozen=True)
class ReflectionConfig:
    """Scheduling parameters for reflection.

    Attributes:
    ----------
    every_n_steps:
        Trigger reflection every N steps.
    on_refusal_streak:
        Trigger reflection after this many consecutive refusals.
    max_notes_per_call:
        Cap on notes accepted from a single backend call.
    max_prompt_entries:
        Number of recent episodic entries included in the reflection prompt.
    """

    every_n_steps: int = 8
    on_refusal_streak: int = 3
    max_notes_per_call: int = 5
    max_prompt_entries: int = 8


@dataclass
class ReflectionLoop:
    """Decide when to reflect, build the prompt, and merge returned notes.

    Parameters
    ----------
    config:
        Scheduling parameters.
    episodic:
        Source memory of recent steps.
    reflective:
        Destination memory for distilled notes.
    reflect_fn:
        Backend callable ``(prompt, episodic) -> list[str]``. May return an
        empty list to indicate "nothing useful".
    """

    config: ReflectionConfig = field(default_factory=ReflectionConfig)
    episodic: EpisodicMemory = field(default_factory=EpisodicMemory)
    reflective: ReflectiveMemory = field(default_factory=ReflectiveMemory)
    reflect_fn: ReflectionFn | None = None
    _steps_since: int = field(default=0, init=False, repr=False)
    _refusal_streak: int = field(default=0, init=False, repr=False)

    def reset(self) -> None:
        """Reset counters for a new game."""
        self._steps_since = 0
        self._refusal_streak = 0

    def record(self, *, refused: bool) -> None:
        """Update schedule counters after a step."""
        self._steps_since += 1
        if refused:
            self._refusal_streak += 1
        else:
            self._refusal_streak = 0

    def should_reflect(self) -> bool:
        """Return whether a reflection pass is due."""
        if self.reflect_fn is None:
            return False
        if self._refusal_streak >= self.config.on_refusal_streak:
            return True
        return self._steps_since >= self.config.every_n_steps

    def maybe_reflect(self) -> list[str]:
        """Run reflection if due, merge notes, and return the notes added.

        Returns:
        -------
        list[str]
            Notes accepted into the reflective memory this call.
        """
        if not self.should_reflect():
            return []
        if self.reflect_fn is None:
            return []

        prompt = self.build_prompt()
        try:
            notes = self.reflect_fn(prompt, self.episodic) or []
        except Exception as exc:
            _LOG.warning("reflection backend failed: %s", exc)
            self._reset_schedule()
            return []

        accepted: list[str] = []
        for note in notes[: self.config.max_notes_per_call]:
            self.reflective.add(note)
            accepted.append(note)
        self._reset_schedule()
        if accepted:
            _LOG.info("reflection added %d note(s)", len(accepted))
        return accepted

    def build_prompt(self) -> str:
        """Build the reflection prompt from recent episodic memory."""
        recent = self.episodic.as_prompt(self.config.max_prompt_entries)
        prior = self.reflective.as_prompt()
        parts = [
            "You are refining short notes that help an agent play an unfamiliar game.",
            "Recent attempts:",
            recent or "(none)",
        ]
        if prior:
            parts.extend(["Existing notes:", prior])
        parts.append("Return 1-3 short notes (one per line) about what works or what to avoid.")
        return "\n".join(parts)

    def _reset_schedule(self) -> None:
        self._steps_since = 0
        self._refusal_streak = 0
