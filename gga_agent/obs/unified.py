"""Module docstring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from gga_agent.obs.frame_adapter import FrameAdapter
from gga_agent.obs.text_adapter import ParsedActionFeedback, ParsedBrief, TextAdapter
from gga_agent.utils.logging import get_logger

__all__ = ["UnifiedObservation", "UnifiedObservationBuilder"]

_LOG = get_logger(__name__)

_NEW_GAME_THRESHOLD_S: float = 0.25


@dataclass(frozen=True)
class UnifiedObservation:
    """Policy-facing observation.

    Attributes:
    ----------
    frame:
        ``(C * stack, H, W)`` float32 in ``[0, 1]``.
    brief:
        Parsed game brief.
    feedback:
        Parsed last-action feedback.
    prompt:
        Prompt-ready string combining brief and feedback.
    elapsed_s:
        Seconds elapsed in the current game.
    step:
        Monotonic step counter for the current game.
    new_game:
        ``True`` if this observation starts a new game (``elapsed_s`` reset).
    """

    frame: np.ndarray
    brief: ParsedBrief
    feedback: ParsedActionFeedback
    prompt: str
    elapsed_s: float
    step: int
    new_game: bool


@dataclass
class UnifiedObservationBuilder:
    """Build :class:`UnifiedObservation` from raw harness observations.

    Parameters
    ----------
    frame_adapter:
        Adapter producing the stacked frame tensor.
    text_adapter:
        Adapter producing the parsed brief and feedback.
    """

    frame_adapter: FrameAdapter = field(default_factory=FrameAdapter)
    text_adapter: TextAdapter = field(default_factory=TextAdapter)
    _step: int = field(default=0, init=False, repr=False)
    _last_elapsed: float = field(default=0.0, init=False, repr=False)

    def reset(self) -> None:
        """Reset all per-game state."""
        self.frame_adapter.reset()
        self.text_adapter.reset()
        self._step = 0
        self._last_elapsed = 0.0

    def build(self, obs: Any) -> UnifiedObservation:
        """Adapt a raw observation into a :class:`UnifiedObservation`.

        Parameters
        ----------
        obs:
            Raw observation from the harness.

        Returns:
        -------
        UnifiedObservation
            Composed observation ready for a policy.
        """
        elapsed = float(getattr(obs, "elapsed_s", 0.0) or 0.0)
        new_game = self._last_elapsed > 0.0 and elapsed < _NEW_GAME_THRESHOLD_S
        if new_game:
            _LOG.info("new game detected (elapsed_s=%.3f); resetting adapters", elapsed)
            self.reset()

        frame = self.frame_adapter.adapt(obs)
        brief, feedback = self.text_adapter.adapt(obs)
        prompt = self.text_adapter.to_prompt(brief, feedback)
        self._last_elapsed = elapsed
        self._step += 1

        return UnifiedObservation(
            frame=frame,
            brief=brief,
            feedback=feedback,
            prompt=prompt,
            elapsed_s=elapsed,
            step=self._step,
            new_game=new_game,
        )
