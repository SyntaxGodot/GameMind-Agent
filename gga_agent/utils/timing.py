"""Module docstring."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Final

from gga_agent.utils.logging import get_logger

__all__ = [
    "DECISION_INTERVAL_FRAMES",
    "DECISION_INTERVAL_S",
    "DEFAULT_FPS",
    "HARD_DECISION_LIMIT_S",
    "DecisionClock",
]

_LOG = get_logger(__name__)

DECISION_INTERVAL_FRAMES: Final[int] = 4
DEFAULT_FPS: Final[int] = 20
DECISION_INTERVAL_S: Final[float] = DECISION_INTERVAL_FRAMES / DEFAULT_FPS
HARD_DECISION_LIMIT_S: Final[float] = 90.0


@dataclass
class DecisionClock:
    """Monotonic clock for tracking per-decision and per-episode time budgets.

    Typical use inside a policy::

        clock = DecisionClock()
        clock.start_decision()
        ... think ...
        clock.end_decision()
        if clock.decision_over_budget(0.9):
            log.warning("policy used %.3fs of %.3fs budget",
                        clock.last_decision_s, DECISION_INTERVAL_S)

    Parameters
    ----------
    decision_interval_s:
        Nominal time between decision points. Defaults to the competition
        cadence (200 ms).
    hard_limit_s:
        Hard wall-clock limit per decision before the harness ends the game.
        Defaults to 90 s.
    """

    decision_interval_s: float = DECISION_INTERVAL_S
    hard_limit_s: float = HARD_DECISION_LIMIT_S
    _t0: float | None = field(default=None, repr=False)
    _episode_start: float = field(default_factory=time.monotonic, repr=False)
    last_decision_s: float = field(default=0.0, init=False)
    decisions: int = field(default=0, init=False)

    def reset_episode(self) -> None:
        """Reset per-episode counters (call when a new game starts)."""
        self._episode_start = time.monotonic()
        self.decisions = 0
        self.last_decision_s = 0.0

    def start_decision(self) -> None:
        """Mark the start of the agent's thinking time for this decision."""
        self._t0 = time.monotonic()

    def end_decision(self) -> float:
        """Mark the end of thinking and return the elapsed time in seconds."""
        if self._t0 is None:
            raise RuntimeError("end_decision() called before start_decision()")
        elapsed = time.monotonic() - self._t0
        self.last_decision_s = elapsed
        self.decisions += 1
        self._t0 = None
        if elapsed > self.decision_interval_s:
            _LOG.debug(
                "decision #%d took %.3fs (cadence %.3fs); reply will land later but is not dropped",
                self.decisions,
                elapsed,
                self.decision_interval_s,
            )
        return elapsed

    def decision_over_budget(self, fraction: float = 1.0) -> bool:
        """Return whether the last decision used more than ``fraction`` of the cadence.

        Parameters
        ----------
        fraction:
            Multiplier on :attr:`decision_interval_s`. ``1.0`` means "over cadence",
            ``0.9`` leaves a 10% safety margin.

        Returns:
        -------
        bool
            ``True`` if ``last_decision_s > fraction * decision_interval_s``.
        """
        return self.last_decision_s > fraction * self.decision_interval_s

    def near_hard_limit(self) -> bool:
        """Return whether the current in-flight decision is close to the hard limit.

        Only meaningful between :meth:`start_decision` and :meth:`end_decision`.
        """
        if self._t0 is None:
            return False
        return (time.monotonic() - self._t0) > 0.8 * self.hard_limit_s

    def elapsed_episode_s(self) -> float:
        """Return wall-clock seconds since :meth:`reset_episode` was last called."""
        return time.monotonic() - self._episode_start
