"""Module docstring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from gga_agent.actions.base import CanonicalAction
from gga_agent.actions.tools import NAMED_KEYS
from gga_agent.obs.unified import UnifiedObservation
from gga_agent.policies.base import BasePolicy

__all__ = ["HeuristicPolicy"]

HeuristicMode = Literal["random", "scripted"]

_SAFE_INTENTS: tuple[str, ...] = ("click", "move", "press_key", "wait", "skip")


@dataclass
class HeuristicPolicy(BasePolicy):
    """Random or scripted policy.

    Parameters
    ----------
    mode:
        ``"random"`` or ``"scripted"``.
    seed:
        Seed for the numpy RNG used in ``"random"`` mode.
    script:
        Tuple of canonical actions cycled in ``"scripted"`` mode. Ignored in
        ``"random"`` mode. If empty, ``"scripted"`` falls back to ``"random"``.
    """

    mode: HeuristicMode = "random"
    seed: int = 0
    script: tuple[CanonicalAction, ...] = ()
    _rng: np.random.Generator = field(init=False, repr=False)
    _script_idx: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._script_idx = 0

    def reset(self) -> None:
        """Reseed the RNG and reset the script cursor for a new game."""
        self._rng = np.random.default_rng(self.seed)
        self._script_idx = 0

    def act(self, obs: UnifiedObservation) -> CanonicalAction:
        """Choose an action based on the configured mode.

        Parameters
        ----------
        obs:
            Unified observation. Only the viewport size is consulted.

        Returns:
        -------
        CanonicalAction
            A safe action bounded to the viewport.
        """
        if self.mode == "scripted" and self.script:
            action = self.script[self._script_idx % len(self.script)]
            self._script_idx += 1
            return action
        return self._random_action(obs)

    def _random_action(self, obs: UnifiedObservation) -> CanonicalAction:
        width, height = self._viewport(obs)
        intent = _SAFE_INTENTS[int(self._rng.integers(0, len(_SAFE_INTENTS)))]
        if intent == "skip":
            return CanonicalAction.noop()
        if intent == "wait":
            return CanonicalAction(intent="wait", duration_ms=int(self._rng.integers(100, 400)))
        if intent == "press_key":
            key = NAMED_KEYS[int(self._rng.integers(0, len(NAMED_KEYS)))]
            return CanonicalAction(intent="press_key", keys=(key,))
        x = int(self._rng.integers(0, width))
        y = int(self._rng.integers(0, height))
        return CanonicalAction(intent=intent, x=x, y=y)  # type: ignore[arg-type]

    @staticmethod
    def _viewport(obs: UnifiedObservation) -> tuple[int, int]:
        if obs.brief.viewport is not None:
            return obs.brief.viewport
        return (640, 480)

    @classmethod
    def from_config(cls, cfg: Any) -> HeuristicPolicy:
        """Build from a config object with ``mode``, ``seed``, ``script`` fields."""
        script_raw = getattr(cfg, "script", ()) or ()
        script = tuple(script_raw) if script_raw else ()
        return cls(
            mode=getattr(cfg, "mode", "random"),
            seed=int(getattr(cfg, "seed", 0)),
            script=script,
        )
