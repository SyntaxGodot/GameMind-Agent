"""Heuristic and random baselines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from gga_agent.actions.base import CanonicalAction
from gga_agent.actions.tools import NAMED_KEYS
from gga_agent.obs.unified import UnifiedObservation
from gga_agent.policies.base import BasePolicy

__all__ = ["HeuristicPolicy"]

HeuristicMode = Literal["random", "scripted", "explorer"]

_SAFE_INTENTS: tuple[str, ...] = ("click", "move", "press_key", "wait", "skip")


@dataclass
class HeuristicPolicy(BasePolicy):
    """Random, scripted, or explorer policy."""

    mode: HeuristicMode = "random"
    seed: int = 0
    script: tuple[CanonicalAction, ...] = ()
    _rng: np.random.Generator = field(init=False, repr=False)
    _script_idx: int = field(default=0, init=False, repr=False)
    _step_count: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._script_idx = 0
        self._step_count = 0

    def reset(self) -> None:
        """Reseed the RNG and reset the script cursor for a new game."""
        self._rng = np.random.default_rng(self.seed)
        self._script_idx = 0
        self._step_count = 0

    def act(self, obs: UnifiedObservation) -> CanonicalAction:
        """Choose an action based on the configured mode."""
        self._step_count += 1
        
        if self.mode == "scripted" and self.script:
            action = self.script[self._script_idx % len(self.script)]
            self._script_idx += 1
            return action
            
        if self.mode == "explorer":
            return self._explorer_action()
            
        return self._random_action(obs)

    def _explorer_action(self) -> CanonicalAction:
        """A simple heuristic: move right, jump often, occasionally click."""
        # Every 5 steps, jump (press Space)
        if self._step_count % 5 == 0:
            return CanonicalAction(intent="press_key", keys=("Space",))
            
        # Every 20 steps, click somewhere in the middle of the screen
        if self._step_count % 20 == 0:
            return CanonicalAction(intent="click", x=320, y=240)
            
        # Otherwise, hold the Right Arrow key to move
        # We use duration_ms so it holds the key for 200ms (one decision tick)
        return CanonicalAction(intent="press_key", keys=("ArrowRight",), duration_ms=250)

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