"""Online learning module for combat-heavy games.

This module hooks into the policy loop to detect combat or active engagement
(via score deltas or frame-to-frame visual motion spikes) and maintains UCB1
bandit action weights so winning tactics are reinforced online.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from gga_agent.actions.base import CanonicalAction
from gga_agent.obs.unified import UnifiedObservation
from gga_agent.utils.logging import get_logger

__all__ = ["CombatTrainer"]

_LOG = get_logger(__name__)


@dataclass
class CombatTrainer:
    """Tracks combat outcomes and adjusts policy weights online."""

    learning_rate: float = 0.25
    exploration_c: float = 0.4
    memory_size: int = 50
    _action_history: deque[CanonicalAction] = field(default_factory=lambda: deque(maxlen=50))
    _action_weights: dict[str, float] = field(default_factory=dict)
    _action_counts: dict[str, int] = field(default_factory=dict)
    _total_updates: int = 0
    _last_score: float = 0.0
    _idle_steps: int = 0
    _battle_active: bool = False

    def observe(
        self, obs: UnifiedObservation, action: CanonicalAction, current_score: float
    ) -> None:
        """Record an action and update combat weights from score or motion cues.

        Parameters
        ----------
        obs:
            The current unified observation.
        action:
            The action taken on the previous decision.
        current_score:
            The current game score or health value (0.0 when unavailable).
        """
        self._action_history.append(action)

        delta = current_score - self._last_score
        motion = self._frame_motion(obs)
        refused_penalty = -0.3 if obs.feedback.refused else 0.0

        if abs(delta) > 0.0:
            self._battle_active = True
            self._idle_steps = 0
            self._update_weights(action, delta + refused_penalty)
        elif motion > 0.04 or refused_penalty < 0.0:
            self._battle_active = True
            self._idle_steps = 0
            signal = (0.15 if motion > 0.04 else 0.0) + refused_penalty
            self._update_weights(action, signal)
        elif self._battle_active:
            self._idle_steps += 1
            if self._idle_steps >= 6:
                self._battle_active = False
                _LOG.info("Combat ended. Adjusted weights: %s", self._action_weights)

        self._last_score = current_score

    @staticmethod
    def _action_key(action: CanonicalAction) -> str:
        if action.intent == "sequence" and action.steps:
            tools = ",".join(step[1] for step in action.steps[:3])
            return f"sequence:{tools}"
        return f"{action.intent}:{action.keys}"

    @staticmethod
    def _frame_motion(obs: UnifiedObservation) -> float:
        frame = obs.frame
        if frame.shape[0] < 6:
            return 0.0
        curr = frame[-3:]
        prev = frame[-6:-3]
        return float(np.mean(np.abs(curr - prev)))

    def _update_weights(self, action: CanonicalAction, reward: float) -> None:
        """Update action weights based on the reward signal."""
        key = self._action_key(action)
        current_weight = self._action_weights.get(key, 1.0)
        count = self._action_counts.get(key, 0) + 1
        self._action_counts[key] = count
        self._total_updates += 1

        new_weight = current_weight + self.learning_rate * reward
        self._action_weights[key] = float(np.clip(new_weight, 0.1, 5.0))

    def get_combat_weight(self, action: CanonicalAction) -> float:
        """Return the UCB1-adjusted weight for an action (default 1.0)."""
        key = self._action_key(action)
        base = self._action_weights.get(key, 1.0)
        count = self._action_counts.get(key, 0)
        if count == 0:
            return base + self.exploration_c
        bonus = self.exploration_c * math.sqrt(math.log(max(1, self._total_updates) + 1) / count)
        return base + bonus

    def reset(self) -> None:
        """Reset per-game state."""
        self._action_history.clear()
        self._action_weights.clear()
        self._action_counts.clear()
        self._total_updates = 0
        self._last_score = 0.0
        self._idle_steps = 0
        self._battle_active = False
