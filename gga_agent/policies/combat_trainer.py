"""Online learning module for combat-heavy games.

This module hooks into the policy loop to detect combat (by monitoring score or
health changes) and records which actions led to winning or losing. For
heuristic agents, it adjusts action weights. For LLM agents, it injects
post-battle reflections into memory.
"""

from __future__ import annotations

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

    learning_rate: float = 0.1
    memory_size: int = 50
    _action_history: deque[CanonicalAction] = field(default_factory=lambda: deque(maxlen=50))
    _action_weights: dict[str, float] = field(default_factory=dict)
    _last_score: float = 0.0
    _battle_active: bool = False

    def observe(
        self, obs: UnifiedObservation, action: CanonicalAction, current_score: float
    ) -> None:
        """Record an action and detect combat state changes.

        Parameters
        ----------
        obs: The current observation.
        action: The action taken.
        current_score: The current game score or health value.
        """
        self._action_history.append(action)

        # Detect score changes (indicates a hit, kill, or damage taken)
        delta = current_score - self._last_score
        if abs(delta) > 0.0:
            self._battle_active = True
            self._update_weights(action, delta)
        elif self._battle_active and abs(delta) == 0.0:
            # No score change for a while, combat probably ended
            self._battle_active = False
            _LOG.info("Combat ended. Adjusted weights: %s", self._action_weights)

        self._last_score = current_score

    def _update_weights(self, action: CanonicalAction, reward: float) -> None:
        """Update action weights based on the reward (score delta)."""
        key = f"{action.intent}:{action.keys}"
        current_weight = self._action_weights.get(key, 1.0)

        # Q-learning style update (simplified)
        new_weight = current_weight + self.learning_rate * reward
        # Clamp weights to avoid runaway behavior
        self._action_weights[key] = float(np.clip(new_weight, 0.1, 5.0))

    def get_combat_weight(self, action: CanonicalAction) -> float:
        """Return the learned weight for an action (default 1.0)."""
        key = f"{action.intent}:{action.keys}"
        return self._action_weights.get(key, 1.0)

    def reset(self) -> None:
        """Reset per-game state."""
        self._action_history.clear()
        self._last_score = 0.0
        self._battle_active = False
