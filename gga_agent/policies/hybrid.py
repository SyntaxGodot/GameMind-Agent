"""The Ultimate Hybrid Policy.

Combines visual tracking, sequence execution, VLM reasoning, and online combat training.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gga_agent.actions.base import CanonicalAction
from gga_agent.obs.unified import UnifiedObservation
from gga_agent.policies.base import BasePolicy
from gga_agent.policies.combat_trainer import CombatTrainer
from gga_agent.policies.vlm_backend import LLaVABackend
from gga_agent.utils.logging import get_logger

__all__ = ["HybridPolicy"]

_LOG = get_logger(__name__)


@dataclass
class HybridPolicy(BasePolicy):
    """Combines combat trainer, VLM, and vision tracking."""

    seed: int = 0
    use_vlm: bool = True
    _combat_trainer: CombatTrainer = field(default_factory=CombatTrainer)
    _vlm: LLaVABackend | None = field(default=None, init=False, repr=False)
    _last_action: CanonicalAction | None = field(default=None, init=False, repr=False)
    _step_count: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.use_vlm:
            try:
                self._vlm = LLaVABackend()
            except Exception as exc:
                _LOG.warning("Failed to load VLM (%s); falling back to vision tracking", exc)
                self._vlm = None

    def reset(self) -> None:
        """Reset step counter and combat trainer state for a new game."""
        self._step_count = 0
        self._last_action = None
        self._combat_trainer.reset()

    def act(self, obs: UnifiedObservation) -> CanonicalAction:
        """Select an action using combat weights, optional VLM, or visual tracking."""
        self._step_count += 1

        # 1. If in combat, use trained weights
        if self._combat_trainer._battle_active:
            action = self._combat_action(obs)
        # 2. Every 10 steps, ask the VLM for a high-level plan
        elif self._vlm is not None and self._step_count % 10 == 0:
            action = self._vlm_action(obs)
        # 3. Otherwise, use smooth visual tracking
        else:
            action = self._tracking_sequence(obs)

        self._last_action = action
        return action

    def observe_outcome(self, obs: UnifiedObservation, score: float = 0.0) -> None:
        """Forward the last action and current score to the combat trainer."""
        if self._last_action is not None:
            self._combat_trainer.observe(obs, self._last_action, score)

    def _combat_action(self, obs: UnifiedObservation) -> CanonicalAction:
        """Use the highest weighted action from the CombatTrainer."""
        width, height = self._viewport(obs)
        candidates = [
            CanonicalAction(intent="click", x=width // 2, y=height // 2),  # Attack
            CanonicalAction(intent="press_key", keys=("Space",)),  # Block/Jump
            CanonicalAction(intent="press_key", keys=("ArrowLeft",)),  # Dodge
        ]
        return max(candidates, key=self._combat_trainer.get_combat_weight)

    def _vlm_action(self, obs: UnifiedObservation) -> CanonicalAction:
        """Use the VLM to generate a rich action."""
        if self._vlm is None:
            return self._tracking_sequence(obs)
        prompt = (
            f"You are playing a game. {obs.prompt}\n"
            "What is the best tool and parameters to use next?"
        )
        latest_frame = obs.frame[-3:, :, :] if obs.frame.shape[0] >= 3 else obs.frame[-1:, :, :]
        raw = self._vlm.decide(prompt, latest_frame)

        try:
            tool = raw.get("tool", "skip")
            params = raw.get("params", {}) or {}
            width, height = self._viewport(obs)
            if tool == "click":
                return CanonicalAction(
                    intent="click",
                    x=int(params.get("x", width // 2)),
                    y=int(params.get("y", height // 2)),
                )
            if tool == "press_key":
                return CanonicalAction(intent="press_key", keys=(str(params.get("key", "Space")),))
        except Exception:
            pass
        return CanonicalAction.noop()

    def _tracking_sequence(self, obs: UnifiedObservation) -> CanonicalAction:
        """Smooth movement using sequences and visual tracking."""
        latest_frame = obs.frame[-3:, :, :] if obs.frame.shape[0] >= 3 else obs.frame[-1:, :, :]
        img = np.transpose(latest_frame, (1, 2, 0))

        # Color variance tracking
        pixels = img.reshape(-1, img.shape[2])
        mean_color = np.mean(pixels, axis=0)
        distances = np.linalg.norm(pixels - mean_color, axis=1)
        player_idx = np.argmax(distances)
        _y, x = np.unravel_index(player_idx, img.shape[:2])

        width, _height = self._viewport(obs)
        actual_x = int((x / img.shape[1]) * width)

        key = "ArrowRight" if actual_x < width // 2 else "ArrowLeft"
        steps = (
            (400, "hold_keys", {"keys": [key]}),
            (200, "hold_keys", {"keys": [key, "Space"]}),
            (0, "key_up", {"key": key}),
        )
        return CanonicalAction(intent="sequence", steps=steps)

    @staticmethod
    def _viewport(obs: UnifiedObservation) -> tuple[int, int]:
        if obs.brief.viewport is not None:
            return obs.brief.viewport
        return (640, 480)
