"""The Ultimate Hybrid Policy.

Combines start/restart openers, motion-guided target tracking, sequence
execution, optional VLM reasoning, and online UCB combat training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from gga_agent.actions.base import CanonicalAction
from gga_agent.obs.unified import UnifiedObservation
from gga_agent.policies.base import BasePolicy
from gga_agent.policies.combat_trainer import CombatTrainer
from gga_agent.utils.logging import get_logger

if TYPE_CHECKING:
    from gga_agent.policies.vlm_backend import LLaVABackend

__all__ = ["HybridPolicy"]

_LOG = get_logger(__name__)

_RESTART_CODES = frozenset({"reload", "relaunch"})


@dataclass
class HybridPolicy(BasePolicy):
    """Combines combat trainer, VLM, and motion-guided vision tracking."""

    seed: int = 0
    use_vlm: bool = True
    _combat_trainer: CombatTrainer = field(default_factory=CombatTrainer)
    _vlm: LLaVABackend | None = field(default=None, init=False, repr=False)
    _last_action: CanonicalAction | None = field(default=None, init=False, repr=False)
    _step_count: int = field(default=0, init=False, repr=False)
    _opener_idx: int = field(default=0, init=False, repr=False)
    _restarts: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.use_vlm:
            try:
                from gga_agent.policies.vlm_backend import LLaVABackend

                self._vlm = LLaVABackend()
            except Exception as exc:
                _LOG.warning("Failed to load VLM (%s); falling back to vision tracking", exc)
                self._vlm = None

    def reset(self) -> None:
        """Reset step counter, opener state, and combat trainer for a new game."""
        self._step_count = 0
        self._opener_idx = 0
        self._restarts = 0
        self._last_action = None
        self._combat_trainer.reset()

    def act(self, obs: UnifiedObservation) -> CanonicalAction:
        """Select an action using openers, combat weights, optional VLM, or tracking."""
        if obs.new_game:
            self.reset()

        self._step_count += 1

        dropped = obs.feedback.raw.get("dropped") or []
        if (
            self._restarts < 2
            and isinstance(dropped, list)
            and any(isinstance(d, dict) and d.get("code") in _RESTART_CODES for d in dropped)
        ):
            self._opener_idx = 0
            self._restarts += 1

        # 0. Start-screen opener sequence (Space, Enter, centre click)
        if self._opener_idx < 3:
            action = self._opener_action(obs)
            self._opener_idx += 1
        # 1. If in combat / high motion, pick the top UCB-weighted combat tactic
        elif self._combat_trainer._battle_active:
            action = self._combat_action(obs)
        # 2. Every 10 steps, ask the VLM for a high-level plan when available
        elif self._vlm is not None and self._step_count % 10 == 0:
            action = self._vlm_action(obs)
        # 3. Otherwise, use motion + salience tracking sequences
        else:
            action = self._tracking_sequence(obs)

        self._last_action = action
        return action

    def observe_outcome(self, obs: UnifiedObservation, score: float = 0.0) -> None:
        """Forward the last action and current score to the combat trainer."""
        if self._last_action is not None:
            self._combat_trainer.observe(obs, self._last_action, score)

    def _opener_action(self, obs: UnifiedObservation) -> CanonicalAction:
        width, height = self._viewport(obs)
        if self._opener_idx == 0:
            return CanonicalAction(intent="press_key", keys=("Space",))
        if self._opener_idx == 1:
            return CanonicalAction(intent="press_key", keys=("Enter",))
        return CanonicalAction(intent="click", x=width // 2, y=height // 2)

    def _combat_action(self, obs: UnifiedObservation) -> CanonicalAction:
        """Use the highest UCB-weighted combat tactic aimed at the active target."""
        tx, ty = self._target_point(obs)
        width, _height = self._viewport(obs)
        dodge_key = "ArrowRight" if tx < width // 2 else "ArrowLeft"
        attack_key = "ArrowLeft" if dodge_key == "ArrowRight" else "ArrowRight"
        candidates = [
            CanonicalAction(intent="click", x=tx, y=ty),
            CanonicalAction(
                intent="sequence",
                steps=(
                    (200, "click", {"x": tx, "y": ty}),
                    (300, "hold_keys", {"keys": [dodge_key, "Space"]}),
                    (0, "key_up", {"key": dodge_key}),
                ),
            ),
            CanonicalAction(
                intent="sequence",
                steps=(
                    (250, "hold_keys", {"keys": [attack_key]}),
                    (200, "click", {"x": tx, "y": ty}),
                    (0, "key_up", {"key": attack_key}),
                ),
            ),
            CanonicalAction(intent="press_key", keys=("Space",), duration_ms=150),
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
        """Smooth movement and periodic aiming using visual salience + motion."""
        tx, ty = self._target_point(obs)
        width, _height = self._viewport(obs)

        key = "ArrowRight" if tx < width // 2 else "ArrowLeft"
        steps = (
            (350, "hold_keys", {"keys": [key]}),
            (200, "click", {"x": tx, "y": ty}),
            (150, "hold_keys", {"keys": [key, "Space"]}),
            (0, "key_up", {"key": key}),
        )
        return CanonicalAction(intent="sequence", steps=steps)

    def _target_point(self, obs: UnifiedObservation) -> tuple[int, int]:
        """Locate the most salient / moving pixel and map it to viewport coordinates."""
        frame = obs.frame
        latest = frame[-3:, :, :] if frame.shape[0] >= 3 else frame[-1:, :, :]
        img = np.transpose(latest, (1, 2, 0))
        pixels = img.reshape(-1, img.shape[2])
        mean_color = np.mean(pixels, axis=0)
        salience = np.linalg.norm(pixels - mean_color, axis=1).reshape(img.shape[:2])

        if frame.shape[0] >= 6:
            prev = np.transpose(frame[-6:-3, :, :], (1, 2, 0))
            motion = np.mean(np.abs(img - prev), axis=2)
            score_map = salience + 2.0 * motion
        else:
            score_map = salience

        y, x = np.unravel_index(np.argmax(score_map), score_map.shape)
        width, height = self._viewport(obs)
        tx = int(np.clip((x / max(1, img.shape[1])) * width, 0, width - 1))
        ty = int(np.clip((y / max(1, img.shape[0])) * height, 0, height - 1))
        return tx, ty

    @staticmethod
    def _viewport(obs: UnifiedObservation) -> tuple[int, int]:
        if obs.brief.viewport is not None:
            return obs.brief.viewport
        return (640, 480)
