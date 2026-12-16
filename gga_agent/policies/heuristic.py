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

HeuristicMode = Literal["random", "scripted", "explorer", "image"]

_SAFE_INTENTS: tuple[str, ...] = ("click", "move", "press_key", "wait", "skip")


@dataclass
class HeuristicPolicy(BasePolicy):
    """Random, scripted, explorer, or image policy."""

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

        if self.mode == "image":
            return self._image_action(obs)

        return self._random_action(obs)

    def _explorer_action(self) -> CanonicalAction:
        """Use the sequence tool to hold a key for 1 second while thinking."""
        # Hold Right Arrow for 800ms, jump with Space for 200ms, then release.
        steps = (
            (800, "hold_keys", {"keys": ["ArrowRight"]}),
            (200, "hold_keys", {"keys": ["ArrowRight", "Space"]}),
            (0, "key_up", {"key": "ArrowRight"}),
        )
        return CanonicalAction(intent="sequence", steps=steps)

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

    def _image_action(self, obs: UnifiedObservation) -> CanonicalAction:
        """A simple vision heuristic: click the brightest spot in the frame."""
        # obs.frame is a (C*stack, H, W) float tensor in [0, 1]
        # We just need the most recent frame (the last 3 channels if RGB)
        latest_frame = obs.frame[-3:, :, :] if obs.frame.shape[0] >= 3 else obs.frame[-1:, :, :]

        # Convert to (H, W, C)
        img = np.transpose(latest_frame, (1, 2, 0))

        # Find the brightest pixel (sum of RGB channels)
        brightness = np.sum(img, axis=2)
        y, x = np.unravel_index(np.argmax(brightness), brightness.shape)

        # Convert back to absolute coordinates based on viewport
        width, height = self._viewport(obs)
        actual_x = int((x / img.shape[1]) * width)
        actual_y = int((y / img.shape[0]) * height)

        # Click the brightest spot
        return CanonicalAction(intent="click", x=actual_x, y=actual_y)

    def _tracking_action(self, obs: UnifiedObservation) -> CanonicalAction:
        """Track the most distinct object (the player) and move towards the center."""
        # Get latest frame (H, W, C)
        latest_frame = obs.frame[-3:, :, :] if obs.frame.shape[0] >= 3 else obs.frame[-1:, :, :]
        img = np.transpose(latest_frame, (1, 2, 0))

        # Calculate color variance to find the most distinct object
        # (Backgrounds are usually uniform, players are colorful)
        pixels = img.reshape(-1, img.shape[2])
        mean_color = np.mean(pixels, axis=0)
        distances = np.linalg.norm(pixels - mean_color, axis=1)

        # Find the pixel furthest from the background average
        player_idx = np.argmax(distances)
        _y, x = np.unravel_index(player_idx, img.shape[:2])

        width, _height = self._viewport(obs)
        actual_x = int((x / img.shape[1]) * width)

        # If player is on the left, move right. If on the right, move left.
        if actual_x < width // 2:
            return CanonicalAction(intent="press_key", keys=("ArrowRight",))
        return CanonicalAction(intent="press_key", keys=("ArrowLeft",))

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
