"""Unit tests for the Gymnasium environment wrapper."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from gga_agent.actions.space import ActionSpace
from gga_agent.env.wrappers import GameEnv
from tests.conftest import FakeObservation


@dataclass
class FakeHarness:
    """Minimal harness stub used by GameEnv tests."""

    observation: Any
    steps: int = 0
    _current: Any = field(init=False)

    def __post_init__(self) -> None:
        self._current = self.observation

    def reset(self, *, seed: int | None = None) -> None:
        self.steps = 0

    def step(self, action: Any) -> Any:
        self.steps += 1
        return self._current

    def close(self) -> None:
        self.steps = -1


def _fake_factory(obs: FakeObservation) -> Any:
    def factory() -> FakeHarness:
        return FakeHarness(observation=obs)

    return factory


def test_game_env_reset(jpeg_frame: bytes) -> None:
    obs = FakeObservation(image=jpeg_frame)
    env = GameEnv(
        harness_factory=_fake_factory(obs),
        viewport_width=640,
        viewport_height=480,
        stack=4,
    )
    frame, info = env.reset()
    assert frame.shape[0] == 12
    assert "prompt" in info


def test_game_env_step(jpeg_frame: bytes) -> None:
    obs = FakeObservation(image=jpeg_frame)
    env = GameEnv(
        harness_factory=_fake_factory(obs),
        action_space=ActionSpace(mode="structured"),
        stack=2,
    )
    env.reset()
    frame, reward, terminated, truncated, info = env.step({"intent": 0, "x": 0, "y": 0, "key": 0})
    assert frame.shape[0] == 6
    assert reward == 0.0
    assert not terminated
    assert not truncated
    assert "canonical_action" in info


def test_game_env_close(jpeg_frame: bytes) -> None:
    obs = FakeObservation(image=jpeg_frame)
    env = GameEnv(harness_factory=_fake_factory(obs))
    env.reset()
    env.close()
    assert env._harness is None


def test_game_env_failure_falls_back(jpeg_frame: bytes) -> None:
    class BrokenHarness(FakeHarness):
        def step(self, action: Any) -> Any:
            raise RuntimeError("boom")

    def factory() -> BrokenHarness:
        return BrokenHarness(observation=FakeObservation(image=jpeg_frame))

    env = GameEnv(harness_factory=factory, stack=2)
    env.reset()
    frame, *_ = env.step(np.zeros(4, dtype=np.float32))
    assert frame.shape[0] == 6
