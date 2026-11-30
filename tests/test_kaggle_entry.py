"""Unit tests for the Kaggle submission entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gga_agent.actions.base import CanonicalAction
from gga_agent.kaggle.agent_entry import Agent
from gga_agent.kaggle.notebook_cell import write_agent
from scripts.make_submission_agent import render_agent_source


def test_agent_step_returns_harness_action(jpeg_frame: bytes) -> None:
    agent = Agent(policy="heuristic")
    obs = _FakeObs(jpeg_frame)
    action = agent.step(obs, tools=[])
    assert hasattr(action, "tool")
    assert hasattr(action, "params")


def test_agent_handles_broken_policy(jpeg_frame: bytes) -> None:
    class ExplodingPolicy:
        def reset(self) -> None:
            pass

        def act(self, obs: Any) -> CanonicalAction:
            raise RuntimeError("boom")

        def observe_outcome(self, obs: Any) -> None:
            pass

    agent = Agent(policy="heuristic")
    agent._policy = ExplodingPolicy()  # type: ignore[assignment]
    obs = _FakeObs(jpeg_frame)
    action = agent.step(obs, tools=[])
    assert action.tool == "skip"


def test_write_agent(tmp_path: Path) -> None:
    path = tmp_path / "agent.py"
    write_agent(str(path))
    assert path.is_file()
    content = path.read_text()
    assert "from gga_agent.kaggle.agent_entry import Agent" in content


def test_render_agent_source() -> None:
    source = render_agent_source("configs/default.yaml")
    assert "configs/default.yaml" in source
    assert "from gga_agent.kaggle.agent_entry import Agent" in source


class _FakeObs:
    def __init__(self, image: bytes) -> None:
        self.image = image
        self.frames = [image]
        self.history: list[bytes] = []
        self.info = {
            "description": "test",
            "controls": {},
            "remaining_s": 100.0,
            "width": 640,
            "height": 480,
        }
        self.last_action = {"tool": "skip", "params": {}, "refused": False}
        self.elapsed_s = 1.0
