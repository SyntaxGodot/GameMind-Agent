"""Unit tests for the action layer."""

from __future__ import annotations

import numpy as np
import pytest
from gga_agent.actions.adapters import ActionAdapter
from gga_agent.actions.base import CanonicalAction
from gga_agent.actions.space import ActionSpace
from gga_agent.actions.tools import NAMED_KEYS, TOOL_NAMES


@pytest.fixture
def adapter() -> ActionAdapter:
    return ActionAdapter(viewport_width=640, viewport_height=480)


def test_tool_names_count() -> None:
    assert len(TOOL_NAMES) == 11
    assert "skip" in TOOL_NAMES
    assert "sequence" in TOOL_NAMES


def test_noop_to_harness(adapter: ActionAdapter) -> None:
    tool, params = adapter.to_tool_params(CanonicalAction.noop())
    assert tool == "skip"
    assert params == {}


def test_click_bounds_coordinates(adapter: ActionAdapter) -> None:
    tool, params = adapter.to_tool_params(CanonicalAction(intent="click", x=1000, y=-5))
    assert tool == "click"
    assert params["x"] == 639
    assert params["y"] == 0
    assert params["button"] == "left"


def test_drag_requires_end_coordinates(adapter: ActionAdapter) -> None:
    with pytest.raises(ValueError):
        adapter.to_tool_params(CanonicalAction(intent="drag", x=10, y=10))


def test_drag_ok(adapter: ActionAdapter) -> None:
    tool, params = adapter.to_tool_params(
        CanonicalAction(intent="drag", x=10, y=10, end_x=100, end_y=100)
    )
    assert tool == "drag"
    assert params["x2"] == 100
    assert params["y2"] == 100


def test_press_key(adapter: ActionAdapter) -> None:
    tool, params = adapter.to_tool_params(CanonicalAction(intent="press_key", keys=("Space",)))
    assert tool == "press_key"
    assert params["key"] == "Space"


def test_wait_positive_duration(adapter: ActionAdapter) -> None:
    tool, params = adapter.to_tool_params(CanonicalAction(intent="wait", duration_ms=200))
    assert tool == "wait"
    assert params["duration_ms"] == 200

    with pytest.raises(ValueError):
        adapter.to_tool_params(CanonicalAction(intent="wait", duration_ms=0))


def test_from_harness_dict(adapter: ActionAdapter) -> None:
    a = adapter.from_harness({"tool": "skip", "params": {}})
    assert a.is_noop()

    b = adapter.from_harness({"tool": "click", "params": {"x": 10, "y": 20}})
    assert b.intent == "click"
    assert b.x == 10
    assert b.y == 20


def test_from_harness_unknown_tool(adapter: ActionAdapter) -> None:
    a = adapter.from_harness({"tool": "not-a-tool", "params": {}})
    assert a.is_noop()


def test_discrete_space_size() -> None:
    space = ActionSpace(mode="discrete")
    n = space.n_discrete()
    assert n >= len(TOOL_NAMES)


def test_continuous_space_decode() -> None:
    space = ActionSpace(mode="continuous")
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    action = space.from_policy_output(vec)
    assert action.intent == "click"
    assert 0 <= action.x < 640
    assert 0 <= action.y < 480


def test_structured_space_decode() -> None:
    space = ActionSpace(mode="structured")
    out = {"intent": 4, "x": 100, "y": 100, "key": 0}
    action = space.from_policy_output(out)
    assert action.intent == "press_key"
    assert action.keys == (NAMED_KEYS[0],)


def test_sequence_to_harness_params(adapter: ActionAdapter) -> None:
    action = CanonicalAction(
        intent="sequence",
        steps=(
            (200, "hold_keys", {"keys": ["ArrowRight"]}),
            (150, "click", {"x": 100, "y": 120}),
            (0, "key_up", {"key": "ArrowRight"}),
        ),
    )
    tool, params = adapter.to_tool_params(action)
    assert tool == "sequence"
    steps = params["steps"]
    assert len(steps) == 3
    assert steps[0] == {"duration_ms": 200, "keys": ["ArrowRight"]}
    assert steps[1] == {"duration_ms": 150, "x": 100, "y": 120, "buttons": ["left"]}
    assert steps[2] == {"duration_ms": 0, "keys": []}
