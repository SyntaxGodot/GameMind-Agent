"""Unit tests for the observation adapters."""

from __future__ import annotations

import numpy as np
import pytest

from gga_agent.obs.base import decode_jpeg, ensure_hwc_uint8, normalize_to_unit
from gga_agent.obs.frame_adapter import FrameAdapter, FrameStack
from gga_agent.obs.text_adapter import TextAdapter
from gga_agent.obs.unified import UnifiedObservationBuilder
from tests.conftest import FakeObservation


def test_decode_jpeg(jpeg_frame: bytes) -> None:
    arr = decode_jpeg(jpeg_frame)
    assert arr.shape == (48, 64, 3)
    assert arr.dtype == np.uint8


def test_decode_jpeg_invalid() -> None:
    with pytest.raises(ValueError):
        decode_jpeg(b"not an image")


def test_ensure_hwc_uint8() -> None:
    arr = np.zeros((10, 10, 3), dtype=np.float32)
    out = ensure_hwc_uint8(arr)
    assert out.dtype == np.uint8
    assert out.shape == (10, 10, 3)

    with pytest.raises(ValueError):
        ensure_hwc_uint8(np.zeros((10, 10)))

    with pytest.raises(ValueError):
        ensure_hwc_uint8(np.zeros((10, 10, 5)))


def test_normalize_to_unit() -> None:
    arr = np.full((4, 4, 3), 255, dtype=np.uint8)
    out = normalize_to_unit(arr)
    assert out.dtype == np.float32
    assert np.allclose(out, 1.0)


def test_frame_stack_fill(jpeg_frame: bytes) -> None:
    frame = decode_jpeg(jpeg_frame)
    stack = FrameStack(length=3)
    stack.push(frame)
    out = stack.as_array()
    assert out.shape == (9, 48, 64)
    assert out.dtype == np.float32


def test_frame_stack_empty_raises() -> None:
    with pytest.raises(RuntimeError):
        FrameStack(length=3).as_array()


def test_frame_adapter_stacks(jpeg_frame: bytes) -> None:
    adapter = FrameAdapter(stack=2)
    obs = FakeObservation(image=jpeg_frame, frames=[jpeg_frame])
    out = adapter.adapt(obs)
    assert out.shape == (6, 48, 64)


def test_text_adapter_parses(fake_obs: FakeObservation) -> None:
    adapter = TextAdapter()
    brief, feedback = adapter.adapt(fake_obs)
    assert brief.description == "reach the goal"
    assert brief.controls["ArrowRight"] == "move right"
    assert brief.remaining_s == 540.0
    assert brief.viewport == (640, 480)
    assert feedback.tool == "click"
    assert feedback.refused is False

    prompt = adapter.to_prompt(brief, feedback)
    assert "Objective: reach the goal" in prompt
    assert "Controls:" in prompt


def test_unified_builder_detects_new_game(jpeg_frame: bytes) -> None:
    builder = UnifiedObservationBuilder()
    obs = FakeObservation(image=jpeg_frame, elapsed_s=10.0)
    first = builder.build(obs)
    assert first.new_game is False
    assert first.frame.shape[0] == 12

    obs.elapsed_s = 0.0
    second = builder.build(obs)
    assert second.new_game is True