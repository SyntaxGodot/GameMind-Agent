from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

import pytest
from PIL import Image


@dataclass
class FakeObservation:
    """Minimal observation stand-in with the attributes our code reads."""

    image: bytes
    frames: list[bytes] = field(default_factory=list)
    history: list[bytes] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)
    last_action: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0


def _encode_jpeg(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def jpeg_frame() -> bytes:
    """A small solid-color JPEG."""
    return _encode_jpeg(64, 48, (10, 20, 30))


@pytest.fixture
def fake_obs(jpeg_frame: bytes) -> FakeObservation:
    """A fake observation suitable for adapter tests."""
    return FakeObservation(
        image=jpeg_frame,
        info={
            "description": "reach the goal",
            "controls": {"ArrowRight": "move right", "Space": "jump"},
            "remaining_s": 540.0,
            "width": 640,
            "height": 480,
        },
        last_action={"tool": "click", "params": {"x": 10, "y": 20}, "refused": False},
        elapsed_s=0.0,
    )
