"""Module docstring."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from gga_agent.obs.base import decode_jpeg, ensure_hwc_uint8, normalize_to_unit
from gga_agent.utils.logging import get_logger

__all__ = ["FrameAdapter", "FrameStack"]

_LOG = get_logger(__name__)

_DEFAULT_STACK: Final[int] = 4


@dataclass
class FrameStack:
    """Fixed-length ring buffer of ``(H, W, 3)`` uint8 frames.

    Parameters
    ----------
    length:
        Number of frames to keep. Must be at least 1.
    """

    length: int = _DEFAULT_STACK
    _buf: deque[np.ndarray] = field(default_factory=deque, repr=False)

    def __post_init__(self) -> None:
        if self.length < 1:
            raise ValueError(f"length must be >= 1, got {self.length}")
        self._buf = deque(maxlen=self.length)

    def reset(self) -> None:
        """Drop all buffered frames."""
        self._buf.clear()

    def push(self, frame: np.ndarray) -> None:
        """Append a frame, evicting the oldest when full."""
        self._buf.append(ensure_hwc_uint8(frame))

    def __len__(self) -> int:
        return len(self._buf)

    def as_array(self) -> np.ndarray:
        """Return stacked frames as ``(C*len, H, W)`` float32 in ``[0, 1]``.

        If fewer than ``length`` frames are buffered, the oldest available
        frame is repeated to fill the stack. Returns a zero array when empty
        (with shape inferred from ``height``/``width`` if provided at
        construction time is not possible here, so an empty stack raises).
        """
        if not self._buf:
            raise RuntimeError("FrameStack is empty; push at least one frame")
        frames = list(self._buf)
        while len(frames) < self.length:
            frames.insert(0, frames[0])
        stacked = np.stack([normalize_to_unit(f) for f in frames], axis=0)
        return np.transpose(stacked, (0, 3, 1, 2)).reshape(
            self.length * stacked.shape[3], *stacked.shape[1:3]
        )


@dataclass
class FrameAdapter:
    """Adapt ``obs.image`` / ``obs.frames`` into a stacked frame tensor.

    Parameters
    ----------
    stack:
        Number of frames to stack along the channel axis.
    resize:
        Optional ``(width, height)`` target. ``None`` keeps the game viewport.
    grayscale:
        If ``True``, convert to single-channel before stacking (halves the
        channel count of the output: ``stack`` instead of ``3 * stack``).
    """

    stack: int = _DEFAULT_STACK
    resize: tuple[int, int] | None = None
    grayscale: bool = False
    _buffer: FrameStack = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._buffer = FrameStack(length=self.stack)

    def reset(self) -> None:
        """Clear per-game frame history (call when a new game starts)."""
        self._buffer.reset()

    def adapt(self, obs: Any) -> np.ndarray:
        """Decode the current frame, push it, and return the stacked tensor.

        Parameters
        ----------
        obs:
            Raw observation with at least an ``image`` attribute (JPEG bytes).
            If ``frames`` is present, all frames are pushed to keep the stack
            dense; otherwise only ``image`` is pushed.

        Returns:
        -------
        numpy.ndarray
            ``(C * stack, H, W)`` float32 in ``[0, 1]``.

        Raises:
        ------
        ValueError
            If ``obs`` has no usable image payload.
        """
        frames = getattr(obs, "frames", None)
        if frames:
            for raw in frames:
                self._buffer.push(self._prepare(raw))
        else:
            image = getattr(obs, "image", None)
            if image is None:
                raise ValueError("obs has neither frames nor image")
            self._buffer.push(self._prepare(image))
        return self._buffer.as_array()

    def _prepare(self, raw: Any) -> np.ndarray:
        # 1. Handle tuples (when the harness sends a sequence of frames)
        if isinstance(raw, tuple):
            # Just grab the most recent frame in the tuple
            raw = raw[-1] if raw else b""

        # 2. Handle numpy arrays
        if isinstance(raw, np.ndarray):
            frame = ensure_hwc_uint8(raw)
            
        # 3. Handle JPEG bytes
        elif isinstance(raw, (bytes, bytearray, memoryview)):
            frame = decode_jpeg(raw)
            
        else:
            raise ValueError(f"unsupported frame type {type(raw).__name__}")
            
        if self.grayscale and frame.shape[2] == 3:
            gray = frame.astype(np.float32).mean(axis=2, keepdims=True)
            frame = gray.astype(np.uint8)
        if self.resize is not None:
            frame = _resize(frame, self.resize)
        return frame


def _resize(frame: np.ndarray, target: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    width, height = target
    img = Image.fromarray(frame)
    img = img.resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8).reshape(height, width, frame.shape[2])
