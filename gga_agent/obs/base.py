"""Module docstring."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "ObservationAdapter",
    "decode_jpeg",
    "ensure_hwc_uint8",
    "normalize_to_unit",
]


@runtime_checkable
class ObservationAdapter(Protocol):
    """Protocol for turning a raw observation into a policy-friendly artefact.

    Implementations must be stateless with respect to game identity: any
    per-game state (frame stacks, text caches) is reset by the caller when
    ``obs.elapsed_s`` drops back near zero and a new game begins.
    """

    def adapt(self, obs: Any) -> Any:
        """Transform a raw observation.

        Parameters
        ----------
        obs:
            The object supplied by the harness (or a synthetic stand-in in tests).

        Returns:
        -------
        Any
            An adapter-specific artefact consumed by a policy.
        """
        ...

    def reset(self) -> None:
        """Clear any per-game state (frame buffers, caches)."""
        ...


def ensure_hwc_uint8(arr: np.ndarray) -> np.ndarray:
    """Validate and return an ``(H, W, C)`` uint8 array.

    Parameters
    ----------
    arr:
        Candidate frame array.

    Returns:
    -------
    numpy.ndarray
        The same array, typed as uint8 and shaped ``(H, W, C)``.

    Raises:
    ------
    ValueError
        If the array is not 3-D or the channel dimension is not 1, 3, or 4.
    """
    if arr.ndim != 3:
        raise ValueError(f"expected (H, W, C) array, got shape {arr.shape}")
    if arr.shape[2] not in (1, 3, 4):
        raise ValueError(f"expected C in (1, 3, 4), got {arr.shape[2]}")
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8, copy=False)
    return arr


def normalize_to_unit(arr: np.ndarray) -> np.ndarray:
    """Scale a uint8 frame to float32 in ``[0, 1]``.

    Parameters
    ----------
    arr:
        ``(H, W, C)`` uint8 array.

    Returns:
    -------
    numpy.ndarray
        ``(H, W, C)`` float32 array with values in ``[0, 1]``.
    """
    checked = ensure_hwc_uint8(arr)
    return checked.astype(np.float32) / 255.0


def decode_jpeg(data: bytes | bytearray | memoryview) -> np.ndarray:
    """Decode JPEG/PNG bytes to an ``(H, W, C)`` uint8 RGB array.

    Parameters
    ----------
    data:
        Encoded image bytes as supplied by the harness in ``obs.image``.

    Returns:
    -------
    numpy.ndarray
        RGB uint8 array.

    Raises:
    ------
    ValueError
        If the bytes cannot be decoded as an image.

    Notes:
    -----
    Pillow is imported lazily so importing :mod:`gga_agent.obs.base` in a bare
    environment does not require Pillow.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError(f"decode_jpeg expected bytes-like, got {type(data).__name__}")

    from io import BytesIO

    from PIL import Image

    try:
        with Image.open(BytesIO(bytes(data))) as img:
            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"failed to decode image bytes: {exc}") from exc

    return ensure_hwc_uint8(arr)
