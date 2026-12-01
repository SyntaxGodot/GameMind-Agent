"""Module docstring."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final

__all__ = [
    "SAMPLE_GAME_BASELINES",
    "SampleBaseline",
    "mean_score",
    "normalize_score",
]

#: Default floor / human baseline for the four sample games. These values are
#: placeholders used for local evaluation only; the official baselines are
#: applied by the competition harness at scoring time.
SAMPLE_GAME_BASELINES: Final[Mapping[str, SampleBaseline]] = {}


@dataclass(frozen=True)
class SampleBaseline:
    """Floor and human baseline for a sample game.

    Attributes:
    ----------
    floor:
        Raw value produced by doing nothing.
    human:
        Raw value of a human baseline run. Must be strictly greater than
        ``floor`` for normalisation to be meaningful.
    """

    floor: float
    human: float


def normalize_score(value: float, floor: float, human: float) -> float:
    """Map a raw game value into ``[0, 1]`` using the competition formula.

    Parameters
    ----------
    value:
        Raw progress value (points, levels, money, etc.).
    floor:
        Raw value of the "do nothing" baseline.
    human:
        Raw value of a human baseline run.

    Returns:
    -------
    float
        Normalized score in ``[0, 1]``.

    Raises:
    ------
    ValueError
        If ``human <= floor``, since normalisation would be undefined.

    Examples:
    --------
    >>> normalize_score(50, 0, 100)
    0.5
    >>> normalize_score(200, 0, 100)
    1.0
    >>> normalize_score(-10, 0, 100)
    0.0
    """
    if human <= floor:
        raise ValueError(f"human baseline ({human}) must be strictly greater than floor ({floor})")
    normalized = (value - floor) / (human - floor)
    return float(min(1.0, max(0.0, normalized)))


def mean_score(scores: Iterable[float]) -> float:
    """Return the unweighted arithmetic mean of ``scores``.

    Parameters
    ----------
    scores:
        Iterable of normalized scores in ``[0, 1]``.

    Returns:
    -------
    float
        The mean, or ``0.0`` if the iterable is empty.

    Examples:
    --------
    >>> mean_score([0.0, 1.0])
    0.5
    >>> mean_score([])
    0.0
    """
    items = list(scores)
    if not items:
        return 0.0
    return float(sum(items) / len(items))
