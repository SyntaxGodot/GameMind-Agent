"""Module docstring."""

from __future__ import annotations

import os
import random
from typing import Final

from gga_agent.utils.logging import get_logger

__all__ = ["derive_seed", "seed_everything"]

_LOG = get_logger(__name__)

#: A stable default seed used when the config does not specify one.
DEFAULT_SEED: Final[int] = 0

#: Common misuse: sending 0 to mean "unseeded". We accept 0 as a real seed.
_MIN_SEED: Final[int] = 0
_MAX_SEED: Final[int] = 2**32 - 1


def derive_seed(base_seed: int, salt: str) -> int:
    """Derive a deterministic per-component seed from a base seed and a salt.

    Using a salt (e.g. ``"game:off_line"`` or ``"policy:llm"``) lets different
    components share a base seed while having independent, reproducible streams.

    Parameters
    ----------
    base_seed:
        The parent seed (must be in ``[0, 2**32 - 1]``).
    salt:
        A short, stable identifier. Must not be empty.

    Returns:
    -------
    int
        A seed in ``[0, 2**32 - 1]`` derived from ``(base_seed, salt)``.

    Raises:
    ------
    ValueError
        If ``base_seed`` is out of range or ``salt`` is empty.

    Examples:
    --------
    >>> derive_seed(0, "policy:llm") == derive_seed(0, "policy:llm")
    True
    >>> derive_seed(0, "a") != derive_seed(0, "b")
    True
    """
    if not (_MIN_SEED <= base_seed <= _MAX_SEED):
        raise ValueError(f"base_seed must be in [{_MIN_SEED}, {_MAX_SEED}], got {base_seed}")
    if not salt:
        raise ValueError("salt must be a non-empty string")

    # Blake2b is stable across platforms and python versions (unlike hash()).
    import hashlib

    digest = hashlib.blake2b(
        f"{base_seed}:{salt}".encode(),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, "big") % (_MAX_SEED + 1)


def seed_everything(
    seed: int = DEFAULT_SEED,
    *,
    strict_torch: bool = False,
) -> None:
    """Seed python, numpy and (if installed) torch RNGs.

    Parameters
    ----------
    seed:
        The base seed. Must be in ``[0, 2**32 - 1]``.
    strict_torch:
        If ``True`` and torch is installed, enable deterministic algorithms.
        Some pretrained VLMs have ops without a deterministic implementation;
        in that case torch raises ``RuntimeError`` at the offending op rather
        than silently producing non-reproducible results.

    Raises:
    ------
    ValueError
        If ``seed`` is out of range.

    Notes:
    -----
    This function does not seed the game environment itself: the harness
    (``gga.game``) is deterministic given actions and timing, so the caller
    seeds only the agent.
    """
    if not (_MIN_SEED <= seed <= _MAX_SEED):
        raise ValueError(f"seed must be in [{_MIN_SEED}, {_MAX_SEED}], got {seed}")

    # Make the seed visible to child processes we may spawn.
    os.environ.setdefault("PYTHONHASHSEED", str(seed))

    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        _LOG.debug("numpy not available; skipped numpy seeding")

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if strict_torch:
            torch.use_deterministic_algorithms(True, warn_only=False)
    except ImportError:
        _LOG.debug("torch not available; skipped torch seeding")
    except RuntimeError as exc:  # pragma: no cover - hardware/driver dependent
        _LOG.warning("could not enable deterministic torch algorithms: %s", exc)

    _LOG.info("seeded python/numpy/torch with seed=%d (strict_torch=%s)", seed, strict_torch)
