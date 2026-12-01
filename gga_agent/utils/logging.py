"""Structured logging for :mod:`gga_agent`.

A single :func:`get_logger` entry point returns module-scoped loggers that:

* follow a stable, greppable format (``TIME LEVEL [name] message``),
* write to stderr by default (so stdout stays clean for the inference server),
* avoid duplicate handlers when called repeatedly,
* honour a single ``GGA_LOG_LEVEL`` environment variable for global control.

The Kaggle inference server writes to stdout, so all diagnostics go to stderr
on purpose: mixing logs into stdout can corrupt the notebook's final cell
output and obscure errors during the 6-hour rerun.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Final

__all__ = ["DEFAULT_FORMAT", "DEFAULT_LEVEL", "configure_logging", "get_logger"]

#: Format string used by every handler installed by this module.
DEFAULT_FORMAT: Final[str] = "%(asctime)s %(levelname)-8s [%(name)s] %(message)s"

#: Date format for :data:`DEFAULT_FORMAT`.
DEFAULT_DATE_FORMAT: Final[str] = "%Y-%m-%dT%H:%M:%S%z"

#: Fallback level when ``GGA_LOG_LEVEL`` is unset or invalid.
DEFAULT_LEVEL: Final[int] = logging.INFO

#: Environment variable that controls the global log level.
_ENV_LEVEL: Final[str] = "GGA_LOG_LEVEL"

#: Marker attribute set on handlers installed by this module, so we never
#: stack duplicate handlers on the root logger when called multiple times.
_GGA_HANDLER_ATTR: Final[str] = "_gga_handler"


def _resolve_level(level: int | str | None) -> int:
    """Resolve a log level from an explicit value, then the environment.

    Parameters
    ----------
    level:
        Explicit level as an ``int`` (e.g. ``logging.DEBUG``) or a case-insensitive
        name (``"debug"``). If ``None``, the ``GGA_LOG_LEVEL`` environment
        variable is consulted, then :data:`DEFAULT_LEVEL`.

    Returns:
    -------
    int
        A valid :mod:`logging` level.

    Examples:
    --------
    >>> _resolve_level("debug") == logging.DEBUG
    True
    >>> _resolve_level(None) >= logging.DEBUG
    True
    """
    if isinstance(level, int):
        return level
    if isinstance(level, str) and level:
        named = logging.getLevelName(level.upper())
        if isinstance(named, int):
            return named
    env = os.environ.get(_ENV_LEVEL, "").strip()
    if env:
        named = logging.getLevelName(env.upper())
        if isinstance(named, int):
            return named
    return DEFAULT_LEVEL


def configure_logging(level: int | str | None = None) -> None:
    """Configure the root logger exactly once.

    Installs a single :class:`logging.StreamHandler` on the root logger that
    writes to stderr with :data:`DEFAULT_FORMAT`. Calling it again is a no-op
    with respect to handler duplication: the handler is tagged with
    :data:`_GGA_HANDLER_ATTR` and detected on subsequent calls.

    Parameters
    ----------
    level:
        Explicit level (int or name). If ``None``, falls back to the
        ``GGA_LOG_LEVEL`` environment variable, then :data:`DEFAULT_LEVEL`.

    Notes:
    -----
    Child loggers created via :func:`get_logger` propagate to the root logger,
    so configuring here is enough to control verbosity for the whole package.
    """
    resolved = _resolve_level(level)
    root = logging.getLogger()

    if not any(getattr(h, _GGA_HANDLER_ATTR, False) for h in root.handlers):
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(logging.Formatter(DEFAULT_FORMAT, DEFAULT_DATE_FORMAT))
        setattr(handler, _GGA_HANDLER_ATTR, True)
        root.addHandler(handler)

    # Do not lower the level of a logger the user configured more verbosely.
    if root.level == logging.WARNING or root.level == logging.NOTSET:
        root.setLevel(resolved)


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a configured logger for the given module name.

    Ensures the root logger is configured via :func:`configure_logging` and
    returns a child logger. The logger name is prefixed with ``gga_agent`` when
    the caller passes a bare module name, keeping all package logs greppable.

    Parameters
    ----------
    name:
        Logger name. If ``None``, uses this module's ``__name__``. If the name
        is not already under the ``gga_agent`` hierarchy, it is prefixed with
        ``gga_agent.`` (unless it already starts with ``gga_agent``).

    Returns:
    -------
    logging.Logger
        A logger that propagates to the configured root handler.

    Examples:
    --------
    >>> log = get_logger("obs.frame_adapter")
    >>> log.name
    'gga_agent.obs.frame_adapter'
    """
    configure_logging()
    resolved_name = name or __name__
    if not resolved_name.startswith("gga_agent") and not resolved_name.startswith("gga"):
        resolved_name = f"gga_agent.{resolved_name}"
    return logging.getLogger(resolved_name)
