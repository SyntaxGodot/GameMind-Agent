from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple

__all__ = [
    "HarnessAction",
    "HarnessObservation",
    "HarnessToolSpec",
    "import_harness",
    "harness_available",
]


class HarnessAction(NamedTuple):
    """Stub mirroring ``gga.protocol.Action``.

    Attributes
    ----------
    tool:
        Tool name from :data:`gga_agent.actions.tools.TOOL_NAMES`.
    params:
        Parameters for the tool, as a dict.
    """

    tool: str
    params: dict[str, Any] = {}


@dataclass(frozen=True)
class HarnessToolSpec:
    """Stub mirroring ``gga.protocol.ToolSpec``.

    Attributes
    ----------
    name:
        Tool name.
    schema:
        JSON schema describing valid parameters.
    """

    name: str
    schema: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HarnessObservation:
    """Stub mirroring ``gga.protocol.Observation``.

    Only the fields :mod:`gga_agent` reads are listed. Additional fields on the
    real harness object are preserved on the instance and accessible via
    attribute access.

    Attributes
    ----------
    image:
        JPEG bytes of the current frame.
    frames:
        Frames since the previous decision point.
    history:
        Up to 8 full-size earlier frames.
    info:
        Brief: description, controls, remaining time, viewport size.
    last_action:
        Feedback on the previous reply.
    elapsed_s:
        Seconds elapsed in the current game.
    """

    image: bytes = b""
    frames: list[bytes] = field(default_factory=list)
    history: list[bytes] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)
    last_action: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0


def harness_available() -> bool:
    """Return whether ``gga.protocol`` is importable.

    Returns
    -------
    bool
        ``True`` inside the competition or a local sample-game run, ``False``
        elsewhere.
    """
    try:
        import gga.protocol  # noqa: F401
    except Exception:
        return False
    return True


def import_harness() -> Any:
    """Return the real ``gga.protocol`` module, or ``None`` if unavailable.

    Downstream code uses the return value only to construct harness ``Action``
    objects and to inspect ``ToolSpec`` instances. Attribute access on
    observations works uniformly with the stubs above.

    Returns
    -------
    module or None
        ``gga.protocol`` if importable, else ``None``.

    Examples
    --------
    >>> mod = import_harness()
    >>> mod is None or hasattr(mod, "Action")
    True
    """
    try:
        import gga.protocol as protocol
    except Exception:
        return None
    return protocol