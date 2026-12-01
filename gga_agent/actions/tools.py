"""Module docstring."""

from __future__ import annotations

from typing import Any, Final, Literal, get_args

__all__ = [
    "NAMED_KEYS",
    "TOOL_NAMES",
    "TOOL_SCHEMAS",
    "ToolName",
    "is_named_key",
]

ToolName = Literal[
    "click",
    "move",
    "drag",
    "scroll",
    "press_key",
    "hold_keys",
    "key_down",
    "key_up",
    "wait",
    "sequence",
    "skip",
]

TOOL_NAMES: Final[tuple[str, ...]] = get_args(ToolName)

TOOL_SCHEMAS: Final[dict[str, dict[str, Any]]] = {
    "click": {
        "params": {"x": "int", "y": "int", "button": "str?"},
    },
    "move": {
        "params": {"x": "int", "y": "int"},
    },
    "drag": {
        "params": {"x": "int", "y": "int", "end_x": "int", "end_y": "int"},
    },
    "scroll": {
        "params": {"x": "int", "y": "int", "dy": "int", "dx": "int?"},
    },
    "press_key": {
        "params": {"key": "str", "duration_ms": "int?"},
    },
    "hold_keys": {
        "params": {"keys": "list[str]", "duration_ms": "int?"},
    },
    "key_down": {
        "params": {"key": "str"},
    },
    "key_up": {
        "params": {"key": "str"},
    },
    "wait": {
        "params": {"duration_ms": "int"},
    },
    "sequence": {
        "params": {"steps": "list[{delay_ms:int, tool:str, params:dict}]", "duration_ms": "int?"},
    },
    "skip": {
        "params": {},
    },
}

NAMED_KEYS: Final[tuple[str, ...]] = (
    "ArrowLeft",
    "ArrowRight",
    "ArrowUp",
    "ArrowDown",
    "Space",
    "Enter",
    "Escape",
    "Tab",
    "Backspace",
    "Shift",
    "Control",
    "Alt",
    "Meta",
)


def is_named_key(key: str) -> bool:
    """Return whether ``key`` is a named key the harness recognises.

    Parameters
    ----------
    key:
        Candidate key string.

    Returns:
    -------
    bool
        ``True`` if ``key`` is one of :data:`NAMED_KEYS`.
    """
    return key in NAMED_KEYS
