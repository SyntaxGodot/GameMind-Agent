"""Module docstring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from gga_agent.actions.base import CanonicalAction
from gga_agent.actions.tools import NAMED_KEYS, TOOL_NAMES

__all__ = ["ActionSpace", "ActionSpaceMode"]

ActionSpaceMode = Literal["discrete", "continuous", "structured"]

_GRID: int = 8
_MAX_DURATION_MS: int = 2000


@dataclass
class ActionSpace:
    """Policy-facing action space.

    Parameters
    ----------
    mode:
        One of ``"discrete"``, ``"continuous"``, ``"structured"``.
    viewport_width:
        Width used to bound pointer coordinates.
    viewport_height:
        Height used to bound pointer coordinates.
    """

    mode: ActionSpaceMode = "continuous"
    viewport_width: int = 640
    viewport_height: int = 480
    _grid: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        xs = np.linspace(0, self.viewport_width - 1, _GRID).astype(np.int32)
        ys = np.linspace(0, self.viewport_height - 1, _GRID).astype(np.int32)
        self._grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)

    def gym_space(self) -> Any:
        """Return the corresponding Gymnasium space.

        Returns:
        -------
        gymnasium.Space
            A ``Discrete``, ``Box``, or ``Dict`` space matching :attr:`mode`.
        """
        import gymnasium as gym

        if self.mode == "discrete":
            return gym.spaces.Discrete(self.n_discrete())
        if self.mode == "continuous":
            high = np.ones(4, dtype=np.float32)
            return gym.spaces.Box(low=-high, high=high, dtype=np.float32)
        return gym.spaces.Dict(
            {
                "intent": gym.spaces.Discrete(len(TOOL_NAMES)),
                "x": gym.spaces.Discrete(self.viewport_width),
                "y": gym.spaces.Discrete(self.viewport_height),
                "key": gym.spaces.Discrete(len(NAMED_KEYS) + 26),
            }
        )

    def n_discrete(self) -> int:
        """Return the size of the discrete action space."""
        pointer_intents = 4
        key_intents = 4
        return (
            len(TOOL_NAMES) + pointer_intents * _GRID * _GRID + key_intents * (len(NAMED_KEYS) + 26)
        )

    def from_policy_output(self, out: Any) -> CanonicalAction:
        """Convert a policy output into a :class:`CanonicalAction`.

        Parameters
        ----------
        out:
            - ``int`` for ``discrete`` mode,
            - ``np.ndarray`` of shape ``(4,)`` for ``continuous`` mode,
            - ``dict`` for ``structured`` mode.

        Returns:
        -------
        CanonicalAction
            Canonical action bounded to the viewport.

        Raises:
        ------
        ValueError
            If ``out`` is malformed for the configured mode.
        """
        if self.mode == "discrete":
            return self._from_discrete(int(out))
        if self.mode == "continuous":
            if isinstance(out, dict):
                raise ValueError("continuous mode requires a 4-element vector, got dict")
            try:
                vec = np.asarray(out, dtype=np.float32)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid continuous action {out!r}: {exc}") from exc
            return self._from_continuous(vec)
        if isinstance(out, dict):
            return self._from_structured(out)
        raise ValueError(f"structured mode requires a dict, got {type(out).__name__}")

    def _from_discrete(self, idx: int) -> CanonicalAction:
        if idx < 0:
            raise ValueError("discrete index must be non-negative")
        if idx < len(TOOL_NAMES):
            tool = TOOL_NAMES[idx]
            if tool == "skip":
                return CanonicalAction.noop()
            if tool == "wait":
                return CanonicalAction(intent="wait", duration_ms=_MAX_DURATION_MS // 2)
            if tool in {"press_key", "key_down", "key_up"}:
                return CanonicalAction(intent=tool, keys=(NAMED_KEYS[0],))  # type: ignore[arg-type]
            if tool == "hold_keys":
                return CanonicalAction(intent="hold_keys", keys=(NAMED_KEYS[0],))
            if tool in {"click", "move", "drag", "scroll"}:
                x, y = self._grid[0]
                return CanonicalAction(intent=tool, x=int(x), y=int(y))  # type: ignore[arg-type]
            return CanonicalAction.noop()
        idx -= len(TOOL_NAMES)
        pointer_span = 4 * _GRID * _GRID
        if idx < pointer_span:
            slot = idx // (_GRID * _GRID)
            cell = idx % (_GRID * _GRID)
            x, y = self._grid[cell]
            intent = ("click", "move", "drag", "scroll")[slot]
            return CanonicalAction(intent=intent, x=int(x), y=int(y))  # type: ignore[arg-type]
        idx -= pointer_span
        key_slot = idx // (len(NAMED_KEYS) + 26)
        key_idx = idx % (len(NAMED_KEYS) + 26)
        key = (
            NAMED_KEYS[key_idx]
            if key_idx < len(NAMED_KEYS)
            else chr(ord("a") + key_idx - len(NAMED_KEYS))
        )
        intent = ("press_key", "hold_keys", "key_down", "key_up")[key_slot]
        return CanonicalAction(intent=intent, keys=(key,))  # type: ignore[arg-type]

    def _from_continuous(self, vec: np.ndarray) -> CanonicalAction:
        if vec.shape != (4,):
            raise ValueError(f"continuous action must have shape (4,), got {vec.shape}")
        if float(vec[0]) <= 0.0:
            return CanonicalAction.noop()
        x = int(
            np.clip((vec[1] + 1.0) / 2.0 * (self.viewport_width - 1), 0, self.viewport_width - 1)
        )
        y = int(
            np.clip((vec[2] + 1.0) / 2.0 * (self.viewport_height - 1), 0, self.viewport_height - 1)
        )
        duration = int(np.clip((vec[3] + 1.0) / 2.0 * _MAX_DURATION_MS, 0, _MAX_DURATION_MS))
        return CanonicalAction(intent="click", x=x, y=y, duration_ms=duration)

    def _from_structured(self, out: dict[str, Any]) -> CanonicalAction:
        intent = TOOL_NAMES[int(out.get("intent", 0))]
        if intent == "skip":
            return CanonicalAction.noop()
        x = int(np.clip(int(out.get("x", 0)), 0, self.viewport_width - 1))
        y = int(np.clip(int(out.get("y", 0)), 0, self.viewport_height - 1))
        key_idx = int(out.get("key", 0))
        key = (
            NAMED_KEYS[key_idx]
            if key_idx < len(NAMED_KEYS)
            else chr(ord("a") + key_idx - len(NAMED_KEYS))
        )
        if intent in {"press_key", "hold_keys", "key_down", "key_up"}:
            return CanonicalAction(intent=intent, keys=(key,))  # type: ignore[arg-type]
        return CanonicalAction(intent=intent, x=x, y=y)  # type: ignore[arg-type]
