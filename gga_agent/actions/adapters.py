"""Module docstring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gga_agent.actions.base import CanonicalAction
from gga_agent.actions.tools import NAMED_KEYS, TOOL_NAMES
from gga_agent.utils.logging import get_logger

__all__ = ["ActionAdapter"]

_LOG = get_logger(__name__)

_BUTTONS = {"left", "right", "middle"}
_DEFAULT_BUTTON = "left"


@dataclass
class ActionAdapter:
    """Bidirectional conversion between canonical and harness actions.

    Parameters
    ----------
    viewport_width:
        Width used to bound pointer coordinates.
    viewport_height:
        Height used to bound pointer coordinates.
    """

    viewport_width: int = 640
    viewport_height: int = 480

    def to_harness(self, action: CanonicalAction) -> Any:
        """Convert a canonical action into a harness ``Action``.

        Parameters
        ----------
        action:
            Canonical action produced by a policy.

        Returns:
        -------
        Any
            Harness ``Action`` object (``tool`` + ``params``). Imported lazily
            from ``gga.protocol`` when available, falling back to
            :class:`~gga_agent.env.protocol.HarnessAction` otherwise.

        Raises:
        ------
        ValueError
            If ``action`` cannot be expressed as a valid harness action.
        """
        tool, params = self._to_tool_params(action)
        from gga_agent.env.protocol import HarnessAction, import_harness

        protocol = import_harness()
        if protocol is not None and hasattr(protocol, "Action"):
            return protocol.Action(tool=tool, params=params)
        return HarnessAction(tool=tool, params=params)

    def to_tool_params(self, action: CanonicalAction) -> tuple[str, dict[str, Any]]:
        """Return ``(tool, params)`` without importing the harness.

        Useful in tests and in the Kaggle entry point when constructing an
        action before the harness is available.
        """
        return self._to_tool_params(action)

    def from_harness(self, raw: Any) -> CanonicalAction:
        """Convert a harness ``Action`` into a :class:`CanonicalAction`.

        Parameters
        ----------
        raw:
            A harness ``Action`` or a mapping with ``tool`` and ``params`` keys.

        Returns:
        -------
        CanonicalAction
            Canonical action. Unknown tools become ``noop``.

        Examples:
        --------
        >>> adapter = ActionAdapter()
        >>> adapter.from_harness({"tool": "skip", "params": {}}).is_noop()
        True
        """
        if isinstance(raw, dict):
            tool = str(raw.get("tool", "skip"))
            params = raw.get("params", {}) or {}
        else:
            tool = str(getattr(raw, "tool", "skip"))
            params = getattr(raw, "params", {}) or {}
        if tool not in TOOL_NAMES:
            _LOG.warning("unknown harness tool %r; mapping to noop", tool)
            return CanonicalAction.noop()
        return self._from_tool_params(tool, params)

    def _to_tool_params(self, action: CanonicalAction) -> tuple[str, dict[str, Any]]:
        intent = action.intent
        if intent == "noop":
            return "skip", {}
        if intent == "click":
            x, y = self._point(action)
            button = str(action.meta.get("button", _DEFAULT_BUTTON))
            if button not in _BUTTONS:
                button = _DEFAULT_BUTTON
            return "click", {"x": x, "y": y, "button": button}
        if intent == "move":
            x, y = self._point(action)
            return "move", {"x": x, "y": y}
        if intent == "drag":
            if action.end_x is None or action.end_y is None:
                raise ValueError("drag requires end_x and end_y")
            x, y = self._point(action)
            ex = self._bound(action.end_x, self.viewport_width)
            ey = self._bound(action.end_y, self.viewport_height)
            button = str(action.meta.get("button", _DEFAULT_BUTTON))
            if button not in _BUTTONS:
                button = _DEFAULT_BUTTON
            return "drag", {"x": x, "y": y, "x2": ex, "y2": ey, "button": button}
        if intent == "scroll":
            x, y = self._point(action)
            dy = int(action.meta.get("dy", 1))
            dx = int(action.meta.get("dx", 0))
            return "scroll", {"x": x, "y": y, "dy": dy, "dx": dx}
        if intent == "press_key":
            key = self._single_key(action)
            params: dict[str, Any] = {"key": key}
            if action.duration_ms is not None:
                params["hold_ms"] = max(1, min(10_000, int(action.duration_ms)))
            return "press_key", params
        if intent == "hold_keys":
            keys = self._keys(action)
            duration = 200 if action.duration_ms is None else int(action.duration_ms)
            duration = max(1, min(10_000, duration))
            return "hold_keys", {"keys": list(keys), "duration_ms": duration}
        if intent == "key_down":
            return "key_down", {"key": self._single_key(action)}
        if intent == "key_up":
            return "key_up", {"key": self._single_key(action)}
        if intent == "wait":
            duration = 200 if action.duration_ms is None else int(action.duration_ms)
            if duration <= 0:
                raise ValueError(f"wait duration must be positive, got {duration}")
            return "wait", {"duration_ms": min(10_000, duration)}
        if intent == "sequence":
            if not action.steps:
                raise ValueError("sequence requires at least one step")

            harness_steps: list[dict[str, Any]] = []
            for delay, tool, step_params in action.steps:
                # The harness sequence expects keys/buttons/x/y directly, not a nested 'tool'
                step_dict: dict[str, Any] = {"duration_ms": max(0, min(10_000, int(delay)))}

                if tool in {"key_down", "press_key"}:
                    step_dict["keys"] = [str(step_params["key"])]
                elif tool == "hold_keys":
                    step_dict["keys"] = [str(k) for k in step_params.get("keys", [])]
                elif tool == "key_up":
                    # Omitting or emptying keys releases previously held keys in sequence
                    step_dict["keys"] = []
                elif tool == "click":
                    step_dict["x"] = self._bound(int(step_params["x"]), self.viewport_width)
                    step_dict["y"] = self._bound(int(step_params["y"]), self.viewport_height)
                    btn = str(step_params.get("button", _DEFAULT_BUTTON))
                    step_dict["buttons"] = [btn if btn in _BUTTONS else _DEFAULT_BUTTON]
                elif tool == "move":
                    step_dict["x"] = self._bound(int(step_params["x"]), self.viewport_width)
                    step_dict["y"] = self._bound(int(step_params["y"]), self.viewport_height)
                elif tool == "raw":
                    if "keys" in step_params:
                        step_dict["keys"] = [str(k) for k in step_params["keys"][:8]]
                    if "buttons" in step_params:
                        step_dict["buttons"] = [b for b in step_params["buttons"] if b in _BUTTONS]
                    if "x" in step_params and "y" in step_params:
                        step_dict["x"] = self._bound(int(step_params["x"]), self.viewport_width)
                        step_dict["y"] = self._bound(int(step_params["y"]), self.viewport_height)

                harness_steps.append(step_dict)

            return "sequence", {"steps": harness_steps}
        raise ValueError(f"unsupported intent {intent!r}")

    def _from_tool_params(self, tool: str, params: dict[str, Any]) -> CanonicalAction:
        if tool == "skip":
            return CanonicalAction.noop()
        if tool in {"click", "move", "drag", "scroll"}:
            x = self._bound(int(params.get("x", 0)), self.viewport_width)
            y = self._bound(int(params.get("y", 0)), self.viewport_height)
            if tool == "drag":
                raw_x2 = params.get("x2", params.get("end_x", x))
                raw_y2 = params.get("y2", params.get("end_y", y))
                ex = self._bound(int(raw_x2), self.viewport_width)
                ey = self._bound(int(raw_y2), self.viewport_height)
                return CanonicalAction(intent="drag", x=x, y=y, end_x=ex, end_y=ey)
            if tool == "scroll":
                return CanonicalAction(
                    intent="scroll",
                    x=x,
                    y=y,
                    meta={"dy": int(params.get("dy", 1)), "dx": int(params.get("dx", 0))},
                )
            return CanonicalAction(intent=tool, x=x, y=y)  # type: ignore[arg-type]
        if tool in {"press_key", "key_down", "key_up"}:
            key = str(params.get("key", NAMED_KEYS[0]))
            duration = params.get("hold_ms", params.get("duration_ms"))
            return CanonicalAction(
                intent=tool,  # type: ignore[arg-type]
                keys=(key,),
                duration_ms=int(duration) if duration is not None else None,
            )
        if tool == "hold_keys":
            keys = tuple(str(k) for k in params.get("keys", []))
            duration = params.get("duration_ms")
            return CanonicalAction(
                intent="hold_keys",
                keys=keys,
                duration_ms=int(duration) if duration is not None else None,
            )
        if tool == "wait":
            return CanonicalAction(intent="wait", duration_ms=int(params.get("duration_ms", 200)))
        if tool == "sequence":
            steps = tuple(
                (
                    int(s.get("duration_ms", 0)),
                    str(s.get("tool", "skip")),
                    dict(s.get("params", {})),
                )
                for s in params.get("steps", [])
            )
            duration = params.get("duration_ms")
            return CanonicalAction(
                intent="sequence",
                steps=steps,
                duration_ms=int(duration) if duration is not None else None,
            )
        return CanonicalAction.noop()

    def _point(self, action: CanonicalAction) -> tuple[int, int]:
        if action.x is None or action.y is None:
            raise ValueError(f"{action.intent} requires x and y")
        return self._bound(action.x, self.viewport_width), self._bound(
            action.y, self.viewport_height
        )

    def _single_key(self, action: CanonicalAction) -> str:
        if not action.keys:
            raise ValueError(f"{action.intent} requires a key")
        return action.keys[0]

    def _keys(self, action: CanonicalAction) -> tuple[str, ...]:
        if not action.keys:
            raise ValueError("hold_keys requires at least one key")
        return action.keys

    @staticmethod
    def _bound(value: int, size: int) -> int:
        return int(max(0, min(size - 1, value)))
