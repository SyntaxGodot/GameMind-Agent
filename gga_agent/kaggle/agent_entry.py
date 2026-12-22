"""The ``Agent`` class written to ``/kaggle/working/agent.py``.

The Kaggle inference server instantiates this class once before game 1, then
calls ``step(obs, tools)`` at every decision point. It must:

* be constructible without any arguments,
* return an action within 90 s (hard limit) per decision,
* handle all 32 games without crashing.
"""

from __future__ import annotations

from typing import Any

from gga_agent.actions.adapters import ActionAdapter
from gga_agent.actions.base import CanonicalAction
from gga_agent.obs.frame_adapter import FrameAdapter
from gga_agent.obs.text_adapter import TextAdapter
from gga_agent.obs.unified import UnifiedObservationBuilder
from gga_agent.policies.base import Policy
from gga_agent.registry import build_policy
from gga_agent.utils.logging import get_logger
from gga_agent.utils.timing import DecisionClock

__all__ = ["Agent"]

_LOG = get_logger(__name__)

_POLICY_NAME = "heuristic"
_VIEWPORT_WIDTH = 640
_VIEWPORT_HEIGHT = 480
_FRAME_STACK = 4


class Agent:
    """Competition entry point.

    Parameters
    ----------
    policy:
        Registered policy name to use. Defaults to ``"heuristic"``.
    policy_kwargs:
        Forwarded to the policy constructor.
    stack:
        Frame stacking depth.
    viewport:
        ``(width, height)`` used to bound pointer coordinates before the first
        observation arrives.
    """

    def __init__(
        self,
        policy: str = _POLICY_NAME,
        policy_kwargs: dict[str, Any] | None = None,
        stack: int = _FRAME_STACK,
        viewport: tuple[int, int] = (_VIEWPORT_WIDTH, _VIEWPORT_HEIGHT),
    ) -> None:
        self._policy_name = policy
        self._policy: Policy = build_policy(policy, **(policy_kwargs or {}))
        self._builder = UnifiedObservationBuilder(
            frame_adapter=FrameAdapter(stack=stack, resize=(160, 120)),
            text_adapter=TextAdapter(),
        )
        self._adapter = ActionAdapter(viewport_width=viewport[0], viewport_height=viewport[1])
        self._clock = DecisionClock()
        self._viewport = viewport
        self._last_elapsed = float("inf")
        _LOG.info("Agent initialized with policy=%s", policy)

    def reset(self) -> None:
        """Reset per-game state."""
        self._builder.reset()
        self._policy.reset()
        self._clock.reset_episode()
        self._last_elapsed = float("inf")

    def step(self, obs: Any, tools: list[Any]) -> Any:
        """Return the next harness action.

        Parameters
        ----------
        obs:
            The harness ``Observation``.
        tools:
            Tool specs from the harness. Currently unused by the default
            policies, but available for richer agents.

        Returns
        -------
        gga.protocol.Action
            The harness action constructed from the policy's canonical action.
        """
        del tools
        self._clock.start_decision()

        # Detect a new game (elapsed_s drops back, or restarts at same time with empty last_action)
        elapsed_s = float(getattr(obs, "elapsed_s", 0.0) or 0.0)
        last_action = getattr(obs, "last_action", None)
        if elapsed_s < self._last_elapsed or (elapsed_s == self._last_elapsed and not last_action):
            self.reset()
        self._last_elapsed = elapsed_s

        unified = self._builder.build(obs)
        self._update_viewport(unified.brief.viewport)

        # 1. Ask the policy for an action
        try:
            canonical: CanonicalAction = self._policy.act(unified)
        except Exception as exc:
            _LOG.warning("policy act failed (%s); using skip", exc)
            canonical = CanonicalAction.noop()

        # 2. Convert to the harness wire format
        try:
            action = self._adapter.to_harness(canonical)
        except Exception as exc:
            _LOG.warning("adapter failed (%s); using skip", exc)
            action = self._adapter.to_harness(CanonicalAction.noop())

        # 3. Extract score and pass it to the policy for online learning
        try:
            raw_score = unified.brief.raw.get("score")
            score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.0
            self._policy.observe_outcome(unified, score)
        except Exception as exc:
            _LOG.debug("policy observe_outcome failed: %s", exc)

        # 4. Log timing metrics
        elapsed = self._clock.end_decision()
        if self._clock.decision_over_budget(2.0):
            _LOG.warning("decision %d took %.3fs (beyond cadence)", self._clock.decisions, elapsed)

        # 5. Return the final action (MUST be at the end)
        return action

    def _update_viewport(self, viewport: tuple[int, int] | None) -> None:
        """Update the action adapter if the game viewport changes."""
        if viewport is None or viewport == self._viewport:
            return
        self._viewport = viewport
        self._adapter = ActionAdapter(
            viewport_width=viewport[0],
            viewport_height=viewport[1],
        )
        _LOG.info("viewport updated to %sx%s", viewport[0], viewport[1])
