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
            frame_adapter=FrameAdapter(stack=stack),
            text_adapter=TextAdapter(),
        )
        self._adapter = ActionAdapter(viewport_width=viewport[0], viewport_height=viewport[1])
        self._clock = DecisionClock()
        self._viewport = viewport
        _LOG.info("Agent initialized with policy=%s", policy)

    def reset(self) -> None:
        """Reset per-game state."""
        self._builder.reset()
        self._policy.reset()
        self._clock.reset_episode()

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

        if getattr(obs, "elapsed_s", 1.0) < 0.25:
            self.reset()

        unified = self._builder.build(obs)
        self._update_viewport(unified.brief.viewport)

        try:
            canonical: CanonicalAction = self._policy.act(unified)
        except Exception as exc:
            _LOG.warning("policy act failed (%s); using skip", exc)
            canonical = CanonicalAction.noop()

        try:
            action = self._adapter.to_harness(canonical)
        except Exception as exc:
            _LOG.warning("adapter failed (%s); using skip", exc)
            action = self._adapter.to_harness(CanonicalAction.noop())

        try:
            self._policy.observe_outcome(unified)
        except Exception as exc:
            _LOG.debug("policy observe_outcome failed: %s", exc)

        elapsed = self._clock.end_decision()
        if self._clock.decision_over_budget(2.0):
            _LOG.warning("decision %d took %.3fs (beyond cadence)", self._clock.decisions, elapsed)

        return action

    def _update_viewport(self, viewport: tuple[int, int] | None) -> None:
        if viewport is None or viewport == self._viewport:
            return
        self._viewport = viewport
        self._adapter = ActionAdapter(
            viewport_width=viewport[0],
            viewport_height=viewport[1],
        )
        _LOG.info("viewport updated to %sx%s", viewport[0], viewport[1])
