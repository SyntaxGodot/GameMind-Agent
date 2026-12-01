from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Generic, TypeVar

import numpy as np

from gga_agent.actions.adapters import ActionAdapter
from gga_agent.actions.base import CanonicalAction
from gga_agent.actions.space import ActionSpace
from gga_agent.obs.frame_adapter import FrameAdapter
from gga_agent.obs.text_adapter import TextAdapter
from gga_agent.obs.unified import UnifiedObservationBuilder
from gga_agent.utils.logging import get_logger

_LOG = get_logger(__name__)

_LOG = get_logger(__name__)

__all__ = ["GameEnv"]

ObsType = TypeVar("ObsType")

HarnessFactory = Callable[[], Any]


@dataclass
class GameEnv(Generic[ObsType]):
    """Gymnasium-compatible environment wrapping a harness instance.

    Parameters
    ----------
    harness_factory:
        Zero-argument callable returning an object exposing ``reset()`` and
        ``step(Action)`` with harness semantics. In the Kaggle rerun this
        yields the live game; in tests it can yield a scripted fake.
    action_space:
        Canonical action space used to decode numeric actions.
    viewport_width:
        Width used to bound pointer coordinates.
    viewport_height:
        Height used to bound pointer coordinates.
    stack:
        Number of frames stacked along the channel axis.
    """

    harness_factory: HarnessFactory
    action_space: ActionSpace = field(default_factory=ActionSpace)
    viewport_width: int = 640
    viewport_height: int = 480
    stack: int = 4
    _harness: Any = field(default=None, init=False, repr=False)
    _builder: UnifiedObservationBuilder = field(init=False, repr=False)
    _adapter: ActionAdapter = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.action_space = ActionSpace(
            mode=self.action_space.mode,
            viewport_width=self.viewport_width,
            viewport_height=self.viewport_height,
        )
        self._builder = UnifiedObservationBuilder(
            frame_adapter=FrameAdapter(stack=self.stack),
            text_adapter=TextAdapter(),
        )
        self._adapter = ActionAdapter(
            viewport_width=self.viewport_width,
            viewport_height=self.viewport_height,
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the underlying harness and return the first observation.

        Parameters
        ----------
        seed:
            Seed forwarded to the harness if it accepts one.
        options:
            Reserved for Gymnasium compatibility.

        Returns
        -------
        tuple[numpy.ndarray, dict[str, Any]]
            Stacked frame tensor and an info dict with the parsed brief.
        """
        del options
        self._harness = self.harness_factory()
        reset = getattr(self._harness, "reset", None)
        if callable(reset):
            try:
                reset(seed=seed) if seed is not None else reset()
            except TypeError:
                reset()
        self._builder.reset()
        raw = getattr(self._harness, "observation", None)
        unified = self._builder.build(raw)
        return unified.frame, {"brief": unified.brief, "prompt": unified.prompt}

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply a numeric action and return the next observation.

        Parameters
        ----------
        action:
            Output of the policy in the canonical space (``int``, ``np.ndarray``
            of shape ``(4,)``, or ``dict`` depending on the mode).

        Returns
        -------
        tuple
            ``(frame, reward, terminated, truncated, info)`` where ``frame`` is
            the next stacked observation and ``info`` carries the parsed brief
            and any refusal feedback.
        """
        canonical = self.action_space.from_policy_output(action)
        harness_action = self._adapter.to_harness(canonical)
        try:
            raw = self._harness.step(harness_action)
        except Exception as exc:
            _LOG.warning("harness step failed: %s", exc)
            raw = getattr(self._harness, "observation", None)
        unified = self._builder.build(raw)
        reward = float(getattr(raw, "reward", 0.0) or 0.0)
        terminated = bool(getattr(raw, "terminated", False))
        truncated = bool(getattr(raw, "truncated", False))
        info = {
            "brief": unified.brief,
            "prompt": unified.prompt,
            "feedback": unified.feedback,
            "canonical_action": canonical,
        }
        return unified.frame, reward, terminated, truncated, info

    def close(self) -> None:
        """Release the underlying harness."""
        close = getattr(self._harness, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:
                _LOG.warning("harness close failed: %s", exc)
        self._harness = None

    @property
    def canonical_action_space(self) -> ActionSpace:
        """Return the canonical action space in use."""
        return self.action_space

    @property
    def last_canonical_action(self) -> CanonicalAction | None:
        """Return the most recent canonical action, if any."""
        return getattr(self, "_last_canonical", None)