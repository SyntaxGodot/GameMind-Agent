"""Module docstring."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from gga_agent.actions.base import CanonicalAction
from gga_agent.obs.unified import UnifiedObservation

__all__ = ["BasePolicy", "Policy"]


@runtime_checkable
class Policy(Protocol):
    """Protocol implemented by all policies."""

    def reset(self) -> None:
        """Reset per-game state. Called when a new game starts."""
        ...

    def act(self, obs: UnifiedObservation) -> CanonicalAction:
        """Choose an action for the given observation."""
        ...

    def observe_outcome(self, obs: UnifiedObservation, score: float = 0.0) -> None:
        """Optional hook called after the action has been applied."""
        ...


class BasePolicy:
    """Convenience base class implementing no-op lifecycle hooks.

    Subclasses override :meth:`act` and, when needed, :meth:`reset` and
    :meth:`observe_outcome`. This keeps concrete policies focused on their
    decision logic.
    """

    def __init__(self, seed: int = 0, **_: Any) -> None:
        """Store the seed for subclasses that use randomness."""
        self.seed = seed

    def reset(self) -> None:
        """No-op by default."""

    def act(self, obs: UnifiedObservation) -> CanonicalAction:
        """Return a no-op action by default; subclasses must override."""
        raise NotImplementedError(f"{type(self).__name__} must implement act()")

    def observe_outcome(self, obs: UnifiedObservation, score: float = 0.0) -> None:
        """No-op by default. Override to learn from score changes."""
        pass
