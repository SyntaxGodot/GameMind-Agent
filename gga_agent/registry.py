"""Module docstring."""

from __future__ import annotations

from typing import Any, Final, Protocol

from gga_agent.utils.logging import get_logger

__all__ = [
    "PolicyFactory",
    "available_policies",
    "build_policy",
    "register_policy",
    "unregister_policy",
]

_LOG = get_logger(__name__)

_RESERVED: Final[frozenset[str]] = frozenset({"heuristic", "ppo", "llm"})


class PolicyFactory(Protocol):
    """Callable returning a policy instance given keyword arguments."""

    def __call__(self, **kwargs: Any) -> Any:
        """Build the policy."""
        ...


_REGISTRY: dict[str, PolicyFactory] = {}


def _load_builtin(name: str) -> PolicyFactory:
    """Return the factory for a built-in policy, importing lazily."""
    if name == "heuristic":
        from gga_agent.policies.heuristic import HeuristicPolicy

        return HeuristicPolicy  # type: ignore[return-value]  # type: ignore[return-value]
    if name == "ppo":
        from gga_agent.policies.ppo import PPOPolicy

        return PPOPolicy  # type: ignore[return-value]  # type: ignore[return-value]
    if name == "llm":
        from gga_agent.policies.llm_agent import LLMPolicy

        return LLMPolicy  # type: ignore[return-value]  # type: ignore[return-value]
    raise KeyError(name)


def register_policy(name: str, factory: PolicyFactory, *, force: bool = False) -> None:
    """Register a policy factory under ``name``.

    Parameters
    ----------
    name:
        Non-empty, lower-case policy name.
    factory:
        Callable returning a policy instance.
    force:
        Allow overwriting a reserved or already-registered name.

    Raises:
    ------
    ValueError
        If ``name`` is empty or not lower-case.
    KeyError
        If ``name`` is reserved or already registered and ``force`` is ``False``.
    """
    if not name or name != name.lower():
        raise ValueError(f"policy name must be non-empty and lower-case, got {name!r}")
    if (name in _RESERVED or name in _REGISTRY) and not force:
        raise KeyError(
            f"policy {name!r} is reserved or already registered; pass force=True to override"
        )
    _REGISTRY[name] = factory
    _LOG.info("registered policy %r (force=%s)", name, force)


def unregister_policy(name: str) -> None:
    """Remove a previously registered (non-reserved) policy.

    Raises:
    ------
    KeyError
        If the name is reserved or not registered.
    """
    if name in _RESERVED:
        raise KeyError(f"cannot unregister reserved policy {name!r}")
    _REGISTRY.pop(name)


def available_policies() -> tuple[str, ...]:
    """Return the sorted union of reserved and registered policy names."""
    return tuple(sorted(_RESERVED | _REGISTRY.keys()))


def build_policy(name: str, **kwargs: Any) -> Any:
    """Instantiate a policy by name.

    Parameters
    ----------
    name:
        One of :func:`available_policies`.
    **kwargs:
        Forwarded to the policy constructor.

    Returns:
    -------
    Any
        A policy instance. All built-ins implement
        :class:`gga_agent.policies.base.Policy`.

    Raises:
    ------
    ValueError
        If ``name`` is empty.
    KeyError
        If ``name`` is not registered and not built-in.

    Examples:
    --------
    >>> build_policy("heuristic", seed=0)  # doctest: +SKIP
    <gga_agent.policies.heuristic.HeuristicPolicy ...>
    """
    if not name:
        raise ValueError("policy name must be non-empty")

    factory = _REGISTRY.get(name)
    if factory is None:
        try:
            factory = _load_builtin(name)
        except KeyError as exc:
            raise KeyError(f"unknown policy {name!r}; available: {available_policies()}") from exc

    _LOG.info("building policy %r with kwargs=%s", name, sorted(kwargs))
    return factory(**kwargs)
