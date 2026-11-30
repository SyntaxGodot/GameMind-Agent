"""Generalist Gaming Agent.

Top-level package for the Kaggle *Generalist Gaming Agent* competition
(https://www.kaggle.com/competitions/generalist-gaming-agent).

The package is organised into five concerns:

* :mod:`gga_agent.obs`      — observation preprocessing (frames, text, unified state).
* :mod:`gga_agent.actions`  — game-agnostic action-space adapter over the 11 tools.
* :mod:`gga_agent.policies` — policies: heuristic, PPO, and VLM/LLM planner.
* :mod:`gga_agent.env`      — local play harness, Gymnasium wrapper, protocol mirror.
* :mod:`gga_agent.eval`     — multi-game evaluation harness and metrics.
* :mod:`gga_agent.kaggle`   — the ``Agent`` entry point served by ``GGAInferenceServer``.

Importing the package must stay side-effect free and cheap: heavy optional
dependencies (``torch``, ``transformers``, ``playwright``) are imported lazily
inside the modules that need them, so ``import gga_agent`` works in a bare
environment and in CI.
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "Generalist Gaming Agent contributors"
__license__ = "MIT"

__all__ = [
    "__author__",
    "__license__",
    "__version__",
    "get_agent",
    "list_policies",
]

#: Names of the policy implementations registered in :mod:`gga_agent.registry`.
#: Kept as a plain tuple so it can be imported without pulling torch/transformers.
_POLICY_NAMES: tuple[str, ...] = ("heuristic", "ppo", "llm")


def list_policies() -> tuple[str, ...]:
    """Return the names of the available policy implementations.

    Returns:
    -------
    tuple of str
        Policy names that can be passed to :func:`get_agent` and to the
        ``policy`` field of ``configs/default.yaml``.

    Examples:
    --------
    >>> from gga_agent import list_policies
    >>> "heuristic" in list_policies()
    True
    """
    return _POLICY_NAMES


def get_agent(policy: str = "heuristic", **kwargs: object) -> object:
    """Instantiate a policy by name via the registry.

    This is a thin, lazily-importing convenience wrapper around
    :func:`gga_agent.registry.build_policy`. It defers the registry import so
    that ``import gga_agent`` never pulls in ``torch``, ``stable_baselines3``,
    or ``transformers`` unless a policy is actually requested.

    Parameters
    ----------
    policy:
        One of :func:`list_policies` (``"heuristic"``, ``"ppo"``, ``"llm"``).
    **kwargs:
        Forwarded to the policy constructor (see ``configs/*_agent.yaml``).

    Returns:
    -------
    object
        A policy instance implementing :class:`gga_agent.policies.base.Policy`.

    Raises:
    ------
    ValueError
        If ``policy`` is not a registered name.

    Examples:
    --------
    >>> agent = get_agent("heuristic", seed=0)  # doctest: +SKIP
    """
    from gga_agent.registry import build_policy  # local import: keep package import cheap

    return build_policy(name=policy, **kwargs)
