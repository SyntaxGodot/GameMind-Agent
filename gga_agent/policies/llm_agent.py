"""Module docstring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from gga_agent.actions.base import CanonicalAction
from gga_agent.actions.tools import TOOL_NAMES
from gga_agent.obs.unified import UnifiedObservation
from gga_agent.policies.base import BasePolicy
from gga_agent.policies.memory import EpisodicMemory, ReflectiveMemory
from gga_agent.policies.reflection import ReflectionConfig, ReflectionLoop
from gga_agent.utils.logging import get_logger
from gga_agent.utils.timing import DecisionClock

__all__ = ["LLMBackend", "LLMPolicy", "OfflineBackend"]

_LOG = get_logger(__name__)


class LLMBackend(Protocol):
    """Protocol implemented by concrete model backends."""

    def decide(self, prompt: str) -> dict[str, Any]:
        """Return a JSON-like mapping with ``tool`` and ``params`` keys."""
        ...

    def reflect(self, prompt: str) -> list[str]:
        """Return short reflective notes."""
        ...


@dataclass
class OfflineBackend:
    """Deterministic backend used when no model is available.

    Returns ``skip`` for every decision and produces no reflective notes. This
    keeps the LLM policy functional (and scoreable) in CI and in local runs
    without weights.
    """

    def decide(self, prompt: str) -> dict[str, Any]:
        """Return a skip action."""
        return {"tool": "skip", "params": {}}

    def reflect(self, prompt: str) -> list[str]:
        """Return no notes."""
        return []


@dataclass
class LLMPolicy(BasePolicy):
    """VLM/LLM planner with episodic memory and periodic reflection.

    Parameters
    ----------
    backend:
        Concrete :class:`LLMBackend`. Defaults to :class:`OfflineBackend`.
    seed:
        Seed forwarded to the base policy; backends that sample should honour it.
    memory_size:
        Episodic memory capacity.
    reflection_every_n:
        Trigger reflection every N steps.
    max_decision_s:
        Soft budget for backend latency. Exceeding it yields ``skip``.
    """

    backend: LLMBackend = field(default_factory=OfflineBackend)
    seed: int = 0
    memory_size: int = 64
    reflection_every_n: int = 8
    max_decision_s: float = 1.0
    _episodic: EpisodicMemory = field(init=False, repr=False)
    _reflective: ReflectiveMemory = field(init=False, repr=False)
    _reflection: ReflectionLoop = field(init=False, repr=False)
    _clock: DecisionClock = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._episodic = EpisodicMemory(capacity=self.memory_size)
        self._reflective = ReflectiveMemory()
        self._reflection = ReflectionLoop(
            config=ReflectionConfig(every_n_steps=self.reflection_every_n),
            episodic=self._episodic,
            reflective=self._reflective,
            reflect_fn=self._reflect_fn,
        )
        self._clock = DecisionClock()

    def reset(self) -> None:
        """Reset per-game memories and reflection schedule."""
        self._episodic.reset()
        self._reflective.reset()
        self._reflection.reset()
        self._clock.reset_episode()

    def act(self, obs: UnifiedObservation) -> CanonicalAction:
        """Ask the backend to choose an action, falling back to ``skip``.

        Parameters
        ----------
        obs:
            Unified observation from the current step.

        Returns:
        -------
        CanonicalAction
            Action returned by the backend, or ``skip`` on error/timeout.
        """
        self._clock.start_decision()
        prompt = self._build_prompt(obs)
        try:
            raw = self.backend.decide(prompt)
        except Exception as exc:
            _LOG.warning("LLM backend failed: %s", exc)
            return self._finalise(obs, CanonicalAction.noop(), refused=False)
        elapsed = self._clock.end_decision()
        if elapsed > self.max_decision_s:
            _LOG.warning(
                "LLM decision took %.3fs > %.3fs; returning skip", elapsed, self.max_decision_s
            )
            return self._finalise(obs, CanonicalAction.noop(), refused=False)
        action = self._decode(raw)
        return self._finalise(obs, action, refused=False)

    def observe_outcome(self, obs: UnifiedObservation, score: float = 0.0) -> None:
        """Record the outcome and run reflection when scheduled."""
        refused = bool(obs.feedback.refused)
        self._reflection.record(refused=refused)
        self._reflection.maybe_reflect()

    def _finalise(
        self,
        obs: UnifiedObservation,
        action: CanonicalAction,
        *,
        refused: bool,
    ) -> CanonicalAction:
        self._episodic.add(
            step=obs.step,
            prompt=self._short_prompt(obs),
            action=action,
            refused=refused,
            reason=None,
        )
        return action

    def _reflect_fn(self, prompt: str, _episodic: EpisodicMemory) -> list[str]:
        try:
            return self.backend.reflect(prompt)
        except Exception as exc:
            _LOG.warning("LLM reflect failed: %s", exc)
            return []

    def _build_prompt(self, obs: UnifiedObservation) -> str:
        sections: list[str] = []
        sections.append("You are playing an unfamiliar browser game.")
        if obs.prompt:
            sections.append(obs.prompt)
        tools = ", ".join(TOOL_NAMES)
        sections.append(f"Available tools: {tools}.")
        recent = self._episodic.as_prompt(8)
        if recent:
            sections.append("Recent steps:\n" + recent)
        notes = self._reflective.as_prompt()
        if notes:
            sections.append("Notes:\n" + notes)
        if obs.feedback.tool:
            sections.append(
                f"Last action: {obs.feedback.tool} {obs.feedback.params}"
                + (f" (refused: {obs.feedback.reason})" if obs.feedback.refused else "")
            )
        sections.append('Reply with JSON: {"tool": "<name>", "params": {...}}')
        return "\n\n".join(sections)

    @staticmethod
    def _short_prompt(obs: UnifiedObservation) -> str:
        viewport = obs.brief.viewport
        return f"t={obs.elapsed_s:.1f}s step={obs.step} viewport={viewport}"

    @staticmethod
    def _decode(raw: Any) -> CanonicalAction:
        if not isinstance(raw, dict):
            _LOG.warning("LLM backend returned non-dict %s; using skip", type(raw).__name__)
            return CanonicalAction.noop()
        tool = str(raw.get("tool", "skip"))
        params = raw.get("params", {}) or {}
        if tool not in TOOL_NAMES:
            _LOG.warning("LLM backend returned unknown tool %r; using skip", tool)
            return CanonicalAction.noop()
        if tool == "skip":
            return CanonicalAction.noop()
        if not isinstance(params, dict):
            _LOG.warning("LLM backend params not a dict; using skip")
            return CanonicalAction.noop()
        return _canonical_from_tool(tool, params)

    @classmethod
    def from_config(cls, cfg: Any, backend: LLMBackend | None = None) -> LLMPolicy:
        """Build from a config object; backend may be injected for testing."""
        return cls(
            backend=backend or OfflineBackend(),
            seed=int(getattr(cfg, "seed", 0)),
            memory_size=int(getattr(cfg, "memory_size", 64)),
            reflection_every_n=int(getattr(cfg, "reflection_every_n", 8)),
            max_decision_s=float(getattr(cfg, "max_decision_s", 1.0)),
        )


def _canonical_from_tool(tool: str, params: dict[str, Any]) -> CanonicalAction:
    if tool in {"click", "move", "scroll"}:
        return CanonicalAction(
            intent=tool,  # type: ignore[arg-type]
            x=int(params.get("x", 0)),
            y=int(params.get("y", 0)),
            meta={"dy": int(params.get("dy", 1)), "dx": int(params.get("dx", 0))},
        )
    if tool == "drag":
        return CanonicalAction(
            intent="drag",
            x=int(params.get("x", 0)),
            y=int(params.get("y", 0)),
            end_x=int(params.get("end_x", 0)),
            end_y=int(params.get("end_y", 0)),
        )
    if tool in {"press_key", "key_down", "key_up"}:
        return CanonicalAction(
            intent=tool,  # type: ignore[arg-type]
            keys=(str(params.get("key", "Space")),),
            duration_ms=int(params["duration_ms"]) if "duration_ms" in params else None,
        )
    if tool == "hold_keys":
        keys = tuple(str(k) for k in params.get("keys", []))
        return CanonicalAction(
            intent="hold_keys",
            keys=keys,
            duration_ms=int(params["duration_ms"]) if "duration_ms" in params else None,
        )
    if tool == "wait":
        return CanonicalAction(intent="wait", duration_ms=int(params.get("duration_ms", 200)))
    if tool == "sequence":
        steps = tuple(
            (int(s.get("delay_ms", 0)), str(s.get("tool", "skip")), dict(s.get("params", {})))
            for s in params.get("steps", [])
        )
        return CanonicalAction(intent="sequence", steps=steps)
    return CanonicalAction.noop()
