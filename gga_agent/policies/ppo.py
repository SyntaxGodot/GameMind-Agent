"""Module docstring."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from gga_agent.actions.base import CanonicalAction
from gga_agent.actions.space import ActionSpace
from gga_agent.obs.unified import UnifiedObservation
from gga_agent.policies.base import BasePolicy
from gga_agent.utils.logging import get_logger

__all__ = ["PPOPolicy"]

_LOG = get_logger(__name__)


@dataclass
class PPOPolicy(BasePolicy):
    """Inference wrapper around a Stable-Baselines3 PPO checkpoint.

    Parameters
    ----------
    checkpoint:
        Path to a ``.zip`` produced by ``PPO.save``. If ``None`` or missing,
        the policy falls back to uniform-random actions.
    action_space:
        Canonical action space used to decode the network output.
    device:
        Torch device string (``"cpu"``, ``"cuda"``).
    deterministic:
        Whether to request deterministic actions from the checkpoint.
    seed:
        Seed for the fallback RNG.
    """

    checkpoint: str | Path | None = None
    action_space: ActionSpace = field(default_factory=ActionSpace)
    device: str = "cpu"
    deterministic: bool = True
    seed: int = 0
    _model: Any = field(default=None, init=False, repr=False)
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._model = self._load_checkpoint()

    def reset(self) -> None:
        """Reset the fallback RNG and any recurrent state."""
        self._rng = np.random.default_rng(self.seed)
        if self._model is not None and hasattr(self._model, "reset_states"):
            self._model.reset_states()

    def act(self, obs: UnifiedObservation) -> CanonicalAction:
        """Choose an action via the loaded model or the random fallback.

        Parameters
        ----------
        obs:
            Unified observation. Its ``frame`` is used as the model input.

        Returns:
        -------
        CanonicalAction
            Decoded action, bounded to the viewport.
        """
        if self._model is None:
            return self._fallback_action(obs)

        try:
            raw, _ = self._model.predict(obs.frame, deterministic=self.deterministic)
        except Exception as exc:
            _LOG.warning("PPO predict failed (%s); using fallback", exc)
            return self._fallback_action(obs)

        try:
            return self.action_space.from_policy_output(raw)
        except Exception as exc:
            _LOG.warning("could not decode PPO output (%s); using fallback", exc)
            return self._fallback_action(obs)

    def _fallback_action(self, obs: UnifiedObservation) -> CanonicalAction:
        width, height = obs.brief.viewport or (640, 480)
        if self._rng.random() < 0.5:
            return CanonicalAction.noop()
        return CanonicalAction(
            intent="click",
            x=int(self._rng.integers(0, width)),
            y=int(self._rng.integers(0, height)),
        )

    def _load_checkpoint(self) -> Any:
        if self.checkpoint is None:
            _LOG.info("PPOPolicy: no checkpoint; using random fallback")
            return None
        path = Path(self.checkpoint)
        if not path.is_file():
            _LOG.warning("PPO checkpoint not found at %s; using random fallback", path)
            return None
        try:
            from stable_baselines3 import PPO
        except ImportError as exc:
            _LOG.warning("stable_baselines3 not installed (%s); using random fallback", exc)
            return None
        try:
            model = PPO.load(str(path), device=self.device)
        except Exception as exc:
            _LOG.warning("failed to load PPO checkpoint %s (%s); using random fallback", path, exc)
            return None
        _LOG.info("PPOPolicy: loaded checkpoint from %s on %s", path, self.device)
        return model

    @classmethod
    def from_config(cls, cfg: Any) -> PPOPolicy:
        """Build from a config object with ``checkpoint``, ``device``, ``seed``."""
        return cls(
            checkpoint=getattr(cfg, "checkpoint", None),
            device=str(getattr(cfg, "device", "cpu")),
            deterministic=bool(getattr(cfg, "deterministic", True)),
            seed=int(getattr(cfg, "seed", 0)),
        )
