"""Module docstring."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Final

import yaml

from gga_agent.utils.logging import get_logger

__all__ = [
    "AgentConfig",
    "AppConfig",
    "ConfigError",
    "EnvConfig",
    "EvalConfig",
    "apply_env_overrides",
    "load_config",
]

_LOG = get_logger(__name__)

_ENV_PREFIX: Final[str] = "GGA_"

_KNOWN_SECTIONS: Final[frozenset[str]] = frozenset({"agent", "env", "eval", "seed"})


class ConfigError(ValueError):
    """Raised when a configuration file is malformed or contains unknown keys."""


@dataclass(frozen=True)
class AgentConfig:
    """Policy and runtime settings for the agent."""

    policy: str = "heuristic"
    seed: int = 0
    device: str = "cpu"
    max_decision_s: float = 1.0
    memory_size: int = 256
    reflection_every_n: int = 8
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EnvConfig:
    """Environment / game-runner settings."""

    game: str = "off_line"
    minutes: float = 1.0
    headless: bool = True
    viewport_width: int = 640
    viewport_height: int = 480
    decision_interval_frames: int = 4
    fps: int = 20


@dataclass(frozen=True)
class EvalConfig:
    """Evaluation harness settings."""

    games: tuple[str, ...] = ("off_line",)
    repeats: int = 1
    output_dir: Path = Path("runs")
    report_format: str = "markdown"


@dataclass(frozen=True)
class AppConfig:
    """Root configuration object."""

    agent: AgentConfig = field(default_factory=AgentConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    seed: int = 0


def _coerce_scalar(value: str) -> Any:
    """Coerce an environment string to bool/int/float when obvious."""
    lowered = value.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def apply_env_overrides(
    raw: Mapping[str, Any], environ: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Apply ``GGA_<SECTION>_<FIELD>`` overrides to a raw config mapping.

    Parameters
    ----------
    raw:
        The config as loaded from YAML, before coercion into dataclasses.
    environ:
        Optional environment mapping; defaults to ``os.environ``.

    Returns:
    -------
    dict[str, Any]
        A new mapping with overrides applied. The input is not mutated.

    Examples:
    --------
    >>> apply_env_overrides({"agent": {"policy": "heuristic"}},
    ...                     {"GGA_AGENT_POLICY": "llm"})["agent"]["policy"]
    'llm'
    """
    env = environ if environ is not None else os.environ
    result: dict[str, Any] = {
        section: dict(body) if isinstance(body, Mapping) else body
        for section, body in raw.items()
    }

    for key, value in env.items():
        if not key.startswith(_ENV_PREFIX):
            continue
        parts = key[len(_ENV_PREFIX) :].lower().split("_", 1)
        if len(parts) != 2:
            continue
        section, field_name = parts
        if section not in _KNOWN_SECTIONS:
            continue
        if section == "seed":
            result["seed"] = _coerce_scalar(value)
            continue
        section_body = result.setdefault(section, {})
        if not isinstance(section_body, dict):
            raise ConfigError(f"override {key}: section '{section}' is not a mapping")
        section_body[field_name] = _coerce_scalar(value)

    return result


def _build_dataclass(cls: type, data: Mapping[str, Any], path: str) -> Any:
    """Recursively build a dataclass from a mapping, rejecting unknown keys."""
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: expected a mapping, got {type(data).__name__}")

    known = {f.name for f in fields(cls) if f.name != "extra"}
    has_extra = any(f.name == "extra" for f in fields(cls))

    unknown = set(data) - known - ({"extra"} if has_extra else set())
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown)}; allowed {sorted(known)}")

    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        if is_dataclass(f.type) and isinstance(f.type, type):
            kwargs[f.name] = _build_dataclass(f.type, value, f"{path}.{f.name}")
        elif f.name == "games" and isinstance(value, list):
            kwargs[f.name] = tuple(str(v) for v in value)
        elif f.name == "output_dir":
            kwargs[f.name] = Path(str(value))
        else:
            kwargs[f.name] = value

    if has_extra:
        extra_keys = set(data) - known
        kwargs["extra"] = {k: data[k] for k in extra_keys} if extra_keys else {}

    return cls(**kwargs)


def load_config(path: str | os.PathLike[str] | None = None) -> AppConfig:
    """Load, override, and validate a YAML configuration file.

    Parameters
    ----------
    path:
        Path to a YAML file. If ``None``, only defaults and environment
        overrides are applied.

    Returns:
    -------
    AppConfig
        A fully validated configuration.

    Raises:
    ------
    ConfigError
        If the file is missing, malformed, or contains unknown keys.

    Examples:
    --------
    >>> cfg = load_config("configs/default.yaml")  # doctest: +SKIP
    >>> cfg.agent.policy  # doctest: +SKIP
    'heuristic'
    """
    if path is None:
        raw: dict[str, Any] = {}
    else:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"config file not found: {p}")
        try:
            loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"{p}: invalid YAML: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ConfigError(f"{p}: top-level must be a mapping, got {type(loaded).__name__}")
        raw = loaded

    unknown_top = set(raw) - _KNOWN_SECTIONS - {"agent", "env", "eval", "seed"}
    if unknown_top:
        raise ConfigError(f"{path or '<defaults>'}: unknown sections {sorted(unknown_top)}")

    overridden = apply_env_overrides(raw)

    agent = _build_dataclass(AgentConfig, overridden.get("agent", {}), "agent")
    env = _build_dataclass(EnvConfig, overridden.get("env", {}), "env")
    ev = _build_dataclass(EvalConfig, overridden.get("eval", {}), "eval")
    seed = int(overridden.get("seed", 0))

    cfg = AppConfig(agent=agent, env=env, eval=ev, seed=seed)
    _LOG.info("loaded config policy=%s game=%s seed=%d", cfg.agent.policy, cfg.env.game, cfg.seed)
    return cfg
