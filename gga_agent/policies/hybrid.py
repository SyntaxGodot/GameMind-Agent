"""Generalist Hybrid Policy: UCB macro-actions + intrinsic curiosity + tracking.

Designed specifically for the Kaggle Generalist Gaming Agent (GGA) contract:
- Parses `obs.brief.description` and `obs.brief.controls` to discover valid
  keys, pointer usage, turn-based vs real-time style, and genre priors.
- Builds an intrinsic reward from screen novelty, motion, and rare-tile (HUD /
  score counter) changes, standardized online and credited with eligibility
  traces across a UCB1 bandit of macro-actions.
- Uses `skip` (`CanonicalAction.noop()`) while a multi-tick `sequence` is
  executing so programs actually run instead of being replaced every 200 ms.
- Handles start screens, frozen/stuck states, game-over recovery, and
  `reload`/`relaunch` events automatically.
- Keeps CPU-only execution at ~1-2 ms per decision with zero heavy imports
  when `use_vlm=False`.
"""

from __future__ import annotations

import math
import random
import re
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from gga_agent.actions.base import CanonicalAction
from gga_agent.obs.unified import UnifiedObservation
from gga_agent.policies.base import BasePolicy
from gga_agent.policies.combat_trainer import CombatTrainer
from gga_agent.utils.logging import get_logger

if TYPE_CHECKING:
    from gga_agent.policies.vlm_backend import LLaVABackend

__all__ = ["HybridPolicy", "parse_brief"]

_LOG = get_logger(__name__)

_RESTART_CODES = frozenset({"reload", "relaunch"})
_TICK_MS = 200

_KEYSETS: dict[str, list[str]] = {
    "arrows": ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"],
    "wasd": ["a", "d", "w", "s"],
    "space": ["Space"],
    "zx": ["z", "x"],
    "qwer": ["q", "w", "e", "r"],
    "enter": ["Enter"],
}

_PRIORS: list[tuple[tuple[str, ...], dict[str, float]]] = [
    (("platform", "jump", "runner", "climb"), {"ArrowRight": 0.5, "d": 0.5, "Space": 0.45}),
    (
        ("shoot", "fire", "aim", "enemy", "enemies", "ship", "kill", "asteroid", "destroy"),
        {"Space": 0.5, "ArrowLeft": 0.25, "ArrowRight": 0.25, "a": 0.25, "d": 0.25},
    ),
    (
        ("race", "racing", "drive", "car", "steer", "line", "lane"),
        {"ArrowUp": 0.55, "ArrowLeft": 0.35, "ArrowRight": 0.35, "w": 0.5},
    ),
    (
        ("maze", "dungeon", "explore", "collect", "nutrient", "stairs"),
        {"ArrowLeft": 0.3, "ArrowRight": 0.3, "ArrowUp": 0.3, "ArrowDown": 0.3},
    ),
]

_SWEEP_WORDS = (
    "shoot",
    "fire",
    "enemy",
    "enemies",
    "collect",
    "maze",
    "explore",
    "coin",
    "asteroid",
    "destroy",
    "survive",
)
_SHOOTER_WORDS = (
    "shoot",
    "fire",
    "aim",
    "left mouse button",
    "fire continuously",
    "destroy",
    "rival ship",
)
_TURN_BASED_WORDS = ("turn-based", "one grid step", "every move", "ignored while")
_PAIRS = (("ArrowLeft", "ArrowRight"), ("ArrowUp", "ArrowDown"), ("a", "d"), ("w", "s"))


def parse_brief(text: str) -> tuple[list[str], bool, bool, bool, bool]:
    """Parse brief + controls text into keys and high-level flags.

    Returns:
    -------
    tuple
        ``(keys, can_click, is_shooter, is_turn_based, has_restart_r)``
    """
    t = (text or "").lower()
    keys: list[str] = []
    if "arrow" in t or "cursor key" in t:
        keys.extend(_KEYSETS["arrows"])
    if "wasd" in t or re.search(r"\bw\b.*\ba\b.*\bs\b.*\bd\b", t):
        keys.extend(_KEYSETS["wasd"])
    if any(w in t for w in ("space", "jump", "shoot", "fire", "thrust")):
        keys.extend(_KEYSETS["space"])
    if re.search(r"\b[zx]\b", t):
        keys.extend(_KEYSETS["zx"])
    if re.search(r"\bq\s*,\s*w\s*,\s*e\b", t):
        keys.extend(_KEYSETS["qwer"])
    if "enter" in t:
        keys.extend(_KEYSETS["enter"])
    has_restart_r = bool(re.search(r"press\s+['\"]?r['\"]?\s+to\s+(restart|play again)", t))
    if has_restart_r:
        keys.append("r")

    can_click = any(
        w in t for w in ("click", "mouse", "tap", "drag", "pointer", "button", "hover", "aim")
    )
    is_shooter = any(w in t for w in _SHOOTER_WORDS) and can_click
    is_turn_based = any(w in t for w in _TURN_BASED_WORDS)

    if not keys and not can_click:
        keys = _KEYSETS["arrows"] + _KEYSETS["space"] + _KEYSETS["enter"]
        can_click = True

    return list(dict.fromkeys(keys)), can_click, is_shooter, is_turn_based, has_restart_r


def _blocks(arr: np.ndarray, n: int) -> np.ndarray:
    h, w = arr.shape[:2]
    sh, sw = max(h // n, 1), max(w // n, 1)
    cropped = arr[: sh * n, : sw * n]
    out: np.ndarray = cropped.reshape(n, sh, n, sw, *cropped.shape[2:]).mean(axis=(1, 3))
    return out


@dataclass
class HybridPolicy(BasePolicy):
    """Generalist UCB macro-action policy with intrinsic curiosity and tracking."""

    seed: int = 0
    use_vlm: bool = False
    w_novel: float = 0.35
    w_motion: float = 0.55
    w_rare: float = 2.2
    ucb_c: float = 0.75
    eps: float = 0.05
    hold_min: int = 2
    hold_max: int = 6
    grid: int = 4
    stuck_frames: int = 8

    _combat_trainer: CombatTrainer = field(default_factory=CombatTrainer)
    _vlm: LLaVABackend | None = field(default=None, init=False, repr=False)
    _rng: random.Random = field(init=False, repr=False)
    _last_action: CanonicalAction | None = field(default=None, init=False, repr=False)
    _brief_sig: str | None = field(default=None, init=False, repr=False)
    _step_count: int = field(default=0, init=False, repr=False)
    _restarts: int = field(default=0, init=False, repr=False)

    # Parsed game capabilities
    _keys: list[str] = field(default_factory=list, init=False, repr=False)
    _can_click: bool = field(default=True, init=False, repr=False)
    _is_shooter: bool = field(default=False, init=False, repr=False)
    _is_turn_based: bool = field(default=False, init=False, repr=False)
    _has_restart_r: bool = field(default=False, init=False, repr=False)

    # Bandit state
    _arms: list[tuple[str, Any]] = field(default_factory=list, init=False, repr=False)
    _n: np.ndarray = field(init=False, repr=False)
    _q: np.ndarray = field(init=False, repr=False)
    _t: int = field(default=0, init=False, repr=False)
    _trace: deque[int] = field(init=False, repr=False)

    # Perceptual / intrinsic reward state
    _frames: int = field(default=0, init=False, repr=False)
    _r_mu: float = field(default=0.0, init=False, repr=False)
    _r_var: float = field(default=0.05, init=False, repr=False)
    _seen: dict[bytes, int] = field(default_factory=dict, init=False, repr=False)
    _tile_freq: np.ndarray = field(init=False, repr=False)
    _prev_g: np.ndarray | None = field(default=None, init=False, repr=False)
    _prev_t: np.ndarray | None = field(default=None, init=False, repr=False)
    _rgb_t: np.ndarray | None = field(default=None, init=False, repr=False)
    _chg_t: np.ndarray = field(init=False, repr=False)

    # Persistence & recovery state
    _opening: list[str] = field(default_factory=list, init=False, repr=False)
    _left: int = field(default=0, init=False, repr=False)
    _still: int = field(default=0, init=False, repr=False)
    _recovery_idx: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._n = np.zeros(1, dtype=np.float64)
        self._q = np.zeros(1, dtype=np.float64)
        self._trace = deque(maxlen=3)
        self._tile_freq = np.zeros((8, 8), dtype=np.float64)
        self._chg_t = np.zeros((8, 8), dtype=np.float64)
        if self.use_vlm:
            try:
                from gga_agent.policies.vlm_backend import LLaVABackend

                self._vlm = LLaVABackend()
            except Exception as exc:
                _LOG.warning("Failed to load VLM (%s); falling back to UCB policy", exc)
                self._vlm = None
        self._setup_game("")

    def reset(self) -> None:
        """Reset all per-game state."""
        self._step_count = 0
        self._restarts = 0
        self._brief_sig = None
        self._last_action = None
        self._combat_trainer.reset()
        self._setup_game("")

    def _setup_game(self, brief_text: str) -> None:
        self._keys, self._can_click, self._is_shooter, self._is_turn_based, self._has_restart_r = (
            parse_brief(brief_text)
        )
        t = (brief_text or "").lower()

        arms: list[tuple[str, Any]] = []
        if self._is_turn_based:
            # In turn-based grid games, single taps avoid wasting moves on held repeats.
            for k in self._keys:
                if k != "r":
                    arms.append(("tap", k))
        else:
            for k in self._keys:
                if k != "r":
                    arms.append(("hold", k))
                    arms.append(("tap", k))
        arms.append(("noop", None))

        if self._can_click:
            for i in range(self.grid):
                for j in range(self.grid):
                    arms.append(("click", (i, j)))
            arms.append(("click_sal", None))
            arms.append(("click_mot", None))
            arms.append(("click_center", None))

        if not self._is_turn_based:
            if "Space" in self._keys:
                for k in self._keys:
                    if k not in {"Space", "Enter", "r"}:
                        arms.append(("combo", (k, "Space")))
            for k1, k2 in _PAIRS:
                if k1 in self._keys and k2 in self._keys:
                    extra = "Space" if "Space" in self._keys else None
                    arms.append(("sweep", (k1, k2, extra)))

        if self._is_shooter:
            arms.append(("aim_fire", None))
            for k in self._keys:
                if k in {"a", "d", "w", "s", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"}:
                    arms.append(("aim_fire", k))

        self._arms = arms
        prior = np.zeros(len(arms), dtype=np.float64)
        for words, bonus in _PRIORS:
            if any(w in t for w in words):
                for i, (kind, arg) in enumerate(arms):
                    if kind == "combo":
                        prior[i] = max(
                            prior[i], 0.8 * (bonus.get(arg[0], 0.0) + bonus.get(arg[1], 0.0))
                        )
                    elif kind in {"hold", "tap"} and arg in bonus:
                        prior[i] = max(prior[i], bonus[arg])
        if any(w in t for w in _SWEEP_WORDS):
            for i, (kind, _arg) in enumerate(arms):
                if kind == "sweep":
                    prior[i] = max(prior[i], 0.55)
        if self._is_shooter:
            for i, (kind, _arg) in enumerate(arms):
                if kind == "aim_fire":
                    prior[i] = max(prior[i], 0.9)

        self._q = prior.copy()
        self._n = (prior > 0.0).astype(np.float64)
        self._t = 0
        self._trace.clear()

        opening: list[str] = []
        if self._can_click:
            opening.extend(["click_sal", "click_center"])
        if "Space" in self._keys or not opening:
            opening.append("key:Space")
        opening.append("key:Enter")
        if self._has_restart_r:
            opening.append("key:r")
        self._opening = opening

        self._frames = 0
        self._r_mu = 0.0
        self._r_var = 0.05
        self._seen.clear()
        self._tile_freq = np.zeros((8, 8), dtype=np.float64)
        self._prev_g = None
        self._prev_t = None
        self._rgb_t = None
        self._chg_t = np.zeros((8, 8), dtype=np.float64)
        self._left = 0
        self._still = 0
        self._recovery_idx = 0

    def act(self, obs: UnifiedObservation) -> CanonicalAction:
        """Choose the next action (returning `noop`/`skip` while a sequence runs)."""
        raw_controls = obs.brief.raw.get("controls", "")
        controls_text = (
            raw_controls
            if isinstance(raw_controls, str) and raw_controls
            else str(dict(obs.brief.controls))
            if obs.brief.controls
            else ""
        )
        brief_sig = f"{obs.brief.description} {controls_text}".strip()
        if obs.new_game or brief_sig != self._brief_sig:
            self._brief_sig = brief_sig
            self._combat_trainer.reset()
            self._setup_game(brief_sig)

        self._step_count += 1

        # Handle harness refusal & reload/relaunch events
        if obs.feedback.refused:
            self._credit(-1.0)
            self._left = 0

        dropped = obs.feedback.raw.get("dropped") or []
        if (
            self._restarts < 2
            and isinstance(dropped, list)
            and any(isinstance(d, dict) and d.get("code") in _RESTART_CODES for d in dropped)
        ):
            self._restarts += 1
            self._opening = (
                ["click_sal", "click_center", "key:Space", "key:Enter"]
                if self._can_click
                else ["key:Space", "key:Enter"]
            )
            self._left = 0

        novelty, motion, rare = self._perceive(obs)
        reward = self.w_novel * novelty + self.w_motion * motion + self.w_rare * rare
        self._r_mu += 0.02 * (reward - self._r_mu)
        self._r_var += 0.02 * ((reward - self._r_mu) ** 2 - self._r_var)
        if self._trace:
            self._credit((reward - self._r_mu) / (math.sqrt(self._r_var) + 1e-3))

        self._still = self._still + 1 if motion < 0.0025 else 0

        # 0. Start-screen opener sequence
        if self._opening:
            step = self._opening.pop(0)
            action = self._special_action(step, obs)
            self._last_action = action
            return action

        # 1. If a multi-tick sequence is still running and we're not stuck, reply skip!
        if self._left > 0 and self._still < self.stuck_frames:
            self._left -= 1
            if self._trace:
                last_kind = self._arms[self._trace[-1]][0]
                if last_kind.startswith("click") or last_kind == "aim_fire":
                    action = self._build_arm_action(self._trace[-1], obs, ticks=1)
                    self._last_action = action
                    return action
            return CanonicalAction.noop()

        # 2. Frozen / game-over recovery
        if self._still >= self.stuck_frames:
            self._still = 0
            self._left = 0
            recovery_pool = ["click_sal", "click_center", "key:Space", "key:Enter"]
            if self._has_restart_r:
                recovery_pool.append("key:r")
            step = recovery_pool[self._recovery_idx % len(recovery_pool)]
            self._recovery_idx += 1
            action = self._special_action(step, obs)
            self._last_action = action
            return action

        # 3. Optional VLM call every 20 steps (only when explicitly enabled)
        if self._vlm is not None and self._step_count % 20 == 0:
            vlm_action = self._vlm_action(obs)
            if not vlm_action.is_noop():
                self._last_action = vlm_action
                return vlm_action

        # 4. UCB1 macro-action selection
        idx = self._pick_arm()
        self._trace.append(idx)
        kind, _arg = self._arms[idx]

        if kind.startswith("click") or kind == "tap" or kind == "noop":
            self._left = 0
            ticks = 1
        elif kind == "sweep":
            self._left = self._rng.randint(6, 12)
            ticks = self._left
        elif kind == "aim_fire":
            self._left = self._rng.randint(2, 4)
            ticks = self._left
        else:
            self._left = self._rng.randint(self.hold_min, self.hold_max)
            ticks = self._left

        action = self._build_arm_action(idx, obs, ticks=ticks)
        self._last_action = action
        return action

    def observe_outcome(self, obs: UnifiedObservation, score: float = 0.0) -> None:
        """Forward the last action and optional numeric score to CombatTrainer."""
        if self._last_action is not None:
            self._combat_trainer.observe(obs, self._last_action, score)

    def _perceive(self, obs: UnifiedObservation) -> tuple[float, float, float]:
        frame = obs.frame
        latest = frame[-3:, :, :] if frame.shape[0] >= 3 else frame[-1:, :, :]
        hwc = np.transpose(latest, (1, 2, 0)).astype(np.float32)
        if min(hwc.shape[:2]) < 32:
            return 0.0, 0.0, 0.0

        rgb = _blocks(hwc, 32)
        gray = rgb.mean(axis=2)
        tiles = gray.reshape(8, 4, 8, 4).mean(axis=(1, 3))
        self._rgb_t = rgb.reshape(8, 4, 8, 4, -1).mean(axis=(1, 3))

        # Quantized frame hash for novelty
        key = (gray * 8.0).clip(0, 7).astype(np.uint8).tobytes()
        if len(self._seen) > 4096:
            self._seen.clear()
        cnt = self._seen.get(key, 0)
        self._seen[key] = cnt + 1
        novelty = 1.0 / math.sqrt(1.0 + cnt)

        if self._prev_g is None or self._prev_t is None:
            motion = 0.0
            rare = 0.0
        else:
            motion = float(np.abs(gray - self._prev_g).mean())
            self._chg_t = np.abs(tiles - self._prev_t)
            chg = self._chg_t > (6.0 / 255.0)
            if self._frames > 30:
                rare = float((chg * (self._tile_freq < 0.08 * (self._frames + 20.0))).sum()) / 4.0
            else:
                rare = 0.0
            self._tile_freq += chg

        self._prev_g = gray
        self._prev_t = tiles
        self._frames += 1
        return novelty, motion, rare

    def _pick_arm(self) -> int:
        self._t += 1
        fresh = np.where(self._n == 0.0)[0]
        if len(fresh) > 0:
            return int(self._rng.choice(list(fresh)))
        if self._rng.random() < self.eps:
            return self._rng.randrange(len(self._arms))
        bonus = self.ucb_c * np.sqrt(np.log(self._t + 1.0) / np.maximum(self._n, 1e-6))
        return int(np.argmax(self._q + bonus))

    def _credit(self, r: float) -> None:
        for lag, idx in enumerate(reversed(self._trace)):
            if idx >= len(self._n):
                continue
            w = 0.6**lag
            self._n[idx] += w
            self._q[idx] += w * (r - self._q[idx]) / self._n[idx]

    def _special_action(self, step: str, obs: UnifiedObservation) -> CanonicalAction:
        width, height = self._viewport(obs)
        if step.startswith("key:"):
            return CanonicalAction(intent="press_key", keys=(step[4:],), duration_ms=100)
        if step == "click_center":
            return CanonicalAction(intent="click", x=width // 2, y=height // 2)
        return self._click_salient(obs, use_motion=False)

    def _build_arm_action(
        self, idx: int, obs: UnifiedObservation, *, ticks: int
    ) -> CanonicalAction:
        kind, arg = self._arms[idx]
        width, height = self._viewport(obs)
        ms = max(1, ticks) * _TICK_MS

        if kind == "hold":
            return CanonicalAction(
                intent="sequence",
                steps=((ms, "raw", {"keys": [arg]}), (0, "raw", {"keys": []})),
            )
        if kind == "tap":
            return CanonicalAction(intent="press_key", keys=(arg,), duration_ms=100)
        if kind == "combo":
            return CanonicalAction(
                intent="sequence",
                steps=((ms, "raw", {"keys": [arg[0], arg[1]]}), (0, "raw", {"keys": []})),
            )
        if kind == "sweep":
            k1, k2, extra = arg
            n_seg = max(1, ms // 600)
            steps_list: list[tuple[int, str, dict[str, Any]]] = []
            for s in range(n_seg):
                keys = [k1 if s % 2 == 0 else k2]
                if extra:
                    keys.append(extra)
                steps_list.append((600, "raw", {"keys": keys}))
            steps_list.append((0, "raw", {"keys": []}))
            return CanonicalAction(intent="sequence", steps=tuple(steps_list))
        if kind == "aim_fire":
            tx, ty = self._target_xy(obs, use_motion=True)
            step_params: dict[str, Any] = {"x": tx, "y": ty, "buttons": ["left"]}
            if arg:
                step_params["keys"] = [arg]
            return CanonicalAction(
                intent="sequence",
                steps=((ms, "raw", step_params), (0, "raw", {"keys": [], "buttons": []})),
            )
        if kind == "click":
            gi, gj = arg
            x = int((gj + self._rng.random()) * width / self.grid)
            y = int((gi + self._rng.random()) * height / self.grid)
            return CanonicalAction(
                intent="click", x=min(max(0, x), width - 1), y=min(max(0, y), height - 1)
            )
        if kind == "click_sal":
            return self._click_salient(obs, use_motion=False)
        if kind == "click_mot":
            return self._click_salient(obs, use_motion=True)
        if kind == "click_center":
            return CanonicalAction(intent="click", x=width // 2, y=height // 2)
        return CanonicalAction(intent="wait", duration_ms=min(ms, 200))

    def _target_xy(self, obs: UnifiedObservation, *, use_motion: bool) -> tuple[int, int]:
        width, height = self._viewport(obs)
        if self._rgb_t is None:
            return width // 2, height // 2
        if use_motion and float(self._chg_t.max()) > (6.0 / 255.0):
            score_map = self._chg_t.copy()
            score_map[0, :] = 0.0
            idx = int(np.argmax(score_map))
        else:
            median_rgb = np.median(self._rgb_t.reshape(-1, self._rgb_t.shape[2]), axis=0)
            sal = np.abs(self._rgb_t - median_rgb).sum(axis=2)
            sal[0, :] = 0.0
            idx = int(np.argmax(sal))
        ti, tj = divmod(idx, 8)
        x = int((tj + 0.5) * width / 8)
        y = int((ti + 0.5) * height / 8)
        return min(max(0, x), width - 1), min(max(0, y), height - 1)

    def _click_salient(self, obs: UnifiedObservation, *, use_motion: bool) -> CanonicalAction:
        tx, ty = self._target_xy(obs, use_motion=use_motion)
        return CanonicalAction(intent="click", x=tx, y=ty)

    def _vlm_action(self, obs: UnifiedObservation) -> CanonicalAction:
        if self._vlm is None:
            return CanonicalAction.noop()
        prompt = (
            f"You are playing a game. {obs.prompt}\n"
            "What is the best tool and parameters to use next?"
        )
        latest_frame = obs.frame[-3:, :, :] if obs.frame.shape[0] >= 3 else obs.frame[-1:, :, :]
        raw = self._vlm.decide(prompt, latest_frame)
        try:
            tool = raw.get("tool", "skip")
            params = raw.get("params", {}) or {}
            width, height = self._viewport(obs)
            if tool == "click":
                return CanonicalAction(
                    intent="click",
                    x=int(params.get("x", width // 2)),
                    y=int(params.get("y", height // 2)),
                )
            if tool == "press_key":
                return CanonicalAction(intent="press_key", keys=(str(params.get("key", "Space")),))
        except Exception:
            pass
        return CanonicalAction.noop()

    @staticmethod
    def _viewport(obs: UnifiedObservation) -> tuple[int, int]:
        if obs.brief.viewport is not None:
            return obs.brief.viewport
        return (640, 480)
