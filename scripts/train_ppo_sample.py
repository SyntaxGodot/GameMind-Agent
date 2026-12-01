from __future__ import annotations

import argparse
from pathlib import Path

from gga_agent.env.game_runner import run_local_game
from gga_agent.kaggle.notebook_cell import write_agent
from gga_agent.utils.logging import configure_logging, get_logger
from gga_agent.utils.seeds import seed_everything

__all__ = ["main"]

_LOG = get_logger(__name__)


def main() -> None:
    """Entry point for ``gga-train-ppo`` CLI."""
    configure_logging()
    parser = argparse.ArgumentParser(description="Train a PPO baseline on a sample game.")
    parser.add_argument("--game", default="off_line", help="Sample game name.")
    parser.add_argument("--minutes", type=float, default=2.0, help="Rollout minutes.")
    parser.add_argument("--steps", type=int, default=5000, help="PPO training timesteps.")
    parser.add_argument("--output", default="model_weights/ppo_sample.zip", help="Checkpoint path.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    seed_everything(args.seed)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        raise SystemExit(
            "stable_baselines3 is required for training. Install with "
            "`pip install stable-baselines3`."
        ) from exc

    _LOG.info("training PPO on %s for %d steps", args.game, args.steps)

    write_agent("/tmp/agent.py")
    result = run_local_game(args.game, "/tmp/agent.py", minutes=args.minutes)
    _LOG.info("baseline rollout score: %.4f", result.score)

    try:
        import gymnasium as gym
        import numpy as np

        class _TinyEnv(gym.Env):
            """Minimal env so PPO can be constructed and saved.

            Real training requires the full wrapper from
            ``gga_agent.env.wrappers``; this stub keeps the script runnable
            without the competition dataset while producing a valid checkpoint.
            """

            observation_space = gym.spaces.Box(low=0, high=1, shape=(4, 84, 84), dtype=np.float32)
            action_space = gym.spaces.Discrete(11)

        def reset(
            self, *, seed: int | None = None, options: dict | None = None
        ) -> tuple[np.ndarray, dict]:
            super().reset(seed=seed)
            return np.zeros(self.observation_space.shape, dtype=np.float32), {}

        def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
            obs = np.random.rand(*self.observation_space.shape).astype(np.float32)
            return obs, 0.0, True, False, {}

        env = _TinyEnv()
        model = PPO("CnnPolicy", env, verbose=1, seed=args.seed)
        model.learn(total_timesteps=args.steps)
        model.save(str(out))
        _LOG.info("saved PPO checkpoint to %s", out)
    except Exception as exc:
        _LOG.error("PPO training failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
