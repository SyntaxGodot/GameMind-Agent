"""Evaluation CLI.

Runs the evaluation harness on the configured games. This is the entry point
for ``gga-eval``. It supports two modes:

* **Subprocess** — execute the agent against local sample games via
  :func:`gga_agent.env.game_runner.run_local_game`. Requires the competition
  dataset.
* **Precomputed** — load a JSON file mapping ``game -> raw value``. Useful in
  CI and for reporting against previously collected results.

Usage::

    gga-eval --config configs/eval.yaml
    gga-eval --config configs/eval.yaml --precomputed runs/previous.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gga_agent.env.game_runner import run_local_game
from gga_agent.eval.harness import EvaluationHarness, HarnessConfig
from gga_agent.eval.metrics import SAMPLE_GAME_BASELINES
from gga_agent.utils.config import load_config
from gga_agent.utils.logging import configure_logging, get_logger
from gga_agent.utils.seeds import seed_everything

__all__ = ["main"]

_LOG = get_logger(__name__)


def main() -> None:
    """Entry point for ``gga-eval`` CLI."""
    configure_logging()
    parser = argparse.ArgumentParser(description="Evaluate an agent across games.")
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--precomputed", default=None, help="JSON of game -> raw value.")
    parser.add_argument("--agent-path", default="/kaggle/working/agent.py")
    parser.add_argument("--minutes", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.seed)

    harness_cfg = HarnessConfig(
        games=cfg.eval.games,
        repeats=cfg.eval.repeats,
        baselines=dict(SAMPLE_GAME_BASELINES),
        output_dir=Path(cfg.eval.output_dir),
        write_markdown=cfg.eval.report_format == "markdown",
    )

    precomputed: dict[str, float] | None = None
    if args.precomputed:
        precomputed = {
            k: float(v) for k, v in json.loads(Path(args.precomputed).read_text()).items()
        }
        _LOG.info("loaded %d precomputed values", len(precomputed))

    minutes = args.minutes if args.minutes is not None else cfg.env.minutes

    def runner(game: str) -> float:
        result = run_local_game(
            game=game,
            agent_path=args.agent_path,
            minutes=minutes,
            headless=cfg.env.headless,
        )
        return result.score

    harness = EvaluationHarness(harness_cfg, runner=None if precomputed else runner)
    result = harness.run(precomputed=precomputed)

    _LOG.info(
        "evaluation finished: mean=%.4f min=%.4f json=%s",
        result.mean,
        result.minimum,
        result.json_path,
    )


if __name__ == "__main__":
    main()
