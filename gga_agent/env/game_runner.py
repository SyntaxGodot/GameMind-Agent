from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gga_agent.utils.logging import get_logger

__all__ = ["GameResult", "run_local_game", "run_sample_games"]

_LOG = get_logger(__name__)

_SCORE_RE = re.compile(r"Score:\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)


@dataclass(frozen=True)
class GameResult:
    """Result of a local sample-game run.

    Attributes
    ----------
    game:
        The game name (e.g. ``"off_line"``).
    score:
        The parsed score in ``[0, 1]``. Defaults to ``0.0`` if not found in the
        output (e.g. if the subprocess crashed).
    stdout:
        Captured standard output.
    stderr:
        Captured standard error.
    returncode:
        The subprocess exit code.
    """

    game: str
    score: float
    stdout: str
    stderr: str
    returncode: int


def run_local_game(
    game: str,
    agent_path: str | Path,
    minutes: float = 1.0,
    headless: bool = True,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> GameResult:
    """Run a single sample game via the ``gga.game`` module.

    Parameters
    ----------
    game:
        Name of the sample game (e.g. ``"off_line"``).
    agent_path:
        Path to the agent script (e.g. ``/kaggle/working/agent.py``).
    minutes:
        Playtime in minutes.
    headless:
        Whether to run the browser in headless mode (sets ``GGA_HEADLESS=1``).
    cwd:
        Working directory for the subprocess. Should be the dataset root so
        the ``gga`` module is importable.
    env:
        Additional environment variables.

    Returns
    -------
    GameResult
        Parsed result.
    """
    cmd = [
        sys.executable,
        "-m",
        "gga.game",
        "--game",
        game,
        "--agent",
        str(agent_path),
        "--minutes",
        str(minutes),
    ]

    run_env = dict(os.environ)
    if headless:
        run_env["GGA_HEADLESS"] = "1"
    if env:
        run_env.update(env)

    _LOG.info("running local game %s (agent=%s, minutes=%s)", game, agent_path, minutes)
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        _LOG.error("failed to run game %s: %s", game, exc)
        return GameResult(game=game, score=0.0, stdout="", stderr=str(exc), returncode=-1)

    score = _parse_score(proc.stdout + "\n" + proc.stderr)
    _LOG.info("game %s finished with score %.4f (rc=%d)", game, score, proc.returncode)

    return GameResult(
        game=game,
        score=score,
        stdout=proc.stdout,
        stderr=proc.stderr,
        returncode=proc.returncode,
    )


def run_sample_games(
    agent_path: str | Path,
    games: list[str],
    minutes: float = 1.0,
    **kwargs: Any,
) -> list[GameResult]:
    """Run multiple sample games sequentially.

    Parameters
    ----------
    agent_path:
        Path to the agent script.
    games:
        List of game names.
    minutes:
        Playtime per game.
    **kwargs:
        Forwarded to :func:`run_local_game`.

    Returns
    -------
    list[GameResult]
        One result per game, in the order requested.
    """
    return [run_local_game(g, agent_path, minutes=minutes, **kwargs) for g in games]


def _parse_score(output: str) -> float:
    """Extract the score from the subprocess output."""
    match = _SCORE_RE.search(output)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    return 0.0