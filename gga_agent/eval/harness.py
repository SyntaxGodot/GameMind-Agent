"""Module docstring."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from gga_agent.eval.metrics import SampleBaseline, mean_score, normalize_score
from gga_agent.eval.report import ReportEntry, build_report
from gga_agent.utils.logging import get_logger

__all__ = ["EvaluationHarness", "EvaluationResult", "HarnessConfig"]

_LOG = get_logger(__name__)

GameRunner = Callable[[str], float]


@dataclass(frozen=True)
class HarnessConfig:
    """Evaluation settings.

    Attributes:
    ----------
    games:
        Games to run. For hidden games this list is only known at scoring time;
        the harness handles arbitrary game identifiers.
    repeats:
        Number of independent runs per game. The mean of repeats is used as
        the game's raw value.
    baselines:
        Per-game floor/human baselines. Missing entries default to
        ``SampleBaseline(0.0, 1.0)``, which treats the runner's output as
        already normalized.
    output_dir:
        Where reports are written.
    write_markdown:
        Whether to write a ``report.md`` in addition to JSON.
    """

    games: tuple[str, ...]
    repeats: int = 1
    baselines: Mapping[str, SampleBaseline] = field(default_factory=dict)
    output_dir: Path = Path("runs")
    write_markdown: bool = True


@dataclass(frozen=True)
class EvaluationResult:
    """Aggregated evaluation output.

    Attributes:
    ----------
    entries:
        Per-game normalized scores and metadata.
    mean:
        The unweighted mean of the per-game normalized scores.
    minimum:
        The minimum per-game normalized score.
    json_path:
        Path to the written JSON report, if any.
    markdown_path:
        Path to the written markdown report, if any.
    """

    entries: tuple[ReportEntry, ...]
    mean: float
    minimum: float
    json_path: Path | None
    markdown_path: Path | None


class EvaluationHarness:
    """Orchestrate evaluation across games.

    Parameters
    ----------
    config:
        Evaluation configuration.
    runner:
        Callable that, given a game name, returns the raw value achieved by the
        policy. If ``None``, the harness requires either a subprocess-based
        runner or pre-recorded values.
    """

    def __init__(
        self,
        config: HarnessConfig,
        runner: GameRunner | None = None,
    ) -> None:
        self.config = config
        self._runner = runner

    def run(self, precomputed: Mapping[str, float] | None = None) -> EvaluationResult:
        """Evaluate across all configured games.

        Parameters
        ----------
        precomputed:
            Optional mapping of ``game -> raw value``. Games present here are
            not run by the runner.

        Returns:
        -------
        EvaluationResult
            Aggregated results and report paths.
        """
        values: dict[str, float] = {}
        for game in self.config.games:
            if precomputed is not None and game in precomputed:
                values[game] = float(precomputed[game])
                _LOG.info("using precomputed value for %s: %.4f", game, values[game])
                continue
            values[game] = self._run_game(game)

        entries = self._build_entries(values)
        scores = [e.normalized for e in entries]
        aggregate = mean_score(scores)
        minimum = min(scores) if scores else 0.0

        json_path, markdown_path = build_report(
            entries=entries,
            mean=aggregate,
            minimum=minimum,
            output_dir=self.config.output_dir,
            write_markdown=self.config.write_markdown,
        )
        _LOG.info("evaluation complete: mean=%.4f min=%.4f", aggregate, minimum)

        return EvaluationResult(
            entries=tuple(entries),
            mean=aggregate,
            minimum=minimum,
            json_path=json_path,
            markdown_path=markdown_path,
        )

    def _run_game(self, game: str) -> float:
        if self._runner is None:
            raise RuntimeError(f"no runner configured and no precomputed value for {game!r}")
        raw = 0.0
        for i in range(self.config.repeats):
            value = self._runner(game)
            _LOG.info("game %s repeat %d/%d -> %.4f", game, i + 1, self.config.repeats, value)
            raw += value
        return raw / max(1, self.config.repeats)

    def _build_entries(self, values: Mapping[str, float]) -> list[ReportEntry]:
        entries: list[ReportEntry] = []
        for game, raw in values.items():
            baseline = self.config.baselines.get(game, SampleBaseline(floor=0.0, human=1.0))
            try:
                normalized = normalize_score(raw, baseline.floor, baseline.human)
            except ValueError as exc:
                _LOG.warning("normalization failed for %s: %s; using 0.0", game, exc)
                normalized = 0.0
            entries.append(
                ReportEntry(
                    game=game,
                    raw=raw,
                    floor=baseline.floor,
                    human=baseline.human,
                    normalized=normalized,
                )
            )
        return entries
