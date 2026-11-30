"""Unit tests for the evaluation harness and metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from gga_agent.eval.harness import EvaluationHarness, HarnessConfig
from gga_agent.eval.metrics import SampleBaseline, mean_score, normalize_score


def test_normalize_score_bounds() -> None:
    assert normalize_score(50, 0, 100) == 0.5
    assert normalize_score(200, 0, 100) == 1.0
    assert normalize_score(-10, 0, 100) == 0.0


def test_normalize_score_invalid() -> None:
    with pytest.raises(ValueError):
        normalize_score(1, 10, 10)


def test_mean_score() -> None:
    assert mean_score([]) == 0.0
    assert mean_score([0.0, 1.0]) == 0.5


def test_harness_precomputed(tmp_path: Path) -> None:
    cfg = HarnessConfig(
        games=("g1", "g2"),
        repeats=1,
        baselines={
            "g1": SampleBaseline(0.0, 100.0),
            "g2": SampleBaseline(0.0, 100.0),
        },
        output_dir=tmp_path,
        write_markdown=True,
    )
    harness = EvaluationHarness(cfg, runner=None)
    result = harness.run(precomputed={"g1": 50.0, "g2": 100.0})

    assert len(result.entries) == 2
    assert result.entries[0].normalized == 0.5
    assert result.entries[1].normalized == 1.0
    assert result.mean == 0.75
    assert result.minimum == 0.5
    assert result.json_path is not None and result.json_path.is_file()
    assert result.markdown_path is not None and result.markdown_path.is_file()

    payload = json.loads(result.json_path.read_text())
    assert payload["mean"] == 0.75
    assert len(payload["entries"]) == 2


def test_harness_runner(tmp_path: Path) -> None:
    cfg = HarnessConfig(
        games=("only",),
        repeats=2,
        baselines={"only": SampleBaseline(0.0, 10.0)},
        output_dir=tmp_path,
        write_markdown=False,
    )
    calls: list[str] = []

    def runner(game: str) -> float:
        calls.append(game)
        return 5.0

    harness = EvaluationHarness(cfg, runner=runner)
    result = harness.run()

    assert calls == ["only", "only"]
    assert result.entries[0].raw == 5.0
    assert result.entries[0].normalized == 0.5
    assert result.markdown_path is None


def test_harness_missing_runner(tmp_path: Path) -> None:
    cfg = HarnessConfig(games=("g",), output_dir=tmp_path)
    harness = EvaluationHarness(cfg, runner=None)
    with pytest.raises(RuntimeError):
        harness.run()
