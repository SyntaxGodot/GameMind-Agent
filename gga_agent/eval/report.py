"""Report rendering for evaluation results.

Writes JSON and markdown reports from :class:`gga_agent.eval.harness`. The
format is stable across runs so that diffs between runs are readable and
machine-parseable.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from gga_agent.utils.logging import get_logger

__all__ = ["ReportEntry", "build_report"]

_LOG = get_logger(__name__)

_JSON_NAME = "report.json"
_MARKDOWN_NAME = "report.md"


@dataclass(frozen=True)
class ReportEntry:
    """One game's result in the report.

    Attributes
    ----------
    game:
        Game identifier.
    raw:
        Raw value produced by the policy.
    floor:
        Floor baseline used for normalisation.
    human:
        Human baseline used for normalisation.
    normalized:
        Normalized score in ``[0, 1]``.
    """

    game: str
    raw: float
    floor: float
    human: float
    normalized: float


def build_report(
    entries: list[ReportEntry],
    mean: float,
    minimum: float,
    output_dir: Path,
    write_markdown: bool = True,
) -> tuple[Path, Path | None]:
    """Write JSON (and optionally markdown) report files.

    Parameters
    ----------
    entries:
        Per-game entries.
    mean:
        Unweighted mean of normalized scores.
    minimum:
        Minimum normalized score.
    output_dir:
        Directory to write into. Created if missing.
    write_markdown:
        Whether to also write ``report.md``.

    Returns
    -------
    tuple[Path, Path | None]
        Paths to the JSON report and the markdown report (``None`` if not
        requested).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "timestamp": timestamp,
        "mean": round(mean, 6),
        "minimum": round(minimum, 6),
        "entries": [asdict(e) for e in entries],
    }

    json_path = output_dir / _JSON_NAME
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _LOG.info("wrote json report to %s", json_path)

    if not write_markdown:
        return json_path, None

    markdown = _render_markdown(entries=entries, mean=mean, minimum=minimum, timestamp=timestamp)
    markdown_path = output_dir / _MARKDOWN_NAME
    markdown_path.write_text(markdown, encoding="utf-8")
    _LOG.info("wrote markdown report to %s", markdown_path)
    return json_path, markdown_path


def _render_markdown(
    entries: list[ReportEntry],
    mean: float,
    minimum: float,
    timestamp: str,
) -> str:
    lines: list[str] = [
        f"# Evaluation Report ({timestamp})",
        "",
        f"**Mean score:** `{mean:.4f}`  ",
        f"**Minimum score:** `{minimum:.4f}`",
        "",
        "| Game | Raw | Floor | Human | Normalized |",
        "|------|-----|-------|-------|------------|",
    ]
    for e in entries:
        lines.append(
            f"| `{e.game}` | {e.raw:.4f} | {e.floor:.4f} | {e.human:.4f} | **{e.normalized:.4f}** |"
        )
    lines.append("")
    return "\n".join(lines)