# Evaluation

Evaluation mirrors the competition's scoring to make local runs comparable to
the leaderboard.

## Scoring formula

Each game's raw progress value (points, money, levels, etc.) is mapped linearly
into `[0, 1]` between a floor and a human baseline, then capped at `1`:
score = min(1, max(0, (value - floor) / (human - floor)))

- `floor` — the raw value of doing nothing (maps to score `0`).
- `human` — the raw value of a human baseline run (maps to score `1`).
- `human > floor` is required; `normalize_score` raises otherwise.

The competition also reports scores over **16 games** for public and private
leaderboards. `gga_agent.eval.harness` computes the unweighted mean over the
configured list.

## Baselines for the four sample games

The competition does not publish floor/human baselines for hidden games. For
sample games, the values are set in `configs/eval.yaml` or passed in code:

```python
from gga_agent.eval.metrics import SampleBaseline

baselines = {
    "off_line": SampleBaseline(floor=0.0, human=100.0),
}
```
