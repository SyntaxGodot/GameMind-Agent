# GameMind-Agent

An offline, game-agnostic agent for the Kaggle competition
[**Generalist Gaming Agent**](https://www.kaggle.com/competitions/generalist-gaming-agent).

The competition asks one agent to play **32 browser games across 10 genres**
from raw screen frames and mouse/keyboard input, while the game keeps running.
Four sample games are available for practice; the other 28 are hidden and only
appear at evaluation time.

This repository provides a modular, testable pipeline for that task, with three
policies and a competition-ready submission notebook.

---

## Highlights

- **Game-agnostic observation stack.** JPEG frames → stacked tensor, brief and
  controls parsed into a compact prompt.
- **Unified action adapter.** One canonical action ↔ the harness's 11 tools.
- **Three policies.**
  - `HeuristicPolicy` — random and scripted baselines (CPU-only, CI-safe).
  - `PPOPolicy` — inference from a Stable-Baselines3 checkpoint with random
    fallback.
  - `LLMPolicy` — a VLM/LLM planner with episodic memory, reflective memory,
    and a pluggable backend (offline backend by default).
- **Evaluation harness.** Reproduces the competition's score normalization,
  aggregates across games, writes JSON + markdown reports.
- **Kaggle submission.** A single notebook cell writes
  `/kaggle/working/agent.py` and starts `GGAInferenceServer`.
- **Reproducibility.** Deterministic seeding, `GGA_*` environment overrides,
  strict config loading.

---

## Repository layout

```text
gga_agent/
obs/ Observation adapters: frames, text, unified observation
actions/ Canonical action, tool mirror, action space, adapter
policies/ heuristic, ppo, llm, memory, reflection
env/ Harness protocol stubs, Gymnasium wrapper, local runner
eval/ Metrics, multi-game harness, report writer
kaggle/ Agent entry point and notebook cell
utils/ Logging, seeds, config, timing
configs/ YAML configs for each policy and for evaluation
scripts/ Training and evaluation CLIs
notebooks/ Kaggle submission notebook
tests/ Pytest suite
.github/ CI workflow and issue/PR templates
```

---

## Quickstart

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .
```

For local sample-game playback (requires the competition dataset):

```bash
pip install -e ".[env]"
playwright install chromium
```
