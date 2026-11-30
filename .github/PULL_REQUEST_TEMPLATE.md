## Summary
Provide a one-line summary of the change. If it relates to an open issue, add
`Closes #<number>`.

## Type of change
- [ ] Bug fix (fix)
- [ ] New feature (feat)
- [ ] Refactor (refactor)
- [ ] Documentation (docs)
- [ ] Tests (test)
- [ ] CI / build (ci / chore)

## Scope
Which area(s) does this PR touch?
- [ ] `gga_agent.obs` (observation adapters)
- [ ] `gga_agent.actions` (action space and adapters)
- [ ] `gga_agent.policies` (heuristic / ppo / llm / memory / reflection)
- [ ] `gga_agent.env` (protocol, wrappers, game runner)
- [ ] `gga_agent.eval` (metrics, harness, report)
- [ ] `gga_agent.kaggle` (entry point, notebook cell)
- [ ] `configs/`, `scripts/`, `notebooks/`
- [ ] `tests/`
- [ ] CI, docs, meta

## How was this tested?
Describe the tests you ran, including the command(s):
- [ ] `pytest`
- [ ] `ruff check gga_agent scripts tests`
- [ ] `mypy gga_agent`
- [ ] Local sample-game run: `GGA_HEADLESS=1 python -m gga.game --game off_line --agent /kaggle/working/agent.py --minutes 1`
- [ ] Kaggle notebook rerun (specify game(s) and score delta)

## Checklist
- [ ] Code follows the project's style (ruff, mypy strict).
- [ ] New and existing tests pass locally.
- [ ] Type hints and docstrings are present on public APIs.
- [ ] No new runtime dependencies unless explicitly justified.
- [ ] README / docs updated if the change affects usage.
- [ ] No secrets, credentials, or large binary files committed.
- [ ] If a new policy or backend is added, it is registered in `gga_agent/registry.py` and documented.

## Additional notes
Any caveats, follow-ups, or performance numbers (latency, startup time).