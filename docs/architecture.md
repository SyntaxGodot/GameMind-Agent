# Architecture

GameMind-Agent is organized into six top-level concerns, each in its own
subpackage, with a thin layer of shared utilities. The design keeps the
observation pipeline, action pipeline, policies, and environment integration
independent so each can be tested and swapped without touching the others.

+------------------------+
| gga_agent.kaggle |
| (Agent, notebook cell)|
+-----------+------------+
|
+---------------+ +-----------v------------+ +------------------+
| gga_agent.env|-->| gga_agent.policies |<--| gga_agent.eval |
| (protocol, | | (heuristic, ppo, llm) | | (metrics, harness|
| gym wrapper)| +-----------+------------+ | report) |
+-------+-------+ | +------------------+
| |
| +----------v-----------+
| | gga_agent.obs |
| | (frame, text, unified)|
| +----------+-----------+
| |
| +----------v-----------+
| | gga_agent.actions |
| | (canonical, tools, |
| | space, adapter) |
| +----------------------+
|
+-------v-------+
| gga_agent.utils|
| (logging, seeds|
| config, timing)|
+----------------+

## Data flow

At each decision point the inference server hands the `Agent`:

- `obs.image` — JPEG of the current frame,
- `obs.frames` — frames since the last decision,
- `obs.history` — up to 8 earlier frames,
- `obs.info` — brief, controls, remaining time, viewport,
- `obs.last_action` — feedback on the previous reply.

The `Agent` wires this through:

1. **`UnifiedObservationBuilder`** (in `gga_agent.obs.unified`)
   - calls `FrameAdapter.adapt` → stacked `(C*stack, H, W)` float tensor in `[0,1]`,
   - calls `TextAdapter.adapt` → parsed brief + last-action feedback,
   - renders a compact prompt via `TextAdapter.to_prompt`,
   - returns a `UnifiedObservation` dataclass.
2. **Policy** (`gga_agent.policies`) — produces a `CanonicalAction` from the
   `UnifiedObservation`.
3. **`ActionAdapter`** (`gga_agent.actions.adapters`) — converts the canonical
   action into the harness `Action(tool=..., params={...})`, bounded to the
   viewport.

The harness applies the action at the first decision point after the reply
arrives. Replies slower than 200 ms land later but are not dropped; the
90 s limit is enforced by the harness.

## Observation layer

| Module | Responsibility |
|--------|----------------|
| `obs/base.py` | `ObservationAdapter` protocol, JPEG decoding, shape helpers. |
| `obs/frame_adapter.py` | `FrameStack` (ring buffer), `FrameAdapter` (stacking, resize, grayscale). |
| `obs/text_adapter.py` | Parses `obs.info` and `obs.last_action` into dataclasses; renders prompts. |
| `obs/unified.py` | Composes frames + text into `UnifiedObservation`; detects new games. |

Frame stacking keeps the newest frame last so CNNs and VLM vision towers see a
consistent temporal ordering.

## Action layer

| Module | Responsibility |
|--------|----------------|
| `actions/base.py` | `CanonicalAction` — tool-agnostic representation. |
| `actions/tools.py` | Mirror of the 11 harness tools and named keys. |
| `actions/space.py` | `ActionSpace` with `discrete`, `continuous`, `structured` modes. |
| `actions/adapters.py` | `ActionAdapter`: canonical ↔ harness `Action`. |

The canonical representation decouples policies from the harness wire format.
`ActionSpace` gives numeric policies (PPO, tabular, DQN) a stable interface;
`ActionAdapter` provides an escape hatch back to the harness types.

## Policy layer

| Module | Responsibility |
|--------|----------------|
| `policies/base.py` | `Policy` protocol (`reset`, `act`, `observe_outcome`), `BasePolicy`. |
| `policies/heuristic.py` | Random and scripted baselines; safe intents; seeded RNG. |
| `policies/ppo.py` | Stable-Baselines3 PPO inference with random fallback. |
| `policies/llm_agent.py` | Pluggable VLM/LLM planner; offline backend by default. |
| `policies/memory.py` | `EpisodicMemory` (ring) and `ReflectiveMemory` (bounded, dedup). |
| `policies/reflection.py` | `ReflectionLoop` — schedule, prompt, note merging. |

`HeuristicPolicy` is the only policy that imports nothing heavy, so it is used
in CI and as a fallback. `PPOPolicy` and `LLMPolicy` are imported lazily through
`gga_agent.registry`.

## Environment layer

| Module | Responsibility |
|--------|----------------|
| `env/protocol.py` | Stubs for `gga.protocol` types + lazy shim (`import_harness`). |
| `env/wrappers.py` | Gymnasium `GameEnv` over the canonical spaces. |
| `env/game_runner.py` | Subprocess wrapper over `python -m gga.game` for local evaluation. |

`GameEnv` accepts a `harness_factory` so tests inject a fake harness; the real
factory lives in `gga_agent.kaggle.agent_entry`.

## Evaluation layer

| Module | Responsibility |
|--------|----------------|
| `eval/metrics.py` | `normalize_score`, `mean_score`, sample baselines. |
| `eval/harness.py` | Multi-game orchestration; precomputed and runner modes. |
| `eval/report.py` | JSON + markdown report writing. |

## Kaggle integration

| Module | Responsibility |
|--------|----------------|
| `kaggle/agent_entry.py` | The `Agent` class the inference server loads. |
| `kaggle/notebook_cell.py` | Writes the agent shim, starts the server; guards `run_local_gateway()`. |

The notebook's final cell is a thin shim over `notebook_cell.main()`, so any
change to the actual `Agent` class propagates without editing the notebook.

## Utilities

| Module | Responsibility |
|--------|----------------|
| `utils/logging.py` | Stderr-only structured logging; `GGA_LOG_LEVEL` controls verbosity. |
| `utils/seeds.py` | Deterministic seeding; `derive_seed` for per-component streams. |
| `utils/config.py` | YAML → typed dataclasses; `GGA_<SECTION>_<FIELD>` overrides. |
| `utils/timing.py` | `DecisionClock` for the 200 ms cadence and 90 s hard limit. |

## Startup budget (15 minutes)

The Kaggle inference server gives the notebook **15 minutes** between kernel
start and the first decision. `Agent.__init__` must therefore avoid:

- loading model weights eagerly (import `transformers`/`vllm` lazily),
- importing `playwright` inside `gga_agent`,
- building large prompts at construction time.

Heavy model loading happens behind `LLMBackend` (or `PPOPolicy`'s `_load_checkpoint`)
and can be measured with `GGA_LOG_LEVEL=DEBUG`.

## Determinism

- `seed_everything` seeds python, numpy, and torch.
- `derive_seed(base, salt)` gives independent per-component streams.
- The games themselves are deterministic given actions and timing, so the only
  source of run-to-run variance is the policy. Deterministic policies
  (`HeuristicPolicy` in `scripted` mode, `LLMPolicy` with `OfflineBackend`,
  `PPOPolicy` with `deterministic=True`) produce identical scores on every run.