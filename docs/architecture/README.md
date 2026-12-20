---
title: Architecture
description: How models, planners, episodes, matched sweeps and offline analysis fit together.
type: documentation
status: stable
updated: 2026-12-19
semantic_relations:
  - type: organizes
    links:
      - "[[AGENTS|Architecture documentation instructions]]"
      - "[[../config/settings|Settings reference]]"
      - "[[../cli/reference|Command-line reference]]"
      - "[[../visualization/gallery|Figure gallery]]"
      - "[[../README|Documentation hub]]"
---

# Architecture

A discrete experiment starts with a model of the world, an inference
configuration and a seed. The planner scores action sequences. An episode
executes one action at a time and records what happened. A sweep repeats
episodes at several parameter values with the same set of seeds.

Choose the saved artifact according to the question. A trajectory contains
the time series needed to examine a particular decision. A sweep contains
episode summaries needed to compare conditions across seeds. An interactive
report includes a copy of each trajectory supplied to it.

## Module map

Paths are relative to `code/tools/src/`, installed as `cognitive`.

| Module | Source | Responsibility |
|---|---|---|
| `cognitive.settings` | `settings.py` | Resolve settings and construct a validated `InferenceConfig`. |
| `cognitive.models.active_inference` | `models/active_inference/generative_model.py` | Validate the discrete model, predict states and observations, and evaluate one policy. |
| `cognitive.models.active_inference` | `models/active_inference/dispatcher.py` and `planning.py` | Update beliefs, combine policy costs by first action, and explain the probability of each action. |
| `cognitive.simulation` | `simulation.py` | Load a model or construct a built-in example. Run the discrete loop and record a `Trajectory`. |
| `cognitive.episodes` | `episodes.py` | Advance a continuous agent or coordinate two discrete controllers at different timescales. |
| `cognitive.sweeps` | `sweeps.py` | Vary a configuration or model parameter, validate saved grids and compare paired seeds. |
| `cognitive.recordings` | `recordings.py` and `_records.py` | Parse and check episode JSON, reconstruct goals and recompute summaries. |
| `cognitive.analysis` | `analysis/diagnostics.py` and `analysis/report.py` | Score recordings against simulated states and package them into a self-contained HTML report. |
| `cognitive.visualization` | `visualization/trajectory_plots.py`, `comparison.py` and `_style.py` | Draw episodes, models, sweep summaries and paired differences with shared figure styling. |
| `cognitive.cli` | `cli.py`, `_commands.py`, `_analysis_cli.py` and `_sweep_cli.py` | Parse arguments, choose a handler and write requested results. |

The knowledge-base report in `code/scripts/kb_report.py` uses the Markdown
vault and the RDF export. Its input and metrics are independent of the
episode reports.

## Data flow

### Running and explaining an experiment

`settings.load_settings` layers defaults, YAML, environment variables and
explicit overrides. A Python caller can also pass a validated configuration
directly. See the [settings reference](../config/settings.md) for the keys and
precedence rules.

```mermaid
flowchart TD
    Settings["Settings and overrides"] --> Config["InferenceConfig"]
    Model["Built-in or YAML model"] --> Engine["Discrete model and dispatcher"]
    Config --> Engine
    Engine --> Explain["explain_policy"]
    Explain --> Plan["PolicyExplanation"]
    Engine --> Run["run_episode"]
    Run --> Record["Trajectory"]
    Engine --> Grid["sweep · one run per value and seed"]
    Grid --> Rows["SweepRow summaries"]
    Rows --> Export["sweep.json and CSV tables"]
    Record --> Files["trajectory.json and trajectory.csv"]
```

The same policy evaluation supplies both the action probabilities and their
explanation. `explain_policy` reports the exact target before sampling.
Inspect `truncated` and each action's `continuation_count` together. A policy
limit can leave some actions with fewer evaluated continuations. A limit
that omits an entire first action is rejected.

The [continuous and hierarchical runners](episodes.md) have different state
contracts. The continuous runner advances the supplied agent. The hierarchical
runner selects a goal, calls the discrete loop for each interval, and carries
the last lower belief and physical state into the next interval. The CLI
writes `hierarchy.json` for both levels and also exports the lower trajectory.

### Analysing saved results

```mermaid
flowchart TD
    T["trajectory.json or hierarchy.json"] --> L["load_trajectory"]
    L --> Inspect["Summary and optional diagnostics"]
    L --> Plots["Episode figures"]
    L --> Report["write_report"]
    Demo["demo_recordings"] --> Report
    Report --> HTML["Offline HTML with embedded runs"]
    S["sweep.json"] --> Read["load_sweep"]
    Read --> Paired["compare_sweep"]
    Paired --> Stats["Paired differences and intervals"]
    Stats --> Tables["Comparison JSON and CSV"]
    Stats --> Plot["Optional paired difference figure"]
```

`cli.py` routes simulation, settings, sweep generation, inspection and
redrawing to `_commands.py`. `_analysis_cli.py` handles policy explanations
and HTML reports. `_sweep_cli.py` handles comparisons of saved sweeps. The
benchmark command delegates to `benchmarks.py`. See the
[command-line reference](../cli/reference.md) for inputs and output paths.

The analysis functions work from recorded arrays. They do not need the
original model file. The report embeds full recordings alongside their
scores, so sharing the HTML also shares the underlying data. Only the demo
path creates new episodes when preparing a report.

## One step of an episode

For each discrete step `t`, `run_episode` performs four operations in order.

1. The dispatcher converts the current beliefs into action probabilities.
2. The agent samples an action from that distribution.
3. The world transitions under `process.B` and emits an observation using `process.A`.
4. The agent predicts its next state using `model.B` and updates its beliefs on the observation.

The process defaults to the agent's model. A different `process` lets the
agent's assumptions differ from its world, as in the
[model mismatch example](../../examples/README.md).

The action and observation at index `t` correspond to the updated belief
and true state at index `t + 1`. Diagnostics use this alignment. The initial
belief and state are stored at index zero. The expected free energies at
`t` describe the action choices available before observing the outcome.

## Reproducibility

- A discrete run uses separate agent and world random streams spawned from
  one seed. To reproduce it, keep the model, configuration, step count, seed,
  any custom process and initial state, and the software environment.
- The CLI starts each sweep value at `simulation.seed` and increments the seed
  once per episode. The Python API also accepts an explicit sequence of seeds.
  Each value's summary reports population standard deviations.
- By default `sweep_model` uses each agent's model to generate its world.
  Pass `process` to hold the world model fixed across agents. Actions can
  still change the trajectory. When `diagnostics=True`, both sweep runners
  score each trajectory with `analyze_trajectory` before saving the summary.
  Include these scores at generation time to compare calibration later.
- A paired comparison matches the complete seed set by identifier, then takes
  each candidate minus the baseline. Its bootstrap seed controls resampling
  independently of the simulation seeds. The
  [API reference](../api/api_reference.md) describes uncertainty and sample limits.
- Keep the original model and settings with `sweep.json`. The file preserves
  the summaries and pairing needed for comparison, while a full rerun also
  needs the experiment inputs.

## Where to extend

| Change | Implementation | Companion checks |
|---|---|---|
| A swept parameter | `SWEEPABLE` in `sweeps.py` and the corresponding `InferenceConfig` field | Sweep round trips and the [CLI reference](../cli/reference.md) |
| A setting | The dataclass in `settings.py` | [Settings reference](../config/settings.md) and `config.yaml` |
| A plot | The relevant module under `visualization/` | Figure tests and the [gallery](../visualization/gallery.md) |
| A command | `build_parser` and `main` in `cli.py` plus the handler module | CLI tests, reference and hosted wheel smoke test |

`code/tests/test_docs_sync.py` checks the reference pages against settings,
command options, plot names and example files. The gallery generator in
`code/scripts/regenerate_gallery.py` builds the figures, captions and file
hashes together.
