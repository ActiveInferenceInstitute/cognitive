---
title: Command-line reference
description: Every command, option, output file and exit status of the cognitive command, plus the report and export commands.
type: reference
status: stable
updated: 2026-12-19
semantic_relations:
  - type: documents
    links:
      - "[[README|Command line]]"
      - "[[../config/settings|Settings reference]]"
      - "[[../visualization/gallery|Figure gallery]]"
---

# Command-line reference

Run `uv sync --locked --extra dev` from the project root and activate the
environment with `source .venv/bin/activate`. Both `cognitive` and
`python -m cognitive` start the same program. Use `cognitive COMMAND --help`
to see the options accepted by one command.

```text
cognitive {settings,simulate,sweep,compare,explain,report,inspect,plot,continuous,hierarchical,benchmark} ...
```

Commands that accept `--config` read the layers in the
[settings reference](../config/settings.md). Built-in defaults are followed
by YAML settings, `COGNITIVE_*` environment variables and explicit overrides.
The examples assume the repository configuration without environment overrides.

## Options shared by `settings`, `simulate` and `sweep`

| Option | Meaning |
|---|---|
| `--config CONFIG` | YAML settings file. Reads `./config.yaml` if present. An explicit path must exist. |
| `--set SECTION.KEY=VALUE` | Override one setting, for example `simulation.steps=50`. Repeatable. |
| `--json` | Print JSON instead of text. |

The following additional options apply to `simulate` and `sweep`.

| Option | Meaning |
|---|---|
| `--model MODEL` | YAML generative model. The built-in two-state model is the default. |
| `--builtin {two_state,corridor}` | Select a built-in model. Choose either this or `--model`. The four-cell corridor has asymmetric left, stay and right actions. |
| `--output OUTPUT` | Directory for the result files. Defaults to `output.directory`. |
| `--no-figures` | Write tables and JSON only. |

## `cognitive settings`

Prints the settings after every layer is applied. Nothing is written.

```bash
cognitive settings
cognitive settings --config examples/configs/settings.yaml --set simulation.steps=50 --json
```

## `cognitive simulate`

At each step, the agent samples an action from the policy posterior, the
hidden state changes and the agent updates its beliefs from an observation.

```text
cognitive simulate [--config CONFIG] [--set SECTION.KEY=VALUE] [--model MODEL | --builtin NAME]
                   [--output OUTPUT] [--no-figures] [--json]
                   [--steps STEPS] [--seed SEED]
```

| Option | Meaning |
|---|---|
| `--steps STEPS` | Shorthand for `--set simulation.steps=STEPS`. Wins over `--set`. |
| `--seed SEED` | Shorthand for `--set simulation.seed=SEED`. Wins over `--set`. |

The same seed, model and settings give the same episode.

```bash
cognitive simulate --steps 30 --seed 7 --output output/episode
cognitive simulate --model examples/configs/two_state.yaml --no-figures --json
cognitive simulate --builtin corridor --steps 30 --seed 7
```

The following files go to the output directory.

| File | Contents |
|---|---|
| `trajectory.json` | Episode configuration, labels, states, observations, actions, beliefs, free energy and its parts, policy posteriors and expected free energy. |
| `trajectory.csv` | One row per step with `step`, `state`, `action`, `observation`, `free_energy`, `complexity` and `accuracy`. Beliefs and posteriors are in the JSON. |
| `episode.<format>` | Panels for beliefs, choices and observations, free energy and the action posterior ([`plot_trajectory`](../visualization/gallery.md)). |
| `efe_step0.<format>` | Expected free energy of each action at the first step ([`plot_efe_components`](../visualization/gallery.md)). |
| `model.<format>` | The model's matrices ([`plot_model`](../visualization/gallery.md)). |

`<format>` is `output.figure_format`. The three figures are skipped with
`--no-figures`.

The printed summary and JSON `summary` include `steps`, `seed`,
`mean_free_energy`, `mean_complexity`, `mean_accuracy`, `belief_accuracy` (mean
probability given to the true state after each update), `preference_rate`
(fraction of observations equal to the preferred one), `mean_policy_entropy`
and `action_counts`.

## `cognitive explain`

Compute the exact first-action distribution at a given belief. This command
prints the result without sampling, advancing the world or writing files.
It works with all discrete inference methods, including `sampling`.

```bash
cognitive explain --builtin corridor --beliefs 1,0,0,0 --prior 0,1,2 --set active_inference.temporal_horizon=2 --json
cognitive explain --model examples/configs/two_state.yaml --set simulation.policy_aggregation=min
```

| Option | Meaning |
|---|---|
| `--model PATH` or `--builtin NAME` | Choose one YAML model or a built-in `two_state` or `corridor` model. |
| `--config PATH`, `--set SECTION.KEY=VALUE` | Resolve inference settings, including horizon, temperature and policy limit. |
| `--beliefs WEIGHTS` | Comma-separated state weights in model order. Defaults to `D`. |
| `--prior WEIGHTS` | Comma-separated first-action weights. Replaces `E`. A zero excludes that action. |
| `--json` | Include the normalized beliefs, labels, planning settings, policy counts and per-action details. |

Each weight vector must have the correct length, finite non-negative entries
and positive total mass. The command rejects an input if a positive weight
would become zero during conversion or normalization. In the corridor
example it evaluates nine two-step policies. For left, stay and right the
probabilities are approximately `0`, `0.254` and `0.746`.

The reported costs exclude the action prior. The probabilities include it.
The best policy is the earliest full sequence attaining the minimum finite
cost, or `null` if all its continuations cost infinity. JSON encodes
out-of-range costs as `"Infinity"` or `"-Infinity"`. If `truncated` is true,
the lexicographic prefix can contain different numbers of continuations for
each action. A limit that omits a first action, or a prior with no finite-cost
supported policy, gives exit status 2. See the
[planning equations and example](../../code/tools/src/models/active_inference/README.md#explain-a-policy-decision).

## `cognitive sweep`

Varies one inference parameter over several values and runs several seeds at
each.

```text
cognitive sweep --parameter PARAMETER --values VALUES [--seeds SEEDS] [--diagnostics]
                [--steps STEPS] [--config CONFIG] [--set SECTION.KEY=VALUE]
                [--model MODEL | --builtin NAME] [--output OUTPUT] [--no-figures] [--json]
```

| Option | Meaning |
|---|---|
| `--parameter PARAMETER` | Required. One of `discount_factor`, `exploration_weight`, `learning_rate`, `method`, `policy_aggregation`, `precision_init`, `temperature`, `temporal_horizon`. |
| `--values VALUES` | Required. Comma-separated values to try. Each is converted to the parameter's type, so `--values 1,2,3` is valid for `temporal_horizon` and `--values marginal,min` for `policy_aggregation`. |
| `--diagnostics` | Also save `top_state_accuracy`, `brier_score` and `expected_calibration_error` per episode, with their means and spreads in the summary table. |
| `--seeds SEEDS` | Episodes per value (default 5). Seeds run from `simulation.seed` upward. |
| `--steps STEPS` | Shorthand for `--set simulation.steps=STEPS`. |

```bash
cognitive sweep --parameter temperature --values 0.3,1,3 --seeds 12 --steps 8 --output output/temperatures
cognitive sweep --parameter policy_aggregation --values marginal,min --no-figures
cognitive sweep --builtin corridor --parameter temporal_horizon --values 1,2,3 --steps 3 --seeds 2
```

Each invocation writes the following files. Choose a separate `--output`
directory for each experiment you want to keep.

| File | Contents |
|---|---|
| `sweep.json` | The validated grid of parameter values and seeds, step count and per-episode summaries, including action counts. Use this file with `compare`. |
| `sweep_episodes.csv` | One row per episode with `parameter`, `value`, `seed`, `steps` and the scalar episode statistics. |
| `sweep_summary.csv` | One row per value, with the number of `episodes` and, for each metric, its mean over the seeds and its standard deviation (columns ending `_std`). |
| `sweep.<format>` | Selected metrics against the swept value, with a band for the spread across seeds ([`plot_sweep`](../visualization/gallery.md)). |

The text summary shows `preference_rate`, `belief_accuracy` and
`mean_free_energy` for each value. The figure uses the population standard
deviation across seeds. The saved grid requires unique values after type
conversion. For example, `1` and `1.0` describe the same temperature.

Use the asymmetric `corridor` model to see the effect of planning horizon.
The [aggregation example](../../examples/README.md) compares policy rules.

## `cognitive compare`

Compare two or more distinct values of one parameter in a saved `sweep.json`.
The first sweep above supplies the input for this example.

```bash
cognitive compare output/temperatures/sweep.json --baseline 1 --metric preference_rate --seed 7 --output output/comparison --figure output/comparison/change.png --json
```

| Argument | Meaning |
|---|---|
| `sweep` | Path to one complete saved sweep. Every value must have the same step count and exactly one episode per matched seed. |
| `--baseline VALUE` | Required reference value in the sweep, numeric or categorical as appropriate. |
| `--metric NAME` | Choose `mean_free_energy` (default), `mean_complexity`, `mean_accuracy`, `belief_accuracy`, `preference_rate` or `mean_policy_entropy`. Grids saved with optional diagnostics also support `top_state_accuracy`, `brier_score` and `expected_calibration_error`. |
| `--confidence LEVEL` | Pointwise interval level strictly between 0 and 1. Defaults to 0.95. |
| `--resamples N` | Number of paired bootstrap draws, from 1 to 1,000,000. Defaults to 10,000. |
| `--seed SEED` | Non-negative resampling seed, default 0. The saved simulation seeds stay fixed. |
| `--output DIR` | Write `comparison.json` with paired differences and `comparison.csv` with one summary row per candidate. |
| `--figure PATH` | Independently save a `.png`, `.svg` or `.pdf` plot at the specified file path. |
| `--json` | Print the full comparison, warnings and written file paths as JSON. |

For each seed, the command subtracts the baseline metric from the candidate
metric. It resamples those paired differences with replacement and reports
a percentile interval for each mean. The intervals assume independent seed
pairs and have no adjustment for multiple comparisons. One pair gives a
difference with no estimated variability or interval. Fewer than ten pairs
or too few resamples for the requested tails produce a warning.

For temperature `0.3` versus `1` in the example, the preferred-observation
fraction increased for 8 seeds and tied for 4. The mean paired difference
was `0.1146` and the 95% interval was `[0.0625, 0.1771]`. The plot displays
rate differences in percentage points, so this mean appears at about
`+11.46`. The JSON and CSV retain the original metric units.

With neither output option, the command prints the comparison without
writing files. Missing pairs, duplicate seeds, an unknown baseline or an
invalid figure suffix give exit status 2.

## `cognitive continuous`

```bash
cognitive continuous --steps 100 --seed 7 --sensor-noise 0.05 --process-noise 0.02 --control-gain 0.8 --output output/continuous
```

Runs the existing two-state, three-order continuous agent with a default initial
world state of ones. Writes `trajectory.json` (kind `continuous`), `trajectory.csv`
and `episode.<format>`. The world uses an Euler update and the agent's residual
action. This command does not optimize expected free energy over continuous actions.

| Option | Meaning |
|---|---|
| `--steps`, `--seed` | Override `simulation.steps` and `simulation.seed`. |
| `--dt DT` | Positive world time step. Default 0.01. |
| `--alpha ALPHA` | Positive belief gradient rate. Default 0.1. |
| `--process-noise SCALE` | Adds Gaussian world noise with standard deviation `SCALE * sqrt(dt)`. Non-negative and finite, default 0.0. |
| `--control-gain GAIN` | Scales the previous residual action in the world update. Non-negative and finite, default 1.0. |
| `--sensor-noise SD` | Finite, non-negative observation noise standard deviation. Default 0.0. |
| `--config`, `--set` | Resolve simulation and output settings. Discrete inference settings do not configure this agent. |
| `--output`, `--json`, `--no-figures` | Output directory, JSON file list, or data without figures. |

## `cognitive hierarchical`

```bash
cognitive hierarchical --steps 30 --seed 7 --decision-interval 5 --output output/hierarchy
```

An upper two-state controller selects a left or right preference vector for a
lower four-cell corridor agent. Both controllers use the resolved discrete inference
configuration. The last lower observation of each interval updates the upper belief.
The final interval may be shorter. Writes `hierarchy.json` with both levels and the
cross-level mapping, a discrete lower `trajectory.json`, `trajectory.csv` and
`episode.<format>`. Pass `hierarchy.json` to `inspect` or `plot` for both levels.

| Option | Meaning |
|---|---|
| `--steps`, `--seed` | Override `simulation.steps` and `simulation.seed`. |
| `--decision-interval N` | Positive lower steps per upper decision. Default 5. |
| `--config`, `--set` | Standard simulation, inference and output settings. |
| `--output`, `--json`, `--no-figures` | Output directory, JSON file list, or data without figures. |

For custom models and world dynamics use the [episode API](../architecture/episodes.md).

## `cognitive inspect`

```bash
cognitive inspect output/episode/trajectory.json --diagnostics --json
cognitive inspect output/continuous/trajectory.json --diagnostics --json
cognitive inspect output/hierarchy/hierarchy.json --diagnostics --json
```

Supply one JSON file from `simulate`, `continuous` or `hierarchical`. The command validates the recording, recomputes
statistics from the arrays and prints them as text or, with `--json`, as one
JSON object. It reads no settings, runs no inference and writes no files.
Invalid records and unreadable files return exit status 2.

| Record | Report |
|---|---|
| Discrete | The episode summary with `kind` set to `discrete`. The saved `summary` is ignored. |
| Continuous | Step count, seed, elapsed time, mean free energy and final world state. |
| Hierarchical | Decision count, step count, seed, `goal_match_rate` and the `lower` summary. |

`goal_match_rate` counts each step whose observation has maximal log preference
under the selected goal. Tied maxima count equally. A short final interval
contributes only its actual steps. In the 30-step hierarchy above, 11 observations
match the active goal, while 12 match the fixed right endpoint used by
`lower.preference_rate`.

Add `--diagnostics` to include a `diagnostics` object with measurements
against the simulated world. Each observation is paired with the updated
estimate for that step.

- Discrete runs include top-state accuracy, mean confidence, mean probability
  assigned to the true state, entropy, multiclass Brier score and calibration
  in ten equal-width bins. The lowest state index breaks probability ties.
  Empty bins have `null` estimates. The Brier score sums squared errors across
  states before averaging over time and ranges from 0 to 2.
- Hierarchical runs add the number of decisions, active steps and matches
  per goal. An unused goal has a `null` match rate.
- Continuous runs compare order-zero belief means with the simulated states.
  They include overall and per-state root mean squared error, plus mean bias
  and mean absolute error per state.

## `cognitive plot`

```bash
cognitive plot output/episode/trajectory.json --step 2 --output output/redrawn
cognitive plot output/continuous/trajectory.json --output output/redrawn-continuous
cognitive plot output/hierarchy/hierarchy.json --step 2 --output output/redrawn-hierarchy
```

Loads the same schema 1 records as `inspect` and leaves the source file intact.
All runs produce `episode.<format>`. Discrete and hierarchical runs also produce
`efe_step<step>.<format>` for the selected discrete action step. In a hierarchy,
the bars show the lower agent's one-step scores under the goal then in effect.
Choice ticks preserve saved observation names and include the preferred observation.
Sparse observation indices appear as categories.
The model matrices are not stored in a trajectory, so `plot_model` needs the model.

| Option | Meaning |
|---|---|
| `trajectory` | Required path to `trajectory.json` or `hierarchy.json`. |
| `--step STEP` | Zero-based step for the bars. Defaults to 0 and is rejected for continuous data. |
| `--config`, `--set` | Resolve output settings through the standard layers. |
| `--output` | Figure directory. Defaults to `output.directory`. |
| `--json` | Print the written file paths as JSON. |

## `cognitive report`

Open one or more saved episodes in an interactive HTML report. Supply the
JSON recordings from earlier commands, or use `--demo` for an independent
example.

```bash
cognitive report output/episode/trajectory.json --output output/episode.html
cognitive report output/episode/trajectory.json output/hierarchy/hierarchy.json --title "Two controllers" --output output/controllers.html --json
cognitive report --demo --output output/demo.html
```

| Argument | Meaning |
|---|---|
| `trajectories` | One or more discrete, continuous or hierarchical episode files. Use `hierarchy.json` to include both levels. |
| `--demo` | Generate four fixed, seeded recordings, independent of local settings. Omit the file arguments with this flag. |
| `--title TEXT` | Set a nonempty heading. Defaults to `Episode explorer`. |
| `--output FILE` | Required HTML file path ending in `.html`. It must differ from every input. |
| `--json` | Print `files` and `recordings` as JSON. Otherwise the command prints the report path. |

Open the output file in a browser with JavaScript enabled. Choose a recording
and move the slider to inspect individual steps. The HTML includes a copy of
each full recording and all resources required for offline use. Sharing the
report also shares these data.

The command validates the recordings before replacing the output. A missing
input, incompatible recording, blank title or invalid destination returns
status 2. A sweep summary is not an episode file.

## `cognitive benchmark`

Time the runtime components. The benchmark program accepts the following options.

```text
cognitive benchmark [-h] [--repetitions REPETITIONS] [--output OUTPUT]
```

```bash
cognitive benchmark --repetitions 1 --output output/benchmark.json
```

`--repetitions` sets a positive count per component and defaults to 10.
`--output` writes the JSON result to a file as well as printing it. The
`cognitive-benchmark` command is the same program. A failure to write the
file can return status 2 after printing completed measurements.

## Exit status

| Status | Meaning |
|---|---|
| `0` | Success. |
| `2` | A setting, input file, output path or argument was rejected. The command prints the reason to standard error. Examples include an unknown key, a missing file, an empty sweep value or an out-of-range count. |

Mistakes in the command line itself (an unknown option or a missing required
option) are reported by `argparse` and also exit with status 2.

## Report and export commands

These separate commands work on the knowledge base. Use `cognitive report`
for episode data.

| Command | Purpose |
|---|---|
| `cognitive-kb-report [ROOT] [--output DIR] [--format png\|svg\|pdf] [--dpi N] [--no-figures]` | Measures how the knowledge base is connected and writes `report.json`, `report.md` and four figures to `output/kb_report`. It reads the graph back from the RDF export, so it reports what the published graph contains. The report is derived data and is not committed. |
| `cognitive-export-rdf` | Exports the knowledge base as RDF (N-Quads and Turtle) for the Open Knowledge Network. |
| `cognitive-kb-index`, `cognitive-verify-links`, `cognitive-validate-docs`, `cognitive-normalize-frontmatter`, `cognitive-create-node` | Knowledge-base maintenance. See [`../tools/README.md`](../tools/README.md). |

`cognitive-export-rdf --check-submission` prints JSON and exits 1 when the graph
fails the machine submission criteria. `--check` detects stale generated graph
documentation. `--write-docs` refreshes it. A normal export writes N-Quads, Turtle
and a SHA-256 manifest. See [OKN export](../okn/README.md) for the criteria and
the distinction between technical checks and registry acceptance.

The figures `cognitive-kb-report` writes are described in the
[figure gallery](../visualization/gallery.md). The scripts in
[`examples/`](../../examples/README.md) call both commands.
