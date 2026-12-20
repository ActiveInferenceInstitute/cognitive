---
title: Cognitive API reference
type: reference
status: stable
updated: 2026-12-19
---

# Cognitive API reference

The installed `cognitive` package contains the discrete runtime and analysis
tools. The `Things` package contains the two executable agent families.
For additional runnable examples, see [API examples](api_examples.md).

## Exports of `cognitive`

All of these names can be imported directly from `cognitive`.

| Area | Public names |
|---|---|
| Model and inference | `DiscreteGenerativeModel`, `ActiveInferenceDispatcher`, `ActiveInferenceFactory`, `ActiveInferenceModel`, `ModelState`, `InferenceConfig`, `InferenceMethod`, `PolicyType` |
| Planning | `PolicyAggregation`, `PolicyExplanation`, `ActionExplanation` |
| Homeostatic control | `HomeostaticControl`, `AdaptiveControl`, `HomeostaticFactory`, `HomeostaticInference` |
| Saved sweeps | `save_sweep`, `load_sweep`, `compare_sweep` |
| Episode analysis | `analyze_trajectory`, `demo_recordings`, `write_report` |
| Matrices and probabilities | `MatrixPlotter`, `compute_entropy`, `ensure_matrix_properties`, `expected_free_energy`, `kl_divergence`, `softmax` |

`cognitive.models.active_inference` also exports `ControlMode`,
`ObservationModel`, `StateSpace` and `TransitionModel`.

## Discrete model and dispatcher

```python
import numpy as np

from cognitive import (
    ActiveInferenceDispatcher,
    DiscreteGenerativeModel,
    InferenceConfig,
    ModelState,
)

model = DiscreteGenerativeModel(
    A=np.array([[0.9, 0.1], [0.1, 0.9]]),
    B=np.stack([np.eye(2), np.array([[0.1, 0.9], [0.9, 0.1]])], axis=2),
    C=np.array([0.0, 1.0]),
    D=np.array([0.5, 0.5]),
    E=np.array([0.5, 0.5]),
)
config = InferenceConfig("variational", "discrete", 2, 0.5, 1.0, seed=7)
dispatcher = ActiveInferenceDispatcher(config, model)

state = ModelState(model.D.copy(), model.E.copy(), 1.0, 0.0, 0.0)
beliefs = dispatcher.dispatch_belief_update(1, state)
state.beliefs = beliefs
policies = dispatcher.dispatch_policy_inference(state)
assert np.isclose(beliefs.sum(), 1.0) and np.isclose(policies.sum(), 1.0)

total, risk, ambiguity, epistemic = model.expected_free_energy(model.D, 0)
assert np.isclose(total, risk + ambiguity)

plan = dispatcher.explain_policy(state)
assert plan.evaluated_policies == 4 and not plan.truncated
assert np.allclose(plan.probabilities, policies)
assert sum(a.continuation_count for a in plan.actions) == 4
```

The model uses `A[o, s] = P(o | s)` and `B[s_next, s_prev, a]`.
`C` holds log preferences over observations. `D` and `E` are state and action priors.
Supply one-dimensional `C`, `D` and `E`. The model copies its inputs and
marks the resulting arrays read-only. To change a validated model, construct
a new instance or use `dataclasses.replace`. Likelihood and transition columns
must sum to one within an absolute tolerance of `1e-8`.

`DiscreteGenerativeModel` (frozen dataclass) provides `from_config`,
`predict_states`, `predict_observations`, `posterior`, `expected_free_energy`,
`enumerate_policies(horizon, limit=None)` and
`evaluate_policy(beliefs, policy, discount_factor, epistemic_weight=0.0)`.
One-step expected free energy returns the total, risk, ambiguity and
epistemic gain. The total is risk plus ambiguity. Epistemic gain is
reported separately and is already accounted for in ambiguity.

`InferenceConfig` takes `method`, `policy_type`, `temporal_horizon`,
`learning_rate`, `precision_init` and the optional `num_samples`, `temperature`,
`discount_factor`, `exploration_weight`, `policy_limit`, `policy_aggregation`,
`seed`. The policy type must be `"discrete"`. Other
values raise `ValueError`, as do out-of-range horizons, learning rates,
precisions, temperatures, sample counts, discount factors, and exploration
weights.

`ActiveInferenceDispatcher(config, model, rng=None)` provides
`dispatch_belief_update(observation, current_state)`,
`dispatch_policy_inference(state, goal_prior=None)`,
`calculate_expected_free_energy(state, goal_prior=None)`,
`explain_policy(state, goal_prior=None)` and `update_precision(prediction_error)`.
An action with zero prior has zero posterior probability and infinite
prior-adjusted cost. Sampling returns empirical frequencies, which can
include zeros even for allowed actions. The default marginal aggregation
weights every enumerated continuation. With `policy_aggregation="min"` only
the best continuation contributes to each first-action weight. A policy
with positive infinite cost has zero weight. If no action with positive
prior has a finite-cost continuation, policy inference raises `ValueError`.

`ActiveInferenceFactory.create` and `create_from_yaml` build a dispatcher from
objects or from a YAML mapping with a `generative_model` section.
Unknown or missing keys raise `ValueError`.

`ActiveInferenceModel` is the abstract base for stateful models. It supplies
`update_beliefs`, `infer_policies`, `update_precision`, `calculate_free_energy`,
`get_state`, `save_state`, and `load_state`. Subclasses implement `step`,
`visualize`, `_load_config`, `_initialize_matrices`, and `_initialize_state`.

### Reading a policy explanation

`dispatcher.explain_policy(state, goal_prior=None)` returns an immutable
`PolicyExplanation`. It leaves the supplied state and the dispatcher's
random stream unchanged. Its `probabilities` are the exact target used
for action inference. With the sampling method, the observed frequencies
returned by `dispatch_policy_inference` can differ from this target.

- `actions` contains one `ActionExplanation` per first action, in index
  order. `minimum_cost` and `aggregated_cost` exclude the prior.
  `probability` includes the normalized `goal_prior`, or `model.E` by default.
  An action with zero prior can have a finite minimum cost and zero probability.
- `best_policy` includes the first action. Ties select the first enumerated
  sequence. A group with no finite continuation has `best_policy=None`.
- `evaluated_policies` includes sequences starting with excluded actions.
  If `truncated` is true, the report covers only the enumerated prefix.
  Check each action's `continuation_count` before interpreting the result.
- `to_dict()` returns JSON-ready data. Costs beyond the finite numeric range
  use the strings `"Infinity"` and `"-Infinity"`.

## Simulation and saved episodes

- `cognitive.simulation` provides `example_model`, `corridor_model`,
  `load_model`, `run_episode` and `Trajectory`. Episode accuracy uses the log
  of each positive likelihood. An exact zero contributes `log(1e-12)` per
  unit of posterior mass to keep the recorded diagnostic finite.
- `cognitive.episodes` provides `run_continuous_episode`,
  `run_hierarchical_episode`, `corridor_hierarchy`, `Hierarchy`,
  `ContinuousTrajectory` and `HierarchicalTrajectory`.
- `cognitive.recordings.load_trajectory(path)` reads schema 1 JSON and
  validates the arrays. `parse_trajectory(raw)` accepts a decoded dictionary.
  `summarize_trajectory(record)` recomputes summary statistics.
  `goal_outcomes(record)` returns the active goal and match flag for each
  lower step of a hierarchical run. See the [episode guide](../architecture/episodes.md).

## Diagnostics and offline reports

`cognitive.analysis.analyze_trajectory(record, *, bins=10)` accepts a
validated trajectory. It compares each estimate to the corresponding
simulated state after the observation. The result is a dictionary.

| Recording | Measurements |
|---|---|
| Discrete | Most likely state accuracy, mean confidence, mean true-state mass, entropy, multiclass Brier score and calibration |
| Hierarchical | The lower discrete metrics plus matches to the active goal at each step and counts per goal |
| Continuous | Overall root mean squared error, plus root mean squared error, mean absolute error and signed bias by state dimension |

Categorical ties select the lowest state index. The Brier score sums squared
errors across states before averaging over steps. The calibration table uses
1 to 100 equal-width confidence bins. Empty bins return null estimates.
Continuous errors use the order-zero belief mean minus the true state.

`write_report(records, output, *, title="Episode explorer")` accepts a
nonempty mapping from display names to recordings. It validates the records
before replacing the destination `.html` file. The report embeds the complete
recordings and works offline in a browser with JavaScript enabled.
`demo_recordings()` generates four seeded examples independently of local
configuration.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from cognitive import analyze_trajectory, demo_recordings, write_report

records = demo_recordings()
scores = analyze_trajectory(records["Corridor"], bins=5)
assert sum(row["count"] for row in scores["calibration"]["bins"]) == scores["steps"]
with TemporaryDirectory() as folder:
    path = write_report(records, Path(folder) / "episodes.html")
    assert path.is_file()
```

## Paired sweeps

`cognitive.sweeps.sweep(model, config, parameter, values, *, steps, seeds=(0,),
process=None, diagnostics=False)` varies one field named in `SWEEPABLE`.
`sweep_model(factory, parameter, values, config, *, steps, seeds=(0,),
process=None, diagnostics=False)` builds an agent model for each numeric value.
By default that model also generates the observations and state transitions.
Pass one `process` to hold the world model fixed across agents. Different
actions can still lead to different states at the same seed.

Use a distinct model parameter label unless the values follow the rules for
the corresponding `SWEEPABLE` field. Numeric configuration names retain
their bounds and types, including integer `temporal_horizon`. The categorical
names `method` and `policy_aggregation` are reserved for `sweep`.

Both runners validate every seed before the first episode. With
`diagnostics=True`, they use `analyze_trajectory` to add `brier_score`,
`top_state_accuracy` and `expected_calibration_error` to every episode.
Calibration uses ten equal-width confidence bins within each episode. The
sweep averages those episode scores, so it gives each seed equal weight.

Each `SweepRow` holds one value, seed and episode summary. `summarize_sweep`
reports per-value means and population standard deviations. `save_table`
writes rows with matching columns to CSV. These runners and table helpers
remain importable from `cognitive.simulation`.

`save_sweep(rows, path)` and `load_sweep(path)` preserve a complete grid of
value and seed pairs in schema 1 JSON. They check the parameter, seed
identities, step counts, action counts and numeric summaries. Every row
must include the same metrics. Save the model, process and configuration
separately if you plan to rerun the experiment.

`compare_sweep(rows, baseline, *, metric="mean_free_energy", confidence=0.95,
resamples=10000, seed=0)` requires at least two values, including the baseline,
with identical sets of unique seeds and equal episode lengths. Choose a metric
from `cognitive.sweeps.SWEEP_METRICS`.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from cognitive import compare_sweep, load_sweep, save_sweep
from cognitive.settings import Settings
from cognitive.simulation import corridor_model
from cognitive.sweeps import sweep

config = Settings().inference_config(temporal_horizon=1)
rows = sweep(corridor_model(), config, "temperature", [0.5, 1.0, 2.0],
             steps=12, seeds=range(12))
with TemporaryDirectory() as folder:
    path = save_sweep(rows, Path(folder) / "sweep.json")
    result = compare_sweep(load_sweep(path), 1.0, metric="preference_rate", seed=17)
assert result["seeds"] == list(range(12))
assert all(row["pairs"] == 12 for row in result["comparisons"])
```

To compare agents with different assumptions about the same sensor, set
the process noise once and sweep the noise assumed by the agent. The
baseline below matches the process. A positive Brier score difference
indicates larger squared prediction errors than the baseline.

```python
from cognitive import compare_sweep
from cognitive.settings import Settings
from cognitive.simulation import example_model
from cognitive.sweeps import sweep_model

world = example_model(sensor_noise=0.38)
rows = sweep_model(
    example_model, "sensor_noise", [0.02, 0.2, 0.38],
    Settings().inference_config(temporal_horizon=1),
    steps=12, seeds=range(12), process=world, diagnostics=True,
)
result = compare_sweep(rows, 0.38, metric="brier_score")
assert [row["value"] for row in result["comparisons"]] == [0.02, 0.2]
```

Each comparison subtracts the baseline from the candidate at the same seed.
The `differences` array follows the sorted `seeds` in the result. For each
candidate the report gives both condition means, the mean and median
difference, sign counts, sample standard deviation and standard error.

The pointwise percentile interval resamples the paired differences with
replacement, using the same draws for every candidate. Set `confidence`
strictly between 0 and 1 and `resamples` from 1 to 1,000,000. The nonnegative
`seed` controls bootstrap draws independently of the episodes. The procedure
assumes independent seed pairs and does not adjust for multiple comparisons.
With one pair, the standard deviation, standard error and interval are null.
Below ten pairs the report warns that the interval may be unreliable.

`cognitive.visualization.comparison.plot_comparison(result)` returns a
Matplotlib figure with the observed differences and mean estimates. The
plot shows rate and calibration differences in percentage points, Brier
score differences in raw score units and information quantities in nats.
JSON retains differences in the original units.
Use `cognitive.visualization.trajectory_plots.save_figure`
to write and close a figure.

## Agent families

- `Things.Simple_POMDP.SimplePOMDP(config)` accepts a YAML path or a dict with
  the sections `model`, `state_space`, `observation_space`, `action_space`,
  `matrices` (`A_matrix` to `E_matrix`), `inference`, and `visualization`, plus
  an optional `seed`. Unknown sections or fields are rejected. Methods include `step`,
  `run`, `reset`, `save_state`, `load_state`, `visualize`. The module also
  exports `SimplePOMDPState` and `compute_expected_free_energy`. New state
  files include the PCG64 generator state. Use the same configuration, seed
  and NumPy environment to continue a sampled run. Earlier files without
  generator state keep the receiving agent's current stream.
- `Things.Continuous_Generic.ContinuousActiveInference` takes `n_states`,
  `n_obs`, `n_orders`, `dt`, `alpha`, `observation_matrix`, `dynamics_matrix`,
  `observation_precision`, `state_precision`, `precision_learning_rate`,
  `dynamics_weight`, `precision_min`, `precision_max` and `seed`. `step(observation)` returns the action and the
  free energy. `reset` restores beliefs, time and observation precision. `ContinuousState` holds the beliefs.
- `Things.Continuous_Generic.ContinuousVisualizer(output_dir)` provides
  `plot_belief_evolution`, `plot_generalized_coordinates_relationships`,
  `save_animation` (Pillow GIF), and `create_summary_plot`.

## Homeostatic control

`HomeostaticFactory.create_basic(config)` and `create_adaptive(config)` accept a
YAML path or a dict with `state_spaces` (`environment`, `observation`,
`action`), `observation_model`, `transition_model`, and `inference`, plus the
optional `target_state`, `initial_beliefs`, `action_prior`, and `seed`. Every
action label needs a transition matrix. The result is a `HomeostaticInference`
with `step`, `select_action`, `update_parameters`, `reset`, and `visualize`.
The controller floors target mass at `1e-12` and renormalizes it when
computing its finite penalty for missing a point target.

## Utilities

- `cognitive.utils.matrix_utils` provides `ensure_matrix_properties`, `compute_entropy`,
  `softmax`, `kl_divergence`, `expected_free_energy` (equal to the first element
  of `DiscreteGenerativeModel.expected_free_energy`). The KL helper normalizes
  each same-shaped input over all entries and returns positive infinity
  if the second input assigns zero mass to an event supported by the first.
- `cognitive.models.matrices.matrix_ops` provides `MatrixOps`, `MatrixLoader`,
  `MatrixInitializer`, `MatrixVisualizer` (data adapters for plots).
- `cognitive.visualization.matrix_plots` provides `MatrixPlotter(output_dir,
  style_config)`, `StateSpacePlotter`, `NetworkPlotter`.
- `cognitive.utils.create_node.NodeCreator(config_path)` renders knowledge-base
  nodes from the templates named in `config.yaml`.
- `cognitive.utils.visualization.NetworkVisualizer` builds and draws the
  knowledge-base link graph.

## Commands

The [CLI reference](../cli/reference.md) lists subcommands, arguments and
outputs. `cognitive.cli` owns argument parsing. Internal handlers for
episode runs, explanations, reports and comparisons call the public APIs
above. `pyproject.toml` declares these console entry points.

| Command | Target |
|---|---|
| `cognitive` | `cognitive.cli:main` |
| `cognitive-kb-report` | `scripts.kb_report:main` |
| `cognitive-export-rdf` | `scripts.export_rdf:main` |
| `cognitive-create-node` | `cognitive.utils.create_node:main` |
| `cognitive-verify-links` | `scripts.verify_links:main` |
| `cognitive-validate-docs` | `scripts.validate_docs:main` |
| `cognitive-normalize-frontmatter` | `scripts.normalize_frontmatter:main` |
| `cognitive-kb-index` | `scripts.kb_index:main` |
| `cognitive-benchmark` | `cognitive.benchmarks:main` |
| `cognitive-build-manuscript` | `scripts.build_manuscript:main` |
| `cognitive-mutation-check` | `scripts.mutation_check:main` |
