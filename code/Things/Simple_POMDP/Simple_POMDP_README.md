---
title: SimplePOMDP
type: reference
status: stable
updated: 2026-12-19
semantic_relations:
  - type: related_to
    links:
      - "[[docs/api/api_reference|API reference]]"
      - "[[code/Things/Simple_POMDP/AGENTS|Simple POMDP agent notes]]"
---

# SimplePOMDP

`SimplePOMDP` (`code/Things/Simple_POMDP/simple_pomdp.py`) is a seeded discrete
POMDP agent with exact Bayesian belief updates and one-step expected free
energy action selection. It is importable as `Things.Simple_POMDP`, which
exports `SimplePOMDP`, `SimplePOMDPState`, and `compute_expected_free_energy`.

## Files

```text
code/Things/Simple_POMDP/
  __init__.py            exports
  simple_pomdp.py        agent, state dataclass, plotter
  README.md              short overview
  Simple_POMDP_README.md this file
  AGENTS.md              agent notes
```

There is no bundled configuration file; configurations are a YAML path or a
dict. The agent takes a private copy of a supplied dictionary, so later edits
by the caller do not change a running simulation. Tests live in
`code/tests/test_simple_pomdp.py`.

## Configuration

The configuration must contain exactly the sections `model`, `state_space`,
`observation_space`, `action_space`, `matrices`, `inference`, and
`visualization`, plus an optional root `seed`. Unknown sections or fields raise
`ValueError`.

| Section | Accepted fields |
|---|---|
| `model` | `name`, `description`, `version` |
| `state_space` | `num_states`, `state_labels`, `initial_state` |
| `observation_space` | `num_observations`, `observation_labels` |
| `action_space` | `num_actions`, `action_labels` |
| `inference` | `learning_rate`, `temperature`, `seed`, `time_horizon` / `temporal_horizon` (must be 1) |
| `visualization` | `output_dir`, `formats`, `dpi`, `style` |

Every `inference` field is either used or rejected with a `ValueError`:

| Field | Effect |
|---|---|
| `learning_rate` | Finite real number in `[0, 1]` blending the exact Bayesian posterior into the previous belief. Zero preserves the previous belief. Boolean, nonnumeric, nonfinite, or out-of-range values are rejected during construction. |
| `temperature` | Positive number. `step()` samples the action from `softmax(-(G - ln E) / temperature)`, where `G` is the one-step expected free energy and `E` the action prior. Omit it for greedy selection, the zero-temperature limit. Both selection rules exclude actions with zero prior. An explicit action supplied by the caller bypasses selection. |
| `seed` | Seeds the generator behind transitions, observations, and sampled actions. The root-level `seed` is equivalent; giving both with different values is an error. |
| `time_horizon`, `temporal_horizon` | Must be 1 when present: the agent scores single actions. Use `ActiveInferenceDispatcher` for multi-step policies. |
| `num_iterations`, `policy_learning_rate` | Rejected: the belief update is one exact Bayes step and `E` is never learned, so nothing would read them. |

`matrices` must define exactly `A_matrix` to `E_matrix`.
Each accepts `shape`, `initialization` (`uniform`, `random`,
`random_stochastic`, `identity_based`, `log_preferences`),
`initialization_params`, `constraints` (`non_negative`, `column_stochastic`,
`sum_to_one`; `row_stochastic` for 2-D matrices only), and `description`.
Matrix-level `learning_rate` is rejected; `inference.learning_rate` controls
the belief update.

Supply positive integral dimensions for each space and a matching `shape`
for each matrix. The optional `initialization_params` mapping accepts
`description` for every initializer, `strength` in `[0, 1]` for
`identity_based`, and `preferences` for `log_preferences`. Provide
`visualization.output_dir` even when no plots are requested.

## Matrix conventions

- `A[o, s]`: observation likelihood, shape `(observations, states)`, column
  stochastic.
- `B[s_next, s_prev, a]`: transitions, shape `(states, states, actions)`,
  column stochastic for every action.
- `C`: one finite log-preference per observation.
- `D`: prior over states, normalised on construction.
- `E`: prior over actions, normalised on construction.

Both priors must have finite, non-negative entries with positive total mass
after applying any requested constraints.

## Behaviour

- `step(action=None)` samples the next state from `B`, samples an observation
  from `A`, applies a Bayes update of the beliefs, and returns
  `(observation, free_energy)`. With no action, it picks one by one-step
  expected free energy minus the log action prior: greedy when `temperature` is
  absent, softmax-sampled when it is set. The returned `free_energy` is the
  variational free energy of the updated belief `q`: `KL(q || predicted) -
  E_q[log p(o | s)]`, where `predicted = B[:, :, action] @ previous_beliefs`.
  At `learning_rate = 1`, `q` is the exact Bayesian posterior and the value
  equals the negative log evidence when evidence is positive. The update
  preserves relative posterior weights even when multiplying the likelihoods
  by the prediction directly would underflow. Positive likelihoods keep their
  true logarithm and an exact zero likelihood uses `log(1e-12)` as a finite
  diagnostic. When `q` places mass on a state whose predicted probability is
  zero (for example a deterministic `B` with `learning_rate < 1`), that term
  also uses `log(1e-12)` as a finite diagnostic instead of returning infinite
  complexity.
- `learning_rate` in `[0, 1]` blends the Bayesian posterior into the previous
  belief.
- `run(steps, actions=None)` validates the step count and any supplied action
  sequence before taking the first step. `reset()` restores the prior, time,
  and history while leaving the random stream at its current position.
- `save_state(path)` writes versioned YAML with integer `schema_version: 2`,
  `current_state`, `beliefs`, `time_step`, `history`, and `rng_state`.
  Construct the receiving agent with the same configuration, seed, and NumPy
  environment for exact continuation. Version 2 requires `rng_state`, which
  stores the PCG64 stream position. The checkpoint does not store the matrices
  or configuration. Version 1 checkpoints restore the stream if `rng_state`
  is present and leave the receiving stream unchanged otherwise.
  `load_state(path)` validates the complete payload before replacing state.
  Time must be a non-negative integer value; state, observation, and action
  indices must be integral and within their respective spaces. Booleans are
  not indices or time values.
  The score lists together have length `time_step`; each other history list
  has length `time_step`.
  Belief vectors have one component per state; expected-free-energy vectors
  have one component per action. Numeric values must be finite.
  Current and historical belief vectors must be non-negative with positive
  mass and are normalized on load.
  Invalid payloads raise `ValueError`. File-access errors remain ordinary
  filesystem exceptions. Rejection leaves the previous state, history,
  and random stream unchanged.
- The seed defaults to 7 when neither the root nor `inference` sets one.
- `state.history` records `states`, `observations`, `actions`, `beliefs`,
  `efe_total`, `efe_epistemic`, and `efe_pragmatic` for every step.
  Version 1 used `free_energy` for both negative log evidence and variational
  free energy, with no field to distinguish them. Loading a version 1
  checkpoint preserves its scores in `legacy_v1_scores` without assigning
  them either meaning. This list covers the first steps of the episode.
  `free_energy` contains only variational free energy computed after that
  prefix. Fresh episodes have an empty `legacy_v1_scores` list. Saving again
  preserves both score lists separately.

## Example

```python
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from Things.Simple_POMDP import SimplePOMDP

with tempfile.TemporaryDirectory() as tmp:
    config = {
        "model": {"name": "two_state", "version": "1"},
        "state_space": {"num_states": 2, "state_labels": ["a", "b"], "initial_state": 0},
        "observation_space": {"num_observations": 2, "observation_labels": ["a", "b"]},
        "action_space": {"num_actions": 2, "action_labels": ["stay", "switch"]},
        "matrices": {
            "A_matrix": {"shape": [2, 2], "initialization": "identity_based"},
            "B_matrix": {"shape": [2, 2, 2], "initialization": "identity_based"},
            "C_matrix": {
                "shape": [2],
                "initialization": "log_preferences",
                "initialization_params": {"preferences": [0.0, 1.0]},
            },
            "D_matrix": {"shape": [2], "initialization": "uniform"},
            "E_matrix": {"shape": [2], "initialization": "uniform"},
        },
        "inference": {"learning_rate": 1.0, "temperature": 1.0},
        "visualization": {"output_dir": str(Path(tmp) / "plots")},
        "seed": 4,
    }
    agent = SimplePOMDP(config)
    observation, free_energy = agent.step()
    agent.run(4)
    assert agent.state.time_step == 5

    checkpoint = agent.save_state(Path(tmp) / "episode.yaml")
    resumed = SimplePOMDP(config)
    resumed.load_state(checkpoint)
    assert resumed.run(10) == agent.run(10)

    agent.visualize("belief_evolution")
    assert (Path(tmp) / "plots" / "belief_evolution.png").exists()
```

## Visualisation

`visualize(plot_type)` saves the figure in each requested format under
`output_dir` (PNG by default) and returns the closed figure.
The free-energy landscape varies the first two beliefs and shares any
remaining probability equally among the other states. Two states give
a line with the second probability equal to one minus the first. One state
gives a single point. Plots leave the live belief vector unchanged.

Supported plot types:

- `belief_evolution`
- `free_energy_landscape`
- `policy_evaluation`
- `state_transitions`
- `observation_likelihood`
- `efe_components_detailed`

Any other name raises `ValueError`.

## Tests

```bash
.venv/bin/python -m pytest code/tests/test_simple_pomdp.py -q
```

Dependencies are NumPy, Matplotlib, and PyYAML, plus the `cognitive` package
for `DiscreteGenerativeModel` and matrix helpers.
