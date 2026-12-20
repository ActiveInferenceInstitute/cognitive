---
title: Discrete Active Inference runtime
type: documentation
status: stable
updated: 2026-12-19
---

# Discrete Active Inference runtime

The active-inference package contains four cooperating pieces:

1. `DiscreteGenerativeModel` validates `A`, `B`, `C`, `D`, and `E` and
   implements prediction, exact Bayesian posteriors, information metrics, and
   finite-horizon policy evaluation.
2. `InferenceConfig` validates method, horizon, learning, precision,
   temperature, sampling, and seed settings.
3. `ActiveInferenceDispatcher` implements variational, mean-field, and
   particle-sampling belief updates plus normalized first-action policy
   distributions.
4. `ActiveInferenceModel` and `HomeostaticInference` provide validated state
   lifecycle, persistence, target handling, and action selection.

Minimal construction:

```python
import numpy as np

from cognitive.models.active_inference import (
    ActiveInferenceDispatcher,
    DiscreteGenerativeModel,
    InferenceConfig,
    ModelState,
)

model = DiscreteGenerativeModel(
    A=np.eye(2),
    B=np.stack([np.eye(2)], axis=2),
    C=np.zeros(2),
    D=np.array([0.5, 0.5]),
    E=np.array([1.0]),
)
dispatcher = ActiveInferenceDispatcher(
    InferenceConfig("variational", "discrete", 1, 1.0, 1.0), model
)
state = ModelState(model.D.copy(), model.E.copy(), 1.0, 0.0, 0.0)
posterior = dispatcher.dispatch_belief_update(0, state)
assert np.isclose(posterior.sum(), 1.0)
```

Only the validated discrete dispatcher modes documented above are exported.

## Numerical and state contracts

The model copies its five arrays and marks them read-only. Construct a new
model to change a parameter. Supply one-dimensional vectors for preferences,
priors, and beliefs. A seed must be a non-negative integer or `None`.
Booleans cannot select an observation or action or set a planning count.

The dispatcher weights each action by its prior times `exp(-G / temperature)`.
By default it sums the weights of enumerated continuations. With
`policy_aggregation="min"` it uses only the best continuation. An explicit
`goal_prior` replaces `E` and must have positive total mass. A zero entry
excludes that action, even in the sampling method. When supplied to
`calculate_expected_free_energy`, its corresponding cost is positive infinity.
Calling that method without a prior returns the unweighted costs.

Risk is evaluated from the log preferences directly. Information gain is
`H(q(o)) - ambiguity`, which avoids computing a posterior for each outcome.
For example, a deterministic prediction of an outcome disfavored by 1,000
nats still incurs the full cost.

```python
import numpy as np

from cognitive import DiscreteGenerativeModel

strict = DiscreteGenerativeModel(
    A=np.eye(2),
    B=np.eye(2)[:, :, None],
    C=np.array([-1000.0, 0.0]),
    D=np.array([1.0, 0.0]),
    E=np.ones(1),
)
total, risk, ambiguity, gain = strict.expected_free_energy(strict.D, 0)
assert total == risk == 1000.0
assert ambiguity == gain == 0.0
```

For discount `d` in `(0, 1]`, the cost at step `t` contributes `d**t * cost`.
A very small power can round to zero before multiplication. For example,
`(1e-200)**2` underflows, yet its product with `1e300` is `1e-100`. The model
combines the logarithms in this range. An infinite cost gives a policy zero weight. The dispatcher raises
`ValueError` if no action with positive prior has a finite-cost continuation.
Here the second action predicts an observation whose preference gap exceeds
the floating-point range. The first action still has a valid cost.

```python
import numpy as np

from cognitive import (
    ActiveInferenceDispatcher,
    DiscreteGenerativeModel,
    InferenceConfig,
    ModelState,
)

model = DiscreteGenerativeModel(
    A=np.eye(2),
    B=np.stack([[[1, 1], [0, 0]], [[0, 0], [1, 1]]], axis=2),
    C=np.array([1e308, -1e308]),
    D=np.ones(2),
    E=np.ones(2),
)
dispatcher = ActiveInferenceDispatcher(
    InferenceConfig("variational", "discrete", 1, 1.0, 1.0), model
)
state = ModelState(model.D.copy(), model.E.copy(), 1.0, 0.0, 0.0)
np.testing.assert_array_equal(dispatcher.calculate_expected_free_energy(state), [0, np.inf])
np.testing.assert_array_equal(dispatcher.dispatch_policy_inference(state), [1, 0])
```

`ActiveInferenceModel.save_state` validates the state before writing to a
unique temporary file beside the destination. Loading checks the state and
action counts against the attached generative model before replacing the live
state.

## Model declaration

The canonical discrete model is also declared in Generalized Notation Notation in
[`specs/discrete_variational.gnn.md`](../../../../../specs/discrete_variational.gnn.md).
That declaration is the canonical statement of `A`, `B`, `C`, `D`, and `E`; the
configuration in
[`config_examples/discrete_variational.yaml`](config_examples/discrete_variational.yaml)
stays the runtime configuration, and
[`code/tests/test_gnn_conformance.py`](../../../../tests/test_gnn_conformance.py)
fails when the two disagree. `gnn_spec.py` reads the declaration with the
standard library plus NumPy; the format's parser revision is pinned in
[`specs/gnn-pin.json`](../../../../../specs/gnn-pin.json). See
[`docs/config/gnn.md`](../../../../../docs/config/gnn.md) for the commands.
