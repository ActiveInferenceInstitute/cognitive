# Methodology {#sec:methodology}

## Discrete inference

`DiscreteGenerativeModel` is immutable after validation. Its constructor
rejects rank mismatches, non-finite values, negative likelihoods, invalid
stochastic axes, empty priors, and preference vectors with non-finite values.
The shared implementation is consumed by
`ActiveInferenceDispatcher`, `SimplePOMDP`, and `HomeostaticInference`, which
prevents each agent family from silently adopting a different matrix
convention.

The variational path blends the current belief with the exact posterior using
the configured learning rate. The mean-field path performs a log-space update
and stable softmax. The sampling path draws Dirichlet particles around the
posterior and normalizes their empirical mean. All three paths return the
same contract: a finite, non-negative vector of length {{MODEL_STATES}} whose
sum is one.

## Expected free energy

For a predicted state distribution $q(s)$ and predicted observation
distribution $q(o)$, expected free energy is the sum of a risk term and an
ambiguity term:

$$
G = \underbrace{D_{KL}(q(o)\,\|\,p^*(o))}_{\text{risk}}
  + \underbrace{\mathbb{E}_{q(s)}[H(P(o\mid s))]}_{\text{ambiguity}}.
$$ {#eq:efe_decomposition}

This is algebraically identical to the expected-surprise form, in which the
expected information gain is subtracted from the expected cost:

$$
G = \underbrace{\mathbb{E}_{q(o)}[-\log p^*(o)]}_{\text{expected surprise}}
  - \underbrace{\left(H[q(s)]-\mathbb{E}_{q(o)}H[q(s\mid o)]\right)}_{\text{epistemic gain}},
$$ {#eq:efe_surprise}

because the ambiguity term already contains the epistemic gain:
$\mathbb{E}_{q(s)}[H(P(o\mid s))] = H[q(o)] - I(s; o)$, where $I(s;o)$ is the
mutual information that [@eq:efe_surprise] names the epistemic gain. Versions of
this package before 1.1.0 subtracted the epistemic term from
[@eq:efe_decomposition] as well, which weighted information seeking twice and
broke the equality between the two forms. The regression test
`test_efe_decompositions_agree` now pins it for randomly generated models.

The method `expected_free_energy()` in
`code/tools/src/models/active_inference/generative_model.py` returns the total
alongside all three components, so the epistemic gain remains available as a
diagnostic without entering the objective a second time. A configurable
`exploration_weight` subtracts a further multiple of the epistemic gain for
callers that want an explicit information-seeking bias; it defaults to zero,
and a value of one reproduces the pre-1.1.0 objective exactly.

Policy evaluation sums discounted one-step scores over the configured
horizon. The default marginal calculation in [@eq:policy_distribution]
counts every enumerated continuation. The optional `min` mode retains only
the lowest score per first action. The sampling method estimates the action
distribution from draws from the variational target. When a positive
discount power falls below the normal floating-point range, the model
combines the logarithms of the weight and nonzero cost magnitude before
restoring the sign. A sequence with positive infinite cost contributes
zero weight. If every sequence supported
by the action prior has infinite cost, the normalizing denominator vanishes
and the dispatcher raises an error.

## Continuous generalized coordinates

`ContinuousActiveInference` stores means and precisions for orders
$0,\ldots,n-1$. With observation mapping $g(x)=Cx$ and dynamics $f(x)=Fx$,
the sensory prediction error is

$$
\varepsilon_y = y - Cx,
$$ {#eq:continuous_prediction_error}

Let $x_k$ denote coordinate $k$, with $x=x_0$. Define the weighted mismatch
$r_k=w\Pi_k(x_{k+1}-Fx_k)$ for adjacent coordinates, where $w$ is the
dynamics weight and $\Pi_k$ the state precision at order $k$. Set
$r_{-1}=r_{n-1}=0$. One simultaneous gradient step gives

$$
x_k^{\mathrm{new}}=x_k+\Delta t\,\alpha
\left(\mathbf{1}_{k=0} C^T\Pi_y\varepsilon_y + F^T r_k - r_{k-1}\right).
$$ {#eq:continuous_update}

Each mismatch contributes to both coordinates in the pair. For a single
coordinate only the sensory term remains. Observation precision can adapt
after the belief update, and the reported energy uses the updated beliefs
and precisions. The visualizer renders the
full history through `matplotlib.animation.FuncAnimation` and Pillow, so the
number of animation frames equals the number of recorded states.

## Agent lifecycle and control

`ActiveInferenceModel` supplies a concrete lifecycle around validated state,
belief updates, policy inference, precision adaptation, free-energy
calculation, and versioned YAML persistence. Abstract hooks raise explicitly
until a subclass supplies behavior. `StateSpace`, `ObservationModel`, and
`TransitionModel` validate dimensions and lookup labels before
`HomeostaticInference` can act. `HomeostaticControl` and `AdaptiveControl`
score each action's predicted state distribution. The `select_action`
method weights a precision-scaled softmax of negative distances to the
target by the mean control score for each action, then normalizes and
selects the highest probability. This control path uses an $L^1$ distance.
The separate `infer_policies` method delegates to the dispatcher.

## Numerical safeguards

The matrix utilities reject non-finite arrays, negative probability mass,
zero-mass distributions, incompatible KL inputs, non-positive temperatures,
and unknown constraints. Axis arguments are preserved for N-dimensional
normalization. Random initializers accept an explicit NumPy generator; all
manuscript runs use the seed in `config.yaml`.
