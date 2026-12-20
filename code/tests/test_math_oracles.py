"""Closed-form and identity oracles for the package's Active Inference math.

Every assertion here compares an implementation against a quantity derived
independently -- an analytic value, an algebraically equivalent decomposition,
or a finite-difference gradient -- rather than against the implementation's own
output.  Finiteness and normalization checks live in ``test_truth_audit.py``;
this module exists to catch a result that is well-formed and wrong.
"""

from __future__ import annotations

from dataclasses import replace
from math import log

import numpy as np
import pytest
from cognitive import DiscreteGenerativeModel, InferenceConfig
from cognitive.models.matrices.matrix_ops import MatrixOps
from cognitive.simulation import run_episode
from cognitive.utils.matrix_utils import compute_entropy
from cognitive.utils.matrix_utils import expected_free_energy as efe_from_matrices
from Things.Continuous_Generic import ContinuousActiveInference


def random_model(rng: np.random.Generator, shape: tuple[int, int, int]) -> DiscreteGenerativeModel:
    """Build a valid random generative model with the requested |O|, |S|, |A|."""
    observations, states, actions = shape
    likelihood = rng.random((observations, states)) + 1e-3
    likelihood /= likelihood.sum(axis=0)
    transitions = rng.random((states, states, actions)) + 1e-3
    transitions /= transitions.sum(axis=0)
    prior = rng.random(states)
    action_prior = rng.random(actions)
    return DiscreteGenerativeModel(
        A=likelihood,
        B=transitions,
        C=rng.normal(size=observations),
        D=prior / prior.sum(),
        E=action_prior / action_prior.sum(),
    )


SHAPES = [(2, 2, 2), (3, 2, 2), (2, 3, 4), (4, 3, 2), (5, 4, 3)]


def _entropy(distribution: np.ndarray) -> float:
    values = np.asarray(distribution, dtype=float)
    return float(-np.sum(np.where(values > 0, values * np.log(np.maximum(values, 1e-300)), 0.0)))


def test_binary_objectives_separate_observations_predictions_and_preferences() -> None:
    # Observe outcome 1 at a fixed state prior before scoring the next action.
    likelihood = ((0.9, 0.3), (0.1, 0.7))
    prior = (0.7, 0.3)
    binary = range(2)
    observed = 1
    observed_joint = tuple(prior[s] * likelihood[observed][s] for s in binary)
    evidence = sum(observed_joint)
    posterior = tuple(mass / evidence for mass in observed_joint)
    accuracy = sum(posterior[s] * log(likelihood[observed][s]) for s in binary)
    complexity = sum(posterior[s] * log(posterior[s] / prior[s]) for s in binary)

    transitions = np.stack([np.eye(2), np.fliplr(np.eye(2))], axis=2)
    config = InferenceConfig("variational", "discrete", 1, 1.0, 1.0)
    for preferences, best_action in [((0.75, 0.25), 1), ((0.25, 0.75), 0)]:
        model = DiscreteGenerativeModel(
            np.array(likelihood),
            transitions,
            np.log(preferences),
            np.array(prior),
            np.array([0.5, 0.5]),
        )

        # The observation is forced by a separate world, not by changing the
        # agent's likelihood. An identity-only action holds the prior fixed.
        observer = replace(model, B=transitions[:, :, :1], E=np.ones(1))
        world = replace(observer, A=np.array([[0.0, 0.0], [1.0, 1.0]]))
        episode = run_episode(observer, config, steps=1, seed=0, process=world)
        assert episode.observations[0] == observed
        assert episode.beliefs[1] == pytest.approx(posterior, abs=1e-9)
        assert episode.accuracy[0] == pytest.approx(accuracy, abs=1e-9)
        assert episode.complexity[0] == pytest.approx(complexity, abs=1e-9)
        assert episode.free_energy[0] == pytest.approx(-log(evidence), abs=1e-9)

        policy_scores = []
        for action, predicted in enumerate((posterior, posterior[::-1])):
            joint = {(o, s): likelihood[o][s] * predicted[s] for o in binary for s in binary}
            outcomes = tuple(sum(joint[o, s] for s in binary) for o in binary)
            risk = sum(outcomes[o] * log(outcomes[o] / preferences[o]) for o in binary)
            ambiguity = gain = total = 0.0
            for (o, s), mass in joint.items():
                conditional = mass / outcomes[o]
                ambiguity -= mass * log(likelihood[o][s])
                gain += mass * log(conditional / predicted[s])
                total += mass * log(predicted[s] / (preferences[o] * conditional))
            assert model.expected_free_energy(episode.beliefs[1], action) == pytest.approx(
                (total, risk, ambiguity, gain), abs=1e-9
            )
            score = model.evaluate_policy(episode.beliefs[1], (action,), discount_factor=1.0)
            assert score == pytest.approx(total, abs=1e-9)
            policy_scores.append(score)
        assert policy_scores[best_action] < policy_scores[1 - best_action]


@pytest.mark.parametrize(("rare_likelihood", "decades"), [(1e-15, 15), (0.0, 12)])
def test_episode_vfe_uses_fallback_only_for_zero_likelihood(
    rare_likelihood: float, decades: int
) -> None:
    model = DiscreteGenerativeModel(
        A=np.array([[1.0 - rare_likelihood], [rare_likelihood]]),
        B=np.ones((1, 1, 1)),
        C=np.zeros(2),
        D=np.ones(1),
        E=np.ones(1),
    )
    world = replace(model, A=np.array([[0.0], [1.0]]))
    config = InferenceConfig("variational", "discrete", 1, 1.0, 1.0)
    episode = run_episode(model, config, steps=1, seed=0, process=world)

    # A positive likelihood gives the true surprise. For an impossible event
    # the finite trajectory diagnostic uses log(1e-12) and retains the prior.
    recorded_surprise = decades * log(10.0)
    assert episode.beliefs[1] == pytest.approx([1.0])
    assert episode.observations[0] == 1
    assert episode.complexity[0] == 0.0
    assert episode.accuracy[0] == pytest.approx(-recorded_surprise, abs=1e-12)
    assert episode.free_energy[0] == pytest.approx(recorded_surprise, abs=1e-12)


@pytest.mark.parametrize("decades", [15, 200])
def test_episode_vfe_preserves_rare_prior_mass_in_kl(decades: int) -> None:
    rare_prior = 10.0**-decades
    identity = np.eye(2)
    model = DiscreteGenerativeModel(
        A=identity,
        B=identity[:, :, None],
        C=np.zeros(2),
        D=np.array([1.0 - rare_prior, rare_prior]),
        E=np.ones(1),
    )
    world = replace(model, D=np.array([0.0, 1.0]))
    config = InferenceConfig("variational", "discrete", 1, 1.0, 1.0)
    episode = run_episode(model, config, steps=1, seed=0, process=world)

    # Observing state 1 collapses the posterior onto it, with zero inaccuracy.
    # The sole nonzero KL term is log(1 / prior[1]), also the surprise.
    complexity = decades * log(10.0)
    assert episode.beliefs[1] == pytest.approx([0.0, 1.0])
    assert episode.accuracy[0] == 0.0
    assert episode.complexity[0] == pytest.approx(complexity, abs=1e-13)
    assert episode.free_energy[0] == pytest.approx(complexity, abs=1e-13)


def test_impossible_observation_separates_posterior_fallback_from_sampled_belief() -> None:
    prior = np.array([0.5, 0.5])
    model = DiscreteGenerativeModel(
        A=np.array([[1.0, 1.0], [0.0, 0.0]]),
        B=np.eye(2)[:, :, None],
        C=np.zeros(2),
        D=prior,
        E=np.ones(1),
    )
    world = replace(model, A=model.A[::-1])
    assert model.posterior(1, prior) == pytest.approx(prior)
    config = InferenceConfig("variational", "discrete", 1, 1.0, 1.0)
    direct = run_episode(model, config, steps=1, seed=0, process=world)
    sampled = run_episode(
        model, replace(config, method="sampling", num_samples=4), steps=1, seed=0, process=world
    )

    # Both observations are impossible under the model. Only the sampled
    # update moves away from the uniform prediction for this seed.
    penalty = 12 * log(10.0)
    for episode in (direct, sampled):
        assert episode.observations[0] == 1
        assert episode.accuracy[0] == pytest.approx(-penalty)
    assert direct.beliefs[1] == pytest.approx(prior)
    assert direct.complexity[0] == 0.0
    assert direct.free_energy[0] == pytest.approx(penalty)
    # KL(q || uniform) = log(2) - H(q), independent of the particular draw.
    kl = log(2.0) + sum(p * log(p) for p in sampled.beliefs[1] if p > 0)
    assert kl > 0
    assert sampled.complexity[0] == pytest.approx(kl, abs=1e-13)
    assert sampled.free_energy[0] == pytest.approx(penalty + kl, abs=1e-13)


@pytest.mark.parametrize("mass", [0.0, 1e-15, 0.25, 1.0])
def test_efe_weights_extreme_log_preferences_on_predicted_support(mass: float) -> None:
    identity = np.eye(2)
    beliefs = np.array([1.0 - mass, mass])
    model = DiscreteGenerativeModel(
        identity, identity[:, :, None], np.array([0.0, -1000.0]), beliefs, np.ones(1)
    )

    # Identity observations reveal the state. Expected surprise is 1000 * mass
    # up to log(1 + exp(-1000)), far below floating-point resolution here.
    gain = -sum(p * log(p) for p in beliefs if p > 0)
    risk = 1000.0 * mass - gain
    assert model.preferences[1] == 0.0
    # A fixed 1e-12 tolerance would also accept zero for the tiny positive mass.
    with np.errstate(all="raise"):
        assert model.expected_free_energy(beliefs, 0) == pytest.approx(
            (risk, risk, 0.0, gain), rel=1e-13, abs=0.0
        )
        assert efe_from_matrices(model.A, model.B, model.C, beliefs, 0) == pytest.approx(
            risk, rel=1e-13, abs=0.0
        )


@pytest.mark.parametrize("shape", SHAPES)
def test_efe_decompositions_agree(shape: tuple[int, int, int]) -> None:
    """``risk + ambiguity`` equals ``expected surprise - information gain``.

    These are the two standard decompositions of expected free energy and they
    are algebraically identical.  Subtracting the epistemic gain from
    ``risk + ambiguity`` -- as this package did before 1.1.0 -- breaks the
    identity by counting information seeking twice.
    """
    model = random_model(np.random.default_rng(sum(shape)), shape)
    for action in range(model.num_actions):
        total, risk, ambiguity, epistemic = model.expected_free_energy(model.D, action)
        predicted_states = model.predict_states(model.D, action)
        predicted_observations = model.predict_observations(predicted_states)
        expected_surprise = -float(
            np.sum(predicted_observations * np.log(np.maximum(model.preferences, 1e-300)))
        )
        assert total == pytest.approx(risk + ambiguity, abs=1e-12)
        assert total == pytest.approx(expected_surprise - epistemic, abs=1e-9)


@pytest.mark.parametrize("shape", SHAPES)
def test_efe_components_match_their_definitions(shape: tuple[int, int, int]) -> None:
    """Each reported component equals its textbook definition."""
    model = random_model(np.random.default_rng(7 + sum(shape)), shape)
    for action in range(model.num_actions):
        _total, risk, ambiguity, epistemic = model.expected_free_energy(model.D, action)
        predicted_states = model.predict_states(model.D, action)
        predicted_observations = model.predict_observations(predicted_states)

        expected_risk = float(
            np.sum(
                predicted_observations
                * np.log(
                    np.maximum(predicted_observations, 1e-300)
                    / np.maximum(model.preferences, 1e-300)
                )
            )
        )
        expected_ambiguity = float(
            np.sum(predicted_states * np.array([_entropy(model.A[:, s]) for s in range(shape[1])]))
        )
        posterior_entropy = float(
            np.sum(
                [
                    predicted_observations[o] * _entropy(model.posterior(o, predicted_states))
                    for o in range(shape[0])
                ]
            )
        )
        assert risk == pytest.approx(expected_risk, abs=1e-9)
        assert ambiguity == pytest.approx(expected_ambiguity, abs=1e-9)
        # Ambiguity is H(o | s); the epistemic gain is the mutual information
        # H(o) - H(o | s). Both must be recoverable from the same joint.
        assert epistemic == pytest.approx(_entropy(predicted_states) - posterior_entropy, abs=1e-9)
        assert ambiguity + epistemic == pytest.approx(_entropy(predicted_observations), abs=1e-9)


@pytest.mark.parametrize("shape", SHAPES)
def test_matrix_utils_efe_matches_generative_model(shape: tuple[int, int, int]) -> None:
    """The helper and model agree for normalized likelihood and transition columns."""
    model = random_model(np.random.default_rng(100 + sum(shape)), shape)
    for action in range(model.num_actions):
        assert efe_from_matrices(model.A, model.B, model.C, model.D, action) == pytest.approx(
            model.expected_free_energy(model.D, action)[0], abs=1e-9
        )


@pytest.mark.parametrize("scaled", ["neither", "A", "B"])
def test_efe_normalization_order_for_near_unit_columns(scaled: str) -> None:
    """Column scaling disappears before mixing but can reweight the mixed prediction."""
    scale = 1.0 - 9e-9
    model = DiscreteGenerativeModel(
        A=np.diag([1.0, scale if scaled == "A" else 1.0]),
        B=np.diag([1.0, scale if scaled == "B" else 1.0])[:, :, None],
        C=np.array([0.0, -1000.0]),
        D=np.array([0.5, 0.5]),
        E=np.ones(1),
    )

    def score(p: float) -> float:
        # The log normalizer log(1 + exp(-1000)) rounds to zero.
        return 1000 * p + p * log(p) + (1 - p) * log(1 - p)

    mass = 0.5 if scaled == "neither" else scale / (1.0 + scale)
    total, risk, ambiguity, _ = model.expected_free_energy(model.D, 0)
    assert (total, risk, ambiguity) == pytest.approx(
        (score(mass), score(mass), 0.0), rel=0, abs=1e-12
    )
    helper = efe_from_matrices(model.A, model.B, model.C, model.D, 0)
    assert helper == pytest.approx(score(0.5), rel=0, abs=1e-12)


def test_ambiguity_is_zero_for_a_noiseless_likelihood() -> None:
    """A deterministic ``A`` carries no observation uncertainty."""
    model = DiscreteGenerativeModel(
        A=np.eye(3),
        B=np.stack([np.eye(3)], axis=2),
        C=np.array([0.0, 1.0, 0.0]),
        D=np.array([0.2, 0.5, 0.3]),
        E=np.array([1.0]),
    )
    _total, _risk, ambiguity, epistemic = model.expected_free_energy(model.D, 0)
    assert ambiguity == pytest.approx(0.0, abs=1e-12)
    # With a noiseless likelihood every observation identifies the state, so
    # the information gain is the full state entropy.
    assert epistemic == pytest.approx(_entropy(model.D), abs=1e-9)


def test_epistemic_gain_is_zero_for_an_uninformative_likelihood() -> None:
    """An ``A`` whose columns are identical carries no information about ``s``."""
    model = DiscreteGenerativeModel(
        A=np.full((2, 3), 0.5),
        B=np.stack([np.eye(3)], axis=2),
        C=np.array([0.0, 0.0]),
        D=np.array([0.2, 0.5, 0.3]),
        E=np.array([1.0]),
    )
    _total, _risk, ambiguity, epistemic = model.expected_free_energy(model.D, 0)
    assert epistemic == pytest.approx(0.0, abs=1e-12)
    assert ambiguity == pytest.approx(np.log(2.0), abs=1e-9)


def test_risk_is_zero_when_predictions_match_preferences() -> None:
    """Risk is a divergence, so it vanishes exactly at the preferred outcome."""
    likelihood = np.array([[0.8, 0.3], [0.2, 0.7]])
    beliefs = np.array([0.4, 0.6])
    predicted = likelihood @ beliefs
    model = DiscreteGenerativeModel(
        A=likelihood,
        B=np.stack([np.eye(2)], axis=2),
        C=np.log(predicted),
        D=beliefs,
        E=np.array([1.0]),
    )
    _total, risk, _ambiguity, _epistemic = model.expected_free_energy(beliefs, 0)
    assert risk == pytest.approx(0.0, abs=1e-12)


def test_preferred_action_has_the_lower_expected_free_energy() -> None:
    """A behavioural oracle: the action that reaches the preferred observation wins."""
    stay = np.eye(2)
    switch = np.array([[0.0, 1.0], [1.0, 0.0]])
    model = DiscreteGenerativeModel(
        A=np.array([[0.95, 0.05], [0.05, 0.95]]),
        B=np.stack([stay, switch], axis=2),
        C=np.array([0.0, 4.0]),
        D=np.array([1.0, 0.0]),
        E=np.array([0.5, 0.5]),
    )
    staying = model.expected_free_energy(model.D, 0)[0]
    switching = model.expected_free_energy(model.D, 1)[0]
    assert switching < staying


def test_epistemic_weight_reproduces_the_pre_1_1_objective() -> None:
    """``epistemic_weight=1`` recovers the objective used before the correction."""
    model = random_model(np.random.default_rng(3), (3, 3, 2))
    for action in range(model.num_actions):
        total, _risk, _ambiguity, epistemic = model.expected_free_energy(model.D, action)
        weighted = model.evaluate_policy(model.D, (action,), 1.0, epistemic_weight=1.0)
        assert weighted == pytest.approx(total - epistemic, abs=1e-12)
        assert model.evaluate_policy(model.D, (action,), 1.0) == pytest.approx(total, abs=1e-12)
    with pytest.raises(ValueError):
        model.evaluate_policy(model.D, (0,), 1.0, epistemic_weight=-0.1)


def test_policy_evaluation_applies_the_discount_factor() -> None:
    """A two-step policy is the discounted sum of its per-step energies."""
    model = random_model(np.random.default_rng(5), (2, 2, 2))
    policy = (0, 1)
    discount = 0.5
    first = model.expected_free_energy(model.D, policy[0])[0]
    second = model.expected_free_energy(model.predict_states(model.D, policy[0]), policy[1])[0]
    assert model.evaluate_policy(model.D, policy, discount) == pytest.approx(
        first + discount * second, abs=1e-12
    )


def test_posterior_matches_bayes_rule() -> None:
    """The state posterior is exactly the normalized likelihood-times-prior."""
    model = random_model(np.random.default_rng(9), (4, 3, 2))
    prior = model.D
    for observation in range(model.num_observations):
        unnormalized = model.A[observation] * prior
        assert model.posterior(observation, prior) == pytest.approx(
            unnormalized / unnormalized.sum(), abs=1e-12
        )


def test_enumerate_policies_is_ordered_and_truncates_lazily() -> None:
    """Truncation keeps the lexicographic prefix rather than an arbitrary subset."""
    model = random_model(np.random.default_rng(1), (2, 2, 3))
    full = model.enumerate_policies(2)
    assert full == sorted(full)
    assert len(full) == 3**2
    assert model.enumerate_policies(2, limit=4) == full[:4]
    # A limit far above the policy count returns the whole space, and a large
    # horizon with a small limit must not materialize the full product.
    assert model.enumerate_policies(2, limit=10_000) == full
    assert len(model.enumerate_policies(20, limit=5)) == 5


def test_entropy_and_divergence_closed_forms() -> None:
    """Analytic values, including the exact boundaries of each definition."""
    assert MatrixOps.compute_entropy(np.array([0.5, 0.5])) == pytest.approx(np.log(2.0))
    assert MatrixOps.compute_entropy(np.array([1.0, 0.0])) == pytest.approx(0.0)
    assert MatrixOps.compute_kl_divergence(
        np.array([0.5, 0.5]), np.array([0.5, 0.5])
    ) == pytest.approx(0.0)
    # D_KL([1, 0] || [0.5, 0.5]) = log 2 exactly.
    assert MatrixOps.compute_kl_divergence(
        np.array([1.0, 0.0]), np.array([0.5, 0.5])
    ) == pytest.approx(np.log(2.0))


def test_compute_entropy_normalizes_along_the_axis_it_sums() -> None:
    """Row entropies come from row-normalized values, not column-normalized ones."""
    matrix = np.array([[0.2, 0.8], [0.5, 0.5], [0.9, 0.1]])
    rows = compute_entropy(matrix, axis=-1)
    assert rows[0] == pytest.approx(-(0.2 * np.log(0.2) + 0.8 * np.log(0.8)))
    assert rows[1] == pytest.approx(np.log(2.0))
    columns = compute_entropy(matrix, axis=0)
    first = matrix[:, 0] / matrix[:, 0].sum()
    assert columns[0] == pytest.approx(_entropy(first))


@pytest.mark.parametrize(
    "dynamics",
    [
        np.eye(2),
        np.array([[0.0, 1.0], [-1.0, 0.3]]),
        np.array([[0.5, -0.2], [0.7, 1.1]]),
    ],
)
def test_step_follows_free_energy_gradient(dynamics: np.ndarray) -> None:
    """The applied belief update is exact gradient descent on the reported energy.

    Omitting the dynamics Jacobian transpose from the update passes for the
    identity matrix and fails for every other dynamics matrix, so the identity
    case alone cannot detect it.
    """
    rng = np.random.default_rng(0)
    agent = ContinuousActiveInference(
        n_states=2, n_obs=2, n_orders=3, dt=0.01, alpha=0.2, dynamics_matrix=dynamics
    )
    agent.state.belief_means = rng.normal(size=(2, 3))
    observation = rng.normal(size=2)
    start = agent.state.belief_means.copy()

    step = 1e-6
    gradient = np.zeros_like(start)
    for row in range(start.shape[0]):
        for column in range(start.shape[1]):
            forward = start.copy()
            forward[row, column] += step
            backward = start.copy()
            backward[row, column] -= step
            gradient[row, column] = (
                agent._compute_free_energy(observation, forward)
                - agent._compute_free_energy(observation, backward)
            ) / (2 * step)

    agent.step(observation)
    applied = (agent.state.belief_means - start) / agent.dt
    assert applied == pytest.approx(-agent.alpha * gradient, abs=1e-6)


def test_continuous_step_reduces_free_energy_for_a_small_step() -> None:
    """Gradient descent with a small step must not increase the objective."""
    agent = ContinuousActiveInference(
        n_states=2,
        n_obs=2,
        n_orders=3,
        dt=0.001,
        alpha=0.05,
        dynamics_matrix=np.array([[0.0, 1.0], [-1.0, 0.2]]),
    )
    observation = np.array([0.7, -0.4])
    before = agent._compute_free_energy(observation, agent.state.belief_means.copy())
    agent.step(observation)
    after = agent._compute_free_energy(observation, agent.state.belief_means.copy())
    assert after <= before + 1e-12


def test_dynamics_weight_is_validated_and_scales_the_dynamic_term() -> None:
    """The dynamic term's weight appears in the reported energy exactly once."""
    means = np.array([[0.3, -0.2, 0.1], [0.4, 0.5, -0.3]])
    observation = np.array([0.1, 0.2])
    energies = {}
    for weight in (0.0, 1.0, 2.0):
        agent = ContinuousActiveInference(n_states=2, n_obs=2, n_orders=3, dynamics_weight=weight)
        agent.state.belief_means = means.copy()
        energies[weight] = agent._compute_free_energy(observation, means)
    dynamic = energies[1.0] - energies[0.0]
    assert energies[2.0] == pytest.approx(energies[0.0] + 2.0 * dynamic, abs=1e-12)
    with pytest.raises(ValueError):
        ContinuousActiveInference(dynamics_weight=-0.1)


def test_risk_is_uncapped_when_log_preferences_are_far_apart() -> None:
    model = DiscreteGenerativeModel(
        A=np.eye(2),
        B=np.eye(2)[:, :, None],
        C=np.array([-1000.0, 0.0]),
        D=np.array([1.0, 0.0]),
        E=np.ones(1),
    )
    with np.errstate(all="raise"):
        assert model.expected_free_energy(model.D, 0) == pytest.approx((1000, 1000, 0, 0))
        assert efe_from_matrices(model.A, model.B, model.C, model.D, 0) == pytest.approx(1000)


def test_underflowing_evidence_still_identifies_supported_state() -> None:
    model = DiscreteGenerativeModel(
        A=np.array([[0.0, 1e-220], [1.0, 1.0]]),
        B=np.eye(2)[:, :, None],
        C=np.zeros(2),
        D=np.array([1.0, 1e-200]),
        E=np.ones(1),
    )
    np.testing.assert_array_equal(model.posterior(0, model.D), [0, 1])


def test_model_arrays_are_independent_read_only_snapshots() -> None:
    original = np.eye(2)
    model = DiscreteGenerativeModel(
        original, original[:, :, None], np.zeros(2), np.ones(2), np.ones(1)
    )
    original[0, 0] = 0
    np.testing.assert_array_equal(model.A, np.eye(2))
    np.testing.assert_array_equal(model.B[:, :, 0], np.eye(2))
    for array in (model.A, model.B, model.C, model.D, model.E):
        with pytest.raises(ValueError, match="read-only"):
            array.flat[0] = 9


def test_soft_observation_retains_the_only_overlap_below_float_range():
    model = DiscreteGenerativeModel(
        np.array([[1e-220, 0], [0, 0], [1, 1]]),
        np.eye(2)[:, :, None],
        np.zeros(3),
        np.full(2, 0.5),
        np.ones(1),
    )
    posterior = model.posterior(np.array([1e-200, 1, 0]), model.D)
    np.testing.assert_array_equal(posterior, [1, 0])


def test_finite_weighted_risk_when_preference_gap_exceeds_float_range() -> None:
    model = DiscreteGenerativeModel(
        A=np.eye(2),
        B=np.eye(2)[:, :, None],
        C=np.array([1e308, -1e308]),
        D=np.array([0.9, 0.1]),
        E=np.ones(1),
    )
    # The gap is 2e308 nats. Its 0.1-weighted contribution is representable.
    with np.errstate(over="raise", invalid="raise"):
        total, risk, ambiguity, _ = model.expected_free_energy(model.D, 0)
        assert total == risk == pytest.approx(2e307, rel=1e-14)
        assert ambiguity == 0.0
        assert efe_from_matrices(model.A, model.B, model.C, model.D, 0) == pytest.approx(risk)
        # The same outcome with unit mass really does exceed the float range.
        assert np.isposinf(model.expected_free_energy(np.array([0.0, 1.0]), 0)[1])
