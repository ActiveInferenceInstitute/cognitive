"""Oracles for the dispatcher parameters that change what the agent does.

Every assertion here was written because a mutation of the corresponding line
survived the suite: `learning_rate` could be applied to the wrong side of the
blend, `temperature` could be dropped entirely, the precision clip could be
moved by three orders of magnitude, and the policy aggregation could be
inverted from a minimum to a maximum -- all without a single test failing.
Coverage reported those lines as executed the whole time.
"""

from __future__ import annotations

import numpy as np
import pytest
from cognitive.models.active_inference.base import ModelState
from cognitive.models.active_inference.dispatcher import (
    ActiveInferenceDispatcher,
    InferenceConfig,
    PolicyAggregation,
)
from cognitive.models.active_inference.generative_model import DiscreteGenerativeModel


def model() -> DiscreteGenerativeModel:
    return DiscreteGenerativeModel(
        A=np.array([[0.9, 0.1], [0.1, 0.9]]),
        B=np.stack([np.eye(2), np.array([[0.1, 0.9], [0.9, 0.1]])], axis=2),
        C=np.array([0.0, 2.0]),
        D=np.array([0.7, 0.3]),
        E=np.array([0.5, 0.5]),
    )


def dispatcher(**overrides: object) -> ActiveInferenceDispatcher:
    settings: dict[str, object] = {
        "method": "variational",
        "policy_type": "discrete",
        "temporal_horizon": 3,
        "learning_rate": 0.25,
        "precision_init": 1.0,
        "seed": 0,
    }
    settings.update(overrides)
    return ActiveInferenceDispatcher(InferenceConfig(**settings), model())


def state(generative: DiscreteGenerativeModel) -> ModelState:
    return ModelState(generative.D.copy(), generative.E.copy(), 1.0, 0.0, 0.0)


@pytest.mark.parametrize("learning_rate", [0.05, 0.25, 0.5, 0.9, 1.0])
def test_variational_update_blends_toward_the_posterior_by_learning_rate(
    learning_rate: float,
) -> None:
    """The blend weights the posterior, not the prior, by ``learning_rate``.

    A rate of 0.5 is symmetric, so it alone cannot tell the two apart.
    """
    engine = dispatcher(learning_rate=learning_rate)
    current = state(engine.model)
    posterior = engine.model.posterior(1, current.beliefs)
    expected = (1.0 - learning_rate) * current.beliefs + learning_rate * posterior
    expected = expected / expected.sum()
    assert engine.dispatch_belief_update(1, current) == pytest.approx(expected, abs=1e-12)


def test_a_smaller_learning_rate_moves_beliefs_less() -> None:
    """Monotonicity in the parameter, independent of its exact algebra."""
    current = state(model())
    prior = current.beliefs.copy()
    distances = []
    for rate in (0.1, 0.5, 1.0):
        updated = dispatcher(learning_rate=rate).dispatch_belief_update(1, current.copy())
        distances.append(float(np.abs(updated - prior).sum()))
    assert distances[0] < distances[1] < distances[2]


@pytest.mark.parametrize("temperature", [0.25, 1.0, 4.0])
def test_policy_inference_applies_the_configured_temperature(temperature: float) -> None:
    """Policies are the softmax of negated energies scaled by temperature."""
    engine = dispatcher(temperature=temperature)
    current = state(engine.model)
    energies = engine.calculate_expected_free_energy(current)
    scaled = -energies / temperature
    expected = np.exp(scaled - scaled.max())
    expected = expected / expected.sum()
    assert engine.dispatch_policy_inference(current) == pytest.approx(expected, abs=1e-12)


def test_a_lower_temperature_sharpens_the_policy_distribution() -> None:
    """Temperature controls determinism, so the ordering of entropies is fixed."""
    current = state(model())
    entropies = []
    for temperature in (0.2, 1.0, 5.0):
        policies = dispatcher(temperature=temperature).dispatch_policy_inference(current.copy())
        entropies.append(float(-np.sum(policies * np.log(np.maximum(policies, 1e-300)))))
    assert entropies[0] < entropies[1] < entropies[2]


def test_minimum_aggregation_scores_each_action_by_its_best_continuation() -> None:
    """``min`` is optimistic: the action inherits its most favourable policy."""
    engine = dispatcher(policy_aggregation=PolicyAggregation.MIN)
    current = state(engine.model)
    values = engine.calculate_expected_free_energy(current)
    policies = engine.model.enumerate_policies(3, engine.config.policy_limit)
    energies = [
        engine.model.evaluate_policy(current.beliefs, policy, engine.config.discount_factor)
        for policy in policies
    ]
    for action in range(engine.model.num_actions):
        best = min(
            energy for policy, energy in zip(policies, energies, strict=True) if policy[0] == action
        )
        assert values[action] == pytest.approx(best, abs=1e-12)
        # The optimistic score can never exceed the average over continuations.
        average = np.mean(
            [
                energy
                for policy, energy in zip(policies, energies, strict=True)
                if policy[0] == action
            ]
        )
        assert values[action] <= average + 1e-12


def test_marginal_aggregation_reproduces_the_bayesian_model_average() -> None:
    """``marginal`` sums the policy posterior over policies sharing a first action."""
    temperature = 0.7
    engine = dispatcher(policy_aggregation=PolicyAggregation.MARGINAL, temperature=temperature)
    current = state(engine.model)
    policies = engine.model.enumerate_policies(3, engine.config.policy_limit)
    energies = np.array(
        [
            engine.model.evaluate_policy(current.beliefs, policy, engine.config.discount_factor)
            for policy in policies
        ]
    )
    weights = np.exp(-(energies - energies.min()) / temperature)
    expected = np.array(
        [
            weights[[index for index, policy in enumerate(policies) if policy[0] == action]].sum()
            for action in range(engine.model.num_actions)
        ]
    )
    expected = expected / expected.sum()
    assert engine.dispatch_policy_inference(current) == pytest.approx(expected, abs=1e-12)


def test_the_two_aggregations_disagree_and_are_both_selectable() -> None:
    """The setting must change the answer, or it is not a setting."""
    current = state(model())
    minimum = dispatcher(policy_aggregation="min").calculate_expected_free_energy(current.copy())
    marginal = dispatcher(policy_aggregation="marginal").calculate_expected_free_energy(
        current.copy()
    )
    # A soft minimum is never above the hard minimum it softens.
    assert np.all(marginal <= minimum + 1e-12)
    assert not np.allclose(marginal, minimum)
    with pytest.raises(ValueError):
        dispatcher(policy_aggregation="median")


def test_precision_update_does_not_mutate_a_shared_config() -> None:
    shared = InferenceConfig("variational", "discrete", 1, 0.25, 1.0)
    generative = model()
    first = ActiveInferenceDispatcher(shared, generative)
    second = ActiveInferenceDispatcher(shared, generative)

    updated = first.update_precision(0.0)

    assert updated > 1.0
    assert first.config.precision_init == pytest.approx(updated)
    assert shared.precision_init == 1.0
    assert second.config.precision_init == 1.0


def test_precision_update_is_clipped_at_its_documented_bounds() -> None:
    """Both ends of the clip are exercised, not just the interior."""
    engine = dispatcher()
    # A vanishing prediction error drives the target to 1e8, so repeated
    # updates must converge to the upper bound and stop there.
    for _ in range(500):
        precision = engine.update_precision(0.0)
    assert precision == pytest.approx(1e6)
    assert engine.update_precision(0.0) == pytest.approx(1e6)

    # A huge error drives the target to zero, and the lower bound holds.
    engine.config.precision_init = 1.0
    for _ in range(500):
        precision = engine.update_precision(1e12)
    assert precision == pytest.approx(0.1)

    with pytest.raises(ValueError, match="prediction_error"):
        engine.update_precision(-1.0)
    with pytest.raises(ValueError, match="prediction_error"):
        engine.update_precision(float("nan"))


def test_goal_prior_enters_the_policy_posterior_exactly_once() -> None:
    """A goal prior shifts energies by its log, and mean-field does not double it."""
    engine = dispatcher()
    current = state(engine.model)
    prior = np.array([0.8, 0.2])
    without = engine.calculate_expected_free_energy(current)
    with_prior = engine.calculate_expected_free_energy(current, prior)
    assert with_prior == pytest.approx(without - np.log(prior), abs=1e-9)

    mean_field = dispatcher(method="mean_field")
    variational = dispatcher(method="variational")
    assert mean_field.dispatch_policy_inference(current.copy(), prior) == pytest.approx(
        variational.dispatch_policy_inference(current.copy(), prior), abs=1e-9
    )
    with pytest.raises(ValueError, match="goal_prior must have shape"):
        engine.calculate_expected_free_energy(current, np.array([0.5, 0.3, 0.2]))


def test_the_default_aggregation_is_the_bayesian_model_average() -> None:
    """Version 2.0.0 made ``marginal`` the default; ``min`` stays selectable."""
    current = state(model())
    default = dispatcher().calculate_expected_free_energy(current.copy())
    marginal = dispatcher(policy_aggregation="marginal").calculate_expected_free_energy(
        current.copy()
    )
    minimum = dispatcher(policy_aggregation="min").calculate_expected_free_energy(current.copy())
    assert default == pytest.approx(marginal, abs=1e-12)
    assert not np.allclose(default, minimum)


@pytest.mark.parametrize("method", ["variational", "mean_field", "sampling"])
@pytest.mark.parametrize("temperature", [0.25, 1.0, 4.0])
@pytest.mark.parametrize("goal_prior", [None, np.array([0.2, 0.8])])
def test_action_prior_weights_policy_inference_once_without_changing_public_energy(
    method: str, temperature: float, goal_prior: np.ndarray | None
) -> None:
    base = model()
    biased = DiscreteGenerativeModel(
        A=base.A,
        B=base.B,
        C=base.C,
        D=base.D,
        E=np.array([0.85, 0.15]),
    )
    engine = ActiveInferenceDispatcher(
        InferenceConfig(
            method=method,
            policy_type="discrete",
            temporal_horizon=1,
            learning_rate=1.0,
            precision_init=1.0,
            temperature=temperature,
            num_samples=4096,
            seed=0,
        ),
        biased,
    )
    current = state(biased)
    energies = np.array(
        [
            biased.evaluate_policy(current.beliefs, (action,), engine.config.discount_factor)
            for action in range(2)
        ]
    )
    prior = biased.E if goal_prior is None else goal_prior
    weights = prior * np.exp(-(energies - energies.min()) / temperature)
    expected = weights / weights.sum()

    assert engine.calculate_expected_free_energy(current) == pytest.approx(energies, abs=1e-12)
    assert engine.calculate_expected_free_energy(current, prior) == pytest.approx(
        energies - temperature * np.log(prior), abs=1e-12
    )
    actual = engine.dispatch_policy_inference(current, goal_prior)
    tolerance = 0.025 if method == "sampling" else 1e-10
    assert actual == pytest.approx(expected, abs=tolerance)


@pytest.mark.parametrize(
    ("likelihood", "prior", "observation", "expected"),
    [
        (
            [[0.6, 0.0, 0.3], [0.4, 1.0, 0.7]],
            [0.25, 0.25, 0.5],
            0,
            [0.5, 0.0, 0.5],
        ),
        (
            [[0.6, 0.5, 0.3], [0.4, 0.5, 0.7]],
            [0.0, 0.5, 0.5],
            0,
            [0.0, 0.625, 0.375],
        ),
        (np.eye(3), [0.2, 0.3, 0.5], 2, [0.0, 0.0, 1.0]),
        (np.eye(3), [1.0, 0.0, 0.0], 2, [1.0, 0.0, 0.0]),
    ],
    ids=["likelihood-zero", "prior-zero", "singleton", "impossible-observation"],
)
def test_sampling_beliefs_preserve_exact_posterior_support(
    likelihood: list[list[float]] | np.ndarray,
    prior: list[float],
    observation: int,
    expected: list[float],
) -> None:
    generative = DiscreteGenerativeModel(
        A=np.asarray(likelihood),
        B=np.eye(3)[:, :, np.newaxis],
        C=np.zeros(len(likelihood)),
        D=np.array(prior),
        E=np.ones(1),
    )
    engine = ActiveInferenceDispatcher(
        InferenceConfig(
            method="sampling",
            policy_type="discrete",
            temporal_horizon=1,
            learning_rate=1.0,
            precision_init=1.0,
            num_samples=512,
            seed=0,
        ),
        generative,
    )
    current = state(generative)
    updated = engine.dispatch_belief_update(observation, current)
    expected_vector = np.array(expected)

    assert np.all(updated[expected_vector == 0.0] == 0.0)
    assert updated == pytest.approx(expected_vector, abs=0.01)
    assert updated.sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_array_equal(current.beliefs, prior)
    if np.count_nonzero(expected_vector) == 1:
        np.testing.assert_array_equal(updated, expected_vector)


@pytest.mark.parametrize("method", ["variational", "mean_field", "sampling"])
def test_zero_prior_excludes_even_the_best_action(method: str) -> None:
    base = model()
    biased = DiscreteGenerativeModel(base.A, base.B, base.C, base.D, np.array([1.0, 0.0]))
    engine = ActiveInferenceDispatcher(
        InferenceConfig(method, "discrete", 1, 1.0, 1.0, temperature=1e-6),
        biased,
    )
    current = state(biased)
    costs = engine.calculate_expected_free_energy(current)
    assert costs[0] > costs[1]
    assert np.isposinf(engine.calculate_expected_free_energy(current, biased.E)[1])
    np.testing.assert_array_equal(engine.dispatch_policy_inference(current), [1, 0])
    np.testing.assert_array_equal(
        engine.dispatch_policy_inference(current, np.array([0.0, 1.0])), [0, 1]
    )


@pytest.mark.parametrize("prior", [[0, 0], [-1, 2], [[0, 1]], [1, float("nan")]])
def test_goal_prior_rejects_invalid_mass_or_shape(prior: list) -> None:
    engine = dispatcher()
    with pytest.raises(ValueError, match="goal_prior"):
        engine.dispatch_policy_inference(state(engine.model), np.asarray(prior))


def test_cold_planner_preserves_prior_and_number_of_tied_continuations() -> None:
    # A prefix of three tied policies contains two starting with 0, one with 1.
    base = model()
    tied = DiscreteGenerativeModel(
        base.A, np.stack([np.eye(2)] * 2, axis=2), base.C, base.D, np.array([0.2, 0.8])
    )
    engine = ActiveInferenceDispatcher(
        InferenceConfig("variational", "discrete", 2, 1.0, 1.0, temperature=1e-320, policy_limit=3),
        tied,
    )
    with np.errstate(over="raise", invalid="raise"):
        assert engine.dispatch_policy_inference(state(tied)) == pytest.approx([1 / 3, 2 / 3])


@pytest.mark.parametrize("aggregation", ["min", "marginal"])
@pytest.mark.parametrize(("horizon", "discount"), [(2, 1.0), (3, 1e-200)])
def test_overflowing_policy_costs_cannot_poison_finite_alternatives(
    aggregation: str, horizon: int, discount: float
) -> None:
    # Only the all-zero policy has representable cost. Every action 1
    # incurs a preference gap of 2e308, even if its discount rounds to zero.
    generative = DiscreteGenerativeModel(
        A=np.eye(2),
        B=np.stack([[[1, 1], [0, 0]], [[0, 0], [1, 1]]], axis=2),
        C=np.array([1e308, -1e308]),
        D=np.ones(2),
        E=np.ones(2),
    )
    engine = ActiveInferenceDispatcher(
        InferenceConfig(
            "variational",
            "discrete",
            horizon,
            1.0,
            1.0,
            discount_factor=discount,
            policy_aggregation=aggregation,
        ),
        generative,
    )
    current = state(generative)
    with np.errstate(over="raise", invalid="raise"):
        last_bad = (0,) * (horizon - 1) + (1,)
        assert generative.evaluate_policy(current.beliefs, last_bad, discount) == np.inf
        np.testing.assert_array_equal(engine.calculate_expected_free_energy(current), [0, np.inf])
        np.testing.assert_array_equal(engine.dispatch_policy_inference(current), [1, 0])
        # Excluding action 0 must not allow the dispatcher to sample it anyway.
        with pytest.raises(ValueError, match="finite.*cost"):
            engine.dispatch_policy_inference(current, goal_prior=np.array([0, 1]))


def test_discount_power_can_underflow_while_its_weighted_term_is_representable() -> None:
    model = DiscreteGenerativeModel(
        A=np.eye(2),
        B=np.stack([[[1, 1], [0, 0]], [[0, 0], [1, 1]]], axis=2),
        C=np.array([0.0, -1e300]),
        D=np.ones(2),
        E=np.ones(2),
    )
    # First two steps cost zero. The last contributes 1e300 * (1e-200)^2.
    assert model.evaluate_policy(model.D, (0, 0, 1), 1e-200) == pytest.approx(
        1e-100, rel=1e-12, abs=0.0
    )
    with pytest.raises(ValueError, match="Action out of range"):
        model.evaluate_policy(model.D, (0, 0, 1, 9), 1e-200)


def test_unreachable_first_action_fails_before_evaluating_any_policy() -> None:
    engine = dispatcher(temporal_horizon=4, policy_limit=8)
    current = state(engine.model)
    current.beliefs = np.zeros(2)
    # Evaluating even one policy would fail on these beliefs.
    with pytest.raises(ValueError, match="policy_limit=8 is too low"):
        engine.calculate_expected_free_energy(current)


def test_mean_field_preserves_posterior_support() -> None:
    base = model()
    exact = DiscreteGenerativeModel(np.eye(2), base.B, base.C, base.D, base.E)
    engine = ActiveInferenceDispatcher(
        InferenceConfig("mean_field", "discrete", 1, 0.25, 1.0), exact
    )
    np.testing.assert_array_equal(engine.dispatch_belief_update(0, state(exact)), [1, 0])


@pytest.mark.parametrize(
    "name, bad",
    [
        ("temporal_horizon", 2.5),
        ("num_samples", 2.5),
        ("policy_limit", True),
        ("seed", -1),
        ("seed", 1.5),
        ("seed", True),
        ("learning_rate", True),
        ("precision_init", None),
        ("temperature", "0.5"),
        ("exploration_weight", False),
    ],
)
def test_config_rejects_invalid_scalars_before_dispatch(name: str, bad: object) -> None:
    with pytest.raises(ValueError, match=name):
        dispatcher(**{name: bad})


def test_large_temperature_cancels_uniform_prior_against_equal_continuations():
    tied = DiscreteGenerativeModel(
        np.ones((1, 1)), np.ones((1, 1, 4)), np.zeros(1), np.ones(1), np.full(4, 0.25)
    )
    engine = ActiveInferenceDispatcher(
        InferenceConfig("variational", "discrete", 2, 1.0, 1.0, temperature=1.5e308), tied
    )
    current = ModelState(tied.D, tied.E, 1.0, 0.0, 0.0)
    np.testing.assert_array_equal(
        engine.calculate_expected_free_energy(current, tied.E), np.zeros(4)
    )
