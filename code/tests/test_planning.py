"""Closed-form and enumerated oracles for deterministic planning explanations."""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError, replace
from itertools import islice, product

import numpy as np
import pytest
from cognitive.models.active_inference import (
    ActiveInferenceDispatcher,
    DiscreteGenerativeModel,
    InferenceConfig,
    ModelState,
)


def _state(model: DiscreteGenerativeModel) -> ModelState:
    return ModelState(model.D.copy(), model.E.copy(), 1.0, 0.0, 0.0)


def _tied(actions: int = 2) -> DiscreteGenerativeModel:
    return DiscreteGenerativeModel(
        np.ones((1, 1)), np.ones((1, 1, actions)), np.zeros(1), np.ones(1), np.ones(actions)
    )


def test_hot_aggregate_survives_an_overflowing_temperature_product() -> None:
    # Sixteen tied policies, each costing 7.5e307 nats per step. T*log(4)
    # overflows on its own but the aggregate cost fits in a double.
    model = replace(_tied(4), A=np.array([[1.0], [0.0]]), C=np.array([-7.5e307, 0.0]))
    cfg = InferenceConfig(
        "variational", "discrete", 2, 1.0, 1.0, temperature=1.5e308, discount_factor=1.0
    )
    dispatcher = ActiveInferenceDispatcher(cfg, model)
    state = _state(model)
    expected = 1.5e308 * (1 - math.log(4))
    with np.errstate(over="raise", invalid="raise"):
        costs = dispatcher.calculate_expected_free_energy(state)
        assert costs == pytest.approx(np.full(4, expected), rel=1e-14)
        assert dispatcher.calculate_expected_free_energy(state, model.E) == pytest.approx(
            np.full(4, 1.5e308)
        )
        report = dispatcher.explain_policy(state)
        assert report.probabilities == pytest.approx([0.25] * 4)
        assert [a.aggregated_cost for a in report.actions] == pytest.approx(costs)


@pytest.mark.parametrize("aggregation", ["min", "marginal"])
@pytest.mark.parametrize("limit", [5, 8, 9])
@pytest.mark.parametrize("temperature", [0.4, 3.0])
def test_explanation_matches_direct_enumeration(
    aggregation: str, limit: int, temperature: float
) -> None:
    # Independently propagate the predictive distribution, then evaluate
    # surprise minus information gain instead of the model's risk + ambiguity.
    model = DiscreteGenerativeModel(
        A=np.array([[0.93, 0.12], [0.07, 0.88]]),
        B=np.stack([[[0.9, 0.1], [0.1, 0.9]], [[0.2, 0.6], [0.8, 0.4]]], axis=2),
        C=np.array([0.0, 1.7]),
        D=np.array([0.8, 0.2]),
        E=np.array([0.3, 0.7]),
    )
    cfg = InferenceConfig(
        "variational",
        "discrete",
        3,
        1.0,
        1.0,
        temperature=temperature,
        discount_factor=0.8,
        exploration_weight=0.25,
        policy_limit=limit,
        policy_aggregation=aggregation,
    )
    state = _state(model)
    state.beliefs = np.array([0.4, 0.6])
    prior = np.array([3.0, 1.0])
    dispatcher = ActiveInferenceDispatcher(cfg, model)
    explanation = dispatcher.explain_policy(state, prior)
    assert explanation.horizon == 3
    assert explanation.policy_limit == limit
    assert explanation.evaluated_policies == min(limit, 8)
    assert explanation.truncated is (limit < 8)
    assert explanation.aggregation == aggregation
    assert explanation.temperature == temperature
    assert explanation.discount_factor == 0.8
    assert explanation.exploration_weight == 0.25
    preferences = np.exp(model.C) / np.exp(model.C).sum()
    costs = {}
    for policy in islice(product(range(2), repeat=3), limit):
        beliefs = state.beliefs
        total = 0.0
        for t, action in enumerate(policy):
            beliefs = model.B[:, :, action] @ beliefs
            obs = model.A @ beliefs
            info = np.sum(model.A * beliefs * np.log(model.A / obs[:, None]))
            total += (0.8**t) * (-obs @ np.log(preferences) - 1.25 * info)
        costs[policy] = total

    weights = []
    for first, item in enumerate(explanation.actions):
        group = {p: cost for p, cost in costs.items() if p[0] == first}
        expected_policy = min(group, key=group.__getitem__)
        assert item.action == first
        assert item.prior == prior[first] / prior.sum()
        assert item.continuation_count == len(group)
        assert item.best_policy == expected_policy
        assert item.minimum_cost == pytest.approx(group[expected_policy], abs=1e-13)
        mass = [math.exp(-cost / temperature) for cost in group.values()]
        weight = sum(mass) if aggregation == "marginal" else max(mass)
        assert item.aggregated_cost == pytest.approx(-temperature * math.log(weight), abs=1e-13)
        weights.append(weight * item.prior)
    assert explanation.probabilities == pytest.approx(np.array(weights) / sum(weights))
    np.testing.assert_array_equal(
        dispatcher.dispatch_policy_inference(state, prior), explanation.probabilities
    )
    np.testing.assert_array_equal(
        dispatcher.calculate_expected_free_energy(state),
        [a.aggregated_cost for a in explanation.actions],
    )


@pytest.mark.parametrize(
    ("aggregation", "expected"), [("min", [0.2, 0.8]), ("marginal", [1 / 3, 2 / 3])]
)
def test_cold_ties_keep_the_first_policy_and_count_the_lexicographic_prefix(
    aggregation: str, expected: list[float]
) -> None:
    model = replace(_tied(), E=np.array([1.0, 4.0]))
    cfg = InferenceConfig(
        "mean_field",
        "discrete",
        2,
        1.0,
        1.0,
        temperature=1e-320,
        policy_limit=3,
        policy_aggregation=aggregation,
    )
    planner = ActiveInferenceDispatcher(cfg, model)
    with np.errstate(all="raise"):
        result = planner.explain_policy(_state(model))
        assert result.truncated
        assert result.probabilities == pytest.approx(expected)
        assert result.probabilities == tuple(planner.dispatch_policy_inference(_state(model)))
    assert [a.continuation_count for a in result.actions] == [2, 1]
    assert [a.best_policy for a in result.actions] == [(0, 0), (1, 0)]
    assert [a.prior for a in result.actions] == [0.2, 0.8]


def test_explanation_is_immutable_does_not_sample_and_preserves_the_next_draw() -> None:
    from cognitive.models.active_inference import ActionExplanation, PolicyExplanation

    model = _tied()
    cfg = InferenceConfig("sampling", "discrete", 2, 1.0, 1.0, num_samples=7, seed=21)
    planner = ActiveInferenceDispatcher(cfg, model)
    control = ActiveInferenceDispatcher(cfg, model)
    state = _state(model)
    prior = np.array([2.0, 3.0])
    result = planner.explain_policy(state, prior)
    assert isinstance(result, PolicyExplanation)
    assert isinstance(result.actions[0], ActionExplanation)
    assert result == planner.explain_policy(state, prior)
    assert result.probabilities == pytest.approx((0.4, 0.6))
    np.testing.assert_array_equal(state.beliefs, model.D)
    np.testing.assert_array_equal(state.policies, model.E)
    np.testing.assert_array_equal(prior, [2.0, 3.0])
    assert planner._rng.bit_generator.state == control._rng.bit_generator.state
    actual = planner.dispatch_policy_inference(state, prior)
    np.testing.assert_array_equal(actual, control.dispatch_policy_inference(state, prior))
    assert tuple(actual) != result.probabilities  # 7 draws cannot represent 2/5.
    with pytest.raises(FrozenInstanceError):
        result.actions[0].probability = 0.9
    with pytest.raises(FrozenInstanceError):
        result.horizon = 5
    prior[0] = 0
    cfg.temperature = 2
    serialized = result.to_dict()
    assert json.loads(json.dumps(serialized, allow_nan=False)) == serialized
    serialized["actions"][0]["best_policy"][0] = 9
    assert result.temperature == 1.0 and result.actions[0].prior == 0.4
    assert result.actions[0].best_policy == (0, 0)


def test_zero_prior_keeps_the_unweighted_cost_and_policy_visible() -> None:
    model = _tied()
    planner = ActiveInferenceDispatcher(
        InferenceConfig("variational", "discrete", 1, 1.0, 1.0), model
    )
    info = planner.explain_policy(_state(model), np.array([0.0, 7.0]))
    first = info.actions[0]
    assert first.best_policy == (0,)
    assert first.continuation_count == 1
    assert first.aggregated_cost == first.minimum_cost == first.probability == first.prior == 0
    assert info.probabilities == (0.0, 1.0)


def test_infinite_group_is_distinct_from_an_excluded_action_and_round_trips_to_json() -> None:
    model = DiscreteGenerativeModel(
        A=np.eye(2),
        B=np.stack([[[1, 1], [0, 0]], [[0, 0], [1, 1]]], axis=2),
        C=np.array([1e308, -1e308]),
        D=np.ones(2),
        E=np.ones(2),
    )
    engine = ActiveInferenceDispatcher(
        InferenceConfig("variational", "discrete", 2, 1.0, 1.0), model
    )
    with np.errstate(over="raise", invalid="raise"):
        info = engine.explain_policy(_state(model))
        assert info.probabilities == (1.0, 0.0)
        assert info.actions[0].best_policy == (0, 0)
        assert info.actions[1].prior == 0.5
        assert info.actions[1].best_policy is None
        assert info.actions[1].minimum_cost == info.actions[1].aggregated_cost == math.inf
        assert info.actions[1].continuation_count == 2
        row = json.loads(json.dumps(info.to_dict(), allow_nan=False))["actions"][1]
        assert row["best_policy"] is None
        assert row["minimum_cost"] == row["aggregated_cost"] == "Infinity"
        with pytest.raises(ValueError, match="finite policy cost"):
            engine.explain_policy(_state(model), np.array([0, 1]))


def test_unrepresentable_aggregate_still_permits_normalized_probabilities() -> None:
    model = _tied(4)
    engine = ActiveInferenceDispatcher(
        InferenceConfig("variational", "discrete", 2, 1.0, 1.0, temperature=1.5e308), model
    )
    with np.errstate(over="raise", invalid="raise"):
        info = engine.explain_policy(_state(model))
    assert info.probabilities == (0.25,) * 4
    assert info.actions[0].aggregated_cost == -math.inf
    serialized = json.loads(json.dumps(info.to_dict(), allow_nan=False))
    assert serialized["actions"][0]["aggregated_cost"] == "-Infinity"


def test_only_action_has_one_continuation_even_when_the_limit_is_one() -> None:
    model = _tied(1)
    engine = ActiveInferenceDispatcher(
        InferenceConfig("variational", "discrete", 4, 1.0, 1.0, policy_limit=1), model
    )
    report = engine.explain_policy(_state(model))
    assert not report.truncated and report.evaluated_policies == 1
    assert report.probabilities == (1.0,)
    assert report.actions[0].best_policy == (0, 0, 0, 0)


@pytest.mark.parametrize("prior", [[0, 0], [1, -1], [0.5], [1, math.nan], [math.inf, 0]])
def test_explanation_checks_the_prior_before_enumeration(prior: list[float]) -> None:
    model = _tied()
    engine = ActiveInferenceDispatcher(
        InferenceConfig("variational", "discrete", 99999999, 1.0, 1.0, policy_limit=2), model
    )
    with pytest.raises(ValueError, match="goal_prior"):
        engine.explain_policy(_state(model), np.array(prior))
    with pytest.raises(ValueError, match="policy_limit=2 is too low"):
        engine.explain_policy(_state(model))


def test_normalization_cannot_silently_remove_a_supported_action() -> None:
    model = _tied()
    config = InferenceConfig("variational", "discrete", 1, 1.0, 1.0)
    dispatcher = ActiveInferenceDispatcher(config, model)
    with np.errstate(all="raise"), pytest.raises(ValueError, match="loses positive mass"):
        dispatcher.explain_policy(_state(model), np.array([1e308, 1e-300]))
