"""Numerical and lifecycle checks for the generalized-coordinate agent."""

import numpy as np
import pytest
from Things.Continuous_Generic import ContinuousActiveInference


def test_more_observations_than_states_use_the_rectangular_mapping():
    agent = ContinuousActiveInference(n_states=2, n_obs=3, n_orders=1, dt=0.5, alpha=1.0)
    action, energy = agent.step(np.array([2.0, 4.0, -6.0]))
    np.testing.assert_array_equal(agent.observation_matrix, np.eye(3, 2))
    np.testing.assert_array_equal(action, [2.0, 4.0])
    np.testing.assert_array_equal(agent.state.belief_means[:, 0], [1.0, 2.0])
    assert energy == pytest.approx(0.5 * (1 + 4 + 36))


def test_reset_restores_the_initial_precision_for_replay():
    agent = ContinuousActiveInference(
        precision_learning_rate=0.7, observation_precision=np.array([3.0, 5.0])
    )
    obs = np.array([0.5, 0.2])
    action, energy = agent.step(obs)
    expected = agent.state.copy()
    agent.reset()
    np.testing.assert_array_equal(agent.observation_precision, [3.0, 5.0])
    replay_action, replay_energy = agent.step(obs)
    np.testing.assert_array_equal(agent.state.belief_means, expected.belief_means)
    np.testing.assert_array_equal(replay_action, action)
    assert replay_energy == energy


def test_positive_state_precision_is_preserved_across_steps():
    agent = ContinuousActiveInference(n_states=1, n_obs=1, n_orders=2, state_precision=1e-15)
    agent.step(np.ones(1))
    np.testing.assert_array_equal(agent.state.belief_precisions, [[1e-15, 1e-15]])


@pytest.mark.parametrize("obs", [1e200, 1e308])
def test_nonfinite_update_leaves_all_continuous_state_unchanged(obs):
    agent = ContinuousActiveInference(observation_precision=4.0, precision_learning_rate=0.5)
    agent.step(np.array([0.25, 0.5]))
    before = agent.state.copy()
    precision = agent.observation_precision.copy()
    with pytest.raises(ValueError):
        agent.step(np.array([obs, 1.0]))
    np.testing.assert_array_equal(agent.observation_precision, precision)
    np.testing.assert_array_equal(agent.state.belief_means, before.belief_means)
    np.testing.assert_array_equal(agent.state.belief_precisions, before.belief_precisions)
    assert agent.state.time == before.time


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("n_obs", True),
        ("seed", False),
        ("dt", True),
        ("alpha", "0.5"),
        ("precision_learning_rate", None),
        ("precision_max", 10**400),
        ("dynamics_weight", [0.5]),
        ("observation_precision", True),
    ],
)
def test_continuous_scalar_parameters_require_numbers(name, value):
    with pytest.raises(ValueError, match=name):
        ContinuousActiveInference(**{name: value})
