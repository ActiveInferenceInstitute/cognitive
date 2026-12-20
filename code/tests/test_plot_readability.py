"""Rendering regressions for recorded episodes and scientific figure scales."""

from __future__ import annotations

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from cognitive.episodes import corridor_hierarchy, run_continuous_episode, run_hierarchical_episode
from cognitive.settings import Settings
from cognitive.simulation import example_model, run_episode
from cognitive.visualization.trajectory_plots import (
    plot_continuous_trajectory,
    plot_efe_components,
    plot_hierarchical_trajectory,
    plot_model,
    plot_sweep,
    plot_trajectory,
    save_figure,
)
from Things.Continuous_Generic import ContinuousActiveInference

pytestmark = pytest.mark.visualization


def _draw(fig):
    """Verify visible panel bounds with real font metrics and constrained layout."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        bounds = ax.get_tightbbox(renderer)
        assert 0 <= bounds.x0 < bounds.x1 <= fig.bbox.x1
        assert 0 <= bounds.y0 < bounds.y1 <= fig.bbox.y1
        if legend := ax.get_legend():
            assert legend.get_window_extent().y0 >= ax.get_window_extent().y1
            assert legend.get_window_extent().y1 < ax.title.get_window_extent().y0


def test_single_step_and_literal_labels_render_without_math_interpretation():
    # These are valid recording labels and invalid math expressions.
    labels = {
        "actions": [r"$\unknown$", "a long action label with a last word"],
        "observations": ["a long observation with a numeric suffix 00067", ""],
    }
    recording = run_episode(example_model(), Settings().inference_config(), 1, labels=labels)
    fig = plot_trajectory(recording)
    try:
        _draw(fig)
        belief, choice, energy, policy = fig.axes
        assert list(belief.get_xticks()) == [0, 1]
        assert list(choice.get_xticks()) == list(policy.get_xticks()) == [1]
        assert all(line.get_marker() != "None" for line in energy.lines)
        assert policy.get_yticklabels()[0].get_text() == labels["actions"][0]
        assert "00067" in choice.get_yticklabels()[0].get_text()
        assert belief.images[0].get_clim() == policy.images[0].get_clim() == (0, 1)
        assert policy.images[0].get_interpolation() == "nearest"
    finally:
        plt.close(fig)


def test_dense_categories_keep_chosen_and_preferred_ticks_without_subsampling_data():
    model = example_model()
    count = 18
    model = replace(model, B=np.repeat(model.B[:, :, :1], count, axis=2), E=np.ones(count))
    config = replace(Settings().inference_config(), temporal_horizon=1)
    recording = run_episode(model, config, 14)
    figures = [plot_trajectory(recording), plot_efe_components(recording)]
    try:
        for fig in figures:
            _draw(fig)
        _, choice, _, policy = figures[0].axes
        assert recording.preferred_observation in choice.get_yticks()
        assert len(choice.get_yticks()) <= 8
        assert policy.images[0].get_array().shape == (count, 14)
        bars = figures[1].axes[0]
        assert len(bars.patches) == 4 * count
        assert recording.actions[0] in bars.get_xticks()
        assert any(label.get_text().endswith("(chosen)") for label in bars.get_xticklabels())
    finally:
        for fig in figures:
            plt.close(fig)


def test_model_uses_shared_probability_limits_and_normalized_preferences():
    model = replace(example_model(), C=np.array([-8.0, 0.0]))
    fig = plot_model(model)
    try:
        _draw(fig)
        assert all(ax.images[0].get_clim() == (0, 1) for ax in fig.axes)
        assert np.allclose(fig.axes[-2].images[0].get_array()[:, 0], model.preferences)
        assert [item.get_text() for item in fig.axes[-2].texts] == ["<0.01", ">0.99"]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("dimensions, steps", [(1, 1), (5, 20)])
def test_continuous_panels_align_state_action_and_energy_samples(dimensions, steps):
    agent = ContinuousActiveInference(n_states=dimensions, n_obs=dimensions)
    t = run_continuous_episode(agent, steps, sensor_noise=0.01)
    fig = plot_continuous_trajectory(t)
    try:
        _draw(fig)
        states, actions, energy = fig.axes
        assert states.get_xlim() == actions.get_xlim() == energy.get_xlim()
        assert energy.get_xlim()[1] > t.time[-1]
        assert np.array_equal(states.lines[0].get_xdata(), t.time)
        assert np.array_equal(states.lines[1].get_ydata(), t.belief_means[:, 0, 0])
        assert np.array_equal(actions.lines[0].get_xdata(), t.time[1:])
        assert np.array_equal(energy.lines[0].get_ydata(), t.free_energy)
        if steps == 1:
            assert energy.lines[0].get_marker() == "o"
            assert actions.lines[0].get_marker() == "o"
    finally:
        plt.close(fig)


def test_hierarchy_goals_extend_to_the_last_partial_interval():
    config = Settings().inference_config()
    t = run_hierarchical_episode(corridor_hierarchy(), config, config, 7, decision_interval=3)
    fig = plot_hierarchical_trajectory(t)
    try:
        _draw(fig)
        beliefs, goals, world = fig.axes
        assert list(goals.lines[0].get_xdata()) == [0, 3, 6, 7]
        assert list(goals.lines[0].get_ydata()) == [*t.goals, t.goals[-1]]
        assert np.array_equal(beliefs.lines[0].get_ydata(), t.upper_beliefs[:, 0])
        assert list(world.lines[1].get_xdata()) == list(range(1, 8))
    finally:
        plt.close(fig)


def test_sweep_singleton_spread_and_invalid_input():
    row = {
        "parameter": "temperature",
        "value": 0.7,
        "belief_accuracy": 0.6,
        "belief_accuracy_std": 0.1,
    }
    fig = plot_sweep([row], ("belief_accuracy",))
    try:
        _draw(fig)
        assert list(fig.axes[0].get_xticks()) == [0.7]
        assert np.allclose(fig.axes[0].collections[0].get_segments()[0], [[0.7, 0.5], [0.7, 0.7]])
    finally:
        plt.close(fig)
    before = plt.get_fignums()
    with pytest.raises(ValueError, match="metrics"):
        plot_sweep([row], ())
    with pytest.raises(ValueError, match="one parameter"):
        plot_sweep([row, {**row, "parameter": "noise"}])
    with pytest.raises(ValueError, match="finite"):
        plot_sweep([{**row, "belief_accuracy_std": -1}], ("belief_accuracy",))
    assert plt.get_fignums() == before


@pytest.mark.parametrize("format_name", ["png", "svg", "pdf"])
def test_rendered_plots_repeat_with_no_global_style_change(tmp_path, format_name):
    original = plt.rcParams["svg.hashsalt"]
    paths = [
        save_figure(plot_model(example_model()), tmp_path / f"{i}.{format_name}", dpi=70)
        for i in range(2)
    ]
    assert paths[0].stat().st_size > 1024
    assert paths[0].read_bytes() == paths[1].read_bytes()
    assert plt.rcParams["svg.hashsalt"] == original


def test_long_run_keeps_all_steps_and_integer_endpoints():
    config = replace(Settings().inference_config(), temporal_horizon=1)
    trajectory = run_episode(example_model(), config, 241, seed=7)
    fig = plot_trajectory(trajectory)
    try:
        _draw(fig)
        belief, _, energy, policy = fig.axes
        assert belief.images[0].get_array().shape == (2, 242)
        assert np.array_equal(policy.images[0].get_array(), trajectory.policy_posteriors.T)
        assert np.array_equal(energy.lines[0].get_ydata(), trajectory.free_energy)
        for ax in fig.axes:
            ticks = ax.get_xticks()
            assert len(ticks) <= 10 and np.all(ticks == np.floor(ticks))
            assert ticks[0] == (0 if ax is belief else 1)
            assert ticks[-1] == 241
    finally:
        plt.close(fig)
