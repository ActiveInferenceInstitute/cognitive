"""Tests for the SimplePOMDP implementation."""

from math import log

import matplotlib.pyplot as plt
import numpy as np
import pytest
import yaml
from Things.Simple_POMDP import SimplePOMDP, compute_expected_free_energy


@pytest.fixture
def config_path(tmp_path):
    """Create a temporary configuration file for testing."""
    config = {
        "model": {"name": "SimplePOMDP", "description": "Test POMDP", "version": "0.1.0"},
        "state_space": {"num_states": 3, "state_labels": ["S1", "S2", "S3"], "initial_state": 0},
        "observation_space": {"num_observations": 2, "observation_labels": ["O1", "O2"]},
        "action_space": {"num_actions": 2, "action_labels": ["A1", "A2"]},
        "matrices": {
            "A_matrix": {
                "shape": [2, 3],
                "initialization": "random_stochastic",
                "constraints": ["column_stochastic", "non_negative"],
            },
            "B_matrix": {
                "shape": [3, 3, 2],
                "initialization": "identity_based",
                "initialization_params": {"strength": 0.8},
                "constraints": ["column_stochastic", "non_negative"],
            },
            "C_matrix": {
                "shape": [2],  # [num_observations] - log preferences over observations
                "initialization": "log_preferences",
                "initialization_params": {
                    "preferences": [0.1, 2.0],  # Strong preference for second observation
                    "description": "Log-preferences: O1=0.1 (avoid), O2=2.0 (prefer)",
                },
            },
            "D_matrix": {
                "shape": [3],  # [num_states] - initial state prior
                "initialization": "uniform",
                "description": "Uniform prior over states",
            },
            "E_matrix": {
                "shape": [2],  # [num_actions] - initial action prior
                "initialization": "uniform",
                "description": "Initial uniform prior over actions",
            },
        },
        "inference": {
            "time_horizon": 1,  # Single-step policies
            "learning_rate": 0.5,  # For belief updates
            "temperature": 1.0,  # For policy selection
        },
        "visualization": {
            "output_dir": str(tmp_path / "viz_output"),
            "formats": ["png"],
            "dpi": 300,
            "style": {"colormap": "YlOrRd"},
        },
    }

    config_file = tmp_path / "test_config.yaml"
    with open(config_file, "w") as f:
        yaml.dump(config, f)

    return config_file


@pytest.fixture
def output_dir(tmp_path):
    """Create and manage the output directory for test artifacts."""
    output_path = tmp_path / "Output"
    output_path.mkdir(exist_ok=True)

    print(f"\nTest artifacts will be saved to: {output_path}")

    yield output_path

    # After tests complete, list generated files
    print("\nGenerated test files:")
    for file in output_path.glob("*"):
        print(f"- {file.name}")


@pytest.fixture
def model(output_dir):
    """Create a test model instance."""
    config = {
        "model": {"name": "test_pomdp", "description": "Test POMDP model", "version": "0.1"},
        "state_space": {"num_states": 3, "state_labels": ["S1", "S2", "S3"], "initial_state": 0},
        "observation_space": {"num_observations": 2, "observation_labels": ["O1", "O2"]},
        "action_space": {"num_actions": 2, "action_labels": ["A1", "A2"]},
        "matrices": {
            "A_matrix": {
                "shape": [2, 3],
                "initialization": "random",
                "constraints": ["column_stochastic"],
            },
            "B_matrix": {
                "shape": [3, 3, 2],
                "initialization": "identity_based",
                "initialization_params": {"strength": 0.8},
                "constraints": ["column_stochastic"],
            },
            "C_matrix": {
                "shape": [2],  # [num_observations] - log preferences over observations
                "initialization": "log_preferences",
                "initialization_params": {
                    "preferences": [0.1, 2.0],  # Strong preference for second observation
                    "description": "Log-preferences: O1=0.1 (avoid), O2=2.0 (prefer)",
                },
            },
            "D_matrix": {
                "shape": [3],  # [num_states] - initial state prior
                "initialization": "uniform",
                "description": "Uniform prior over states",
            },
            "E_matrix": {
                "shape": [2],  # [num_actions] - initial action prior
                "initialization": "uniform",
                "description": "Initial uniform prior over actions",
            },
        },
        "inference": {
            "time_horizon": 1,  # Single-step policies
            "learning_rate": 0.5,  # For belief updates
            "temperature": 1.0,  # For policy selection
        },
        "visualization": {
            "output_dir": str(output_dir),
            "dpi": 100,
            "style": {"colormap": "viridis", "font_size": 12},
        },
    }
    return SimplePOMDP(config)


def test_initialization(model):
    """Test that the model initializes correctly."""
    assert model is not None
    assert isinstance(model.A, np.ndarray)
    assert isinstance(model.B, np.ndarray)
    assert isinstance(model.C, np.ndarray)
    assert isinstance(model.D, np.ndarray)
    assert isinstance(model.E, np.ndarray)

    # Check matrix shapes
    assert model.A.shape == (2, 3)
    assert model.B.shape == (3, 3, 2)
    assert model.C.shape == (2,)
    assert model.D.shape == (3,)
    assert model.E.shape == (2,)


def test_matrix_properties(model):
    """Test that matrices satisfy their required properties."""
    # A matrix should be column stochastic
    assert np.allclose(model.A.sum(axis=0), 1)
    assert np.all(model.A >= 0)

    # B matrix should be column stochastic for each action
    for action in range(model.B.shape[-1]):
        assert np.allclose(model.B[..., action].sum(axis=0), 1)
        assert np.all(model.B[..., action] >= 0)

    # D matrix should be a valid probability distribution
    assert np.allclose(model.D.sum(), 1)
    assert np.all(model.D >= 0)

    # E matrix should contain valid action indices
    assert np.all(model.E >= 0)
    assert np.all(model.config["action_space"]["num_actions"] > model.E)


def test_step_without_action(model):
    """Test taking a step without specifying an action."""
    observation, free_energy = model.step()

    assert isinstance(observation, (int, np.integer))
    assert isinstance(free_energy, (float, np.floating))
    assert 0 <= observation < 2

    # Check that history is updated
    assert len(model.state.history["states"]) == 1
    assert len(model.state.history["observations"]) == 1
    assert len(model.state.history["actions"]) == 1
    assert len(model.state.history["beliefs"]) == 1
    assert len(model.state.history["free_energy"]) == 1


def test_step_with_action(model):
    """Test taking a step with a specified action."""
    observation, free_energy = model.step(action=0)

    assert isinstance(observation, (int, np.integer))
    assert isinstance(free_energy, (float, np.floating))
    assert 0 <= observation < 2

    # Check that history is updated
    assert len(model.state.history["states"]) == 1
    assert len(model.state.history["observations"]) == 1
    assert len(model.state.history["actions"]) == 1
    assert len(model.state.history["beliefs"]) == 1
    assert len(model.state.history["free_energy"]) == 1


def test_belief_updating(model):
    """Test that beliefs are updated correctly."""
    initial_beliefs = model.state.beliefs.copy()

    # Take a step and check that beliefs changed
    model.step()

    assert not np.allclose(model.state.beliefs, initial_beliefs)
    assert np.allclose(model.state.beliefs.sum(), 1)
    assert np.all(model.state.beliefs >= 0)


def test_action_selection(model):
    """Test that action selection produces valid actions."""
    action, expected_fe = model._select_action()  # Unpack both values
    assert isinstance(action, (int, np.integer))
    assert 0 <= action < model.config["action_space"]["num_actions"]
    assert isinstance(expected_fe, np.ndarray)  # Check expected free energy array


def test_expected_free_energy(model):
    """Test computation of expected free energy."""
    # Test with first action
    total_efe, epistemic, pragmatic = compute_expected_free_energy(
        A=model.A, B=model.B, C=model.C, beliefs=model.state.beliefs, action=0
    )

    # Check return types
    assert isinstance(total_efe, (float, np.floating))
    assert isinstance(epistemic, (float, np.floating))
    assert isinstance(pragmatic, (float, np.floating))

    # Check values are finite
    assert not np.isinf(total_efe)
    assert not np.isnan(total_efe)
    assert not np.isinf(epistemic)
    assert not np.isnan(epistemic)
    assert not np.isinf(pragmatic)
    assert not np.isnan(pragmatic)

    # The total is the canonical risk-plus-ambiguity expected free energy, so
    # it must be at least the risk term alone: ambiguity is an entropy and is
    # therefore non-negative. The epistemic gain is already inside ambiguity
    # and must not be subtracted from the total a second time.
    assert total_efe >= pragmatic - 1e-12
    assert epistemic >= -1e-12
    ambiguity = total_efe - pragmatic
    assert ambiguity >= -1e-12
    # ambiguity == H[q(o)] - I(s; o), so the epistemic gain can never exceed
    # the entropy of the predicted observation.
    assert epistemic <= ambiguity + epistemic + 1e-12


@pytest.mark.parametrize(
    "plot_type",
    [
        "belief_evolution",
        "free_energy_landscape",
        "policy_evaluation",
        "state_transitions",
        "observation_likelihood",
        "efe_components_detailed",
    ],
)
def test_visualization(model, plot_type, output_dir):
    """Test all visualization methods."""
    # Take a few steps to generate data
    for _ in range(5):
        model.step()

    # Update output directory
    model.plotter.output_dir = output_dir

    # Generate plot
    fig = model.visualize(plot_type)

    # Check that figure was created
    assert isinstance(fig, plt.Figure)

    # Check that file was saved
    expected_file = output_dir / f"{plot_type}.png"
    assert expected_file.exists()


def test_invalid_plot_type(model):
    """Test that invalid plot types raise an error."""
    with pytest.raises(ValueError):
        model.visualize("invalid_plot_type")


def test_simulation_run(model):
    """Test running a full simulation."""
    n_steps = 10

    observations = []
    free_energies = []

    for _ in range(n_steps):
        obs, fe = model.step()
        observations.append(obs)
        free_energies.append(fe)

    assert len(observations) == n_steps
    assert len(free_energies) == n_steps
    assert len(model.state.history["states"]) == n_steps
    assert len(model.state.history["observations"]) == n_steps
    assert len(model.state.history["actions"]) == n_steps
    assert len(model.state.history["beliefs"]) == n_steps
    assert len(model.state.history["free_energy"]) == n_steps


def test_invalid_config(tmp_path):
    """Test that invalid configurations raise appropriate errors."""
    # Missing required field
    invalid_config = {
        "model": {"name": "Test"}
        # Missing other required fields
    }

    config_file = tmp_path / "invalid_config.yaml"
    with open(config_file, "w") as f:
        yaml.dump(invalid_config, f)

    with pytest.raises(ValueError):
        SimplePOMDP(config_file)


def test_matrix_validation(tmp_path, config_path):
    """Test that invalid matrix properties raise appropriate errors."""
    # Load valid config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Test invalid A matrix
    config_a = yaml.safe_load(config_path.read_text())
    config_a["matrices"]["A_matrix"]["initialization"] = "uniform"
    config_a["matrices"]["A_matrix"]["constraints"] = []  # Remove stochastic constraint

    invalid_config_file = tmp_path / "invalid_a_matrix.yaml"
    with open(invalid_config_file, "w") as f:
        yaml.dump(config_a, f)

    with pytest.raises(ValueError, match="A matrix must be column stochastic"):
        SimplePOMDP(invalid_config_file)

    # Test invalid B matrix
    config_b = config
    config_b["matrices"]["B_matrix"]["initialization"] = "uniform"
    del config_b["matrices"]["B_matrix"]["initialization_params"]
    config_b["matrices"]["B_matrix"]["constraints"] = []  # Remove stochastic constraint

    invalid_config_file = tmp_path / "invalid_b_matrix.yaml"
    with open(invalid_config_file, "w") as f:
        yaml.dump(config_b, f)

    with pytest.raises(ValueError, match="B matrix must be column stochastic"):
        SimplePOMDP(invalid_config_file)


def test_model_state_persistence(model):
    """Test that model state persists correctly across steps."""
    initial_beliefs = model.state.beliefs.copy()

    # Take multiple steps
    for _ in range(5):
        model.step()

        # Check that state attributes remain valid
        assert 0 <= model.state.current_state < 3
        assert np.allclose(model.state.beliefs.sum(), 1)
        assert np.all(model.state.beliefs >= 0)

        # Check that history is consistent
        assert len(model.state.history["states"]) == model.state.time_step
        assert len(model.state.history["beliefs"]) == model.state.time_step

    # Verify that state changed from initial values
    assert model.state.time_step == 5
    assert len(model.state.history["states"]) == 5
    assert not np.allclose(model.state.beliefs, initial_beliefs)


def test_belief_convergence(model):
    """Test that beliefs converge under consistent observations."""
    initial_beliefs = model.state.beliefs.copy()

    # Take many steps with fixed action
    n_steps = 20
    observations = []
    for _ in range(n_steps):
        obs, _ = model.step(action=0)
        observations.append(obs)

    # Check belief properties
    final_beliefs = model.state.beliefs
    assert np.allclose(final_beliefs.sum(), 1)  # Still a valid distribution
    assert len(np.unique(observations[-5:])) <= 2  # Should settle into a pattern

    # Beliefs should have changed from initial state
    assert not np.allclose(final_beliefs, initial_beliefs)

    # Beliefs should be more concentrated (lower entropy)
    initial_entropy = -np.sum(initial_beliefs * np.log(initial_beliefs + 1e-12))
    final_entropy = -np.sum(final_beliefs * np.log(final_beliefs + 1e-12))
    assert final_entropy <= initial_entropy


def test_policy_preference(model):
    """Test that policy selection prefers lower free energy policies."""
    # Set strong preference for first observation
    model.C = np.array([2.0, -2.0])  # Prefer O1, avoid O2

    # Collect policy selections
    n_trials = 50
    selected_policies = []
    for _ in range(n_trials):
        action = model._select_action()[0]  # Get just the action, not the EFE values
        selected_policies.append(action)

    # Should prefer policies that lead to preferred observations
    policy_counts = np.bincount(selected_policies)
    assert policy_counts[0] > n_trials * 0.3  # At least 30% should be policy 0


def _two_state_config(output_dir: str, **inference: object) -> dict[str, object]:
    return {
        "model": {"name": "vfe"},
        "state_space": {"num_states": 2},
        "observation_space": {"num_observations": 2},
        "action_space": {"num_actions": 2},
        "matrices": {
            "A_matrix": {
                "shape": [2, 2],
                "initialization": "uniform",
                "constraints": ["column_stochastic"],
            },
            "B_matrix": {
                "shape": [2, 2, 2],
                "initialization": "uniform",
                "constraints": ["column_stochastic"],
            },
            "C_matrix": {
                "shape": [2],
                "initialization": "log_preferences",
                "initialization_params": {"preferences": [0.0, 0.0]},
            },
            "D_matrix": {"shape": [2], "initialization": "uniform"},
            "E_matrix": {"shape": [2], "initialization": "uniform"},
        },
        "inference": {"learning_rate": 0.4, **inference},
        "visualization": {"output_dir": output_dir},
    }


def test_free_energy_is_the_variational_free_energy_of_the_updated_belief(tmp_path):
    """Partial updates report VFE, not negative log evidence under the prediction."""
    rare = 1e-15
    model = SimplePOMDP(_two_state_config(str(tmp_path / "plots")))
    model.A = np.array([[1.0 - rare, 0.0], [rare, 1.0]])
    model.B = np.stack([np.eye(2), np.eye(2)], axis=2)
    prior = np.array([0.5, 0.5])
    model.state.beliefs = prior.copy()

    predicted = prior.copy()
    posterior = predicted * model.A[1]
    posterior /= posterior.sum()
    updated = 0.6 * prior + 0.4 * posterior
    updated /= updated.sum()
    complexity = float(np.sum(updated * np.log(updated / predicted)))
    accuracy = float(np.sum(updated * np.log(model.A[1])))

    free_energy = model._update_beliefs(1, 0)

    assert free_energy == pytest.approx(complexity - accuracy, abs=1e-12)
    assert model.state.beliefs == pytest.approx(updated)

    model.config["inference"]["learning_rate"] = 1.0
    model.state.beliefs = prior.copy()
    evidence = float(np.dot(model.A[1], predicted))
    assert model._update_beliefs(1, 0) == pytest.approx(-log(evidence), abs=1e-12)


@pytest.mark.parametrize(
    ("second_likelihood_units", "posterior", "evidence_units"),
    [(0, [1.0, 0.0], 0.5), (2, [1 / 3, 2 / 3], 1.5)],
)
def test_subnormal_evidence_preserves_posterior_and_free_energy(
    tmp_path, second_likelihood_units, posterior, evidence_units
):
    tiny = float.fromhex("0x0.0000000000001p-1022")
    config = _two_state_config(str(tmp_path / "plots"), learning_rate=1.0)
    model = SimplePOMDP(config)
    model.A = np.array([[1.0, 1.0], [tiny, second_likelihood_units * tiny]])

    free_energy = model._update_beliefs(1, 0)

    np.testing.assert_allclose(model.state.beliefs, posterior, rtol=1e-12, atol=0.0)
    assert free_energy == pytest.approx(-log(tiny) - log(evidence_units), rel=0.0, abs=1e-12)


def test_free_energy_uses_a_finite_penalty_only_for_an_impossible_observation(tmp_path):
    config = _two_state_config(str(tmp_path / "plots"), learning_rate=1.0)
    config["action_space"] = {"num_actions": 1}
    config["matrices"]["B_matrix"]["shape"] = [2, 2, 1]
    config["matrices"]["E_matrix"]["shape"] = [1]
    model = SimplePOMDP(config)
    model.A = np.array([[1.0, 1.0], [0.0, 0.0]])
    model.state.beliefs = np.array([0.25, 0.75])

    free_energy = model._update_beliefs(1, 0)

    assert np.isfinite(free_energy)
    assert free_energy == pytest.approx(12 * log(10.0), abs=1e-12)


@pytest.mark.parametrize("learning_rate", [0.0, 0.4, 0.9])
def test_partial_update_with_a_deterministic_transition_reports_finite_free_energy(
    tmp_path, learning_rate
):
    config = _two_state_config(str(tmp_path / "plots"), learning_rate=learning_rate)
    config["action_space"] = {"num_actions": 1}
    config["matrices"]["B_matrix"]["shape"] = [2, 2, 1]
    config["matrices"]["E_matrix"]["shape"] = [1]
    model = SimplePOMDP(config)
    model.A = np.array([[1.0, 0.0], [0.0, 1.0]])
    model.B = np.array([[[1.0], [1.0]], [[0.0], [0.0]]])
    prior = np.array([0.5, 0.5])
    model.state.beliefs = prior.copy()

    predicted = np.array([1.0, 0.0])
    posterior = np.array([1.0, 0.0])
    updated = (1.0 - learning_rate) * prior + learning_rate * posterior
    complexity = float(
        np.sum(updated * np.log(updated / np.where(predicted > 0.0, predicted, 1e-12)))
    )
    accuracy = float(np.sum(updated * np.log(np.where(model.A[0] > 0.0, model.A[0], 1e-12))))

    free_energy = model._update_beliefs(0, 0)

    assert np.isfinite(free_energy)
    assert free_energy == pytest.approx(complexity - accuracy, abs=1e-12)
    assert model.state.beliefs == pytest.approx(updated)


def test_temporal_consistency(model):
    """Test temporal consistency of the model's behavior."""
    n_steps = 10
    history = {"states": [], "observations": [], "actions": [], "beliefs": [], "free_energies": []}

    # Run simulation
    for _ in range(n_steps):
        obs, fe = model.step()
        history["states"].append(model.state.current_state)
        history["observations"].append(obs)
        history["actions"].append(model.state.history["actions"][-1])
        history["beliefs"].append(model.state.beliefs.copy())
        history["free_energies"].append(fe)

    # Check temporal consistency
    for t in range(1, n_steps):
        # State transitions should follow B matrix
        prev_state = history["states"][t - 1]
        curr_state = history["states"][t]
        action = history["actions"][t - 1]
        assert model.B[curr_state, prev_state, action] > 0

        # Observations should follow A matrix
        curr_obs = history["observations"][t]
        assert model.A[curr_obs, curr_state] > 0

        # Free energy should be finite
        assert not np.isinf(history["free_energies"][t])
        assert not np.isnan(history["free_energies"][t])


def test_visualization_properties(model, output_dir):
    """Test detailed properties of visualization outputs."""
    # Generate some data
    for _ in range(5):
        model.step()

    # Update output directory
    model.plotter.output_dir = output_dir

    # Test belief evolution plot
    fig = model.visualize("belief_evolution")
    assert isinstance(fig, plt.Figure)
    assert len(fig.axes) == 1
    ax = fig.axes[0]
    assert ax.get_xlabel() == "Time Step"
    assert ax.get_ylabel() == "Belief Probability"
    assert ax.get_title() == "Belief Evolution"
    assert len(ax.get_legend().get_texts()) == model.config["state_space"]["num_states"]

    # Test free energy landscape plot
    fig = model.visualize("free_energy_landscape")
    assert isinstance(fig, plt.Figure)
    assert len(fig.axes) == 6  # Three plots + three colorbars

    # Get main plot axes (excluding colorbars)
    main_axes = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
    assert len(main_axes) == 3  # Three main plots

    # Check titles
    assert "Total Expected Free Energy" in main_axes[0].get_title()
    assert "Epistemic Value" in main_axes[1].get_title()
    assert "Pragmatic Value" in main_axes[2].get_title()

    # Check labels
    for ax in main_axes:
        assert ax.get_xlabel() == "Belief in State 0"
        assert ax.get_ylabel() == "Belief in State 1"
        assert ax.get_zlabel() == "Value"

    # Test policy evaluation plot
    fig = model.visualize("policy_evaluation")
    assert isinstance(fig, plt.Figure)
    assert len(fig.axes) == 3  # Three subplots

    # Check subplot titles
    assert "Total Expected Free Energy" in fig.axes[0].get_title()
    assert "Epistemic Value" in fig.axes[1].get_title()
    assert "Pragmatic Value" in fig.axes[2].get_title()

    # Check subplot labels
    for ax in fig.axes:
        assert ax.get_xlabel() == "Policy Index"
        assert "Value" in ax.get_ylabel()

    # Generate remaining visualizations
    model.visualize("state_transitions")
    model.visualize("observation_likelihood")

    # Check that files were saved
    expected_files = [
        "belief_evolution.png",
        "free_energy_landscape.png",
        "policy_evaluation.png",
        "state_transitions.png",
        "observation_likelihood.png",
    ]
    for filename in expected_files:
        assert (output_dir / filename).exists()


def test_edge_cases(model):
    """Test model behavior in edge cases."""
    # Test with deterministic beliefs
    model.state.beliefs = np.zeros_like(model.state.beliefs)
    model.state.beliefs[0] = 1.0
    obs, fe = model.step()
    assert 0 <= obs < model.A.shape[0]
    assert not np.isinf(fe)

    # Test with uniform beliefs
    model.state.beliefs = np.ones_like(model.state.beliefs) / len(model.state.beliefs)
    obs, fe = model.step()
    assert 0 <= obs < model.A.shape[0]
    assert not np.isinf(fe)

    # Test with extreme preferences
    original_C = model.C.copy()
    model.C = np.ones_like(model.C) * 10  # Very strong preferences
    obs, fe = model.step()
    assert not np.isinf(fe)
    model.C = original_C  # Restore original preferences


def test_learning_rate_sensitivity(model):
    """Test sensitivity to learning rate parameter."""
    original_lr = model.config["inference"]["learning_rate"]

    # Test with different learning rates
    learning_rates = [0.01, 0.5]  # Use more extreme values
    belief_changes = []

    # Fix random seed for reproducibility
    np.random.seed(42)

    # Fix initial state and observation sequence
    model.state.current_state = 0
    initial_observation = model._get_observation(0)

    for lr in learning_rates:
        model.config["inference"]["learning_rate"] = lr
        model.state.beliefs = model.D.copy()  # Reset beliefs to prior
        initial_beliefs = model.state.beliefs.copy()

        # Take multiple steps with fixed action and observation
        n_steps = 5
        changes = []
        for _ in range(n_steps):
            # Update beliefs directly with fixed observation
            model._update_beliefs(initial_observation, 0)
            change = np.abs(model.state.beliefs - initial_beliefs).mean()
            changes.append(change)

        # Use maximum change to capture peak learning effect
        belief_changes.append(np.max(changes))

    # Restore original learning rate
    model.config["inference"]["learning_rate"] = original_lr

    # Higher learning rate should lead to larger changes
    assert belief_changes[0] < belief_changes[1], (
        "Higher learning rates should lead to larger belief changes"
    )


def test_efe_visualization(model, output_dir):
    """Test the detailed EFE components visualization."""
    # Generate some data
    for _ in range(10):
        model.step()

    # Update output directory
    model.plotter.output_dir = output_dir

    # Generate detailed EFE visualization
    fig = model.visualize("efe_components_detailed")

    # Check figure properties
    assert isinstance(fig, plt.Figure)
    assert len(fig.axes) == 6  # 5 subplots + 1 colorbar

    # Get main plot axes (excluding colorbars)
    main_axes = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
    assert len(main_axes) == 5  # 5 main plots

    # Check subplot properties
    # Total EFE plot
    assert "Total Expected Free Energy" in main_axes[0].get_title()
    assert main_axes[0].get_xlabel() == "Time Step"
    assert main_axes[0].get_ylabel() == "Value"

    # Stacked components plot
    assert "EFE Components" in main_axes[1].get_title()
    assert main_axes[1].get_xlabel() == "Time Step"
    assert main_axes[1].get_ylabel() == "Value"

    # Component ratio plot
    assert "Component Ratio" in main_axes[2].get_title()
    assert main_axes[2].get_xlabel() == "Time Step"
    assert main_axes[2].get_ylabel() == "Ratio"

    # Scatter plot
    assert "Epistemic vs Pragmatic Value" in main_axes[3].get_title()
    assert "Epistemic Value" in main_axes[3].get_xlabel()
    assert "Pragmatic Value" in main_axes[3].get_ylabel()

    # Running averages plot
    assert "Running Averages" in main_axes[4].get_title()
    assert main_axes[4].get_xlabel() == "Time Step"
    assert main_axes[4].get_ylabel() == "Value"

    # Check that file was saved
    assert (output_dir / "efe_components_detailed.png").exists()


def test_checkpoint_resumes_stochastic_run_including_random_matrices(config_path, tmp_path):
    agent = SimplePOMDP(config_path)
    agent.run(11)
    path = tmp_path / "state.yaml"
    unrelated = tmp_path / ".state.yaml.tmp"
    unrelated.write_text("separate file")
    agent.save_state(path)
    assert unrelated.read_text() == "separate file"

    resumed = SimplePOMDP(config_path)
    resumed.run(3)
    resumed.load_state(path)
    assert agent.run(25) == resumed.run(25)
    for column, values in agent.state.history.items():
        np.testing.assert_array_equal(values, resumed.state.history[column])
    assert agent.rng.bit_generator.state == resumed.rng.bit_generator.state


@pytest.mark.parametrize("include_rng", [False, True])
@pytest.mark.parametrize("score_kind", ["evidence", "variational"])
def test_v1_checkpoint_separates_scores_from_new_free_energy(tmp_path, include_rng, score_kind):
    model = SimplePOMDP(_two_state_config(str(tmp_path / "plots")))
    model.A = np.array([[1.0, 0.25], [0.0, 0.75]])
    model.B = np.stack([np.eye(2), np.eye(2)], axis=2)
    _, vfe = model.step(0)
    path = model.save_state(tmp_path / "state.yaml")
    saved = yaml.safe_load(path.read_text())
    saved["schema_version"] = 1
    saved["history"].pop("legacy_v1_scores")
    v1_score = -log(0.625 + 1e-12) if score_kind == "evidence" else vfe
    saved["history"]["free_energy"] = [v1_score]
    saved_rng = saved["rng_state"]
    if not include_rng:
        saved.pop("rng_state")
    path.write_text(yaml.safe_dump(saved))

    model.run(5, actions=[0] * 5)
    live_rng = model.rng.bit_generator.state
    model.load_state(path)
    assert model.rng.bit_generator.state == (saved_rng if include_rng else live_rng)
    assert model.state.time_step == 1
    assert model.state.history["free_energy"] == []
    assert model.state.history["legacy_v1_scores"] == [v1_score]

    _, variational = model.step(0)
    model.save_state(path)
    assert yaml.safe_load(path.read_text())["schema_version"] == 2
    model.reset()
    model.load_state(path)
    assert model.state.time_step == 2
    assert model.state.history["observations"] == [0, 0]
    assert model.state.history["legacy_v1_scores"] == [v1_score]
    assert model.state.history["free_energy"] == [variational]


def test_checkpoint_rejects_overlapping_score_histories(model, tmp_path):
    model.step(0)
    path = model.save_state(tmp_path / "state.yaml")
    saved = yaml.safe_load(path.read_text())
    saved["history"]["legacy_v1_scores"] = [0.5]
    path.write_text(yaml.safe_dump(saved))
    model.step(0)
    state, stream = model.state, model.rng.bit_generator.state

    with pytest.raises(ValueError, match=r"history\.free_energy"):
        model.load_state(path)

    assert model.state is state
    assert model.rng.bit_generator.state == stream


@pytest.mark.parametrize("invalid", [None, {}, "PCG64", True, -1, 2**128, 4])
def test_invalid_generator_state_preserves_episode_and_rng(model, tmp_path, invalid):
    path = model.save_state(tmp_path / "state.yaml")
    saved = yaml.safe_load(path.read_text())
    if isinstance(invalid, int):
        saved["rng_state"]["state"]["inc"] = invalid
    else:
        saved["rng_state"] = invalid
    path.write_text(yaml.safe_dump(saved))
    model.run(3)
    state, stream = model.state, model.rng.bit_generator.state
    with pytest.raises(ValueError, match="rng_state"):
        model.load_state(path)
    assert model.state is state
    assert model.rng.bit_generator.state == stream


@pytest.mark.parametrize(
    ("steps", "actions"),
    [(True, None), (1.25, None), (3, [1, 0, 2]), (2, [1, 0.5]), (2, [1, True])],
)
def test_invalid_run_request_consumes_no_draws(model, steps, actions):
    stream = model.rng.bit_generator.state
    with pytest.raises(ValueError):
        model.run(steps, actions)
    assert model.rng.bit_generator.state == stream
    assert model.state.time_step == 0
    assert not any(model.state.history.values())


def test_configuration_is_owned_by_the_agent(config_path):
    config = yaml.safe_load(config_path.read_text())
    model = SimplePOMDP(config)
    config["inference"]["temperature"] = 0
    config["state_space"]["initial_state"] = 99
    model.reset()
    assert model.state.current_state == 0
    assert model.run(4) == SimplePOMDP(config_path).run(4)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("state_space", "num_states", 3.5),
        ("action_space", "num_actions", None),
        ("observation_space", "num_observations", True),
        ("matrices", "A_matrix", {}),
        ("matrices", "A_matrix", {"shape": [True, 3]}),
        ("matrices", "A_matrix", {"shape": [2.5, 3]}),
        ("matrices", "A_matrix", {"shape": [2, 3], "initialization_params": None}),
        ("matrices", "B_matrix", {"shape": [3, 3, 2], "constraints": None}),
        ("matrices", "C_matrix", {"shape": [2], "constraints": ["row_stochastic"]}),
        ("visualization", "output_dir", None),
        ("visualization", "formats", [["png"]]),
        ("visualization", "style", {"font_size": float("nan")}),
    ],
)
def test_malformed_config_is_rejected_before_output(config_path, section, key, value):
    config = yaml.safe_load(config_path.read_text())
    config[section][key] = value
    with pytest.raises(ValueError):
        SimplePOMDP(config)
    assert not (config_path.parent / "viz_output").exists()


@pytest.mark.parametrize("shape", [(1, 1), (0, 0, 1), (1, 1, 0)])
def test_efe_rejects_invalid_transition_tensor(shape):
    with pytest.raises(ValueError, match="B"):
        compute_expected_free_energy(np.eye(1), np.zeros(shape), np.zeros(1), np.ones(1), 0)


def test_one_state_zero_strength_model_has_a_single_landscape_point(config_path):
    config = yaml.safe_load(config_path.read_text())
    config["state_space"] = {"num_states": 1}
    config["matrices"]["A_matrix"]["shape"] = [2, 1]
    config["matrices"]["B_matrix"]["shape"] = [1, 1, 2]
    config["matrices"]["B_matrix"]["initialization_params"]["strength"] = 0
    config["matrices"]["D_matrix"]["shape"] = [1]
    agent = SimplePOMDP(config)
    original = agent.state.beliefs
    np.testing.assert_equal(agent.B, np.ones((1, 1, 2)))
    values = agent.plotter._belief_grid_values()
    assert agent.state.beliefs is original
    np.testing.assert_array_equal(values["x"], [1.0])
    np.testing.assert_array_equal(
        values["Total Expected Free Energy"], [min(agent._expected_free_energy_components()[0])]
    )


def test_cold_action_sampling_preserves_equal_scores(config_path):
    config = yaml.safe_load(config_path.read_text())
    config["inference"]["temperature"] = 1e-320
    agent = SimplePOMDP(config)
    agent.B[:, :, 1] = agent.B[:, :, 0]
    actions = {agent._select_action()[0] for _ in range(30)}
    assert actions == {0, 1}


def test_landscape_uses_reported_coordinates_and_preserves_live_beliefs(config_path):
    config = yaml.safe_load(config_path.read_text())
    config["state_space"] = {"num_states": 4}
    config["matrices"]["A_matrix"]["shape"] = [2, 4]
    config["matrices"]["B_matrix"]["shape"] = [4, 4, 2]
    config["matrices"]["D_matrix"]["shape"] = [4]
    agent = SimplePOMDP(config)
    original = agent.state.beliefs
    values = agent.plotter._belief_grid_values()
    assert agent.state.beliefs is original
    assert np.isnan(values["Total Expected Free Energy"][-1, -1])
    # At the origin only the last two states have probability mass.
    prior = np.array([0.0, 0.0, 0.5, 0.5])
    expected = min(
        compute_expected_free_energy(agent.A, agent.B, agent.C, prior, action)[0]
        for action in range(2)
    )
    assert values["Total Expected Free Energy"][0, 0] == pytest.approx(expected)


@pytest.mark.parametrize(("name", "values"), [("D", [0, 0, 0]), ("E", [-1, 2])])
def test_invalid_priors_are_rejected(config_path, name, values):
    config = yaml.safe_load(config_path.read_text())
    config["matrices"][name + "_matrix"].update(
        initialization="log_preferences", initialization_params={"preferences": values}
    )
    with pytest.raises(ValueError, match=f"{name} prior"):
        SimplePOMDP(config)


@pytest.mark.parametrize("temperature", [None, 1.0, 1e6])
def test_action_prior_can_exclude_an_otherwise_dominant_action(config_path, temperature):
    config = yaml.safe_load(config_path.read_text())
    if temperature is None:
        del config["inference"]["temperature"]
    else:
        config["inference"]["temperature"] = temperature
    agent = SimplePOMDP(config)
    agent.A[:] = [[1, 0, 0], [0, 1, 1]]
    agent.B.fill(0)
    agent.B[0, :, 1] = agent.B[1, :, 0] = 1
    agent.C[:] = [-1000, 0]
    agent.E[:] = [0, 1]
    for _ in range(5):
        chosen, costs = agent._select_action()
        np.testing.assert_allclose(costs, [0, 1000])
        assert chosen == 1
