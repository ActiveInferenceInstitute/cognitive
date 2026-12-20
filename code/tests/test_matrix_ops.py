"""
Tests for matrix operations.
"""

import numpy as np
import pytest
from cognitive.models.matrices.matrix_ops import MatrixInitializer, MatrixLoader, MatrixOps


class TestMatrixOps:
    """Test matrix operation utilities."""

    def test_normalize_columns(self, sample_matrix_2d):
        """Test column normalization."""
        normalized = MatrixOps.normalize_columns(sample_matrix_2d)
        # Check each column sums to 1
        assert np.allclose(normalized.sum(axis=0), 1.0)
        # Check non-negativity preserved
        assert np.all(normalized >= 0)

    def test_normalize_rows(self, sample_matrix_2d):
        """Test row normalization."""
        normalized = MatrixOps.normalize_rows(sample_matrix_2d)
        # Check each row sums to 1
        assert np.allclose(normalized.sum(axis=1), 1.0)
        # Check non-negativity preserved
        assert np.all(normalized >= 0)

    def test_ensure_probability_distribution(self):
        """Test probability distribution enforcement."""
        # Test with negative values
        matrix = np.array([[-1, 0.5], [2, 0.5]])
        prob_dist = MatrixOps.ensure_probability_distribution(matrix)
        assert np.all(prob_dist >= 0)
        assert np.allclose(prob_dist.sum(axis=0), 1.0)

    def test_compute_entropy(self, sample_belief_vector):
        """Test entropy computation."""
        entropy = MatrixOps.compute_entropy(sample_belief_vector)
        # Entropy should be non-negative
        assert entropy >= 0
        # Test with deterministic distribution
        deterministic = np.array([1.0, 0.0, 0.0])
        assert MatrixOps.compute_entropy(deterministic) == 0

    def test_compute_kl_divergence(self):
        """Test KL divergence computation."""
        P = np.array([0.5, 0.5])
        Q = np.array([0.9, 0.1])
        kl = MatrixOps.compute_kl_divergence(P, Q)
        # KL divergence should be non-negative
        assert kl >= 0
        # KL divergence should be zero for identical distributions
        assert MatrixOps.compute_kl_divergence(P, P) == 0

    def test_softmax(self):
        """Test softmax computation."""
        x = np.array([1.0, 2.0, 3.0])
        probs = MatrixOps.softmax(x)
        # Check output is probability distribution
        assert np.allclose(probs.sum(), 1.0)
        assert np.all(probs >= 0)
        # Check ordering preserved
        assert np.all(np.diff(probs) > 0)


class TestMatrixLoader:
    """Test matrix loading utilities."""

    def test_load_spec(self, sample_markdown_spec):
        """Test loading matrix specification from markdown."""
        spec = MatrixLoader.load_spec(sample_markdown_spec)
        assert spec["type"] == "matrix_spec"
        assert spec["dimensions"]["rows"] == 3
        assert "sum(cols) == 1.0" in spec["shape_constraints"]

    def test_load_matrix(self, sample_matrix_data):
        """Test loading matrix data from file."""
        matrix = MatrixLoader.load_matrix(sample_matrix_data)
        assert matrix.shape == (3, 3)
        assert np.allclose(matrix.sum(axis=0), 1.0)

    def test_validate_matrix(self, sample_matrix_2d, sample_matrix_spec):
        """Test matrix validation against specification."""
        assert MatrixLoader.validate_matrix(sample_matrix_2d, sample_matrix_spec)

        # Wrong shape should fail
        invalid_shape = np.array([[1.1, -0.1], [0.2, 1.2]])
        assert not MatrixLoader.validate_matrix(invalid_shape, sample_matrix_spec)

        # Correct shape but a column violates the sum(cols) == 1.0 constraint
        invalid_stochastic = sample_matrix_2d.copy()
        invalid_stochastic[:, 0] = [0.9, 0.9, 0.9]
        assert invalid_stochastic.shape == (3, 3)
        assert not MatrixLoader.validate_matrix(invalid_stochastic, sample_matrix_spec)

        # Correct shape but a negative value violates all_values >= 0
        invalid_negative = sample_matrix_2d.copy()
        invalid_negative[0, 0] = -0.1
        assert not MatrixLoader.validate_matrix(invalid_negative, sample_matrix_spec)


class TestMatrixInitializer:
    """Test matrix initialization utilities."""

    def test_random_stochastic(self):
        """Test random stochastic matrix initialization."""
        shape = (3, 3)
        matrix = MatrixInitializer.random_stochastic(shape)
        # Check dimensions
        assert matrix.shape == shape
        # Check stochastic properties
        assert np.allclose(matrix.sum(axis=0), 1.0)
        assert np.all(matrix >= 0)

    def test_identity_based(self):
        """Test identity-based matrix initialization."""
        shape = (3, 3)
        strength = 0.9
        matrix = MatrixInitializer.identity_based(shape, strength)
        # Check dimensions
        assert matrix.shape == shape
        # Check diagonal dominance
        assert np.all(np.diag(matrix) > 0.5)
        # Check stochastic properties
        assert np.allclose(matrix.sum(axis=0), 1.0)
        assert np.all(matrix >= 0)

    def test_uniform(self):
        """Test uniform matrix initialization."""
        shape = (3, 3)
        matrix = MatrixInitializer.uniform(shape)
        # Check dimensions
        assert matrix.shape == shape
        # Check uniformity
        assert np.allclose(matrix, 1.0 / 9.0)
        # Check stochastic properties
        assert np.allclose(matrix.sum(), 1.0)
        assert np.all(matrix >= 0)


@pytest.mark.parametrize("shape,strength", [((2, 2), 0.9), ((3, 3), 0.8), ((4, 4), 0.7)])
def test_identity_based_parametrized(shape, strength):
    """Parametrized tests for identity-based initialization."""
    matrix = MatrixInitializer.identity_based(shape, strength)
    assert matrix.shape == shape
    assert np.all(np.diag(matrix) >= strength * 0.9)  # Allow for normalization effects
    assert np.allclose(matrix.sum(axis=0), 1.0)


@pytest.mark.parametrize(
    "distribution,expected_entropy",
    [
        (np.array([1.0, 0.0]), 0.0),  # Deterministic
        (np.array([0.5, 0.5]), np.log(2)),  # Maximum entropy for 2 states
    ],
)
def test_entropy_special_cases(distribution, expected_entropy):
    """Test entropy computation for special cases."""
    computed_entropy = MatrixOps.compute_entropy(distribution)
    assert np.allclose(computed_entropy, expected_entropy)


def test_softmax_stays_finite_for_extreme_temperatures():
    with np.errstate(all="raise"):
        cold = MatrixOps.softmax(np.array([[2.0, 1.0], [2.0, 2.0]]), temperature=1e-320)
        hot = MatrixOps.softmax(np.array([1e308, -1e308]), temperature=1e308)
    np.testing.assert_array_equal(cold, [[1.0, 0.0], [0.5, 0.5]])
    np.testing.assert_allclose(hot, np.exp([1, -1]) / np.exp([1, -1]).sum())


def test_matrix_spec_delimiters_must_be_lines(tmp_path):
    source = tmp_path / "model.md"
    source.write_text('---\nname: "A---B"\n---\nBody', encoding="utf-8")
    assert MatrixLoader.load_spec(source) == {"name": "A---B"}


def test_invalid_data_cannot_bypass_matrix_constraints(tmp_path):
    matrix = tmp_path / "bad.npy"
    np.save(matrix, np.array([[np.inf]]))
    with pytest.raises(ValueError, match="finite"):
        MatrixLoader.load_matrix(matrix)
    row_spec = {"shape_constraints": ["sum(rows) == 1.0"]}
    assert not MatrixLoader.validate_matrix(np.array([1.0]), row_spec)
    assert not MatrixLoader.validate_matrix(np.empty((0, 2)), row_spec)
    with pytest.raises(ValueError, match="Unsupported"):
        MatrixLoader.validate_matrix(np.array([np.nan]), {"shape_constraints": ["misspelled"]})


@pytest.mark.parametrize("shape", [(), (1.9, 1.9), (True, True)])
def test_initializers_require_nonempty_integral_shapes(shape):
    for init in (
        MatrixInitializer.random_stochastic,
        MatrixInitializer.identity_based,
        MatrixInitializer.uniform,
    ):
        with pytest.raises(ValueError, match="positive|integer"):
            init(shape)


def test_kl_divergence_preserves_rare_and_impossible_events():
    from cognitive import kl_divergence

    for divergence in (kl_divergence, MatrixOps.compute_kl_divergence):
        p = np.array([1.0, 0.0])
        assert divergence(p, p) == 0.0
        assert divergence(p, p[::-1]) == np.inf
        assert divergence(p, np.array([1e-300, 1.0])) == pytest.approx(-np.log(1e-300))
        with pytest.raises(ValueError, match="same shape"):
            divergence(p, p[None, :])
