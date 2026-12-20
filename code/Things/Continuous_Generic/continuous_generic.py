"""Validated continuous-time active inference primitives.

The implementation uses a finite generalized-coordinate approximation.  The
zeroth coordinate is the latent state, higher coordinates are its successive
derivatives, and the configured dynamics matrix describes the expected
derivative at every order.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np

EPS = 1e-12


def _scalar(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number")
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc


def _finite_array(value: np.ndarray | list[float], *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain at least one finite value")
    return array


@dataclass
class ContinuousState:
    """Mutable state of a continuous agent."""

    belief_means: np.ndarray
    belief_precisions: np.ndarray
    time: float = 0.0

    def copy(self) -> ContinuousState:
        return ContinuousState(self.belief_means.copy(), self.belief_precisions.copy(), self.time)


class ContinuousActiveInference:
    """Perform precision-weighted generalized-coordinate updates.

    Parameters are intentionally explicit so a run can be reproduced from a
    configuration file.  ``observation_matrix`` maps latent states to
    observations and ``dynamics_matrix`` maps each generalized coordinate to
    its expected derivative.  Rectangular observation matrices are supported.

    ``alpha`` is the gradient-descent step size and ``dynamics_weight`` is the
    weight of the dynamic (generalized-coordinate) term in the free energy.
    ``step`` applies exact gradient descent on the free energy that
    ``_compute_free_energy`` reports, so a finite-difference gradient of that
    function reproduces the applied update; the regression test
    ``test_step_follows_free_energy_gradient`` pins the identity for
    non-identity dynamics matrices.

    When ``precision_learning_rate`` is positive the observation precision
    tracks the inverse squared residual, which is unbounded in both directions:
    a zero residual asks for ``1 / EPS`` and a large one for nearly zero. A
    single step at ``1e12`` multiplies the gradient by ``dt * alpha * 1e12`` and
    throws the beliefs far from the data, after which the huge residual drives
    the precision to zero and freezes the update. The learned target is
    therefore clipped to ``[precision_min, precision_max]``, and the initial
    ``observation_precision`` must lie inside that interval when learning is
    on. The sensory update is stable only while ``dt * alpha * precision_max``
    stays below 2, so lower ``precision_max`` when raising ``dt`` or ``alpha``.
    """

    def __init__(
        self,
        n_states: int = 2,
        n_obs: int = 2,
        n_orders: int = 3,
        dt: float = 0.01,
        alpha: float = 0.1,
        observation_matrix: np.ndarray | list[list[float]] | None = None,
        dynamics_matrix: np.ndarray | list[list[float]] | None = None,
        observation_precision: float | np.ndarray = 1.0,
        state_precision: float | np.ndarray = 1.0,
        precision_learning_rate: float = 0.0,
        dynamics_weight: float = 1.0,
        seed: int | None = 0,
        precision_min: float = 1e-3,
        precision_max: float = 1e3,
    ) -> None:
        self.n_states = self._positive_int(n_states, "n_states")
        self.n_obs = self._positive_int(n_obs, "n_obs")
        self.n_orders = self._positive_int(n_orders, "n_orders")
        dt = _scalar(dt, "dt")
        alpha = _scalar(alpha, "alpha")
        precision_learning_rate = _scalar(precision_learning_rate, "precision_learning_rate")
        dynamics_weight = _scalar(dynamics_weight, "dynamics_weight")
        precision_min = _scalar(precision_min, "precision_min")
        precision_max = _scalar(precision_max, "precision_max")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if not 0.0 <= precision_learning_rate <= 1.0:
            raise ValueError("precision_learning_rate must be in [0, 1]")
        if not np.isfinite(dynamics_weight) or dynamics_weight < 0:
            raise ValueError("dynamics_weight must be finite and non-negative")
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("seed must be a non-negative integer or None")
        if not (np.isfinite(precision_min) and np.isfinite(precision_max)):
            raise ValueError("precision_min and precision_max must be finite")
        if not 0.0 < precision_min < precision_max:
            raise ValueError("precision bounds must satisfy 0 < precision_min < precision_max")
        self.precision_min = precision_min
        self.precision_max = precision_max
        self.dt = dt
        self.alpha = alpha
        self.dynamics_weight = dynamics_weight
        self.precision_learning_rate = precision_learning_rate
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.observation_matrix = self._validate_matrix(
            observation_matrix
            if observation_matrix is not None
            else np.eye(self.n_obs, self.n_states),
            (self.n_obs, self.n_states),
            "observation_matrix",
        )
        self.dynamics_matrix = self._validate_matrix(
            dynamics_matrix if dynamics_matrix is not None else np.eye(self.n_states),
            (self.n_states, self.n_states),
            "dynamics_matrix",
        )
        self.observation_precision = self._precision_vector(
            observation_precision, self.n_obs, "observation_precision"
        )
        if self.precision_learning_rate > 0 and (
            np.any(self.observation_precision < self.precision_min)
            or np.any(self.observation_precision > self.precision_max)
        ):
            raise ValueError(
                "observation_precision must lie in [precision_min, precision_max] "
                "when precision_learning_rate is positive"
            )
        self._initial_observation_precision = self.observation_precision.copy()
        state_precision_vector = self._precision_vector(
            state_precision, self.n_states, "state_precision"
        )
        self._initial_state_precision = np.repeat(
            state_precision_vector[:, None], self.n_orders, axis=1
        )
        self.state = ContinuousState(
            belief_means=np.zeros((self.n_states, self.n_orders), dtype=float),
            belief_precisions=self._initial_state_precision.copy(),
        )

    @staticmethod
    def _positive_int(value: int, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
        return int(value)

    @staticmethod
    def _validate_matrix(
        value: np.ndarray | list[list[float]], shape: tuple[int, int], name: str
    ) -> np.ndarray:
        matrix = _finite_array(value, name=name)
        if matrix.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {matrix.shape}")
        return matrix.copy()

    @staticmethod
    def _precision_vector(value: float | np.ndarray, size: int, name: str) -> np.ndarray:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a positive scalar or shape {(size,)}")
        array = np.asarray(value, dtype=float)
        if array.ndim == 0:
            array = np.full(size, float(array))
        if array.shape != (size,) or not np.all(np.isfinite(array)) or np.any(array <= 0):
            raise ValueError(f"{name} must be a positive scalar or shape {(size,)}")
        return array.copy()

    def reset(self, belief_means: np.ndarray | None = None) -> None:
        """Reset time, beliefs and both precisions, optionally supplying initial means."""
        if belief_means is None:
            means = np.zeros((self.n_states, self.n_orders), dtype=float)
        else:
            means = _finite_array(belief_means, name="belief_means")
            if means.shape != (self.n_states, self.n_orders):
                raise ValueError(f"belief_means must have shape {(self.n_states, self.n_orders)}")
            means = means.copy()
        self.state = ContinuousState(means, self._initial_state_precision.copy())
        self.observation_precision = self._initial_observation_precision.copy()

    def _sensory_mapping(self, belief_means: np.ndarray) -> np.ndarray:
        means = _finite_array(belief_means, name="belief_means")
        if means.shape != (self.n_states, self.n_orders):
            raise ValueError(f"belief_means must have shape {(self.n_states, self.n_orders)}")
        return self.observation_matrix @ means[:, 0]

    def _compute_free_energy(
        self,
        observation: np.ndarray,
        belief_means: np.ndarray,
        *,
        observation_precision: np.ndarray | None = None,
    ) -> float:
        obs = _finite_array(observation, name="observation").reshape(-1)
        if obs.shape != (self.n_obs,):
            raise ValueError(f"observation must have shape {(self.n_obs,)}")
        means = _finite_array(belief_means, name="belief_means")
        prediction_error = obs - self._sensory_mapping(means)
        precision = (
            self.observation_precision if observation_precision is None else observation_precision
        )
        sensory_energy = 0.5 * float(np.sum(precision * prediction_error**2))
        dynamic_energy = 0.0
        for order in range(self.n_orders - 1):
            error = means[:, order + 1] - self.dynamics_matrix @ means[:, order]
            dynamic_energy += 0.5 * float(np.sum(self.state.belief_precisions[:, order] * error**2))
        return sensory_energy + self.dynamics_weight * dynamic_energy

    def step(self, observation: np.ndarray) -> tuple[np.ndarray, float]:
        """Update beliefs from one observation and return action and free energy."""
        # Evaluate all candidate values before committing any of them. A finite
        # observation can still overflow when squaring its prediction error.
        try:
            with np.errstate(over="raise", invalid="raise"):
                return self._step(observation)
        except (FloatingPointError, OverflowError) as exc:
            raise ValueError("Continuous update produced a non-finite value") from exc

    def _step(self, observation: np.ndarray) -> tuple[np.ndarray, float]:
        obs = _finite_array(observation, name="observation").reshape(-1)
        if obs.shape != (self.n_obs,):
            raise ValueError(f"observation must have shape {(self.n_obs,)}")
        means = self.state.belief_means
        prediction_error = obs - self._sensory_mapping(means)
        sensory_gradient = self.observation_matrix.T @ (
            self.observation_precision * prediction_error
        )

        # updates is -dF/dmu for the free energy defined in _compute_free_energy,
        # scaled by the step size alpha. The dynamic term contributes
        # +f' D^T Pi e to the coordinate it predicts from and -f' Pi e to the
        # coordinate it predicts; omitting the D^T Jacobian factor is only
        # correct when dynamics_matrix is the identity.
        updates = np.zeros_like(means)
        updates[:, 0] = sensory_gradient
        for order in range(self.n_orders - 1):
            dynamic_error = means[:, order + 1] - self.dynamics_matrix @ means[:, order]
            weighted = self.dynamics_weight * self.state.belief_precisions[:, order] * dynamic_error
            updates[:, order] += self.dynamics_matrix.T @ weighted
            updates[:, order + 1] -= weighted
        means = means + self.dt * self.alpha * updates

        precision = self.observation_precision
        if self.precision_learning_rate:
            residual = np.abs(prediction_error)
            observed_precision = 1.0 / np.maximum(residual**2, EPS)
            target = np.full(
                self.n_obs,
                np.clip(observed_precision.mean(), self.precision_min, self.precision_max),
            )
            precision = np.clip(
                (1.0 - self.precision_learning_rate) * self.observation_precision
                + self.precision_learning_rate * target,
                self.precision_min,
                self.precision_max,
            )
        free_energy = self._compute_free_energy(obs, means, observation_precision=precision)
        action = self.observation_matrix.T @ (precision * prediction_error)
        time = self.state.time + self.dt
        if not np.isfinite(time) or not np.isfinite(free_energy) or not np.all(np.isfinite(action)):
            raise ValueError("Continuous update produced a non-finite value")
        self.state.belief_means[:] = means
        self.observation_precision = precision
        self.state.time = time
        return np.asarray(action, dtype=float), float(free_energy)
