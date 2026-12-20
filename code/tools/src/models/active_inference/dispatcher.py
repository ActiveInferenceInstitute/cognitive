"""Validated inference dispatch for discrete Active Inference models."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import yaml

from ...utils.matrix_utils import as_integer, normalize_mass, softmax
from .base import ModelState
from .generative_model import DiscreteGenerativeModel


class InferenceMethod(StrEnum):
    """Implemented belief and policy inference methods."""

    VARIATIONAL = "variational"
    SAMPLING = "sampling"
    MEAN_FIELD = "mean_field"


class PolicyType(StrEnum):
    """Policy representation supported by the discrete dispatcher."""

    DISCRETE = "discrete"


class PolicyAggregation(StrEnum):
    """How the energies of policies sharing a first action are combined.

    ``MARGINAL`` (the default) is the Bayesian model average used in the
    standard formulation, ``P(a) proportional to sum over policies starting
    with a of exp(-G(policy) / temperature)``. An action reachable by many
    adequate policies is preferred over one reachable by a single excellent
    policy.

    ``MIN`` scores each first action by its best continuation, which is an
    optimistic planning assumption: the action is judged as if the agent will
    follow the most favourable policy available after it.
    """

    MIN = "min"
    MARGINAL = "marginal"


@dataclass
class InferenceConfig:
    """Validated configuration for inference dispatch."""

    method: InferenceMethod
    policy_type: PolicyType
    temporal_horizon: int
    learning_rate: float
    precision_init: float
    num_samples: int = 256
    temperature: float = 1.0
    discount_factor: float = 0.95
    # Additional weight on expected information gain, subtracted from the
    # canonical expected free energy of every policy step. 0.0 is the canonical objective.
    exploration_weight: float = 0.0
    # If policy_limit truncates enumeration below one policy per first action,
    # dispatch_policy_inference raises instead of silently zeroing that action.
    policy_limit: int = 4096
    policy_aggregation: PolicyAggregation = PolicyAggregation.MARGINAL
    seed: int | None = 0

    def __post_init__(self) -> None:
        self.method = InferenceMethod(self.method)
        self.policy_type = PolicyType(self.policy_type)
        self.policy_aggregation = PolicyAggregation(self.policy_aggregation)
        if self.policy_type is not PolicyType.DISCRETE:
            raise ValueError("Only discrete policies are implemented by this dispatcher")
        self.temporal_horizon = as_integer(self.temporal_horizon, "temporal_horizon")
        self.num_samples = as_integer(self.num_samples, "num_samples")
        self.policy_limit = as_integer(self.policy_limit, "policy_limit")
        if self.seed is not None:
            self.seed = as_integer(self.seed, "seed")
            if self.seed < 0:
                raise ValueError("seed must be a non-negative integer or None")
        for name in (
            "learning_rate",
            "precision_init",
            "temperature",
            "discount_factor",
            "exploration_weight",
        ):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (float, int, np.integer, np.floating)
            ):
                raise ValueError(f"{name} must be a number")
            setattr(self, name, float(value))
        if self.temporal_horizon < 1:
            raise ValueError("temporal_horizon must be at least one")
        if not 0.0 < self.learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if self.precision_init <= 0 or not np.isfinite(self.precision_init):
            raise ValueError("precision_init must be finite and positive")
        if self.num_samples < 2:
            raise ValueError("num_samples must be at least two")
        if self.temperature <= 0 or not np.isfinite(self.temperature):
            raise ValueError("temperature must be finite and positive")
        if not 0.0 < self.discount_factor <= 1.0:
            raise ValueError("discount_factor must be in (0, 1]")
        if not 0.0 <= self.exploration_weight <= 1.0 or not np.isfinite(self.exploration_weight):
            raise ValueError("exploration_weight must be in [0, 1]")
        if self.policy_limit < 1:
            raise ValueError("policy_limit must be positive")


class ActiveInferenceDispatcher:
    """Dispatch validated inference methods over one discrete generative model."""

    def __init__(
        self,
        config: InferenceConfig,
        model: DiscreteGenerativeModel,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config
        self.model = model
        self._rng = rng or np.random.default_rng(config.seed)

    def dispatch_belief_update(
        self,
        observation: int | np.ndarray,
        current_state: ModelState,
    ) -> np.ndarray:
        """Return a finite, normalized posterior without mutating ``current_state``."""
        update_fn = {
            InferenceMethod.VARIATIONAL: self._variational_belief_update,
            InferenceMethod.SAMPLING: self._sampling_belief_update,
            InferenceMethod.MEAN_FIELD: self._mean_field_belief_update,
        }[self.config.method]
        beliefs = update_fn(observation, current_state)
        return self._normalize(beliefs, self.model.num_states)

    def dispatch_policy_inference(
        self,
        state: ModelState,
        goal_prior: np.ndarray | None = None,
    ) -> np.ndarray:
        """Infer first-action probabilities using ``goal_prior`` or, by default, ``E``.

        A policy with infinite cost has zero weight. At least one action
        with positive prior must admit a finite-cost policy.
        """
        update_fn = {
            InferenceMethod.VARIATIONAL: self._variational_policy_inference,
            InferenceMethod.SAMPLING: self._sampling_policy_inference,
            InferenceMethod.MEAN_FIELD: self._variational_policy_inference,
        }[self.config.method]
        policies = update_fn(state, goal_prior)
        return self._normalize(policies, self.model.num_actions)

    def _variational_belief_update(
        self, observation: int | np.ndarray, state: ModelState
    ) -> np.ndarray:
        posterior = self.model.posterior(observation, state.beliefs)
        return self._blend(state.beliefs, posterior)

    def _mean_field_belief_update(
        self, observation: int | np.ndarray, state: ModelState
    ) -> np.ndarray:
        posterior = self.model.posterior(observation, state.beliefs)
        if not np.isfinite(state.precision) or state.precision <= 0:
            raise ValueError("precision must be finite and positive")
        support = posterior > 0
        log_q = np.log(self._normalize(state.beliefs, self.model.num_states)[support])
        log_ratio = np.log(posterior[support]) - log_q
        # A constant logit shift keeps even very high precision from producing +inf.
        with np.errstate(over="ignore"):
            logits = log_q + self.config.learning_rate * state.precision * (
                log_ratio - log_ratio.max()
            )
        beliefs = np.zeros_like(posterior)
        beliefs[support] = self._softmax(logits)
        return beliefs

    def _sampling_belief_update(
        self, observation: int | np.ndarray, state: ModelState
    ) -> np.ndarray:
        posterior = self.model.posterior(observation, state.beliefs)
        support = posterior > 0.0
        if np.count_nonzero(support) == 1:
            return posterior
        concentration = max(float(self.config.num_samples), 2.0)
        particles = self._rng.dirichlet(
            posterior[support] * concentration, size=self.config.num_samples
        )
        beliefs = np.zeros_like(posterior)
        beliefs[support] = np.mean(particles, axis=0)
        return self._normalize(beliefs, self.model.num_states)

    def _variational_policy_inference(
        self, state: ModelState, goal_prior: np.ndarray | None
    ) -> np.ndarray:
        # Both exact policies use prior(a) * exp(-G(a)/T). Keep the prior
        # and continuation weights outside the temperature scaling so they
        # survive ties at very low T. Excluded actions stay exactly at zero.
        prior = self._action_prior(goal_prior)
        support = prior > 0
        minima, log_weights = self._policy_scores(state)
        energies = minima[support]
        if not np.any(np.isfinite(energies)):
            raise ValueError("No action with positive prior has a finite policy cost")
        with np.errstate(over="ignore"):
            scaled = (energies.min() - energies) / self.config.temperature
        probabilities = np.zeros_like(prior)
        probabilities[support] = self._softmax(
            np.log(prior[support]) + log_weights[support] + scaled
        )
        return probabilities

    def _sampling_policy_inference(
        self, state: ModelState, goal_prior: np.ndarray | None
    ) -> np.ndarray:
        target = self._variational_policy_inference(state, goal_prior)
        samples = self._rng.choice(
            self.model.num_actions,
            size=self.config.num_samples,
            p=target,
        )
        counts = np.bincount(samples, minlength=self.model.num_actions).astype(float)
        return self._normalize(counts, self.model.num_actions)

    def calculate_expected_free_energy(
        self, state: ModelState, goal_prior: np.ndarray | None = None
    ) -> np.ndarray:
        """Return per-action expected free energy for the given beliefs.

        This public method lets model classes (such as
        ``ActiveInferenceModel``) compute expected free energy without reaching
        into private dispatcher internals.

        With a ``goal_prior`` the returned value is ``G - T * ln(prior)`` so that
        ``softmax(-value / T)`` is ``prior * exp(-G / T)`` normalized, the same
        distribution the mean-field method computes from ``ln(prior) - G / T``.
        """
        prior = None if goal_prior is None else self._action_prior(goal_prior)
        minima, log_weights = self._policy_scores(state)
        # Combine tied-continuation weights with the prior before scaling.
        # Their logs may cancel even if either product with T would overflow.
        with np.errstate(divide="ignore", over="ignore"):
            if prior is not None:
                log_weights += np.log(prior)
            return minima - self.config.temperature * log_weights

    def _policy_scores(self, state: ModelState) -> tuple[np.ndarray, np.ndarray]:
        """Return best costs and log weights of continuations by first action."""
        actions = self.model.num_actions
        horizon = self.config.temporal_horizon
        limit = self.config.policy_limit
        # Lexicographic enumeration reaches the last first action at index
        # (actions - 1) * actions ** (horizon - 1). Stop as soon as the cap
        # is exceeded, before allocating policies or computing a huge power.
        last_start = actions - 1
        if actions > 1:
            for _ in range(horizon - 1):
                if last_start >= limit:
                    break
                last_start *= actions
        if last_start >= limit:
            raise ValueError(
                f"policy_limit={limit} is too low to enumerate a policy that starts with "
                f"action {actions - 1}. Raise policy_limit or reduce temporal_horizon."
            )

        groups: list[list[float]] = [[] for _ in range(actions)]
        for policy in self.model.enumerate_policies(horizon, limit):
            cost = self.model.evaluate_policy(
                state.beliefs,
                policy,
                self.config.discount_factor,
                self.config.exploration_weight,
            )
            groups[policy[0]].append(cost)
        minima = np.empty(actions)
        log_weights = np.zeros(actions)
        for action, candidates in enumerate(groups):
            minima[action] = min(candidates)
            # All continuations carry zero weight. Keep the infinite cost
            # and skip centering, which would subtract infinity from itself.
            if np.isposinf(minima[action]):
                continue
            if self.config.policy_aggregation is PolicyAggregation.MARGINAL:
                # Shift before dividing to keep at least one unit weight.
                with np.errstate(over="ignore", under="ignore"):
                    scaled = (minima[action] - np.asarray(candidates)) / self.config.temperature
                    log_weights[action] = np.log(np.exp(scaled).sum())
        return minima, log_weights

    def update_precision(self, prediction_error: float) -> float:
        """Update precision using a bounded reciprocal prediction error."""
        error = float(prediction_error)
        if error < 0 or not np.isfinite(error):
            raise ValueError("prediction_error must be finite and non-negative")
        target = 1.0 / (error + 1e-8)
        self.config.precision_init = float(
            np.clip(0.9 * self.config.precision_init + 0.1 * target, 0.1, 1e6)
        )
        return self.config.precision_init

    def _blend(self, prior: np.ndarray, posterior: np.ndarray) -> np.ndarray:
        prior_vector = self._normalize(prior, self.model.num_states)
        posterior_vector = self._normalize(posterior, self.model.num_states)
        return self._normalize(
            (1.0 - self.config.learning_rate) * prior_vector
            + self.config.learning_rate * posterior_vector,
            self.model.num_states,
        )

    def _action_prior(self, goal_prior: np.ndarray | None) -> np.ndarray:
        if goal_prior is None:
            return self.model.E.copy()
        candidate = np.asarray(goal_prior, dtype=float)
        if candidate.shape != (self.model.num_actions,):
            raise ValueError(f"goal_prior must have shape {(self.model.num_actions,)}")
        if not np.all(np.isfinite(candidate)) or np.any(candidate < 0) or not np.any(candidate > 0):
            raise ValueError(
                "goal_prior must contain finite, non-negative values and positive mass"
            )
        return normalize_mass(candidate)

    @staticmethod
    def _normalize(values: np.ndarray, size: int) -> np.ndarray:
        array = np.asarray(values, dtype=float).reshape(-1)
        if array.size != size or not np.all(np.isfinite(array)):
            raise ValueError(f"Expected {size} finite values")
        return normalize_mass(np.maximum(array, 0.0))

    @staticmethod
    def _softmax(values: np.ndarray) -> np.ndarray:
        logits = np.asarray(values, dtype=float)
        # At tiny temperatures some centered logits can overflow to -inf.
        finite = ~np.isneginf(logits)
        result = np.zeros_like(logits)
        result[finite] = softmax(logits[finite])
        return result


class ActiveInferenceFactory:
    """Factory for configured discrete Active Inference dispatchers."""

    @staticmethod
    def create(
        config: InferenceConfig, model: DiscreteGenerativeModel
    ) -> ActiveInferenceDispatcher:
        return ActiveInferenceDispatcher(config, model)

    @staticmethod
    def create_from_yaml(config_path: str | Path) -> ActiveInferenceDispatcher:
        path = Path(config_path)
        with path.open(encoding="utf-8") as config_file:
            raw = yaml.safe_load(config_file) or {}
        if not isinstance(raw, dict):
            raise ValueError("Dispatcher configuration must be a mapping")
        model_config = raw.get("generative_model")
        if not isinstance(model_config, dict):
            raise ValueError("Configuration must contain a generative_model mapping")
        model = DiscreteGenerativeModel.from_config(model_config)
        config_fields = {
            "method",
            "policy_type",
            "temporal_horizon",
            "learning_rate",
            "precision_init",
            "num_samples",
            "temperature",
            "discount_factor",
            "exploration_weight",
            "policy_limit",
            "policy_aggregation",
            "seed",
        }
        config_values = {key: value for key, value in raw.items() if key in config_fields}
        missing = config_fields.difference(config_values).difference(
            {
                "num_samples",
                "temperature",
                "discount_factor",
                "exploration_weight",
                "policy_limit",
                "policy_aggregation",
                "seed",
            }
        )
        if missing:
            raise ValueError(f"Missing dispatcher configuration fields: {sorted(missing)}")
        unknown = set(raw).difference(config_fields | {"generative_model"})
        if unknown:
            raise ValueError(f"Unknown dispatcher configuration fields: {sorted(unknown)}")
        return ActiveInferenceFactory.create(InferenceConfig(**config_values), model)
