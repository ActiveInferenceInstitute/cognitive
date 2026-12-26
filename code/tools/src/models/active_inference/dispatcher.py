"""Validated inference dispatch for discrete Active Inference models."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

import numpy as np
import yaml

from ...utils.matrix_utils import as_integer, normalize_mass, softmax
from .base import ModelState
from .generative_model import DiscreteGenerativeModel
from .planning import PolicyAggregation, PolicyExplanation, _PolicyScores


class InferenceMethod(StrEnum):
    """Implemented belief and policy inference methods."""

    VARIATIONAL = "variational"
    SAMPLING = "sampling"
    MEAN_FIELD = "mean_field"


class PolicyType(StrEnum):
    """Policy representation supported by the discrete dispatcher."""

    DISCRETE = "discrete"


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
        # Own the configuration so precision updates cannot mutate a config
        # object shared with another dispatcher or with the caller.
        self.config = replace(config)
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
        return update_fn(state, goal_prior)

    def explain_policy(
        self, state: ModelState, goal_prior: np.ndarray | None = None
    ) -> PolicyExplanation:
        """Explain the exact policy target without sampling or mutating the state.

        Costs exclude the first-action prior. Probabilities include the
        normalized ``goal_prior`` if supplied, otherwise the model's ``E``.
        For the sampling method these are the probabilities used for draws.
        """
        prior = self._action_prior(goal_prior)
        return self._policy_scores(state).explain(prior)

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
        prior = self._action_prior(goal_prior)
        return self._policy_scores(state).probabilities(prior)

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
        return self._policy_scores(state).costs(prior)

    def _policy_scores(self, state: ModelState) -> _PolicyScores:
        return _PolicyScores.evaluate(self.model, state.beliefs, self.config)

    def update_precision(self, prediction_error: float) -> float:
        """Update this dispatcher's precision from a bounded reciprocal prediction error."""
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
        with np.errstate(under="ignore"):
            normalized = normalize_mass(candidate)
        if np.any((candidate > 0) & (normalized == 0)):
            raise ValueError("goal_prior loses positive mass during normalization")
        return normalized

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
