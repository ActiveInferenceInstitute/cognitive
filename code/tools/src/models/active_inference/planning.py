"""Finite-horizon first-action planning and deterministic, read-only diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from itertools import groupby
from operator import itemgetter
from typing import TYPE_CHECKING

import numpy as np

from ...utils.matrix_utils import normalize_mass, softmax
from .generative_model import DiscreteGenerativeModel

if TYPE_CHECKING:
    from .dispatcher import InferenceConfig


class PolicyAggregation(StrEnum):
    """Combine policies sharing a first action by summing mass or taking the best."""

    MIN = "min"
    MARGINAL = "marginal"


def _json_cost(cost: float) -> float | str:
    """Preserve the sign of costs outside the finite JSON number range."""
    if np.isfinite(cost):
        return cost
    return "Infinity" if cost > 0 else "-Infinity"


@dataclass(frozen=True, slots=True)
class ActionExplanation:
    """One action's prior, unweighted costs and final probability.

    The best policy includes the first action. An exact tie selects the
    earliest enumerated policy. If every continuation has infinite cost,
    there is no finite best policy and `best_policy` is None.
    """

    action: int
    prior: float
    continuation_count: int
    best_policy: tuple[int, ...] | None
    minimum_cost: float
    aggregated_cost: float
    probability: float

    def to_dict(self) -> dict[str, object]:
        """Return independent data suitable for strict JSON encoding."""
        return {
            "action": self.action,
            "prior": self.prior,
            "continuation_count": self.continuation_count,
            "best_policy": list(self.best_policy) if self.best_policy is not None else None,
            "minimum_cost": _json_cost(self.minimum_cost),
            "aggregated_cost": _json_cost(self.aggregated_cost),
            "probability": self.probability,
        }


@dataclass(frozen=True, slots=True)
class PolicyExplanation:
    """Snapshot of the exact policy target, before any sampling approximation."""

    horizon: int
    aggregation: PolicyAggregation
    temperature: float
    discount_factor: float
    exploration_weight: float
    policy_limit: int
    truncated: bool
    actions: tuple[ActionExplanation, ...]

    @property
    def evaluated_policies(self) -> int:
        """Number of full policies scored, including excluded first actions."""
        return sum(action.continuation_count for action in self.actions)

    @property
    def probabilities(self) -> tuple[float, ...]:
        """Exact target probabilities in first-action index order."""
        return tuple(action.probability for action in self.actions)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready copy with infinite costs encoded as signed strings."""
        return {
            "horizon": self.horizon,
            "aggregation": self.aggregation.value,
            "temperature": self.temperature,
            "discount_factor": self.discount_factor,
            "exploration_weight": self.exploration_weight,
            "policy_limit": self.policy_limit,
            "evaluated_policies": self.evaluated_policies,
            "truncated": self.truncated,
            "probabilities": list(self.probabilities),
            "actions": [action.to_dict() for action in self.actions],
        }


def _policy_count(actions: int, horizon: int, limit: int) -> int:
    """Check coverage of first actions without computing an unbounded power."""
    if actions == 1:
        return 1
    # The last action first appears at (actions - 1) * actions**(horizon - 1).
    per_action = 1
    for _ in range(horizon - 1):
        if (actions - 1) * per_action >= limit:
            break
        per_action *= actions
    if (actions - 1) * per_action >= limit:
        raise ValueError(
            f"policy_limit={limit} is too low to enumerate a policy that starts with "
            f"action {actions - 1}. Raise policy_limit or reduce temporal_horizon."
        )
    return actions * per_action


@dataclass(slots=True)
class _PolicyScores:
    """One evaluation, shared by cost reporting, action inference and explanation.

    Keep the minimum and the log of the centered continuation mass separate.
    Rounding their temperature-scaled combination before inference would lose
    the relative mass of tied policies at low temperatures.
    """

    config: InferenceConfig
    minima: np.ndarray
    log_weights: np.ndarray
    counts: tuple[int, ...]
    best: tuple[tuple[int, ...] | None, ...]
    truncated: bool

    @classmethod
    def evaluate(
        cls, model: DiscreteGenerativeModel, beliefs: np.ndarray, config: InferenceConfig
    ) -> _PolicyScores:
        horizon, limit = config.temporal_horizon, config.policy_limit
        total = _policy_count(model.num_actions, horizon, limit)
        policies = model.enumerate_policies(horizon, min(limit, total))
        minima = np.empty(model.num_actions)
        log_weights = np.zeros(model.num_actions)
        counts: list[int] = []
        best: list[tuple[int, ...] | None] = []
        # Lexicographic enumeration places each first action's policies together.
        for action, group in groupby(policies, key=itemgetter(0)):
            members = list(group)
            candidates = [
                model.evaluate_policy(
                    beliefs, policy, config.discount_factor, config.exploration_weight
                )
                for policy in members
            ]
            counts.append(len(members))
            minima[action] = min(candidates)
            if np.isposinf(minima[action]):
                # No finite continuation. Retain the cost and avoid inf - inf.
                best.append(None)
                continue
            best.append(members[candidates.index(minima[action])])
            if config.policy_aggregation is PolicyAggregation.MARGINAL:
                with np.errstate(over="ignore", under="ignore"):
                    scaled = (minima[action] - np.asarray(candidates)) / config.temperature
                    log_weights[action] = np.log(np.exp(scaled).sum())
        return cls(config, minima, log_weights, tuple(counts), tuple(best), len(policies) < total)

    def costs(self, prior: np.ndarray | None = None) -> np.ndarray:
        """Aggregate costs, optionally including the action prior exactly once."""
        log_weights = self.log_weights.copy()
        temperature = self.config.temperature
        with np.errstate(divide="ignore", over="ignore", under="ignore"):
            # Log continuation mass and log prior can cancel before scaling.
            if prior is not None:
                log_weights += np.log(prior)
            correction = temperature * log_weights
            costs = self.minima - correction
            # T * log(weight) may overflow although its difference from the
            # minimum is finite. Only rescale those entries to avoid rounding
            # away small differences on the ordinary path.
            overflow = np.isinf(correction) & np.isfinite(log_weights) & np.isfinite(self.minima)
            if np.any(overflow):
                costs[overflow] = temperature * (
                    self.minima[overflow] / temperature - log_weights[overflow]
                )
        return costs

    def probabilities(self, prior: np.ndarray) -> np.ndarray:
        """Normalize the centered log mass over actions supported by the prior."""
        support = prior > 0
        energies = self.minima[support]
        if not np.any(np.isfinite(energies)):
            raise ValueError("No action with positive prior has a finite policy cost")
        # Scaling only the energy differences preserves ties even at tiny T.
        with np.errstate(over="ignore", under="ignore"):
            scaled = (energies.min() - energies) / self.config.temperature
            logits = np.full_like(prior, -np.inf)
            logits[support] = np.log(prior[support]) + self.log_weights[support] + scaled
            finite = np.isfinite(logits)
            probabilities = np.zeros_like(prior)
            probabilities[finite] = softmax(logits[finite])
            return normalize_mass(probabilities)

    def explain(self, prior: np.ndarray) -> PolicyExplanation:
        """Detach scalar values and immutable policies from the current planner."""
        probabilities = self.probabilities(prior)
        costs = self.costs()
        actions = tuple(
            ActionExplanation(
                action=i,
                prior=float(prior[i]),
                continuation_count=self.counts[i],
                best_policy=self.best[i],
                minimum_cost=float(self.minima[i]),
                aggregated_cost=float(costs[i]),
                probability=float(probabilities[i]),
            )
            for i in range(len(prior))
        )
        return PolicyExplanation(
            horizon=self.config.temporal_horizon,
            aggregation=self.config.policy_aggregation,
            temperature=self.config.temperature,
            discount_factor=self.config.discount_factor,
            exploration_weight=self.config.exploration_weight,
            policy_limit=self.config.policy_limit,
            truncated=self.truncated,
            actions=actions,
        )
