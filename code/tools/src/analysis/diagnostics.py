"""Descriptive checks on recorded beliefs, actions and outcomes.

Step t pairs the observation at t with the *updated* estimate at t + 1.
No metric here re-runs the planner or estimates effects of interventions.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..episodes import ContinuousTrajectory, HierarchicalTrajectory
from ..recordings import Recording, goal_outcomes
from ..simulation import Trajectory
from ..utils.matrix_utils import compute_entropy


def _calibration(confidence: np.ndarray, correct: np.ndarray, bins: int) -> dict[str, Any]:
    # Boundaries belong to the bin on the right, except the endpoint 1.
    edges = np.arange(bins + 1) / bins
    indices = np.searchsorted(edges[1:-1], confidence, side="right")
    counts = np.bincount(indices, minlength=bins)
    total = np.bincount(indices, weights=confidence, minlength=bins)
    hits = np.bincount(indices, weights=correct, minlength=bins)
    return {
        "bins": [
            {
                "low": float(edges[i]),
                "high": float(edges[i + 1]),
                "count": int(n),
                "confidence": float(total[i] / n) if n else None,
                "accuracy": float(hits[i] / n) if n else None,
            }
            for i, n in enumerate(counts)
        ],
        "expected_calibration_error": float(np.abs(total - hits).sum() / len(confidence)),
    }


def _categorical(run: Trajectory, bins: int) -> dict[str, Any]:
    posterior = run.beliefs[1:]
    truth = run.states[1:]
    mode = np.argmax(posterior, axis=1)
    correct = mode == truth
    confidence = posterior[np.arange(run.steps), mode]
    residuals = posterior.copy()
    residuals[np.arange(run.steps), truth] -= 1.0
    # Use the sum over categories (the multiclass Brier scale is 0 to 2).
    brier = np.sum(residuals**2, axis=1)
    return {
        "top_state_accuracy": float(correct.mean()),
        "mean_confidence": float(confidence.mean()),
        "mean_true_state_mass": run.belief_accuracy,
        "brier_score": float(brier.mean()),
        "mean_state_entropy": float(compute_entropy(posterior, axis=1).mean()),
        "calibration": _calibration(confidence, correct, bins),
    }


def _tracking(run: ContinuousTrajectory) -> dict[str, Any]:
    # Scale before squaring to avoid overflow on finite, high-magnitude traces.
    with np.errstate(over="raise", invalid="raise"):
        try:
            error = run.belief_means[1:, :, 0] - run.states[1:]
            scale = np.max(np.abs(error), axis=0)
            relative = error / np.where(scale == 0, 1.0, scale)
            rmse = scale * np.sqrt(np.mean(relative**2, axis=0))
            total_scale = float(scale.max())
            return {
                "rmse": total_scale * float(np.sqrt(np.mean((error / (total_scale or 1)) ** 2))),
                "rmse_by_state": rmse.tolist(),
                "bias_by_state": (scale * relative.mean(axis=0)).tolist(),
                "mae_by_state": (scale * np.abs(relative).mean(axis=0)).tolist(),
            }
        except FloatingPointError as error:
            raise ValueError("Continuous tracking error exceeds the numeric range") from error


def analyze_trajectory(record: Recording, *, bins: int = 10) -> dict[str, Any]:
    """Score a validated recording against the simulated world without rerunning it.

    Discrete scores use the posterior after each observation. The lowest state
    index breaks ties. Equal-width reliability bins are left closed and the
    final bin includes 1. Empty bins have null estimates. Hierarchical summaries
    include every step of a partial final decision. Continuous errors compare
    order-zero belief means with the corresponding simulated state.
    """
    if type(bins) is not int or not 1 <= bins <= 100:
        raise ValueError("bins must be an integer from 1 to 100")
    if isinstance(record, ContinuousTrajectory):
        return {"kind": "continuous", "steps": len(record.actions), **_tracking(record)}
    if isinstance(record, Trajectory):
        return {"kind": "discrete", "steps": record.steps, **_categorical(record, bins)}
    if not isinstance(record, HierarchicalTrajectory):
        raise TypeError("Expected a discrete, continuous or hierarchical trajectory")
    lower = record.lower
    active, matched = goal_outcomes(record)
    n_goals = len(record.goal_preferences)
    decisions = np.bincount(record.goals, minlength=n_goals)
    counts = np.bincount(active, minlength=n_goals)
    hits = np.bincount(active[matched], minlength=n_goals)
    return {
        "kind": "hierarchical",
        "steps": lower.steps,
        **_categorical(lower, bins),
        "goal_match_rate": float(matched.mean()),
        "goals": [
            {
                "goal": i,
                "decisions": int(decisions[i]),
                "steps": int(counts[i]),
                "matches": int(hits[i]),
                "match_rate": float(hits[i] / counts[i]) if counts[i] else None,
            }
            for i in range(n_goals)
        ],
    }
