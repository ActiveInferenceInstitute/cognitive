"""Load and summarize saved runs without invoking either inference loop."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np

from ._records import check_rows, indices, numeric, read_record, record_mean
from .episodes import ContinuousTrajectory, HierarchicalTrajectory
from .models.active_inference.dispatcher import InferenceConfig
from .models.active_inference.generative_model import DiscreteGenerativeModel
from .simulation import TRAJECTORY_SCHEMA_VERSION, Trajectory

Recording: TypeAlias = Trajectory | ContinuousTrajectory | HierarchicalTrajectory


def _positive(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _continuous(raw: dict[str, Any]) -> ContinuousTrajectory:
    cfg = raw["config"]
    if not isinstance(cfg, dict) or type(raw["seed"]) is not int or raw["seed"] < 0:
        raise ValueError("Expected a configuration and a non-negative integer seed")
    n, m, orders = (_positive(cfg.get(key), key) for key in ("n_states", "n_obs", "n_orders"))
    time = numeric(raw["time"], "time")
    if time.ndim != 1 or len(time) < 2:
        raise ValueError("time must contain an initial time and at least one step")
    steps = len(time) - 1
    for name in (
        "dt",
        "alpha",
        "precision_min",
        "precision_max",
        "dynamics_weight",
        "precision_learning_rate",
        "process_noise",
        "sensor_noise",
        "control_gain",
    ):
        value: Any = cfg.get(name)
        positive = name in {"dt", "alpha", "precision_min", "precision_max"}
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or (value <= 0 if positive else value < 0)
        ):
            raise ValueError(f"Invalid continuous setting {name}")
    if cfg["precision_learning_rate"] > 1 or cfg["precision_min"] >= cfg["precision_max"]:
        raise ValueError("Invalid precision learning rate or bounds")
    expected = time[0] + np.arange(steps + 1) * cfg["dt"]
    if np.any(np.diff(time) <= 0) or not np.array_equal(time, expected):
        raise ValueError("time must advance by dt at each step")
    for name, shape in (
        ("observation_matrix", (m, n)),
        ("dynamics_matrix", (n, n)),
        ("process_dynamics", (n, n)),
        ("observation_precision", (m,)),
        ("state_precision", (n,)),
        ("initial_belief_precisions", (n, orders)),
    ):
        array = numeric(cfg.get(name), name, shape)
        if "precision" in name and np.any(array <= 0):
            raise ValueError(f"{name} must be positive")
    if not np.array_equal(
        cfg["state_precision"], np.asarray(cfg["initial_belief_precisions"])[:, 0]
    ):
        raise ValueError("Inconsistent initial state precisions")
    if cfg["precision_learning_rate"] and any(
        not cfg["precision_min"] <= value <= cfg["precision_max"]
        for value in cfg["observation_precision"]
    ):
        raise ValueError("Initial observation precision outside learning bounds")
    energy = numeric(raw["free_energy"], "free_energy", (steps,))
    if np.any(energy < 0):
        raise ValueError("Continuous free energy must be non-negative")
    return ContinuousTrajectory(
        raw["seed"],
        time,
        numeric(raw["states"], "states", (steps + 1, n)),
        numeric(raw["observations"], "observations", (steps, m)),
        numeric(raw["actions"], "actions", (steps, n)),
        numeric(raw["belief_means"], "belief_means", (steps + 1, n, orders)),
        energy,
        deepcopy(cfg),
    )


def _hierarchical(raw: dict[str, Any]) -> HierarchicalTrajectory:
    lower = Trajectory.from_dict(raw["lower"])
    cfg, model = raw["upper_config"], raw["upper_model"]
    if not isinstance(cfg, dict) or not isinstance(model, dict):
        raise ValueError("upper_config and upper_model must be mappings")
    if set(cfg) != {field.name for field in fields(InferenceConfig)} | {"decision_interval"}:
        raise ValueError("Unexpected or missing upper_config fields")
    if set(model) != {"A", "B", "C", "D", "E"}:
        raise ValueError("Unexpected or missing upper_model matrices")
    interval = _positive(cfg["decision_interval"], "decision_interval")
    InferenceConfig(**{key: value for key, value in cfg.items() if key != "decision_interval"})
    upper = DiscreteGenerativeModel.from_config(
        {key: numeric(value, key) for key, value in model.items()}
    )
    count = len(range(0, lower.steps, interval))
    decisions = indices(raw["decision_steps"], "decision_steps", count)
    if not np.array_equal(decisions, list(range(0, lower.steps, interval))):
        raise ValueError("decision_steps must agree with decision_interval")
    goals = indices(raw["goals"], "goals", count, upper.num_actions)
    beliefs = numeric(raw["upper_beliefs"], "upper_beliefs", (count + 1, upper.num_states))
    policies = numeric(raw["upper_posteriors"], "upper_posteriors", (count, upper.num_actions))
    check_rows(beliefs, "upper_beliefs")
    check_rows(policies, "upper_posteriors")
    if not np.allclose(beliefs[0], upper.D) or np.any(policies[np.arange(count), goals] == 0):
        raise ValueError(
            "Initial beliefs or selected goals conflict with the upper model or policy"
        )
    prefs = numeric(raw["goal_preferences"], "goal_preferences")
    if prefs.ndim != 2 or prefs.shape[0] != upper.num_actions:
        raise ValueError("Expected one row of preferences per upper action")
    width = prefs.shape[1]
    mapping = indices(raw["observation_map"], "observation_map", width, upper.num_observations)
    if (
        lower.observations.max() >= width
        or lower.preferred_observation >= width
        or (lower.observation_labels and len(lower.observation_labels) != width)
    ):
        raise ValueError("Lower observation space conflicts with goal_preferences")
    return HierarchicalTrajectory(
        lower, decisions, goals, beliefs, policies, deepcopy(cfg), prefs, mapping, deepcopy(model)
    )


def load_trajectory(path: str | Path) -> Recording:
    """Load a schema 1 discrete, continuous or hierarchical recording from JSON."""
    return parse_trajectory(read_record(path))


def parse_trajectory(raw: dict[str, Any]) -> Recording:
    """Validate a decoded schema 1 recording, recomputing all derived data."""
    if not isinstance(raw, dict):
        raise ValueError("A recording must be a mapping")
    if "kind" not in raw:
        return Trajectory.from_dict(raw)
    kind = raw["kind"]
    if kind not in ("continuous", "hierarchical"):
        raise ValueError(f"Unknown trajectory kind {kind!r}")
    if (
        type(raw.get("schema_version")) is not int
        or raw["schema_version"] != TRAJECTORY_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported trajectory schema_version")
    cls = ContinuousTrajectory if kind == "continuous" else HierarchicalTrajectory
    required = {field.name for field in fields(cls)} | {"kind", "schema_version"}
    if set(raw) != required:
        raise ValueError(
            f"Invalid {kind} trajectory fields: {sorted(required.symmetric_difference(raw))}"
        )
    try:
        json.dumps(raw, allow_nan=False)
        with np.errstate(over="raise", invalid="raise"):
            return _continuous(raw) if kind == "continuous" else _hierarchical(raw)
    except (TypeError, OverflowError, FloatingPointError) as error:
        raise ValueError(f"Invalid {kind} trajectory: {error}") from error


def goal_outcomes(record: HierarchicalTrajectory) -> tuple[np.ndarray, np.ndarray]:
    """Expand upper decisions to active goals and observed matches per lower step."""
    lengths = np.diff(np.append(record.decision_steps, record.lower.steps))
    active = np.repeat(record.goals, lengths)
    scores = record.goal_preferences[active, record.lower.observations]
    best = np.max(record.goal_preferences, axis=1)[active]
    return active, scores == best


def summarize_trajectory(record: Recording) -> dict[str, Any]:
    """Recompute descriptive statistics, including agreement with time-varying goals."""
    if isinstance(record, Trajectory):
        return {"kind": "discrete", **record.summary()}
    if isinstance(record, ContinuousTrajectory):
        return {
            "kind": "continuous",
            "steps": len(record.free_energy),
            "seed": record.seed,
            "duration": float(record.time[-1] - record.time[0]),
            "mean_free_energy": record_mean(record.free_energy),
            "final_state": record.states[-1].tolist(),
        }
    _, matched = goal_outcomes(record)
    return {
        "kind": "hierarchical",
        "steps": record.lower.steps,
        "seed": record.lower.seed,
        "decisions": len(record.goals),
        "goal_match_rate": float(np.mean(matched)),
        "lower": record.lower.summary(),
    }
