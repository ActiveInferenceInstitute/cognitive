"""Run discrete parameter sweeps and compare matched episodes across seeds.

A saved sweep is a rectangular grid of per-episode summaries. The seed
identifies a replicate shared by every candidate value. Comparisons never
silently discard missing pairs or pool repeated seeds as independent draws.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ._records import read_record, record_mean
from .models.active_inference.dispatcher import InferenceConfig
from .models.active_inference.generative_model import DiscreteGenerativeModel
from .utils.matrix_utils import as_integer

if TYPE_CHECKING:
    from .simulation import Trajectory

# InferenceConfig fields a sweep may vary, with the type each value must have.
SWEEPABLE = {
    "temperature": float,
    "learning_rate": float,
    "precision_init": float,
    "discount_factor": float,
    "exploration_weight": float,
    "temporal_horizon": int,
    "policy_aggregation": str,
    "method": str,
}

_EPISODE_METRICS = (
    "mean_free_energy",
    "mean_complexity",
    "mean_accuracy",
    "belief_accuracy",
    "preference_rate",
    "mean_policy_entropy",
)
_DIAGNOSTIC_METRICS = ("brier_score", "top_state_accuracy", "expected_calibration_error")
SWEEP_METRICS = _EPISODE_METRICS + _DIAGNOSTIC_METRICS

SWEEP_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class SweepRow:
    """One episode of a sweep: the parameter value, the seed and the summary."""

    parameter: str
    value: float | int | str
    seed: int
    summary: Mapping[str, Any]

    def flat(self) -> dict[str, Any]:
        row: dict[str, Any] = {"parameter": self.parameter, "value": self.value, "seed": self.seed}
        row.update({k: v for k, v in self.summary.items() if k not in ("seed", "action_counts")})
        return row


def _episode_summary(trajectory: Trajectory, diagnostics: bool) -> dict[str, Any]:
    summary = trajectory.summary()
    if diagnostics:
        from .analysis import analyze_trajectory

        scores = analyze_trajectory(trajectory)
        summary.update(
            brier_score=scores["brier_score"],
            top_state_accuracy=scores["top_state_accuracy"],
            expected_calibration_error=scores["calibration"]["expected_calibration_error"],
        )
    return summary


def sweep(
    model: DiscreteGenerativeModel,
    config: InferenceConfig,
    parameter: str,
    values: Sequence[float | int | str],
    *,
    steps: int,
    seeds: Sequence[int] = (0,),
    process: DiscreteGenerativeModel | None = None,
    diagnostics: bool = False,
) -> list[SweepRow]:
    """Run one episode per ``(value, seed)`` and return their summaries.

    ``parameter`` is an :class:`InferenceConfig` field from :data:`SWEEPABLE`.
    Every value is validated by ``InferenceConfig`` before any episode runs, so
    a bad value in the middle of the list fails immediately. Set ``diagnostics``
    to include Brier score, top-state accuracy and expected calibration error.
    """
    from .simulation import _seed, run_episode

    if parameter not in SWEEPABLE:
        raise ValueError(f"Cannot sweep {parameter!r}; choose from {sorted(SWEEPABLE)}")
    if not values:
        raise ValueError("values must not be empty")
    if not seeds:
        raise ValueError("seeds must not be empty")
    if type(diagnostics) is not bool:
        raise ValueError("diagnostics must be a boolean")
    seeds = [_seed(seed) for seed in seeds]
    kind = SWEEPABLE[parameter]
    typed = [_typed(parameter, value, kind) for value in values]
    configs = [replace(config, **{parameter: value}) for value in typed]
    rows: list[SweepRow] = []
    for value, varied in zip(typed, configs, strict=True):
        for seed in seeds:
            trajectory = run_episode(model, varied, steps, seed=seed, process=process)
            rows.append(SweepRow(parameter, value, seed, _episode_summary(trajectory, diagnostics)))
    return rows


def sweep_model(
    factory: Callable[[float], DiscreteGenerativeModel],
    parameter: str,
    values: Sequence[float],
    config: InferenceConfig,
    *,
    steps: int,
    seeds: Sequence[int] = (0,),
    process: DiscreteGenerativeModel | None = None,
    diagnostics: bool = False,
) -> list[SweepRow]:
    """Vary the agent model, optionally holding the generating process fixed.

    ``factory(value)`` builds the model for each value. By default it also
    generates that agent's world. Supply ``process`` to run every agent in the
    same world model. Numeric configuration labels retain their configuration
    constraints. Choose a distinct label for other quantities. Set ``diagnostics``
    for the same optional scoring metrics as :func:`sweep`.
    """
    from .simulation import _seed, run_episode

    if not values:
        raise ValueError("values must not be empty")
    if not seeds:
        raise ValueError("seeds must not be empty")
    if type(diagnostics) is not bool:
        raise ValueError("diagnostics must be a boolean")
    seeds = [_seed(seed) for seed in seeds]
    if not isinstance(parameter, str) or not parameter.strip():
        raise ValueError("Sweep parameter must be a non-empty string")
    kind = SWEEPABLE.get(parameter, float)
    if kind is str:
        raise ValueError(f"{parameter} is reserved for categorical configuration sweeps")
    typed = [_typed(parameter, value, kind) for value in values]
    for value in typed:
        _check_value(parameter, value)
    rows: list[SweepRow] = []
    for value in typed:
        model = factory(float(value))
        for seed in seeds:
            trajectory = run_episode(model, config, steps, seed=seed, process=process)
            rows.append(SweepRow(parameter, value, seed, _episode_summary(trajectory, diagnostics)))
    return rows


def _typed(parameter: str, value: Any, kind: type) -> Any:
    if kind is str:
        return str(value)
    try:
        if kind is int:
            return int(value) if isinstance(value, str) else as_integer(value, parameter)
        if isinstance(value, (bool, np.bool_)):
            raise ValueError
        number = float(value)
        if not math.isfinite(number):
            raise ValueError
        return number
    except (TypeError, ValueError, OverflowError) as error:
        expected = "integer" if kind is int else "finite numeric"
        raise ValueError(f"{parameter} needs {expected} values, got {value!r}") from error


def _metrics(summary: Mapping[str, Any]) -> tuple[str, ...]:
    if not isinstance(summary, Mapping) or not all(key in summary for key in _EPISODE_METRICS):
        raise ValueError("Unexpected or missing sweep summary fields")
    if not any(key in summary for key in _DIAGNOSTIC_METRICS):
        return _EPISODE_METRICS
    if not all(key in summary for key in _DIAGNOSTIC_METRICS):
        raise ValueError("Incomplete sweep diagnostics")
    return SWEEP_METRICS


def _std(samples: np.ndarray, *, ddof: int = 0) -> float:
    """Avoid unrepresentable intermediate sums or squares for finite inputs."""
    with np.errstate(over="raise", invalid="raise", under="raise"):
        try:
            return float(np.std(samples, ddof=ddof))
        except FloatingPointError:
            # The standard library can evaluate the variance as an exact fraction.
            return (
                statistics.stdev(samples.tolist()) if ddof else statistics.pstdev(samples.tolist())
            )


def summarize_sweep(rows: Sequence[SweepRow]) -> list[dict[str, Any]]:
    """Mean and population standard deviation over seeds of each metric, per value."""
    if not rows:
        return []
    metrics = _metrics(rows[0].summary)
    grouped: dict[Any, list[SweepRow]] = {}
    for row in rows:
        if row.parameter != rows[0].parameter:
            raise ValueError("A sweep summary must contain only one parameter")
        if _metrics(row.summary) != metrics:
            raise ValueError("Every sweep row must contain the same metrics")
        if not isinstance(row.value, str):
            _finite_scalar(row.value, row.parameter)
        grouped.setdefault(row.value, []).append(row)
    table: list[dict[str, Any]] = []
    for value, members in grouped.items():
        entry: dict[str, Any] = {
            "parameter": members[0].parameter,
            "value": value,
            "episodes": len(members),
        }
        for metric in metrics:
            samples = np.array(
                [_finite_scalar(member.summary[metric], metric) for member in members]
            )
            entry[metric] = record_mean(samples)
            entry[f"{metric}_std"] = _std(samples)
        table.append(entry)
    return table


def save_table(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    """Write dictionaries with identical keys as CSV."""
    if not rows:
        raise ValueError("rows must not be empty")
    if any(row.keys() != rows[0].keys() for row in rows):
        raise ValueError("All table rows must have the same keys")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return destination


def _finite(value: Any, name: str) -> float:
    if type(value) in (int, float):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{name} must be a finite number")


def _finite_scalar(value: Any, name: str) -> float:
    """Allow native and NumPy scalars in the in-memory summary API."""
    return _finite(value.item() if isinstance(value, np.generic) else value, name)


def _check_summary(row: SweepRow, metrics: tuple[str, ...]) -> int:
    """Check episode metadata and metric identities before pooling any values."""
    summary = row.summary
    if _metrics(summary) != metrics:
        raise ValueError("Every sweep row must contain the same metrics")
    if set(summary) != {
        "seed",
        "steps",
        "action_counts",
        *metrics,
    }:
        raise ValueError("Unexpected or missing sweep summary fields")
    if type(row.seed) is not int or row.seed < 0:
        raise ValueError("Sweep seed must be a non-negative integer")
    if type(summary["seed"]) is not int or summary["seed"] != row.seed:
        raise ValueError("Summary seed differs from the episode seed")
    steps = summary["steps"]
    if type(steps) is not int or steps < 1:
        raise ValueError("Sweep steps must be a positive integer")
    counts = summary["action_counts"]
    if (
        not isinstance(counts, list)
        or not counts
        or any(type(n) is not int or n < 0 for n in counts)
        or sum(counts) != steps
    ):
        raise ValueError("action_counts must be non-negative integers summing to steps")
    values = {key: _finite(summary[key], key) for key in metrics}
    for key in (
        "belief_accuracy",
        "preference_rate",
        "top_state_accuracy",
        "expected_calibration_error",
    ):
        if key in values and not 0 <= values[key] <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    if "brier_score" in values and not 0 <= values["brier_score"] <= 2:
        raise ValueError("brier_score must be in [0, 2]")
    if not 0 <= values["mean_policy_entropy"] <= math.log(len(counts)) + 1e-8:
        raise ValueError("mean_policy_entropy is inconsistent with the action count")
    # A finite log likelihood and a finite KL over float64 probabilities
    # cannot exceed -log(smallest positive representable probability) in magnitude.
    limit = -math.log(math.ulp(0.0)) + 1e-8
    # The model and trajectory loaders allow an absolute tolerance of 1e-8
    # for stochastic columns and their expected log likelihoods.
    if not 0 <= values["mean_complexity"] <= limit or not -limit <= values["mean_accuracy"] <= 1e-8:
        raise ValueError("Invalid mean_complexity or mean_accuracy")
    if not math.isclose(
        values["mean_free_energy"],
        values["mean_complexity"] - values["mean_accuracy"],
        abs_tol=1e-10,
    ):
        raise ValueError("mean_free_energy must equal mean_complexity - mean_accuracy")
    return steps


_Value = float | int | str
_Columns = dict[_Value, dict[int, SweepRow]]


def _check_value(parameter: str, value: _Value) -> None:
    kind = SWEEPABLE.get(parameter, float)
    if kind is str:
        if not isinstance(value, str):
            raise ValueError(f"{parameter} must be a category")
    else:
        _finite(value, parameter)
        if kind is int and type(value) is not int:
            raise ValueError(f"{parameter} must be an integer")
    if parameter in SWEEPABLE:
        # Reuse the runtime domain checks, including method and aggregation names.
        default = InferenceConfig("variational", "discrete", 1, 1.0, 1.0)
        replace(default, **{parameter: value})


def _index(rows: Sequence[SweepRow]) -> tuple[_Columns, list[int], int]:
    if not rows or not all(isinstance(row, SweepRow) for row in rows):
        raise ValueError("Expected a non-empty sequence of SweepRow instances")
    parameter = rows[0].parameter
    if not isinstance(parameter, str) or not parameter.strip():
        raise ValueError("Sweep parameter must be a non-empty string")
    columns: _Columns = {}
    metrics = _metrics(rows[0].summary)
    steps = 0
    for row in rows:
        if row.parameter != parameter:
            raise ValueError("A sweep must contain only one parameter")
        _check_value(parameter, row.value)
        length = _check_summary(row, metrics)
        if steps and length != steps:
            raise ValueError("Every sweep episode must have the same number of steps")
        steps = length
        column = columns.setdefault(row.value, {})
        if row.seed in column:
            raise ValueError(f"Duplicate seed {row.seed} for {parameter}={row.value}")
        column[row.seed] = row
    seeds = next(iter(columns.values())).keys()
    if any(column.keys() != seeds for column in columns.values()):
        raise ValueError("All sweep values must have exactly the same set of matched seeds")
    return columns, sorted(seeds), steps


def save_sweep(rows: Sequence[SweepRow], path: str | Path) -> Path:
    """Save a complete, validated value-by-seed grid including every episode summary."""
    columns, seeds, steps = _index(rows)
    record = {
        "schema_version": SWEEP_SCHEMA_VERSION,
        "kind": "sweep",
        "parameter": rows[0].parameter,
        "values": list(columns),
        "seeds": seeds,
        "steps": steps,
        "rows": [
            {"value": row.value, "seed": row.seed, "summary": dict(row.summary)} for row in rows
        ],
    }
    payload = json.dumps(record, indent=2, allow_nan=False) + "\n"
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(payload, encoding="utf-8")
    return destination


def load_sweep(path: str | Path) -> list[SweepRow]:
    """Load a saved sweep, checking metadata against the individual episode rows."""
    data = read_record(path, kind="sweep")
    if set(data) != {"schema_version", "kind", "parameter", "values", "seeds", "steps", "rows"}:
        raise ValueError("Unexpected or missing sweep fields")
    if (
        data["kind"] != "sweep"
        or type(data["schema_version"]) is not int
        or data["schema_version"] != SWEEP_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported sweep kind or schema_version")
    if not isinstance(data["rows"], list):
        raise ValueError("Sweep rows must be a list")
    rows = []
    for entry in data["rows"]:
        if not isinstance(entry, dict) or set(entry) != {"value", "seed", "summary"}:
            raise ValueError("Unexpected or missing sweep row fields")
        rows.append(SweepRow(data["parameter"], **entry))
    columns, seeds, steps = _index(rows)
    if type(data["steps"]) is not int or data["steps"] != steps:
        raise ValueError("Sweep steps disagree with the episode summaries")
    declared = data["seeds"]
    if (
        not isinstance(declared, list)
        or any(type(seed) is not int for seed in declared)
        or sorted(declared) != seeds
    ):
        raise ValueError("Sweep seeds disagree with the episode rows")
    values = data["values"]
    if not isinstance(values, list) or len(values) != len(columns):
        raise ValueError("Sweep values disagree with the episode rows")
    for value in values:
        _check_value(data["parameter"], value)
    if set(values) != columns.keys():
        raise ValueError("Sweep values disagree with the episode rows")
    return rows


def _interval(
    differences: np.ndarray, confidence: float, resamples: int, seed: int
) -> tuple[float, float]:
    """Bootstrap the paired mean in blocks to bound temporary index storage."""
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    block = max(1, 262144 // len(differences))
    for start in range(0, resamples, block):
        n = min(block, resamples - start)
        picks = rng.integers(len(differences), size=(n, len(differences)))
        means[start : start + n] = differences[picks].mean(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail], method="linear")
    return float(low), float(high)


def compare_sweep(
    rows: Sequence[SweepRow],
    baseline: _Value,
    *,
    metric: str = "mean_free_energy",
    confidence: float = 0.95,
    resamples: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare each candidate minus the baseline at the same simulation seeds.

    The sample SD and standard error refer to paired differences. A pointwise
    percentile bootstrap resamples whole seed pairs with replacement, using the
    same draws for every candidate. Seeds are assumed independent across pairs.
    The intervals are exploratory, especially with few seeds. A single pair has
    no estimate of variability. This is not a multiple-comparison procedure.
    """
    if metric not in SWEEP_METRICS:
        raise ValueError(f"Unknown sweep metric {metric!r}")
    confidence = _finite(confidence, "confidence")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between 0 and 1")
    resamples = as_integer(resamples, "resamples")
    if not 1 <= resamples <= 1_000_000:
        raise ValueError("resamples must be between 1 and 1000000")
    seed = as_integer(seed, "seed")
    if seed < 0:
        raise ValueError("Bootstrap seed must be non-negative")
    columns, seeds, steps = _index(rows)
    if metric not in rows[0].summary:
        raise ValueError(
            f"{metric} requires a sweep generated with diagnostics=True or --diagnostics"
        )
    if len(columns) < 2:
        raise ValueError("A comparison needs at least two distinct sweep values")
    parameter = rows[0].parameter
    if isinstance(baseline, str):
        baseline = _typed(parameter, baseline, SWEEPABLE.get(parameter, float))
    if isinstance(baseline, (bool, np.bool_)) or baseline not in columns:
        raise ValueError(f"Unknown baseline {baseline!r} for {parameter}")
    baseline = columns[baseline][seeds[0]].value
    count = len(seeds)
    warnings = []
    if count == 1:
        warnings.append("One matched seed cannot estimate variability or a confidence interval.")
    elif count < 10:
        warnings.append("Fewer than ten matched seeds. Bootstrap intervals may be unreliable.")
    if count > 1 and (1 - confidence) * resamples / 2 < 1:
        warnings.append("Too few bootstrap draws to resolve the requested interval tails.")

    def samples(value: _Value) -> np.ndarray:
        return np.array([columns[value][key].summary[metric] for key in seeds], dtype=float)

    reference = samples(baseline)
    comparisons = []
    for value in sorted(columns):
        if value == baseline:
            continue
        candidate = samples(value)
        differences = candidate - reference
        sd = _std(differences, ddof=1) if count > 1 else None
        low, high = (
            _interval(differences, confidence, resamples, seed) if count > 1 else (None, None)
        )
        comparisons.append(
            {
                "value": value,
                "pairs": count,
                "baseline_mean": float(np.mean(reference)),
                "candidate_mean": float(np.mean(candidate)),
                "mean_difference": float(np.mean(differences)),
                "median_difference": float(np.median(differences)),
                "sample_std": sd,
                "standard_error": sd / math.sqrt(count) if sd is not None else None,
                "ci_low": low,
                "ci_high": high,
                "positive": int(np.count_nonzero(differences > 0)),
                "zero": int(np.count_nonzero(differences == 0)),
                "negative": int(np.count_nonzero(differences < 0)),
                "differences": differences.tolist(),
            }
        )
    return {
        "schema_version": 1,
        "kind": "sweep_comparison",
        "parameter": parameter,
        "baseline": baseline,
        "metric": metric,
        "steps": steps,
        "seeds": seeds,
        "confidence": confidence,
        "resamples": resamples,
        "seed": seed,
        "method": "paired_percentile_bootstrap",
        "direction": "candidate - baseline",
        "interval_scope": "pointwise",
        "warnings": warnings,
        "comparisons": comparisons,
    }
