"""Command adapters for policy explanations and offline trajectory reports."""

from __future__ import annotations

import argparse
import json
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np

from ._commands import _model, _resolve
from .models.active_inference import ActiveInferenceDispatcher, ModelState
from .utils.matrix_utils import normalize_mass


def _weights(raw: str | None, default: np.ndarray, flag: str) -> np.ndarray:
    if raw is None:
        return default.copy()
    try:
        tokens = raw.split(",")
        values = np.array([float(x) for x in tokens])
        if any(v == 0 and not Decimal(x).is_zero() for v, x in zip(values, tokens, strict=True)):
            raise ValueError(f"{flag} contains a weight outside the numeric range")
    except (ValueError, InvalidOperation) as exc:
        raise ValueError(f"{flag} expects comma-separated numbers in floating-point range") from exc
    if (
        values.shape != default.shape
        or not np.isfinite(values).all()
        or (values < 0).any()
        or not values.any()
    ):
        raise ValueError(
            f"{flag} needs {len(default)} finite nonnegative weights with positive mass"
        )
    with np.errstate(under="ignore"):
        normalized = normalize_mass(values)
    if np.any((values > 0) & (normalized == 0)):
        raise ValueError(f"{flag} loses positive mass during normalization")
    return normalized


def _cost(value: Any) -> str:
    return f"{value:.5g}" if isinstance(value, float) else str(value)


def explain_command(args: argparse.Namespace) -> int:
    """Explain the model's policy target without drawing an action."""
    config = _resolve(args).inference_config()
    model, labels = _model(args)
    beliefs = _weights(args.beliefs, model.D, "--beliefs")
    prior = _weights(args.prior, model.E, "--prior")
    state = ModelState(beliefs, model.E.copy(), config.precision_init, 0.0, 0.0)
    report = ActiveInferenceDispatcher(config, model).explain_policy(state, prior)
    if args.json:
        print(
            json.dumps(
                {**report.to_dict(), "beliefs": beliefs.tolist(), "labels": labels},
                indent=2,
                allow_nan=False,
            )
        )
        return 0
    names = labels.get("actions") or [str(i) for i in range(model.num_actions)]
    status = " (truncated)" if report.truncated else ""
    print(
        f"Horizon {report.horizon} · {report.aggregation} "
        f"· {report.evaluated_policies} policies{status}"
    )
    for entry in report.actions:
        best = (
            " → ".join(names[i] for i in entry.best_policy) if entry.best_policy else "unavailable"
        )
        print(
            f"{names[entry.action]}  p={entry.probability:.2%}  prior={entry.prior:.2%}  "
            f"cost={_cost(entry.aggregated_cost)}  best={best}"
        )
    return 0


def report_command(args: argparse.Namespace) -> int:
    """Validate every input before replacing the destination."""
    from .analysis import demo_recordings, write_report
    from .recordings import load_trajectory

    if args.demo == bool(args.trajectories):
        raise ValueError("Choose either --demo or one or more trajectory files")
    records = demo_recordings() if args.demo else {}
    for path in args.trajectories:
        if path.resolve() == args.output.resolve() or (
            args.output.exists() and args.output.samefile(path)
        ):
            raise ValueError("Report output must differ from every input")
        name = path.stem
        index = 2
        while name in records:
            name = f"{path.stem} ({index})"
            index += 1
        records[name] = load_trajectory(path)
    result = write_report(records, args.output, title=args.title)
    print(
        json.dumps({"files": [str(result)], "recordings": list(records)}) if args.json else result
    )
    return 0
