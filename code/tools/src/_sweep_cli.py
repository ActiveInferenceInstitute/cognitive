"""Render paired comparisons from saved sweep data without running new episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .settings import FIGURE_FORMATS
from .sweeps import compare_sweep, load_sweep, save_table


def _check_outputs(source: Path, output: Path | None, figure: Path | None) -> None:
    targets = [] if output is None else [output / "comparison.json", output / "comparison.csv"]
    if figure is not None:
        if figure.suffix.lower().lstrip(".") not in FIGURE_FORMATS:
            raise ValueError(f"--figure requires one of {FIGURE_FORMATS}")
        targets.append(figure)
    for i, path in enumerate(targets):
        for parent in path.parents:
            if (parent.exists() or parent.is_symlink()) and not parent.is_dir():
                raise ValueError(f"Comparison output parent is not a directory: {parent}")
        if path.is_symlink() or (path.exists() and (not path.is_file() or path.samefile(source))):
            raise ValueError(f"Unsafe comparison output {path}")
        for other in targets[:i]:
            if (path.exists() and other.exists() and path.samefile(other)) or (
                path.resolve() in other.resolve().parents
                or other.resolve() in path.resolve().parents
            ):
                raise ValueError("Comparison outputs must be distinct files")


def _save_report(report: dict[str, Any], output: Path) -> list[str]:
    document, table = output / "comparison.json", output / "comparison.csv"
    metadata = {
        key: report[key]
        for key in (
            "parameter",
            "baseline",
            "metric",
            "steps",
            "confidence",
            "resamples",
            "seed",
            "method",
            "direction",
            "interval_scope",
        )
    }
    rows = [
        {**metadata, **{key: value for key, value in row.items() if key != "differences"}}
        for row in report["comparisons"]
    ]
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True, exist_ok=True)
    document.write_text(payload, encoding="utf-8")
    save_table(rows, table)
    return [str(document), str(table)]


def compare_command(args: argparse.Namespace) -> int:
    """Read one sweep, compare its matched seeds and optionally export JSON and CSV."""
    report = compare_sweep(
        load_sweep(args.sweep),
        args.baseline,
        metric=args.metric,
        confidence=args.confidence,
        resamples=args.resamples,
        seed=args.seed,
    )
    _check_outputs(args.sweep, args.output, args.figure)
    files = [] if args.output is None else _save_report(report, args.output)
    if args.figure is not None:
        import matplotlib

        matplotlib.use("Agg")
        from .visualization.comparison import plot_comparison
        from .visualization.trajectory_plots import save_figure

        files.append(str(save_figure(plot_comparison(report), args.figure)))
    if args.json:
        print(json.dumps({**report, "files": files}, indent=2, allow_nan=False))
        return 0
    count = len(report["seeds"])
    print(
        f"{report['metric']} by {report['parameter']} over {count} matched "
        f"{'seed' if count == 1 else 'seeds'}"
        f" (candidate minus baseline {report['baseline']})"
    )
    for row in report["comparisons"]:
        interval = (
            f"{report['confidence']:.2%} bootstrap interval "
            f"[{row['ci_low']:.6g}, {row['ci_high']:.6g}]"
            if row["ci_low"] is not None
            else "interval unavailable"
        )
        print(f"{row['value']}  mean difference {row['mean_difference']:+.6g}  {interval}")
    for warning in report["warnings"]:
        print(warning)
    for path in files:
        print(path)
    return 0
