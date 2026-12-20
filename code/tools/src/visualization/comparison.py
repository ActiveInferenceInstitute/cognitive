"""Inspect the individual seed differences behind paired sweep estimates."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from . import _style as style


def _signed(x: float) -> str:
    return f"{x:+.3g}".replace("-", "−") if x else "0"


def plot_comparison(report: Mapping[str, Any]) -> Figure:
    """Plot a :func:`cognitive.sweeps.compare_sweep` report against zero change.

    Each dot represents a matched seed. Diamond markers are the means, and the
    whiskers show the pointwise percentile intervals, absent with just one pair.
    Rate differences are converted to percentage points for display only.
    """
    if report.get("kind") != "sweep_comparison" or not report.get("comparisons"):
        raise ValueError("Expected a non-empty sweep comparison")
    rows = report["comparisons"]
    n = len(report["seeds"])
    count = len(rows)
    name = report["metric"]
    rate = name in {
        "belief_accuracy",
        "preference_rate",
        "top_state_accuracy",
        "expected_calibration_error",
    }
    scale = 100 if rate else 1
    unit = "percentage points" if rate else "nats"
    if name == "brier_score":
        unit = "Brier score units"
    metric = (
        "Top-state accuracy"
        if name == "top_state_accuracy"
        else name.replace("_", " ").capitalize()
    )
    parameter = style.short(report["parameter"].replace("_", " ").capitalize())
    baseline = style.short(report["baseline"], 20)
    level = f"{100 * report['confidence']:.4g}%"
    steps = report["steps"]
    detail = (
        f"{parameter} baseline   {baseline}     ·     {steps:,} "
        f"{'step' if steps == 1 else 'steps'} per episode"
    )
    if n == 1:
        detail += "     ·     One matched seed. Interval unavailable."
    else:
        detail += f"     ·     {n:,} matched seeds"
        if n < 10:
            detail += "     ·     Limited sample"
    if count > 30:
        detail += "     ·     Selected labels"

    differences = scale * np.array([row["differences"] for row in rows], dtype=float)
    if n < 1 or differences.shape != (count, n) or not np.isfinite(differences).all():
        raise ValueError("Expected one finite difference per seed and candidate")
    means = scale * np.array([row["mean_difference"] for row in rows], dtype=float)
    if not np.isfinite(means).all():
        raise ValueError("Expected finite mean differences")
    if n > 1:
        bounds = scale * np.array([[row["ci_low"], row["ci_high"]] for row in rows], dtype=float)
        if not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError("Comparison intervals must have finite, ordered bounds")

    fig = style.figure(
        f"{metric}   ·   paired differences", detail, 11.6, min(16, max(3.65, 2.55 + 0.64 * count))
    )
    chart, table = fig.subplots(1, 2, width_ratios=(2.6, 1.1 if n > 1 else 0.45))
    style.panel(chart, parameter, grid=False, key=True)
    style.panel(table, "", grid=False)
    table.set(xticks=[], yticks=[], xlim=(0, 1))
    positions = np.arange(count)
    labeled = positions if count <= 30 else np.linspace(0, count - 1, 22, dtype=int)
    for ax in (chart, table):
        ax.set_ylim(count - 0.5, -0.5)
        if count <= 30:
            for i in positions[::2]:
                ax.axhspan(i - 0.5, i + 0.5, color="#f1f6f5", linewidth=0)
    chart.set_yticks(
        labeled, [style.short(rows[i]["value"], 22) for i in labeled], parse_math=False
    )
    chart.set_xlabel(f"Candidate − baseline ({unit})", labelpad=9)
    chart.xaxis.set_major_locator(MaxNLocator(nbins=7))
    chart.grid(axis="x", color=style.RULE, lw=0.8)
    chart.axvline(0, ls="--", lw=1.4, color=style.CORAL, label="No change", zorder=2)

    # Keep the same seed in the same vertical position for every candidate.
    # The small offsets reveal repeated values without randomizing the picture.
    offsets = np.linspace(-0.12, 0.12, n) if n > 1 else np.zeros(1)
    dense = count > 30
    chart.scatter(
        differences.ravel(),
        (positions[:, None] + offsets - 0.17).ravel(),
        s=6 if dense or n > 100 else 23,
        color=style.TEAL,
        alpha=0.35 if n > 30 else 0.8,
        linewidths=0,
        rasterized=differences.size > 5000,
        label="Seed difference",
        zorder=3,
    )
    y = positions + 0.16
    if n > 1:
        # Draw the endpoints directly. A percentile interval need not contain its mean.
        chart.hlines(
            y,
            bounds[:, 0],
            bounds[:, 1],
            color=style.INK,
            lw=1.3 if dense else 2.4,
            label=f"{level} pointwise bootstrap interval",
            zorder=4,
        )
        chart.vlines(
            bounds.ravel(), y.repeat(2) - 0.08, y.repeat(2) + 0.08, color=style.INK, lw=1.2
        )
    chart.plot(
        means,
        y,
        "D",
        color=style.INK,
        ms=3 if dense else 6.5,
        markeredgecolor="white",
        markeredgewidth=0.7,
        label="Mean",
        zorder=5,
    )
    chart.margins(x=0.065)
    if not np.any(differences):
        chart.set_xticks([0])
    style.legend(chart)

    def column(x: float, title: str, strings: list[str], color: str) -> None:
        table.text(
            x,
            1.02,
            title,
            transform=table.transAxes,
            ha="center",
            va="bottom",
            fontsize=9,
            weight="bold",
            color=style.MUTED,
        )
        for i, text in zip(labeled, strings, strict=True):
            table.text(x, i, text, ha="center", va="center", color=color, fontsize=9)

    column(0.17 if n > 1 else 0.5, "Mean", [_signed(means[i]) for i in labeled], style.INK)
    if n > 1:
        column(
            0.68,
            f"{level} interval",
            [f"[{_signed(bounds[i, 0])},  {_signed(bounds[i, 1])}]" for i in labeled],
            style.MUTED,
        )
    return fig
