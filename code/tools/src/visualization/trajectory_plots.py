"""Scientific figures from recorded episodes, model probabilities and sweeps.

The caller owns each returned figure. :func:`save_figure` writes it and closes
it. All probability images share the same linear scale from zero to one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from ..episodes import ContinuousTrajectory, HierarchicalTrajectory
from ..models.active_inference.generative_model import DiscreteGenerativeModel
from ..simulation import Trajectory
from . import _style as style

CHOICE = style.CORAL
RISK, AMBIGUITY, GAIN, TOTAL = style.TEAL, style.OCHRE, "#687a9e", style.INK
SEQUENTIAL = style.PROBABILITY


def _labels(given: Sequence[str], count: int, prefix: str) -> list[str]:
    return [
        style.short(given[i]) if i < len(given) and given[i].strip() else f"{prefix}{i}"
        for i in range(count)
    ]


def _heading(name: str, steps: int, seed: int) -> str:
    unit = "step" if steps == 1 else "steps"
    return f"{name}   ·   {steps:,} {unit}   ·   seed {style.short(seed, 14)}"


def _probabilities(
    ax: Any,
    probabilities: np.ndarray,
    names: Sequence[str],
    indices: np.ndarray,
    title: str,
    *,
    actions: bool,
) -> None:
    start, size = int(actions), len(indices)
    time = np.arange(start, start + size)
    style.panel(ax, title, grid=False, key=True)
    ax.imshow(
        probabilities.T,
        aspect="auto",
        origin="lower",
        vmin=0,
        vmax=1,
        cmap=SEQUENTIAL,
        interpolation="nearest",
        extent=(start - 0.5, time[-1] + 0.5, -0.5, len(names) - 0.5),
    )
    if size <= 60:
        ax.vlines(time[1:] - 0.5, -0.5, len(names) - 0.5, color="white", alpha=0.4, lw=0.6)
    ax.plot(
        time,
        indices,
        "s" if actions else "o",
        markerfacecolor=CHOICE if actions else "white",
        markeredgecolor="white" if actions else TOTAL,
        markeredgewidth=0.9,
        markersize=np.clip(250 / size, 2, 5.5),
        label="Chosen action" if actions else "True state",
    )
    style.categories(ax, names)
    style.step_ticks(ax, start, int(time[-1]))
    ax.set_xlabel("Step")
    style.legend(ax)


def plot_trajectory(trajectory: Trajectory) -> Figure:
    """Beliefs, choices, free energy and policy posteriors of one episode."""
    steps = trajectory.steps
    states = _labels(trajectory.state_labels, trajectory.beliefs.shape[1], "s")
    actions = _labels(trajectory.action_labels, trajectory.policy_posteriors.shape[1], "a")
    observations = trajectory.observation_labels
    levels = sorted(
        set(range(len(actions)))
        | {int(value) for value in trajectory.observations}
        | {trajectory.preferred_observation}
    )
    positions = {level: index for index, level in enumerate(levels)}
    observed_positions = [positions[int(value)] for value in trajectory.observations]
    preferred = positions[trajectory.preferred_observation]
    paired = []
    for level in levels:
        action = actions[level] if level < len(actions) else ""
        obs = style.short(observations[level]) if level < len(observations) else ""
        label = f"{action} | {obs or f'o{level}'}"
        paired.append(label if len(label) <= 26 else label.replace(" | ", " |\n", 1))

    config = trajectory.config
    detail = (
        f"Method   {style.short(config.get('method', 'unspecified'))}     ·     "
        f"Policy aggregation   {style.short(config.get('policy_aggregation', 'unspecified'))}"
    )
    rows = min(8, max(len(states), len(levels)))
    fig = style.figure(
        _heading("Discrete episode", steps, trajectory.seed),
        detail,
        12.3,
        8.0 + 0.4 * max(0, rows - 4),
        scale=True,
    )
    belief_ax, choice_ax, energy_ax, policy_ax = fig.subplots(2, 2).ravel()
    _probabilities(
        belief_ax,
        trajectory.beliefs,
        states,
        trajectory.states,
        "Beliefs q(s) over time",
        actions=False,
    )
    _probabilities(
        policy_ax,
        trajectory.policy_posteriors,
        actions,
        trajectory.actions,
        "Action posterior P(a)",
        actions=True,
    )

    time = np.arange(1, steps + 1)
    style.panel(choice_ax, "Choices and observations", key=True)
    # A ring around a smaller square keeps both marks visible at coincident indices.
    size = np.clip(360 / steps, 3.5, 9)
    choice_ax.scatter(
        time,
        trajectory.actions,
        marker="s",
        s=(0.46 * size) ** 2,
        color=CHOICE,
        label="Action",
        zorder=4,
    )
    choice_ax.step(time, observed_positions, where="mid", color=style.TEAL, alpha=0.55, lw=1.2)
    choice_ax.scatter(
        time,
        observed_positions,
        s=size**2,
        edgecolor=style.TEAL,
        facecolor="white",
        label="Observation",
        zorder=3,
        linewidth=1.3,
    )
    choice_ax.axhline(preferred, color=style.OCHRE, linestyle="--", label="Preferred observation")
    choice_ax.set(xlabel="Step", ylim=(-0.5, len(levels) - 0.5))
    style.categories(choice_ax, paired, keep=preferred)
    style.step_ticks(choice_ax, 1, steps)
    style.legend(choice_ax)

    style.panel(energy_ax, "Variational free energy per step", key=True)
    for values, color, line, marker, label in (
        (trajectory.free_energy, TOTAL, "-", "o", "Free energy F"),
        (trajectory.complexity, AMBIGUITY, "--", "s", "Complexity"),
        (-trajectory.accuracy, RISK, ":", "D", "−Accuracy"),
    ):
        energy_ax.plot(
            time,
            values,
            color=color,
            ls=line,
            lw=2,
            marker=marker if steps <= 8 else None,
            label=label,
        )
    energy_ax.set(xlabel="Step", ylabel="Nats")
    style.step_ticks(energy_ax, 1, steps)
    style.legend(energy_ax)
    return fig


def plot_efe_components(trajectory: Trajectory, step: int = 0) -> Figure:
    """Risk, ambiguity, total and information gain of each action at one decision."""
    if not 0 <= step < trajectory.steps:
        raise ValueError(f"step must be in [0, {trajectory.steps - 1}], got {step}")
    count = trajectory.efe.shape[1]
    labels = _labels(trajectory.action_labels, count, "a")
    positions = np.arange(count)
    fig = style.figure(
        f"Expected free energy   ·   step {step}",
        "G = risk + ambiguity. Information gain is reported separately.",
        min(15, max(8.8, count * 1.85)),
        5.6,
    )
    ax = fig.subplots()
    style.panel(ax, "One-step predictions by action", key=True)
    for offset, (name, values, colour) in enumerate(
        (
            ("Risk", trajectory.risk[step], RISK),
            ("Ambiguity", trajectory.ambiguity[step], AMBIGUITY),
            ("Expected free energy G", trajectory.efe[step], TOTAL),
            ("Information gain", trajectory.epistemic[step], GAIN),
        )
    ):
        bars = ax.bar(
            positions + (offset - 1.5) * 0.19,
            values,
            0.17,
            label=name,
            color=colour,
            hatch="//" if offset == 3 else None,
            edgecolor="white",
            linewidth=0,
        )
        if count <= 5:
            ax.bar_label(bars, fmt="%.3g", fontsize=8.5, color=TOTAL, padding=4)
    chosen = int(trajectory.actions[step])
    ax.set_ylabel("Nats")
    ticks = style.ticks(count, 12, keep=chosen)
    labels[chosen] += " (chosen)"
    ax.set_xticks(ticks, [labels[i] for i in ticks], parse_math=False)
    ax.get_xticklabels()[list(ticks).index(chosen)].set(color=CHOICE, weight="bold")
    if (count > 3 and max(map(len, labels)) > 17) or count > 8:
        plt.setp(ax.get_xticklabels(), rotation=34, ha="right", rotation_mode="anchor")
    ax.margins(y=0.17)
    style.legend(ax)
    return fig


def plot_sweep(
    summary: Sequence[Mapping[str, Any]],
    metrics: Sequence[str] = ("preference_rate", "belief_accuracy", "mean_free_energy"),
) -> Figure:
    """One panel per metric against the swept value with population SD across seeds."""
    if not summary:
        raise ValueError("summary must not be empty")
    if not metrics:
        raise ValueError("metrics must not be empty")
    parameter = str(summary[0]["parameter"])
    if any(row["parameter"] != parameter for row in summary):
        raise ValueError("A sweep summary must contain only one parameter")
    values = [row["value"] for row in summary]
    numeric = all(isinstance(value, (int, float, np.integer, np.floating)) for value in values)
    labels = [style.short(value, 18) for value in values]
    tilt = not numeric and (max(map(len, labels)) * len(labels) > 32 or len(labels) > 6)
    counts = {row.get("episodes") for row in summary}
    episodes = counts.pop() if len(counts) == 1 else None
    title = f"Sweep of {style.short(parameter.replace('_', ' '))}"
    if episodes:
        title += f"   ·   {episodes} {'episode' if episodes == 1 else 'episodes'} per value"
    data = []
    for metric in metrics:
        means = np.array([float(row[metric]) for row in summary])
        spread = np.array([float(row.get(f"{metric}_std", 0.0)) for row in summary])
        if not np.all(np.isfinite(means)) or not np.all(np.isfinite(spread) & (spread >= 0)):
            raise ValueError(f"{metric} requires finite means and non-negative finite deviations")
        data.append((metric, means, spread))
    band = "Shading shows" if numeric and len(values) > 1 else "Error bars show"
    detail = f"{band} ±1 population standard deviation across seeds."
    if not all(f"{metric}_std" in row for row in summary for metric in metrics):
        detail = "Means by parameter value with ±1 population standard deviation where supplied."
    fig = style.figure(
        title,
        detail,
        max(8.5, 4.2 * len(metrics)),
        5.3 if tilt else 4.6,
    )
    axes = fig.subplots(1, len(metrics), squeeze=False)[0]
    for ax, (metric, means, spread) in zip(axes, data, strict=True):
        rate = metric in ("preference_rate", "belief_accuracy")
        colour = style.TEAL if rate else TOTAL
        style.panel(ax, style.short(metric.replace("_", " ").capitalize(), 32))
        if numeric:
            order = np.argsort(values)
            x = np.asarray(values, dtype=float)[order]
            ax.plot(
                x,
                means[order],
                marker="o",
                color=colour,
                lw=2,
                ms=6,
                markeredgecolor="white",
                zorder=3,
            )
            if len(x) == 1:
                ax.errorbar(x, means, yerr=spread, fmt="none", color=colour, capsize=4)
                ax.set_xticks(x)
            else:
                ax.fill_between(
                    x,
                    (means - spread)[order],
                    (means + spread)[order],
                    color=colour,
                    alpha=0.17,
                    linewidth=0,
                )
                if len(x) <= 7 and min(np.diff(x)) > 0.06 * np.ptp(x):
                    ax.set_xticks(x)
                    if min(np.diff(x)) < 0.12 * np.ptp(x):
                        ax.tick_params(axis="x", labelrotation=55)
                else:
                    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        else:
            ax.bar(range(len(values)), means, width=0.6, yerr=spread, color=colour, capsize=4)
            ticks = style.ticks(len(labels), 9)
            ax.set_xticks(ticks, [labels[i] for i in ticks], parse_math=False)
            if tilt:
                plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
        if rate:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if metric in (
            "mean_free_energy",
            "mean_complexity",
            "mean_accuracy",
            "mean_policy_entropy",
        ):
            ax.set_ylabel("Nats")
        ax.set_xlabel(style.short(parameter.replace("_", " ")))
    return fig


def plot_model(model: DiscreteGenerativeModel) -> Figure:
    """The likelihood A, transition per action, normalized preferences C and prior D."""
    actions = model.num_actions
    matrices = [
        (model.A, "A   Likelihood", "Observation", "State"),
        *(
            (model.B[:, :, i], f"B   Action {i}", "Next state", "Current state")
            for i in range(actions)
        ),
        (model.preferences[:, None], "C   Preferences", "Observation", "softmax(C)"),
        (model.D[:, None], "D   Prior", "State", "P(s)"),
    ]
    cols = len(matrices) if len(matrices) <= 6 else 4
    rows = (len(matrices) + cols - 1) // cols
    fig = style.figure(
        "Generative model",
        "Columns are probability distributions. C shows normalized preferences.",
        max(10.5, cols * 2.45),
        1.0 + rows * 3.5,
        scale=True,
    )
    for i, (array, title, y, x) in enumerate(matrices):
        ax = fig.add_subplot(rows, cols, i + 1)
        style.panel(ax, title, grid=False)
        ax.imshow(array, vmin=0, vmax=1, cmap=SEQUENTIAL, interpolation="nearest", aspect="auto")
        h, w = array.shape
        if max(h, w) <= 5:
            for (row, col), value in np.ndenumerate(array):
                # Black and white cross at the same contrast near this ramp's 0.68.
                ink = "black" if value < 0.68 else "white"
                label = (
                    "<0.01"
                    if 0 < value < 0.005
                    else ">0.99"
                    if 0.995 <= value < 1
                    else f"{value:.2f}"
                )
                ax.text(
                    col,
                    row,
                    label,
                    ha="center",
                    va="center",
                    color=ink,
                    fontsize=9 if w <= 3 else 7.5,
                )
            ax.vlines(np.arange(1, w) - 0.5, -0.5, h - 0.5, color="white", lw=1)
            ax.hlines(np.arange(1, h) - 0.5, -0.5, w - 0.5, color="white", lw=1)
        ax.set(xlabel=x, ylabel=y)
        ax.set_xticks(style.ticks(w, 6) if w > 1 else [])
        ax.set_yticks(style.ticks(h, 7))
    return fig


def save_figure(fig: Figure, path: str | Path, dpi: int = 150) -> Path:
    """Write ``fig`` (format from the suffix), create the folder, and close it."""
    destination = Path(path)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Standalone vector files otherwise encode the wall clock and random SVG IDs.
        suffix = destination.suffix.lower()
        if suffix == ".svg":
            with plt.rc_context({"svg.hashsalt": "cognitive"}):
                fig.savefig(destination, dpi=dpi, metadata={"Date": None})
        elif suffix == ".pdf":
            fig.savefig(destination, dpi=dpi, metadata={"CreationDate": None})
        else:
            fig.savefig(destination, dpi=dpi)
    finally:
        plt.close(fig)
    return destination


def plot_continuous_trajectory(trajectory: ContinuousTrajectory) -> Figure:
    """Draw continuous states, latent beliefs, actions and measured free energy."""
    steps, dimensions = trajectory.actions.shape
    time = trajectory.time
    fig = style.figure(
        _heading("Continuous episode", steps, trajectory.seed),
        f"{dimensions} state dimension{'s' if dimensions != 1 else ''}     ·     "
        f"Time increment   {time[1] - time[0]:.4g}     ·     Beliefs show the position component",
        11,
        8.6,
    )
    states, actions, energy = fig.subplots(3, 1, sharex=True)
    style.panel(states, "States and belief means", key=True)
    style.panel(actions, "Residual actions", key=True)
    style.panel(energy, "Precision-weighted free energy")
    for i in range(dimensions):
        trace = style.trace(i, steps + 1, dimensions)
        states.plot(time, trajectory.states[:, i], label=f"State {i}", **trace)
        states.plot(time, trajectory.belief_means[:, i, 0], "--", label=f"Belief {i}", **trace)
        actions.plot(
            time[1:],
            trajectory.actions[:, i],
            label=f"Action {i}",
            **style.trace(i, steps, dimensions),
        )
    energy.plot(
        time[1:], trajectory.free_energy, color=TOTAL, lw=1.8, marker="o" if steps <= 5 else None
    )
    margin = 0.012 * (time[-1] - time[0])
    energy.set(xlabel="Time", xlim=(time[0] - margin, time[-1] + margin))
    if steps <= 4:
        energy.set_xticks(time)
    style.legend(states, columns=8)
    style.legend(actions, columns=8)
    return fig


def plot_hierarchical_trajectory(trajectory: HierarchicalTrajectory) -> Figure:
    """Draw upper beliefs and decisions aligned with lower states and actions."""
    lower = trajectory.lower
    boundaries = np.append(trajectory.decision_steps, lower.steps)
    count = len(trajectory.goals)
    fig = style.figure(
        _heading("Hierarchical episode", lower.steps, lower.seed),
        f"{count} upper decision{'s' if count != 1 else ''}     ·     "
        "Each diamond marks a goal selection",
        11,
        8.6,
    )
    beliefs, goals, world = fig.subplots(3, 1, sharex=True)
    style.panel(beliefs, "Upper state beliefs", key=True)
    style.panel(goals, "Selected upper goal")
    style.panel(world, "Lower states and actions", key=True)
    for i, values in enumerate(trajectory.upper_beliefs.T):
        beliefs.step(
            boundaries,
            values,
            where="post",
            color=style.SERIES[i % len(style.SERIES)],
            label=f"Upper state {i}",
            lw=1.8,
            marker="osD^"[i % 4] if count <= 32 else None,
            linestyle="-" if i % 2 == 0 else "--",
            ms=4,
        )
    beliefs.set(ylabel="Probability", ylim=(-0.09, 1.09), yticks=[0, 0.5, 1])
    goals.step(
        boundaries,
        np.append(trajectory.goals, trajectory.goals[-1]),
        where="post",
        color=CHOICE,
        lw=2.2,
    )
    goals.scatter(trajectory.decision_steps, trajectory.goals, marker="D", color=CHOICE, s=24)
    n_goals = trajectory.upper_posteriors.shape[1]
    style.categories(goals, [f"Goal {i}" for i in range(n_goals)])
    goals.set_ylim(-0.35, n_goals - 0.65)
    world.step(
        np.arange(lower.steps + 1),
        lower.states,
        where="post",
        label="State",
        color=TOTAL,
        marker="o" if lower.steps <= 60 else None,
        lw=1.8,
        ms=4,
    )
    world.step(
        np.arange(1, lower.steps + 1),
        lower.actions,
        where="mid",
        label="Action",
        color=CHOICE,
        marker="s" if lower.steps <= 60 else None,
        ls="--",
        lw=1.6,
        ms=4,
    )
    world.set(xlabel="World step", ylabel="Index")
    levels = max(lower.beliefs.shape[1], lower.policy_posteriors.shape[1])
    world.set(yticks=style.ticks(levels, 7), ylim=(-0.3, levels - 0.7))
    style.step_ticks(world, 0, lower.steps)
    for ax in (beliefs, goals, world):
        for t in boundaries[1 : -1 : max(1, count // 24)]:
            ax.axvline(t, color="#adbec3", linestyle=":", linewidth=1, zorder=1)
    style.legend(beliefs, columns=6)
    style.legend(world)
    return fig
