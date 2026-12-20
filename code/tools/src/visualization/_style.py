"""Shared, figure-local styling for scientific episode plots."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

INK, TEAL, CORAL, OCHRE = "#162d42", "#007d78", "#be4a32", "#96600d"
MUTED, RULE = "#465f70", "#d9e2e3"
SERIES = (TEAL, CORAL, "#4d5da6", OCHRE, "#744b85", "#447442", INK)
PROBABILITY = LinearSegmentedColormap.from_list(
    "probability", ("#f1f6f5", "#b8e1d6", "#59b3ae", "#126e78", "#142f48")
)


def short(value: object, limit: int = 24) -> str:
    """Bound label width while keeping distinguishing suffixes such as indices."""
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text
    return f"{text[: limit - 6]}…{text[-5:]}"


def figure(title: str, detail: str, width: float, height: float, *, scale: bool = False) -> Figure:
    """Reserve a fixed physical header so the plot can grow with its data."""
    fig = plt.figure(figsize=(width, height), layout="constrained", facecolor="white")
    fig.get_layout_engine().set(
        rect=(0, 0, 1, 1 - 0.9 / height), w_pad=0.2, h_pad=0.18, wspace=0.045, hspace=0.04
    )
    left = 0.24 / width
    fig.suptitle(
        title,
        x=left,
        y=1 - 0.17 / height,
        ha="left",
        va="top",
        fontsize=17,
        weight="bold",
        color=INK,
        parse_math=False,
    ).set_in_layout(False)
    fig.text(left, 1 - 0.55 / height, detail, va="top", fontsize=10, color=MUTED, parse_math=False)
    for start, end, color, weight in (
        (left, 1 - left, RULE, 0.8),
        (left, left + 0.65 / width, TEAL, 2.5),
    ):
        fig.add_artist(
            Line2D(
                [start, end],
                [1 - 0.86 / height] * 2,
                transform=fig.transFigure,
                color=color,
                linewidth=weight,
                solid_capstyle="butt",
            )
        )
    if scale:
        fig.legend(
            handles=[
                Patch(color=PROBABILITY(float(p)), label=f"{p:g}") for p in np.linspace(0, 1, 5)
            ],
            title="Probability",
            title_fontsize=9,
            fontsize=9,
            labelcolor=INK,
            ncols=5,
            frameon=False,
            handlelength=1,
            handletextpad=0.4,
            columnspacing=1,
            loc="upper right",
            bbox_to_anchor=(1 - left, 1 - 0.19 / height),
            borderaxespad=0,
            borderpad=0,
            alignment="right",
        ).get_title().set_color(MUTED)
    return fig


def panel(ax: Any, title: str, *, grid: bool = True, key: bool = False) -> None:
    """Give each panel a left-aligned title and space for a key above the data."""
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", colors=MUTED, labelsize=9, length=0, pad=6)
    if grid:
        ax.grid(axis="y", color=RULE, linewidth=0.75)
        ax.spines["bottom"].set(visible=True, color=RULE, linewidth=0.8)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(y=0.11)
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set(color=MUTED, fontsize=9, parse_math=False)
    _title(ax, title, 29 if key else 12)


def _title(ax: Any, title: str, pad: int) -> None:
    ax.set_title(
        title,
        loc="center",
        x=0,
        ha="left",
        color=INK,
        pad=pad,
        fontsize=11,
        weight="bold",
        parse_math=False,
    )


def legend(ax: Any, *, columns: int = 4) -> None:
    """Keep the legend entirely above plotted data, including single observations."""
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) > 2 * columns:
        shown = 2 * columns - 2
        handles = [*handles[:shown], Line2D([], [], linestyle="none")]
        labels = [*labels[:shown], f"+ {len(labels) - shown} more"]
    if len(handles) > columns:
        _title(ax, ax.get_title(), 45)
    ax.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        ncols=columns,
        borderaxespad=0,
        fontsize=8.5,
        frameon=False,
        labelcolor=MUTED,
        handlelength=1.7,
        handletextpad=0.45,
        columnspacing=1.3,
        borderpad=0,
        markerscale=1.15,
    )


def step_ticks(ax: Any, start: int, stop: int) -> None:
    """Choose integer ticks within the recording, including the one-step case."""
    ax.set_xlim(start - 0.5, stop + 0.5)
    if stop - start <= 8:
        ax.set_xticks(range(start, stop + 1))
    else:
        ticks = MaxNLocator(nbins=7, integer=True).tick_values(start, stop)
        # Always show the endpoints. Omit nearby interior ticks that would collide.
        gap = 0.085 * (stop - start)
        inside = ticks[(ticks >= start + gap) & (ticks <= stop - gap)]
        ax.set_xticks([start, *inside, stop])


def ticks(count: int, limit: int, *, keep: int | None = None) -> np.ndarray:
    """Thin labels on dense axes while retaining a selected row or column."""
    index = np.linspace(0, count - 1, min(limit, count), dtype=int)
    if keep is not None and keep not in index:
        # Preserve the endpoints while making room for a nearby high-priority tick.
        index[1 + np.argmin(np.abs(index[1:-1] - keep))] = keep
    return index


def categories(ax: Any, names: Sequence[str], *, keep: int | None = None) -> None:
    """Keep recorded names literal, even when they contain math delimiters."""
    index = ticks(len(names), 8, keep=keep)
    ax.set_yticks(index, [names[i] for i in index], parse_math=False)


def trace(index: int, samples: int, dimensions: int) -> dict[str, Any]:
    """Stagger markers so traces of coincident dimensions remain visible."""
    stride = max(dimensions, samples // 10)
    return dict(
        color=SERIES[index % len(SERIES)],
        marker="osD^vP*"[index % 7],
        markevery=(index * stride // dimensions % samples, stride),
        ms=5,
        markeredgecolor="white",
        markeredgewidth=0.55,
        linewidth=1.6,
    )
