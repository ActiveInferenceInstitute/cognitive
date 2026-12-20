"""Run episodes and sweeps, or inspect the results from disk."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .settings import Settings, load_settings
from .simulation import corridor_model, example_model, load_model, run_episode
from .sweeps import save_sweep, save_table, summarize_sweep, sweep


def _overrides(pairs: Sequence[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for pair in pairs:
        key, separator, value = pair.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"--set expects SECTION.KEY=VALUE, got {pair!r}")
        parsed[key.strip()] = value.strip()
    return parsed


def _resolve(args: argparse.Namespace) -> Settings:
    overrides = _overrides(args.set)
    for option, key in (("steps", "simulation.steps"), ("seed", "simulation.seed")):
        value = getattr(args, option, None)
        if value is not None:
            overrides[key] = str(value)
    return load_settings(args.config, overrides=overrides)


def _model(args: argparse.Namespace) -> tuple[Any, dict[str, list[str]]]:
    if args.model:
        return load_model(args.model)
    if args.builtin == "corridor":
        return corridor_model(), {
            "states": [f"cell {i}" for i in range(4)],
            "observations": [f"cell {i}" for i in range(4)],
            "actions": ["left", "stay", "right"],
        }
    return example_model(), {
        "states": ["dark", "light"],
        "actions": ["stay", "flip"],
        "observations": ["dim", "bright"],
    }


def _output(args: argparse.Namespace, settings: Settings) -> Path:
    return args.output or Path(settings.output.directory)


def _use_agg() -> None:
    import matplotlib

    matplotlib.use("Agg")


def _settings_command(args: argparse.Namespace) -> int:
    settings = _resolve(args)
    if args.json:
        print(json.dumps(settings.to_dict(), indent=2))
    else:
        for section, values in settings.to_dict().items():
            print(f"{section}:")
            for key, value in values.items():
                print(f"  {key}: {value}")
    return 0


def _simulate_command(args: argparse.Namespace) -> int:
    settings = _resolve(args)
    model, labels = _model(args)
    config = settings.inference_config()
    trajectory = run_episode(
        model, config, settings.simulation.steps, seed=settings.simulation.seed, labels=labels
    )
    out = _output(args, settings)
    written = [
        trajectory.save_json(out / "trajectory.json"),
        trajectory.save_csv(out / "trajectory.csv"),
    ]
    if not args.no_figures:
        _use_agg()
        from .visualization.trajectory_plots import (
            plot_efe_components,
            plot_model,
            plot_trajectory,
            save_figure,
        )

        suffix, dpi = settings.output.figure_format, settings.output.dpi
        written += [
            save_figure(plot_trajectory(trajectory), out / f"episode.{suffix}", dpi),
            save_figure(plot_efe_components(trajectory, 0), out / f"efe_step0.{suffix}", dpi),
            save_figure(plot_model(model), out / f"model.{suffix}", dpi),
        ]
    result = {"summary": trajectory.summary(), "files": [str(path) for path in written]}
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for key, value in result["summary"].items():
            print(f"{key}: {value}")
        for path in result["files"]:
            print(path)
    return 0


def _sweep_command(args: argparse.Namespace) -> int:
    settings = _resolve(args)
    model, _ = _model(args)
    if args.seeds < 1:
        raise ValueError("--seeds must be at least one")
    values: list[Any] = [item.strip() for item in args.values.split(",")]
    if not any(values):
        raise ValueError("--values must list at least one value")
    if not all(values):
        raise ValueError("--values contains an empty entry")
    rows = sweep(
        model,
        settings.inference_config(),
        args.parameter,
        values,
        steps=settings.simulation.steps,
        diagnostics=args.diagnostics,
        seeds=range(settings.simulation.seed, settings.simulation.seed + args.seeds),
    )
    summary = summarize_sweep(rows)
    out = _output(args, settings)
    written = [
        save_sweep(rows, out / "sweep.json"),
        save_table([row.flat() for row in rows], out / "sweep_episodes.csv"),
        save_table(summary, out / "sweep_summary.csv"),
    ]
    if not args.no_figures:
        _use_agg()
        from .visualization.trajectory_plots import plot_sweep, save_figure

        written.append(
            save_figure(
                plot_sweep(summary),
                out / f"sweep.{settings.output.figure_format}",
                settings.output.dpi,
            )
        )
    result = {"summary": summary, "files": [str(path) for path in written]}
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for row in summary:
            print(
                f"{row['parameter']}={row['value']}: preference_rate={row['preference_rate']:.3f} "
                f"belief_accuracy={row['belief_accuracy']:.3f} "
                f"mean_free_energy={row['mean_free_energy']:.3f}"
            )
        for path in result["files"]:
            print(path)
    return 0


def _inspect_command(args: argparse.Namespace) -> int:
    """Validate an existing run without reading settings or writing output."""
    from .recordings import load_trajectory, summarize_trajectory

    record = load_trajectory(args.trajectory)
    summary = summarize_trajectory(record)
    if args.diagnostics:
        from .analysis import analyze_trajectory

        summary["diagnostics"] = analyze_trajectory(record)
    if args.json:
        print(json.dumps(summary, indent=2, allow_nan=False))
    else:
        for key, value in summary.items():
            print(f"{key}: {value}")
    return 0


def _plot_command(args: argparse.Namespace) -> int:
    """Load recorded data and render it without running inference again."""
    from .episodes import ContinuousTrajectory, HierarchicalTrajectory
    from .recordings import load_trajectory

    settings = _resolve(args)
    trajectory = load_trajectory(args.trajectory)
    step = args.step if args.step is not None else 0
    if isinstance(trajectory, ContinuousTrajectory):
        if args.step is not None:
            raise ValueError("--step applies only to discrete actions")
        lower = None
    else:
        lower = trajectory.lower if isinstance(trajectory, HierarchicalTrajectory) else trajectory
        if not 0 <= step < lower.steps:
            raise ValueError(f"step must be in [0, {lower.steps - 1}]")

    _use_agg()
    from .visualization.trajectory_plots import (
        plot_continuous_trajectory,
        plot_efe_components,
        plot_hierarchical_trajectory,
        plot_trajectory,
        save_figure,
    )

    out = _output(args, settings)
    suffix, dpi = settings.output.figure_format, settings.output.dpi
    if isinstance(trajectory, ContinuousTrajectory):
        figure = plot_continuous_trajectory(trajectory)
    elif isinstance(trajectory, HierarchicalTrajectory):
        figure = plot_hierarchical_trajectory(trajectory)
    else:
        figure = plot_trajectory(trajectory)
    files = [save_figure(figure, out / f"episode.{suffix}", dpi)]
    if lower is not None:
        files.append(
            save_figure(plot_efe_components(lower, step), out / f"efe_step{step}.{suffix}", dpi)
        )
    paths = [str(path) for path in files]
    print(json.dumps({"files": paths}, indent=2) if args.json else "\n".join(paths))
    return 0


def _episode_command(args: argparse.Namespace) -> int:
    """Run the configured continuous or two-level corridor example."""
    from Things.Continuous_Generic import ContinuousActiveInference

    from .episodes import corridor_hierarchy, run_continuous_episode, run_hierarchical_episode

    settings = _resolve(args)
    out = _output(args, settings)
    if args.command == "continuous":
        continuous = run_continuous_episode(
            ContinuousActiveInference(dt=args.dt, alpha=args.alpha),
            settings.simulation.steps,
            seed=settings.simulation.seed,
            sensor_noise=args.sensor_noise,
            process_noise=args.process_noise,
            control_gain=args.control_gain,
        )
        written = [
            continuous.save_json(out / "trajectory.json"),
            continuous.save_csv(out / "trajectory.csv"),
        ]
        if not args.no_figures:
            _use_agg()
            from .visualization.trajectory_plots import plot_continuous_trajectory, save_figure

            written.append(
                save_figure(
                    plot_continuous_trajectory(continuous),
                    out / f"episode.{settings.output.figure_format}",
                    settings.output.dpi,
                )
            )
    else:
        hierarchical = run_hierarchical_episode(
            corridor_hierarchy(),
            settings.inference_config(),
            settings.inference_config(),
            settings.simulation.steps,
            seed=settings.simulation.seed,
            decision_interval=args.decision_interval,
        )
        written = [
            hierarchical.save_json(out / "hierarchy.json"),
            hierarchical.lower.save_json(out / "trajectory.json"),
            hierarchical.lower.save_csv(out / "trajectory.csv"),
        ]
        if not args.no_figures:
            _use_agg()
            from .visualization.trajectory_plots import plot_hierarchical_trajectory, save_figure

            written.append(
                save_figure(
                    plot_hierarchical_trajectory(hierarchical),
                    out / f"episode.{settings.output.figure_format}",
                    settings.output.dpi,
                )
            )
    paths = [str(path) for path in written]
    print(json.dumps({"files": paths}, indent=2) if args.json else "\n".join(paths))
    return 0
