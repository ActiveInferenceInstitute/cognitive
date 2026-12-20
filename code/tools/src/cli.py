"""Simulate, explain and compare Active Inference experiments.

Run cognitive COMMAND --help for options. Invalid input exits with code 2.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import _commands as runners
from ._analysis_cli import explain_command, report_command
from ._sweep_cli import compare_command
from .sweeps import SWEEP_METRICS, SWEEPABLE


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, help="YAML settings (default: ./config.yaml if any)")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override one setting, for example simulation.steps=50 (repeatable)",
    )


def _model_arguments(parser: argparse.ArgumentParser) -> None:
    _common(parser)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model", type=Path, help="YAML generative model")
    models.add_argument(
        "--builtin",
        choices=("two_state", "corridor"),
        default="two_state",
        help="built-in generative model (default: two_state)",
    )


def _simulation_arguments(parser: argparse.ArgumentParser) -> None:
    _model_arguments(parser)
    parser.add_argument("--output", type=Path, help="output directory (default: output.directory)")
    parser.add_argument("--no-figures", action="store_true", help="write tables and JSON only")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cognitive", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    show = commands.add_parser("settings", help="print the resolved settings")
    _common(show)
    show.add_argument("--json", action="store_true", help="print JSON instead of YAML-like text")

    simulate = commands.add_parser("simulate", help="run one episode")
    _simulation_arguments(simulate)
    simulate.add_argument("--steps", type=int, help="override simulation.steps")
    simulate.add_argument("--seed", type=int, help="override simulation.seed")

    sweeping = commands.add_parser("sweep", help="vary one inference parameter")
    _simulation_arguments(sweeping)
    sweeping.add_argument("--parameter", required=True, choices=sorted(SWEEPABLE))
    sweeping.add_argument("--values", required=True, help="comma-separated values to try")
    sweeping.add_argument("--seeds", type=int, default=5, help="episodes per value (default 5)")
    sweeping.add_argument(
        "--diagnostics",
        action="store_true",
        help="also score state accuracy, Brier score and calibration error",
    )
    sweeping.add_argument("--steps", type=int, help="override simulation.steps")

    compare = commands.add_parser("compare", help="compare saved sweep values by paired seed")
    compare.add_argument("sweep", type=Path, help="saved sweep.json")
    compare.add_argument("--baseline", required=True, help="reference parameter value")
    compare.add_argument("--metric", choices=SWEEP_METRICS, default="mean_free_energy")
    compare.add_argument(
        "--confidence", type=float, default=0.95, help="interval level (default 0.95)"
    )
    compare.add_argument(
        "--resamples", type=int, default=10000, help="paired bootstrap draws (default 10000)"
    )
    compare.add_argument("--seed", type=int, default=0, help="resampling seed (default 0)")
    compare.add_argument(
        "--output", type=Path, help="directory for comparison.json and comparison.csv"
    )
    compare.add_argument("--figure", type=Path, help="save the paired comparison plot to this path")
    compare.add_argument("--json", action="store_true", help="print comparison as JSON")

    explain = commands.add_parser("explain", help="explain action probabilities without sampling")
    _model_arguments(explain)
    explain.add_argument("--beliefs", help="comma-separated state weights (default model D)")
    explain.add_argument("--prior", help="comma-separated action weights (default model E)")
    explain.add_argument("--json", action="store_true", help="print the complete plan as JSON")

    report = commands.add_parser("report", help="build an interactive offline episode explorer")
    report.add_argument(
        "trajectories", type=Path, nargs="*", help="one or more saved trajectory files"
    )
    report.add_argument(
        "--demo", action="store_true", help="use four built-in examples instead of files"
    )
    report.add_argument("--title", default="Episode explorer", help="page heading")
    report.add_argument("--output", type=Path, required=True, help="destination .html file")
    report.add_argument("--json", action="store_true", help="print report metadata as JSON")

    inspect = commands.add_parser("inspect", help="validate and summarize a saved trajectory")
    inspect.add_argument("trajectory", type=Path, help="saved trajectory.json or hierarchy.json")
    inspect.add_argument(
        "--diagnostics", action="store_true", help="include calibration or tracking errors"
    )
    inspect.add_argument("--json", action="store_true", help="print summary as JSON")

    plotting = commands.add_parser("plot", help="redraw a saved trajectory")
    _common(plotting)
    plotting.add_argument("trajectory", type=Path, help="saved trajectory.json or hierarchy.json")
    plotting.add_argument("--output", type=Path, help="output directory")
    plotting.add_argument(
        "--step", type=int, help="discrete step for expected free energy bars (default 0)"
    )
    plotting.add_argument("--json", action="store_true", help="print written files as JSON")

    for name in ("continuous", "hierarchical"):
        episode = commands.add_parser(name, help=f"run a {name} episode")
        _common(episode)
        episode.add_argument("--steps", type=int, help="number of world steps")
        episode.add_argument("--seed", type=int, help="random seed")
        episode.add_argument("--output", type=Path, help="output directory")
        episode.add_argument("--no-figures", action="store_true", help="write data only")
        episode.add_argument("--json", action="store_true", help="print output files as JSON")
        if name == "continuous":
            episode.add_argument("--dt", type=float, default=0.01, help="world time step")
            episode.add_argument("--alpha", type=float, default=0.1, help="belief update rate")
            episode.add_argument(
                "--process-noise", type=float, default=0.0, help="world noise scale"
            )
            episode.add_argument(
                "--control-gain", type=float, default=1.0, help="residual action gain"
            )
            episode.add_argument(
                "--sensor-noise",
                type=float,
                default=0.0,
                help="observation noise standard deviation",
            )
        else:
            episode.add_argument(
                "--decision-interval", type=int, default=5, help="world steps per upper decision"
            )

    commands.add_parser(
        "benchmark",
        help="time the runtime components (arguments after the command go to the benchmark)",
        add_help=False,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        if arguments[:1] == ["benchmark"]:
            from .benchmarks import main as benchmark_main

            return benchmark_main(arguments[1:])
        args = build_parser().parse_args(arguments)
        handlers = {
            "report": report_command,
            "explain": explain_command,
            "compare": compare_command,
            "settings": runners._settings_command,
            "simulate": runners._simulate_command,
            "sweep": runners._sweep_command,
            "plot": runners._plot_command,
            "inspect": runners._inspect_command,
            "continuous": runners._episode_command,
            "hierarchical": runners._episode_command,
        }
        return handlers[args.command](args)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
