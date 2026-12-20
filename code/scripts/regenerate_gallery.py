"""Regenerate the complete gallery from recorded episodes and the RDF page graph."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import shutil
import sys
from importlib.metadata import version
from pathlib import Path

from cognitive.episodes import corridor_hierarchy, run_continuous_episode, run_hierarchical_episode
from cognitive.settings import Settings
from cognitive.simulation import example_model, run_episode
from cognitive.sweeps import compare_sweep, save_sweep, save_table, summarize_sweep, sweep
from Things.Continuous_Generic import ContinuousActiveInference

from .kb_report import compute_report, draw_figures, knowledge_graph

FIGURES = {
    "episode.png": ("plot_trajectory", "Beliefs, true states, actions and free energy."),
    "efe_components.png": ("plot_efe_components", "Expected free energy parts at step 0."),
    "temperature_sweep.png": (
        "plot_sweep",
        "Means and population standard deviations across seeds.",
    ),
    "temperature_comparison.png": (
        "plot_comparison",
        "Paired differences in preference rate relative to the default temperature.",
    ),
    "model.png": ("plot_model", "Likelihood, transition, preference and prior matrices."),
    "continuous.png": (
        "plot_continuous_trajectory",
        "Continuous states, belief means and residual actions.",
    ),
    "hierarchical.png": (
        "plot_hierarchical_trajectory",
        "Upper beliefs and goals against lower states and actions.",
    ),
    "kb_in_degree.png": (
        "in_degree_distribution",
        "Share of pages with at least k incoming links.",
    ),
    "kb_domain_sizes.png": (
        "domain_sizes",
        "Pages per domain and the share of links staying inside.",
    ),
    "kb_domain_links.png": (
        "domain_links",
        "Links from row domain to column domain, colored by log(1 + links).",
    ),
    "kb_relations.png": (
        "relations",
        "The most frequent link relations on a logarithmic scale.",
    ),
}


def gallery_markdown(parameters: dict, report: dict) -> str:
    """Build captions directly from the run parameters and measured graph report."""
    comparison = parameters["comparison"]
    steps, seed, seeds = (parameters[name] for name in ("steps", "seed", "seeds"))
    sections = [
        "---",
        "title: Figure gallery",
        "type: documentation",
        "status: stable",
        "updated: 2026-12-20",
        "semantic_relations:",
        "  - type: documents",
        "    links:",
        '      - "[[AGENTS|Visualization instructions]]"',
        '      - "[[README|Visualization]]"',
        "---",
        "",
        "# Figure gallery",
        "",
        "Every `plot_*` function returns a Matplotlib figure and leaves the backend alone. "
        "`save_figure` writes and closes a figure. Captions and figures are regenerated together.",
        "",
        "```bash",
        "uv run --locked --extra dev python -m scripts.regenerate_gallery --publish"
        f" --steps {steps} --seed {seed} --seeds {seeds}",
        "```",
        "",
        "The command writes recorded data and a hash receipt under `output/gallery`, then copies "
        "the figures and this page into the documentation with `--publish`. Without that option, "
        "it writes only under the chosen `--output` directory.",
        "",
        "## Reproduction parameters",
        "",
        "```json",
        json.dumps(parameters, indent=2),
        "```",
        "",
        f"The individual episodes use seed {seed}. Each temperature uses "
        + (
            f"the same {seeds} seeds, from zero through {seeds - 1}." if seeds > 1 else "seed zero."
        ),
        "",
    ]
    for filename, (function, description) in FIGURES.items():
        sections.extend([f"## `{function}`", "", f"![{description}](figures/{filename})", ""])
        if filename == "episode.png":
            caption = (
                f"The two-state model ran for {steps} step{'s' if steps > 1 else ''}. "
                "White circles mark the true state. In the upper right, a square inside a ring "
                "means the action and observation share an index."
            )
        elif filename == "efe_components.png":
            caption = (
                "The first decision uses the initial beliefs. Add risk and ambiguity to recover "
                "the solid navy total for each action. The hatched bar reports information gain."
            )
        elif filename == "temperature_sweep.png":
            caption = (
                f"Each temperature uses {steps} step{'s' if steps > 1 else ''} per episode. "
                + (
                    "Shading extends one population standard deviation above and below "
                    "the mean across seeds."
                    if seeds > 1
                    else "With a single seed, the shaded band has zero width."
                )
            )
        elif filename == "temperature_comparison.png":
            caption = (
                f"Each dot shows the change in preference rate from temperature "
                f"{comparison['baseline']} to the candidate for the same seed. "
                "Diamonds mark mean differences in percentage points. "
            )
            if seeds > 1:
                caption += (
                    f"Whiskers show {comparison['confidence']:.0%} pointwise percentile intervals "
                    f"from {comparison['resamples']:,} paired bootstrap draws. These exploratory "
                    "intervals apply separately to each candidate."
                )
            else:
                caption += "One matched seed cannot estimate an interval."
        elif filename == "model.png":
            caption = (
                "Read each column as a probability distribution on the same zero-to-one scale. "
                "The two B panels show how the action changes the next state. "
                "The C panel normalizes the log preferences."
            )
        elif filename == "continuous.png":
            caption = (
                f"The continuous episode ran for {parameters['continuous_steps']} steps with "
                f"sensor noise {parameters['continuous_sensor_noise']}. "
                "Solid lines show the underlying state and dashed lines the belief means. "
                "The agent uses residual control in an Euler world."
            )
        elif filename == "hierarchical.png":
            caption = (
                f"The upper controller selects a goal every {parameters['decision_interval']} "
                "world steps. The lower beliefs and physical state persist across decisions."
            )
        elif filename == "kb_in_degree.png":
            caption = (
                f"The graph contains {report['pages']:,} pages and {report['links']:,} "
                f"directed links. The median is {report['median_in_degree']:g} incoming links "
                f"per page and the maximum is {report['max_in_degree']:,}. "
                "The denominator includes pages without incoming links. "
                f"Weakly connected components total {report['weak_components']:,}. "
                f"Isolated pages total {len(report['isolated_pages']):,}."
            )
        elif filename == "kb_domain_sizes.png":
            caption = (
                "Bars count pages. Dots show the fraction of outgoing links in a domain "
                "that lead to another page in the same domain."
            )
        elif filename == "kb_domain_links.png":
            caption = (
                "Rows are sources and columns are targets. Colors encode log(1 + links). "
                "The matrix covers all domains, including any top-level pages."
                + (
                    " Numbers show raw counts. Blank cells have zero links."
                    if len(report["domains"]) <= 15
                    else ""
                )
            )
        else:
            caption = (
                "The chart shows up to twenty relations. Several relations can describe the "
                "same directed link, so the counts can overlap. Connectivity measures describe "
                "the documentation structure and cannot establish scientific validity."
            )
        sections.extend([caption, ""])
    sections.extend(
        [
            "## Saved-data plots",
            "",
            "Use `cognitive plot` on a discrete or continuous `trajectory.json` or on "
            "`hierarchy.json`. The command redraws the recorded run without rerunning inference. "
            "The optional `--step` selects a discrete step for the energy bars. "
            "`plot_model` requires the original model.",
            "",
            "To reproduce the paired comparison, read `sweep.json` from the gallery output. "
            "`comparison.json` retains each difference and the resampling settings.",
            "",
            "```bash",
            "cognitive compare output/gallery/sweep.json "
            f"--baseline {comparison['baseline']} --metric {comparison['metric']} "
            "--figure output/paired.png",
            "```",
            "",
            "`cognitive-kb-report` writes the four knowledge-base figures separately.",
            "",
        ]
    )
    return "\n".join(sections)


def regenerate_gallery(
    root: Path, output: Path, *, steps: int = 30, seed: int = 7, seeds: int = 10
) -> dict:
    """Record source hashes, generate all figures and write matching captions."""
    if min(steps, seeds) < 1 or seed < 0:
        raise ValueError("steps and seeds must be positive; seed must be non-negative")
    graph = knowledge_graph(root)
    report = compute_report(graph)
    import matplotlib

    matplotlib.use("Agg")
    from cognitive.visualization.comparison import plot_comparison
    from cognitive.visualization.trajectory_plots import (
        plot_continuous_trajectory,
        plot_efe_components,
        plot_hierarchical_trajectory,
        plot_model,
        plot_sweep,
        plot_trajectory,
        save_figure,
    )

    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    config = Settings().inference_config()
    model = example_model()
    trajectory = run_episode(model, config, steps, seed=seed)
    trajectory.save_json(output / "trajectory.json")
    temperatures = [0.1, 0.3, 1.0, 3.0]
    rows = sweep(model, config, "temperature", temperatures, steps=steps, seeds=range(seeds))
    summary = summarize_sweep(rows)
    save_sweep(rows, output / "sweep.json")
    save_table(summary, output / "sweep_summary.csv")
    comparison = compare_sweep(rows, baseline=1.0, metric="preference_rate")
    (output / "comparison.json").write_text(
        json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    continuous = run_continuous_episode(
        ContinuousActiveInference(), 100, seed=seed, sensor_noise=0.05
    )
    continuous.save_json(output / "continuous.json")
    hierarchical = run_hierarchical_episode(corridor_hierarchy(), config, config, steps, seed=seed)
    hierarchical.save_json(output / "hierarchy.json")
    # Write and close each figure before constructing the next one.
    save_figure(plot_trajectory(trajectory), figures / "episode.png")
    save_figure(plot_efe_components(trajectory), figures / "efe_components.png")
    save_figure(plot_sweep(summary), figures / "temperature_sweep.png")
    save_figure(plot_comparison(comparison), figures / "temperature_comparison.png")
    save_figure(plot_model(model), figures / "model.png")
    save_figure(plot_continuous_trajectory(continuous), figures / "continuous.png")
    save_figure(plot_hierarchical_trajectory(hierarchical), figures / "hierarchical.png")
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    kb_figures = draw_figures(graph, report, output / "kb", image_format="png", dpi=150)
    for path in kb_figures:
        target = {
            "in_degree_distribution": "kb_in_degree",
            "domain_sizes": "kb_domain_sizes",
            "domain_links": "kb_domain_links",
            "relations": "kb_relations",
        }[path.stem]
        shutil.copyfile(path, figures / f"{target}.png")
    parameters = {
        "steps": steps,
        "seed": seed,
        "temperatures": temperatures,
        "seeds": seeds,
        "comparison": {
            key: comparison[key]
            for key in ("baseline", "metric", "confidence", "resamples", "seed")
        },
        "continuous_steps": len(continuous.actions),
        "continuous_sensor_noise": continuous.config["sensor_noise"],
        "decision_interval": hierarchical.upper_config["decision_interval"],
    }
    (output / "gallery.md").write_text(gallery_markdown(parameters, report), encoding="utf-8")
    package_root = Path(inspect.getfile(Settings)).parent
    source_files = {
        f"code/tools/src/{path.relative_to(package_root)}": path
        for path in package_root.rglob("*.py")
    }
    source_files.update(
        {f"code/scripts/{path.name}": path for path in Path(__file__).parent.glob("*.py")}
    )
    continuous_root = Path(inspect.getfile(ContinuousActiveInference)).parent
    source_files.update(
        {
            f"code/Things/Continuous_Generic/{path.name}": path
            for path in continuous_root.glob("*.py")
        }
    )
    source_files["code/Things/__init__.py"] = continuous_root.parent / "__init__.py"
    source_hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in source_files.items()
    }
    source_hashes.update(
        {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((root / "knowledge_base").rglob("*.md"))
        }
    )
    # A reused directory may also hold past runs and user-authored files.
    artifacts = [
        output / "trajectory.json",
        output / "sweep_summary.csv",
        output / "sweep.json",
        output / "comparison.json",
        output / "continuous.json",
        output / "hierarchy.json",
        output / "report.json",
        output / "gallery.md",
        *(figures / name for name in FIGURES),
        *kb_figures,
    ]
    receipt = {
        "schema_version": 1,
        "parameters": parameters,
        "runtime": {
            "python": sys.version,
            **{
                name: version(name)
                for name in (
                    "cognitive-active-inference",
                    "numpy",
                    "matplotlib",
                    "networkx",
                    "PyYAML",
                )
            },
        },
        "sources": source_hashes,
        "outputs": {
            str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(artifacts)
        },
    }
    (output / "receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


def main(argv: list[str] | None = None) -> int:
    """Generate a gallery; publish only when explicitly requested on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("output/gallery"))
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument(
        "--publish", action="store_true", help="update committed documentation and figures"
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = args.output.resolve()
    receipt = regenerate_gallery(root, output, steps=args.steps, seed=args.seed, seeds=args.seeds)
    if args.publish:
        destination = root / "docs/visualization"
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output / "gallery.md", destination / "gallery.md")
        # A reused output directory may contain unrelated files from an earlier run.
        (destination / "figures").mkdir(exist_ok=True)
        for filename in FIGURES:
            shutil.copyfile(output / "figures" / filename, destination / "figures" / filename)
    print(
        json.dumps(
            {
                "figures": len(FIGURES),
                "receipt": str(output / "receipt.json"),
                "parameters": receipt["parameters"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
