"""Portable episode reports built from validated arrays and local package resources."""

from __future__ import annotations

from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile

from jinja2 import Environment, StrictUndefined

from ..recordings import Recording, parse_trajectory, summarize_trajectory
from .diagnostics import analyze_trajectory


def write_report(
    records: Mapping[str, Recording],
    output: str | Path,
    *,
    title: str = "Episode explorer",
) -> Path:
    """Write one interactive, self-contained HTML file with downloadable records.

    Names, labels and titles are plain text. Only packaged code and style are
    executable. All records are validated before the destination is replaced.
    """
    destination = Path(output)
    if destination.suffix.lower() != ".html":
        raise ValueError("Report output must be an .html file")
    if not records:
        raise ValueError("A report needs at least one recording")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("A report title must be nonempty")
    bundle = []
    for name, record in records.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each recording needs a nonempty name")
        validated = parse_trajectory(record.to_dict())
        summary = summarize_trajectory(validated)
        bundle.append(
            {
                "name": name,
                "summary": summary,
                "seed": str(summary["seed"]),
                "scores": analyze_trajectory(validated),
                "record": validated.to_dict(),
            }
        )
    resources = files(__package__)
    environment = Environment(autoescape=True, undefined=StrictUndefined)
    environment.policies["json.dumps_kwargs"] = {"allow_nan": False, "separators": (",", ":")}
    template = environment.from_string(
        resources.joinpath("report.html").read_text(encoding="utf-8")
    )
    content = template.render(
        # A str subclass can implement __html__ and bypass template escaping.
        title=str.__str__(title),
        runs=bundle,
        theme=resources.joinpath("report.css").read_text(encoding="utf-8"),
        script="\n".join(
            resources.joinpath(f).read_text(encoding="utf-8") for f in ("chart.js", "report.js")
        ),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content.encode("utf-8"))
            stream.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


def demo_recordings() -> dict[str, Recording]:
    """Run four fixed, seeded examples independently of local configuration."""
    import numpy as np
    from Things.Continuous_Generic import ContinuousActiveInference

    from ..episodes import corridor_hierarchy, run_continuous_episode, run_hierarchical_episode
    from ..settings import Settings
    from ..simulation import corridor_model, example_model, run_episode

    settings = Settings()
    policy = settings.inference_config(learning_rate=1.0, temporal_horizon=2)
    labels = {
        "states": ["West", "Center", "East", "Goal"],
        "observations": ["West", "Center", "East", "Goal"],
        "actions": ["Left", "Stay", "Right"],
    }
    return {
        "Corridor": run_episode(corridor_model(), policy, 48, seed=7, labels=labels),
        "Noisy sensor": run_episode(
            example_model(),
            policy,
            48,
            seed=7,
            process=example_model(sensor_noise=0.38),
            labels={
                "states": ["Dark", "Light"],
                "actions": ["Stay", "Flip"],
                "observations": ["Dim", "Bright"],
            },
        ),
        "Changing goals": run_hierarchical_episode(
            corridor_hierarchy(),
            policy,
            policy,
            53,
            seed=8,
            decision_interval=6,
        ),
        "Continuous tracking": run_continuous_episode(
            ContinuousActiveInference(n_states=2, n_obs=2, dt=0.04, alpha=0.2),
            120,
            seed=42,
            initial_state=np.array([1.0, -0.5]),
            process_noise=0.12,
            sensor_noise=0.06,
            control_gain=0.15,
        ),
    }
