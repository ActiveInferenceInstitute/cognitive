"""Build the executable Cognitive Active Inference manuscript."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from cognitive import __version__
from cognitive.models.active_inference.base import ModelState
from cognitive.models.active_inference.dispatcher import ActiveInferenceDispatcher, InferenceConfig
from cognitive.models.active_inference.generative_model import DiscreteGenerativeModel
from Things.Continuous_Generic import ContinuousActiveInference

from scripts.check_markdown_links import local_file_path
from scripts.markdown_fences import iter_fenced_blocks

TOKEN_PATTERN = re.compile(r"\{\{([A-Z][A-Z0-9_]*)\}\}")


def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError("Manuscript configuration must be a mapping")
    expected = {"paper", "authors", "publication", "keywords", "metadata", "render", "experiment"}
    unknown = set(config).difference(expected)
    if unknown:
        raise ValueError(f"Unknown manuscript configuration fields: {sorted(unknown)}")
    required = {"paper", "authors", "publication", "keywords", "metadata", "render", "experiment"}
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Missing manuscript configuration fields: {sorted(missing)}")
    section_fields = {
        "paper": {"title", "subtitle", "version", "date"},
        "publication": {"repository", "license"},
        "metadata": {"language", "audience"},
        "render": {"formats"},
    }
    section_required = {
        "paper": {"title", "version", "date"},
        "publication": {"repository", "license"},
        "metadata": {"language", "audience"},
        "render": {"formats"},
    }
    for section, allowed in section_fields.items():
        value = config[section]
        if not isinstance(value, dict):
            raise ValueError(f"{section} must be a mapping")
        unknown_section = set(value).difference(allowed)
        if unknown_section:
            raise ValueError(f"Unknown {section} fields: {sorted(unknown_section)}")
        missing_section = section_required[section].difference(value)
        if missing_section:
            raise ValueError(f"Missing {section} fields: {sorted(missing_section)}")
    authors = config["authors"]
    if not isinstance(authors, list) or not authors:
        raise ValueError("authors must be a non-empty list")
    for author in authors:
        if not isinstance(author, dict):
            raise ValueError("each author must be a mapping")
        unknown_author = set(author).difference({"name", "affiliation", "corresponding"})
        if unknown_author:
            raise ValueError(f"Unknown author fields: {sorted(unknown_author)}")
        for field in ("name", "affiliation"):
            if field == "name" or field in author:
                value = author.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"author {field} must be non-empty text")
    keywords = config["keywords"]
    if not isinstance(keywords, list) or not all(isinstance(item, str) for item in keywords):
        raise ValueError("keywords must be a list of strings")
    formats = config["render"].get("formats")
    if not isinstance(formats, dict) or set(formats) != {"markdown", "html", "pdf"}:
        raise ValueError("render.formats must define markdown, html, and pdf")
    if not all(isinstance(value, bool) for value in formats.values()):
        raise ValueError("render.formats values must be boolean")
    experiment = config["experiment"]
    if not isinstance(experiment, dict):
        raise ValueError("experiment must be a mapping")
    experiment_keys = {"seed", "horizon", "observations", "model", "continuous_steps"}
    unknown_experiment = set(experiment).difference(experiment_keys)
    if unknown_experiment:
        raise ValueError(f"Unknown experiment fields: {sorted(unknown_experiment)}")
    if type(experiment.get("seed")) is not int or experiment["seed"] < 0:
        raise ValueError("experiment.seed must be a non-negative integer")
    if type(experiment.get("horizon")) is not int or experiment["horizon"] < 1:
        raise ValueError("experiment.horizon must be positive")
    observations = experiment.get("observations")
    if not isinstance(observations, list) or not observations:
        raise ValueError("experiment.observations must be a non-empty list")
    if any(type(value) is not int or value < 0 for value in observations):
        raise ValueError("experiment.observations must contain non-negative integer indices")
    if not isinstance(experiment.get("model"), dict):
        raise ValueError("experiment.model must be a mapping")
    continuous_steps = experiment.get("continuous_steps")
    if type(continuous_steps) is not int or continuous_steps < 2:
        raise ValueError("experiment.continuous_steps must be at least two")
    return config


def _model_and_results(config: dict[str, Any]) -> tuple[DiscreteGenerativeModel, dict[str, Any]]:
    experiment = config["experiment"]
    model = DiscreteGenerativeModel.from_config(experiment["model"])
    observations = experiment["observations"]
    if any(value < 0 or value >= model.num_observations for value in observations):
        raise ValueError("experiment.observations contains an out-of-range observation")
    methods = ("variational", "mean_field", "sampling")
    beliefs: dict[str, list[list[float]]] = {}
    policies: dict[str, list[float]] = {}
    state = ModelState(model.D.copy(), model.E.copy(), 1.0, 0.0, 0.0)
    for method in methods:
        dispatcher = ActiveInferenceDispatcher(
            InferenceConfig(
                method=method,
                policy_type="discrete",
                temporal_horizon=int(experiment["horizon"]),
                learning_rate=0.5,
                precision_init=1.0,
                num_samples=256,
                policy_limit=4096,
                seed=int(experiment["seed"]),
            ),
            model,
        )
        current = state.copy()
        trajectory = [current.beliefs.tolist()]
        for observation in observations:
            current.beliefs = dispatcher.dispatch_belief_update(observation, current)
            trajectory.append(current.beliefs.tolist())
        beliefs[method] = trajectory
        policies[method] = dispatcher.dispatch_policy_inference(current).tolist()

    # Expected free energy is evaluated at the belief the agent actually holds
    # after the observation sequence, not at the prior D. From a uniform prior
    # every column-stochastic transition in this experiment predicts the same
    # state distribution, so a decomposition taken at D is identical for every
    # action and shows nothing about the choice between them.
    efe_beliefs = np.asarray(beliefs["variational"][-1], dtype=float)
    efe = [model.expected_free_energy(efe_beliefs, action) for action in range(model.num_actions)]
    continuous = ContinuousActiveInference(
        n_states=model.num_states,
        n_obs=model.num_observations,
        n_orders=3,
        seed=int(experiment["seed"]),
    )
    continuous_time: list[float] = []
    continuous_beliefs: list[list[float]] = []
    for index in range(int(experiment["continuous_steps"])):
        observation_index = observations[index % len(observations)]
        observation = np.zeros(model.num_observations, dtype=float)
        observation[observation_index] = 1.0
        continuous_time.append(float(continuous.state.time))
        continuous_beliefs.append(continuous.state.belief_means[:, 0].tolist())
        continuous.step(observation)

    policy_count = model.num_actions ** int(experiment["horizon"])
    return model, {
        "methods": list(methods),
        "observations": observations,
        "beliefs": beliefs,
        "policies": policies,
        "efe": efe,
        "efe_beliefs": efe_beliefs.tolist(),
        "continuous_time": continuous_time,
        "continuous_beliefs": continuous_beliefs,
        "policy_count": policy_count,
    }


def _save_figures(
    output: Path, model: DiscreteGenerativeModel, results: dict[str, Any]
) -> list[dict[str, Any]]:
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    registry: list[dict[str, Any]] = []

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method in results["methods"]:
        trajectory = np.asarray(results["beliefs"][method], dtype=float)
        ax.plot(trajectory[:, 0], label=f"{method}: state 0")
        if model.num_states > 1:
            ax.plot(trajectory[:, 1], linestyle="--", label=f"{method}: state 1")
    ax.set_xlabel("Observation update")
    ax.set_ylabel("Posterior belief")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Exact Bayesian posterior under three inference paths")
    ax.legend(fontsize="small", ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "belief_updates.png", dpi=180)
    plt.close(fig)
    registry.append(
        {
            "label": "fig:belief_updates",
            "file": "figures/belief_updates.png",
            "source": "build_manuscript.py",
        }
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(model.num_actions)
    width = 0.8 / len(results["methods"])
    for index, method in enumerate(results["methods"]):
        ax.bar(x + (index - 1) * width, results["policies"][method], width, label=method)
    ax.set_xlabel("First action")
    ax.set_ylabel("Policy probability")
    ax.set_xticks(x, [str(value) for value in x])
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Normalized policy distributions")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "policy_distributions.png", dpi=180)
    plt.close(fig)
    registry.append(
        {
            "label": "fig:policy_distributions",
            "file": "figures/policy_distributions.png",
            "source": "build_manuscript.py",
        }
    )

    # Risk and ambiguity are stacked because they sum to the total; the
    # epistemic gain sits apart because it is a diagnostic already contained in
    # ambiguity, not a third addend. Plotting it as a negative bar alongside the
    # other two would restate the double-counting corrected in 1.1.0.
    efe = np.asarray(results["efe"], dtype=float)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.15, efe[:, 1], 0.3, label="risk")
    ax.bar(x - 0.15, efe[:, 2], 0.3, bottom=efe[:, 1], label="ambiguity")
    ax.bar(
        x + 0.2,
        efe[:, 3],
        0.3,
        color="0.55",
        label="information gain (diagnostic)",
    )
    ax.plot(x - 0.15, efe[:, 0], "k_", markersize=22, label="total $G$")
    ax.set_xlabel("Action")
    ax.set_ylabel("Expected free-energy component")
    ax.set_xticks(x, [str(value) for value in x])
    ax.set_title("Expected free energy: risk plus ambiguity, with epistemic gain")
    # Headroom keeps the legend clear of the bars rather than over them.
    ax.set_ylim(0.0, float(max(efe[:, 0].max(), efe[:, 3].max())) * 1.45)
    ax.legend(fontsize=8, loc="upper center", ncol=2, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "efe_decomposition.png", dpi=180)
    plt.close(fig)
    registry.append(
        {
            "label": "fig:efe_decomposition",
            "file": "figures/efe_decomposition.png",
            "source": "build_manuscript.py",
        }
    )

    continuous_beliefs = np.asarray(results["continuous_beliefs"], dtype=float)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for state in range(continuous_beliefs.shape[1]):
        ax.plot(results["continuous_time"], continuous_beliefs[:, state], label=f"state {state}")
    ax.set_xlabel("Time")
    ax.set_ylabel("Generalized-coordinate mean")
    ax.set_title("Continuous precision-weighted belief dynamics")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "continuous_trajectory.png", dpi=180)
    plt.close(fig)
    registry.append(
        {
            "label": "fig:continuous_trajectory",
            "file": "figures/continuous_trajectory.png",
            "source": "build_manuscript.py",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    axes[0].imshow(model.A, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[0].set_title("A: observation")
    axes[1].imshow(model.B[:, :, 0], cmap="viridis", vmin=0.0, vmax=1.0)
    axes[1].set_title("B: action 0")
    axes[2].imshow(model.B[:, :, min(1, model.num_actions - 1)], cmap="viridis", vmin=0.0, vmax=1.0)
    axes[2].set_title("B: action 1")
    for axis in axes:
        axis.set_xlabel("column")
        axis.set_ylabel("row")
    fig.suptitle("Validated generative-model matrices")
    fig.tight_layout()
    fig.savefig(figure_dir / "model_matrices.png", dpi=180)
    plt.close(fig)
    registry.append(
        {
            "label": "fig:model_matrices",
            "file": "figures/model_matrices.png",
            "source": "build_manuscript.py",
        }
    )
    return registry


def _variables(
    config: dict[str, Any],
    model: DiscreteGenerativeModel,
    results: dict[str, Any],
    figure_count: int,
) -> dict[str, str]:
    experiment = config["experiment"]
    return {
        "MODEL_STATES": str(model.num_states),
        "MODEL_OBSERVATIONS": str(model.num_observations),
        "MODEL_ACTIONS": str(model.num_actions),
        "MODEL_A_SHAPE": str(tuple(model.A.shape)),
        "MODEL_B_SHAPE": str(tuple(model.B.shape)),
        "HORIZON": str(experiment["horizon"]),
        "SEED": str(experiment["seed"]),
        "OBS_SEQUENCE": ", ".join(str(value) for value in results["observations"]),
        "POLICY_COUNT": str(results["policy_count"]),
        "METHOD_COUNT": str(len(results["methods"])),
        "FIGURE_COUNT": str(figure_count),
        "PACKAGE_VERSION": __version__,
        "EFE_BELIEF": ", ".join(f"{value:.3f}" for value in results["efe_beliefs"]),
        "EFE_MIN_ACTION": str(
            int(min(range(len(results["efe"])), key=lambda index: results["efe"][index][0]))
        ),
    }


def _hydrate_sources(output: Path, variables: dict[str, str], manuscript_dir: Path) -> Path:
    sections = sorted(manuscript_dir.glob("[0-9][0-9]_*.md"))
    if not sections:
        raise ValueError(f"No numbered manuscript sections found in {manuscript_dir}")
    combined: list[str] = []
    for path in sections:
        content = path.read_text(encoding="utf-8")
        content = TOKEN_PATTERN.sub(lambda match: variables[match.group(1)], content)
        unresolved = TOKEN_PATTERN.findall(content)
        if unresolved:
            raise ValueError(
                f"Unresolved manuscript variables in {path}: {sorted(set(unresolved))}"
            )
        combined.append(content.rstrip())
    combined_path = output / "combined.md"
    combined_path.write_text("\n\n".join(combined) + "\n", encoding="utf-8")
    return combined_path


def _validate_figure_registry(
    output: Path, registry: list[dict[str, Any]], combined: Path
) -> list[str]:
    """Check generated assets and return their order in the authored manuscript."""
    if not registry:
        raise ValueError("Manuscript has an empty figure registry")
    labels: set[str] = set()
    files: set[str] = set()
    for entry in registry:
        label, filename = entry["label"], entry["file"]
        if not isinstance(label, str) or not re.fullmatch(r"fig:[A-Za-z0-9_-]+", label):
            raise ValueError(f"Invalid registered figure label: {label!r}")
        if not isinstance(filename, str) or not re.fullmatch(
            r"figures/[A-Za-z0-9_-]+\.png", filename
        ):
            raise ValueError(f"Invalid registered figure path: {filename!r}")
        if label in labels or filename in files:
            raise ValueError(f"Duplicate figure registry entry: {label}, {filename}")
        labels.add(label)
        files.add(filename)
        path = output / filename
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Registered figure must be a regular nonempty file: {filename}")

    # Match the manuscript label, reference, and path patterns in validate_docs.
    source = combined.read_text(encoding="utf-8")
    declared = re.findall(r"\{#(fig:[A-Za-z0-9_-]+)(?:\s[^}]*)?\}", source)
    references = set(re.findall(r"\[@(fig:[A-Za-z0-9_-]+)\]", source))
    figure_paths = {
        f"figures/{filename}" for filename in re.findall(r"figures/([A-Za-z0-9_-]+\.png)", source)
    }
    if len(declared) != len(set(declared)):
        raise ValueError("Duplicate manuscript figure labels")
    if set(declared) != labels:
        raise ValueError(
            "Manuscript figure labels do not match registry: "
            f"unregistered={sorted(set(declared) - labels)}, "
            f"undeclared={sorted(labels - set(declared))}"
        )
    if figure_paths != files:
        raise ValueError(
            "Manuscript figure paths do not match registry: "
            f"unregistered={sorted(figure_paths - files)}, unused={sorted(files - figure_paths)}"
        )
    images = re.findall(
        r"!\[[^\]]*\]\((figures/[A-Za-z0-9_-]+\.png)\)"
        r"\s*\{#(fig:[A-Za-z0-9_-]+)(?:\s[^}]*)?\}",
        source,
    )
    declared_pairs = {(label, filename) for filename, label in images}
    registered_pairs = {(entry["label"], entry["file"]) for entry in registry}
    if declared_pairs != registered_pairs:
        raise ValueError(
            "Manuscript figure label/path pairs do not match registry: "
            f"unregistered={sorted(declared_pairs - registered_pairs)}, "
            f"undeclared={sorted(registered_pairs - declared_pairs)}"
        )
    unresolved = references - labels
    if unresolved:
        raise ValueError(f"Unresolved manuscript figure references: {sorted(unresolved)}")
    return [filename for filename, _ in images]


class _RenderedLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.images: list[str] = []
        self.files: dict[str, str | None] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        fields = dict(attrs)
        if tag == "img":
            self.images.append(fields.get("src") or "")
        elif tag == "base" and fields.get("href") not in {None, "", "manuscript.html"}:
            raise ValueError("Rendered HTML base would redirect manuscript links")
        elif tag == "a":
            href = fields.get("href") or ""
            link = urlsplit(href)
            if link.scheme == "file":
                raise ValueError(f"Rendered file URL points outside the manuscript build: {href}")
            if link.path and not (link.scheme or link.netloc):
                self.files[href] = local_file_path(link.path)


def validate_staged_links(output: Path, *, rendered: bool) -> None:
    """Verify an existing native build in place without regenerating missing targets."""
    manifest = json.loads((output / "build_manifest.json").read_bytes())
    registry = json.loads((output / "figure_registry.json").read_bytes())
    if manifest.get("rendered_documents") is not rendered or registry != manifest.get("figures"):
        raise ValueError("Manuscript stage or figure registry differs from the build manifest")
    images = _validate_figure_registry(output, registry, output / "combined.md")
    if rendered:
        links = _RenderedLinks()
        links.feed((output / "manuscript.html").read_text(encoding="utf-8"))
        links.close()
        if links.images != ["cover.png", *images]:
            raise ValueError("Rendered image links differ from the cover and authored figures")
        cover = output / "cover.png"
        if cover.is_symlink() or not cover.is_file() or not cover.stat().st_size:
            raise ValueError("Missing or invalid rendered cover.png")
        artifacts = manifest.get("artifacts_sha256", {})
        missing = [href for href, path in links.files.items() if path not in artifacts]
        if missing:
            raise ValueError(f"Rendered links outside the manuscript build: {sorted(missing)}")
    if not manifest.get("artifacts_sha256") or not _is_build_output(output):
        raise ValueError("Staged manuscript files differ from the build manifest")


def _strip_crossref_caption_prefix(document: dict[str, Any]) -> None:
    """Remove prefixes that LaTeX adds again around crossref captions."""

    def strip_inlines(inlines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(inlines) >= 4:
            first = inlines[0].get("c")
            number = inlines[2].get("c")
            if (
                inlines[0].get("t") == "Str"
                and first in {"Figure", "Table"}
                and inlines[1].get("t") == "Space"
                and inlines[2].get("t") == "Str"
                and isinstance(number, str)
                and number.rstrip(":").isdigit()
                and inlines[3].get("t") == "Space"
            ):
                return inlines[4:]
        return inlines

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("t") in {"Figure", "Table"}:
                caption = node.get("c", [None, None])[1]
                if isinstance(caption, list) and len(caption) == 2:
                    blocks = caption[1]
                    if blocks and blocks[0].get("t") == "Plain":
                        blocks[0]["c"] = strip_inlines(blocks[0]["c"])
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(document)


def _latex_preamble(source: str) -> str:
    """Return the LaTeX of every closed ``latex`` fence in ``source``.

    A preamble with no such fence used to produce an empty ``preamble.tex``, so
    the PDF was typeset without the packages and macros the manuscript needs and
    the first symptom was an undefined control sequence deep in the LaTeX log.
    """
    blocks = [
        # One line ending throughout, whatever the source file used.
        block.body.replace("\r\n", "\n").replace("\r", "\n")
        for block in iter_fenced_blocks(source)
        if block.terminated and block.info.lower() == "latex"
    ]
    if not blocks:
        raise ValueError(
            "preamble.md contains no closed latex fence, so the PDF would have no preamble"
        )
    return "\n\n".join(blocks) + "\n"


def _byline(authors: list[dict[str, Any]]) -> dict[str, Any]:
    """Use literal Pandoc text so the affiliation cannot enter the author index."""
    display = []
    names = []
    for author in authors:
        name = {"t": "Str", "c": author["name"].strip()}
        line = [name]
        if "affiliation" in author:
            line.extend([{"t": "LineBreak"}, {"t": "Str", "c": author["affiliation"].strip()}])
        display.append({"t": "MetaInlines", "c": line})
        names.append({"t": "MetaInlines", "c": [name]})
    return {
        "author": {"t": "MetaList", "c": display},
        "author-meta": {"t": "MetaList", "c": names},
    }


def _illustrate_model(output: Path, config: dict[str, Any]) -> str:
    """Draw the actual likelihood and action slices without changing the body figures."""
    model = config["experiment"]["model"]
    transition = np.asarray(model["B"], dtype=float)
    panels = [("Observation A", np.asarray(model["A"], dtype=float))]
    panels.extend((f"Action {i}", layer) for i, layer in enumerate(np.moveaxis(transition, 2, 0)))
    figure = plt.figure(figsize=(11, 8), facecolor="#141414")
    try:
        figure.text(0.05, 0.90, "DISCRETE STATE SPACE", color="#ff7267", size=15, weight="bold")
        figure.text(
            0.05,
            0.80,
            "How a control changes the next state",
            color="white",
            size=29,
            weight="bold",
        )
        for i, (title, matrix) in enumerate(panels):
            width = 0.94 / len(panels)
            ax = figure.add_axes((0.03 + i * width + 0.04, 0.30, width - 0.07, 0.39))
            ax.imshow(matrix, cmap="gray", vmin=0, vmax=1)
            ax.set_title(title, pad=12, color="white", size=17)
            ax.set_xticks(range(matrix.shape[1]))
            ax.set_yticks(range(matrix.shape[0]))
            ax.tick_params(colors="white", labelsize=13)
            for (row, column), value in np.ndenumerate(matrix):
                ax.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="white" if value < 0.5 else "black",
                    size=16,
                    weight="bold",
                )
        figure.text(
            0.05,
            0.17,
            "Each column conditions on the current state.",
            color="white",
            size=19,
            weight="bold",
        )
        figure.text(
            0.05,
            0.095,
            "Rows index outcomes in A and next states in the action panels.",
            color="white",
            size=15,
        )
        figure.savefig(output / "cover.png", dpi=200)
    finally:
        plt.close(figure)
    return "Observation and transition matrices with current states in columns. " + " ".join(
        f"{name} rows {matrix.tolist()}." for name, matrix in panels
    )


def _render(
    output: Path,
    combined: Path,
    config: dict[str, Any],
    manuscript_dir: Path,
    render_pdf: bool,
) -> None:
    paper = config["paper"]
    bibliography = output / "references.bib"
    preamble = output / "preamble.tex"
    preamble_source = (manuscript_dir / "preamble.md").read_text(encoding="utf-8")
    preamble.write_text(_latex_preamble(preamble_source), encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="cognitive-crossref-") as temporary_dir:
        crossref_json = Path(temporary_dir) / "crossref.json"
        preprocess = [
            "pandoc",
            str(combined),
            "--from=markdown+tex_math_dollars+raw_tex",
            "--filter",
            "pandoc-crossref",
            "--number-sections",
            "--quiet",
            "--to=json",
            "--output=" + str(crossref_json),
        ]
        subprocess.run(preprocess, check=True, cwd=output)
        crossref_document = json.loads(crossref_json.read_text(encoding="utf-8"))
        _strip_crossref_caption_prefix(crossref_document)
        crossref_document["meta"].update(_byline(config["authors"]))
        description = _illustrate_model(output, config)
        image = {
            "t": "Image",
            "c": [
                ["", [], [["width", "100%"]]],
                [{"t": "Str", "c": description}],
                ["cover.png", ""],
            ],
        }
        crossref_document["blocks"][:0] = [
            {"t": "Para", "c": [image]},
            {"t": "RawBlock", "c": ["latex", r"\clearpage"]},
        ]
        crossref_json.write_text(json.dumps(crossref_document), encoding="utf-8")
        common = [
            "pandoc",
            str(crossref_json),
            "--from=json",
            "--citeproc",
            "--bibliography=" + str(bibliography),
            "--number-sections",
            "--resource-path=" + str(output),
            "--metadata",
            f"title={paper['title']}",
            "--metadata",
            f"subtitle={paper.get('subtitle', '')}",
            "--metadata",
            f"date={paper.get('date', '')}",
            "--quiet",
        ]
        html_command = common + [
            "--standalone",
            "--to=html5",
            "--output=" + str(output / "manuscript.html"),
        ]
        subprocess.run(html_command, check=True, cwd=output)
        if render_pdf:
            pdf_command = common + [
                "--pdf-engine=xelatex",
                "--include-in-header=" + str(preamble),
                "--to=pdf",
                "--output=" + str(output / "manuscript.pdf"),
            ]
            subprocess.run(pdf_command, check=True, cwd=output)


def _artifact_hashes(path: Path) -> dict[str, str]:
    """Bind every generated file except the manifest itself."""
    return {
        item.relative_to(path).as_posix(): hashlib.sha256(item.read_bytes()).hexdigest()
        for item in sorted(path.rglob("*"))
        if item.is_file() and item != path / "build_manifest.json"
    }


def _is_build_output(path: Path) -> bool:
    """Recognize complete builds and protect unrelated files in reused directories."""
    manifest = path / "build_manifest.json"
    if path.is_symlink() or not manifest.is_file() or manifest.is_symlink():
        return False
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema_version") != 1:
            return False
        for item in path.rglob("*"):
            if item.is_symlink() or (not item.is_file() and item != path / "figures"):
                return False
        registry = json.loads((path / "figure_registry.json").read_text(encoding="utf-8"))
        if not registry or registry != data.get("figures"):
            return False
        allowed = {
            "combined.md",
            "manuscript_variables.json",
            "references.bib",
            "figure_registry.json",
        }
        if data.get("rendered_documents"):
            allowed.update({"cover.png", "manuscript.html", "preamble.tex"})
        if data.get("rendered_pdf"):
            allowed.add("manuscript.pdf")
        for entry in registry:
            name = entry["file"]
            if not re.fullmatch(r"figures/[a-zA-Z0-9_-]+[.]png", name):
                return False
            allowed.add(name)
        hashes = _artifact_hashes(path)
        # Older schema 1 builds recorded only the combined manuscript digest.
        return (
            set(hashes) == allowed
            and hashes["combined.md"] == data.get("combined_sha256")
            and data.get("artifacts_sha256", hashes) == hashes
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _prepare_output(output: Path) -> None:
    """Admit a destination without deleting its previous build."""
    if output.is_symlink() or Path.cwd().resolve().is_relative_to(output.resolve()):
        raise ValueError(f"Refusing to replace working directory, ancestor or symlink: {output}")
    if output.exists():
        if not output.is_dir() or (any(output.iterdir()) and not _is_build_output(output)):
            raise ValueError(
                f"Refusing to delete non-build directory or modified artifacts: {output}. "
                "Choose an empty or unmodified manuscript output directory."
            )
    else:
        output.mkdir(parents=True)


def build(
    config_path: str | Path | None = None,
    output_path: str | Path | None = None,
    render_pdf: bool = True,
    render_documents: bool = True,
) -> Path:
    """Build figures, hydrated source, and rendered manuscript artifacts.

    ``render_documents=False`` runs every stage the package itself owns --
    experiment, figures, variables, hydration, manifests -- and skips only the
    Pandoc and XeLaTeX invocations. That lets an environment without a document
    toolchain still exercise the pipeline end to end, so a break in the
    executable manuscript surfaces there instead of only at release time.
    """
    config_file = (
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else Path.cwd() / "docs" / "manuscript" / "config.yaml"
    )
    config = _load_config(config_file)
    output = (
        Path(output_path).expanduser().absolute()
        if output_path is not None
        else Path.cwd() / "build" / "manuscript"
    )
    model, results = _model_and_results(config)
    _prepare_output(output)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".cognitive-build-") as staging:
        candidate = Path(staging) / "candidate"
        candidate.mkdir()
        _write_build(candidate, config_file, config, model, results, render_documents, render_pdf)
        validate_staged_links(candidate, rendered=render_documents)
        _prepare_output(output)
        # Move the old build only after the complete replacement exists.
        # Retain the backup outside the scratch directory if recovery itself fails.
        previous = Path(tempfile.mkdtemp(dir=output.parent, prefix=".cognitive-previous-"))
        try:
            output.rename(previous / "build")
        except OSError:
            previous.rmdir()
            raise
        try:
            candidate.rename(output)
        except OSError:
            (previous / "build").rename(output)
            previous.rmdir()
            raise
        shutil.rmtree(previous)
    return output.resolve()


def _write_build(
    output: Path,
    config_file: Path,
    config: dict[str, Any],
    model: DiscreteGenerativeModel,
    results: dict[str, Any],
    render_documents: bool,
    render_pdf: bool,
) -> None:
    manuscript_dir = config_file.parent
    registry = _save_figures(output, model, results)
    variables = _variables(config, model, results, len(registry))
    (output / "references.bib").write_text(
        (manuscript_dir / "references.bib").read_text(encoding="utf-8"), encoding="utf-8"
    )
    combined = _hydrate_sources(output, variables, manuscript_dir)
    _validate_figure_registry(output, registry, combined)
    if render_documents:
        _render(output, combined, config, manuscript_dir, render_pdf=render_pdf)
    manifest = {
        "schema_version": 1,
        "package_version": __version__,
        "config": str(config_file),
        "paper": config["paper"],
        "authors": config["authors"],
        "publication": config["publication"],
        "keywords": config["keywords"],
        "metadata": config["metadata"],
        "render": config["render"],
        "variables": variables,
        "figures": registry,
        "combined_sha256": hashlib.sha256(combined.read_bytes()).hexdigest(),
        "rendered_documents": render_documents,
        "rendered_pdf": render_documents and render_pdf,
    }
    (output / "figure_registry.json").write_text(
        json.dumps(registry, indent=2) + "\n", encoding="utf-8"
    )
    (output / "manuscript_variables.json").write_text(
        json.dumps(variables, indent=2) + "\n", encoding="utf-8"
    )
    manifest["artifacts_sha256"] = _artifact_hashes(output)
    (output / "build_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the executable Cognitive manuscript")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--no-pdf", action="store_true", help="Build HTML and figures without LaTeX PDF"
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Build figures, variables, and hydrated source without running Pandoc or XeLaTeX",
    )
    args = parser.parse_args(argv)
    output = build(
        args.config,
        args.output,
        render_pdf=not args.no_pdf,
        render_documents=not args.no_render,
    )
    print(f"Built manuscript artifacts in {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
