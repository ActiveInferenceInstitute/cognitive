"""The reference pages for the new features name everything the code exposes.

A page that lists options by hand drifts the day an option is added. These
tests read the code (settings fields, argparse help, public plot functions,
example scripts) and require each name to appear on the page that documents it.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
from math import log, log1p
from pathlib import Path

import numpy as np
import pytest
from cognitive import DiscreteGenerativeModel, expected_free_energy, settings
from cognitive.cli import build_parser
from cognitive.cli import main as cli_main
from cognitive.simulation import run_episode
from cognitive.sweeps import SWEEP_METRICS, SWEEPABLE
from cognitive.visualization import trajectory_plots

REPO_ROOT = Path(__file__).resolve().parents[2]


def read(relative: str) -> str:
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


def help_text(*arguments: str) -> str:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), pytest.raises(SystemExit) as result:
        cli_main([*arguments, "--help"])
    assert result.value.code == 0
    return buffer.getvalue()


@pytest.mark.parametrize("section", ["active_inference", "simulation", "output"])
def test_settings_reference_documents_every_key_with_its_default(section: str) -> None:
    page = read("docs/config/settings.md")
    defaults = settings.Settings().to_dict()[section]
    for key in settings.section_keys(section):
        assert f"`{section}.{key}`" in page, f"settings.md does not document {section}.{key}"
        assert f"`{defaults[key]}`" in page or f"`{defaults[key]!r}`" in page, (
            f"settings.md does not state the default of {section}.{key} ({defaults[key]!r})"
        )


def test_settings_reference_states_the_environment_prefix_and_the_default_file() -> None:
    page = read("docs/config/settings.md")
    assert settings.ENV_PREFIX in page and settings.DEFAULT_CONFIG_NAME in page


def test_base_complexity_table_compares_rare_and_absent_prior_mass() -> None:
    page = read("knowledge_base/free_energy_principle/mathematics/variational_free_energy.md")
    for mass in (1e-15, 0.0):
        diagnostic = log1p(1e-12) - log(mass + 1e-12)
        exact = f"{-log(mass):.4f}" if mass else "∞"
        assert f"| {mass:g} | {diagnostic:.4f} | {exact} |" in page


def test_efe_table_compares_column_and_prediction_normalization() -> None:
    page = read("knowledge_base/mathematics/expected_free_energy.md")
    for scale in (1.0, 1.0 - 9e-9):
        model = DiscreteGenerativeModel(
            A=np.diag([1.0, scale]),
            B=np.eye(2)[:, :, None],
            C=np.array([0.0, -1000.0]),
            D=np.array([0.5, 0.5]),
            E=np.ones(1),
        )
        total = model.expected_free_energy(model.D, 0)[0]
        helper = expected_free_energy(model.A, model.B, model.C, model.D, 0)
        assert f"| {scale:.9f} | {total:.9f} | {helper:.9f} |" in page


def test_vfe_table_distinguishes_full_and_example_learning_rates() -> None:
    page = read("knowledge_base/free_energy_principle/mathematics/variational_free_energy.md")
    section = page.partition("### A rare state under two learning rates")[2].split("\n#")[0]
    rows = [
        [float(cell) for cell in line.strip("|").split("|")]
        for line in section.splitlines()
        if re.match(r"^\|\s*\d", line)
    ]
    settings_path = REPO_ROOT / "examples/configs/settings.yaml"
    example = settings.load_settings(settings_path, environ={})
    rates = [1.0, example.active_inference.learning_rate]
    assert [row[0] for row in rows] == rates
    prior = np.array([1.0 - 1e-15, 1e-15])
    model = DiscreteGenerativeModel(
        np.eye(2), np.eye(2)[:, :, None], np.zeros(2), prior, np.ones(1)
    )
    assert model.posterior(1, prior) == pytest.approx([0.0, 1.0])
    for rate, row in zip(rates, rows, strict=True):
        config = example.inference_config(learning_rate=rate)
        episode = run_episode(model, config, steps=1, seed=0, initial_state=1)
        q0 = (1 - rate) * prior[0]
        q1 = 1 - q0
        accuracy = q0 * log(1e-12)
        kl = q1 * log(q1 / prior[1]) + (q0 * log(q0 / prior[0]) if q0 else 0.0)
        expected = [q1, accuracy, kl, kl - accuracy]
        actual = [
            episode.beliefs[1, 1],
            episode.accuracy[0],
            episode.complexity[0],
            episode.free_energy[0],
        ]
        assert actual == pytest.approx(expected, abs=1e-12)
        assert row[1:] == pytest.approx(expected, abs=5e-5)


def _commands() -> tuple[str, ...]:
    # Read the actual command names without depending on help wrapping or terminal width.
    subcommands = next(
        action
        for action in build_parser()._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    return tuple(subcommands.choices)


def _command_section(command: str) -> str:
    heading = f"## `cognitive {command}`\n"
    page = read("docs/cli/reference.md")
    assert page.count(heading) == 1, f"Expected one CLI reference section for {command}"
    return page.split(heading, 1)[1].split("\n## ", 1)[0]


def test_cli_index_and_reference_cover_exactly_the_registered_commands() -> None:
    index = read("docs/cli/README.md")
    page = read("docs/cli/reference.md")
    names = set(_commands())
    assert set(re.findall(r"^\| `cognitive ([\w-]+)` \|", index, re.MULTILINE)) == names
    assert set(re.findall(r"^## `cognitive ([\w-]+)`$", page, re.MULTILINE)) == names
    usage = re.search(r"^cognitive \{([^}]+)\} \.\.\.$", page, re.MULTILINE)
    assert usage and set(usage[1].split(",")) == names


@pytest.mark.parametrize("command", _commands())
def test_cli_reference_lists_every_subcommand_option(command: str) -> None:
    # Exercise the real entry point, including the delegated benchmark parser.
    # A flag in another command's section cannot cover a missing option here.
    option = re.compile(r"--[a-z][a-z0-9_-]*")
    actual = set(option.findall(help_text(command))) - {"--help"}
    documented = set(option.findall(_command_section(command))) - {"--help"}
    assert actual == documented, f"Options differ in docs/cli/reference.md for {command}"


@pytest.mark.parametrize("command, names", [("sweep", SWEEPABLE), ("compare", SWEEP_METRICS)])
def test_cli_reference_names_parameter_and_metric_choices(command: str, names) -> None:
    section = _command_section(command)
    for name in names:
        assert f"`{name}`" in section, f"Expected {name} in the {command} reference"


def test_cli_reference_covers_benchmark_and_the_report_and_export_commands() -> None:
    page = read("docs/cli/reference.md")
    for name in (
        "cognitive benchmark",
        "cognitive-kb-report",
        "cognitive-export-rdf",
        "python -m cognitive",
    ):
        assert name in page


def test_visualization_catalogue_names_every_public_plot_and_every_figure_file() -> None:
    page = read("docs/visualization/gallery.md")
    functions = [
        name
        for name in dir(trajectory_plots)
        if name.startswith(("plot_", "save_")) and callable(getattr(trajectory_plots, name))
    ]
    assert functions
    for name in functions:
        assert f"`{name}`" in page, f"gallery.md does not describe {name}"
    for image in re.findall(r"\]\((figures/[^)]+\.png)\)", page):
        assert (REPO_ROOT / "docs/visualization" / image).is_file(), image
    for name in ("in_degree_distribution", "domain_sizes", "domain_links", "relations"):
        assert name in page, f"gallery.md does not describe the kb_report figure {name}"


def test_examples_readme_lists_every_script_and_config() -> None:
    page = read("examples/README.md")
    for path in sorted((REPO_ROOT / "examples").glob("[0-9][0-9]_*.py")):
        assert f"`{path.name}`" in page, f"examples/README.md does not list {path.name}"
    for path in sorted((REPO_ROOT / "examples" / "configs").glob("*.yaml")):
        assert path.name in page, f"examples/README.md does not mention {path.name}"


def test_the_documentation_hubs_link_to_the_new_sections() -> None:
    hub = read("docs/README.md")
    for section in ("cli/", "visualization/", "architecture/", "config/settings.md"):
        assert section in hub, f"docs/README.md does not link {section}"
    assert "examples/README.md" in read("README.md")
