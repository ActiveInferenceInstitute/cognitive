"""End-to-end coverage for the manuscript builder and the documentation gates.

Both are executable parts of the repository that a reader is invited to run.
Before this module existed neither was exercised by the suite, so a break in
the builder or in the validator surfaced only when someone ran a release.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml
from scripts import build_manuscript
from scripts.validate_docs import load_term_policy, validate

REPO_ROOT = Path(__file__).resolve().parents[2]


def _check_staged_links(output: Path, *, rendered: bool) -> None:
    """Withdraw each native asset in a disposable build without rerunning the builder."""
    build_manuscript.validate_staged_links(output, rendered=rendered)
    with pytest.raises(ValueError, match="stage"):
        build_manuscript.validate_staged_links(output, rendered=not rendered)
    registry = json.loads((output / "figure_registry.json").read_bytes())
    targets = [entry["file"] for entry in registry]
    assert targets
    if rendered:
        targets.append("cover.png")
    for name in targets:
        target = output / name
        held = target.rename(output.parent / target.name)
        try:
            with pytest.raises(ValueError, match=name):
                build_manuscript.validate_staged_links(output, rendered=rendered)
        finally:
            held.rename(target)
        build_manuscript.validate_staged_links(output, rendered=rendered)


def test_builder_produces_every_declared_figure_and_variable(tmp_path: Path) -> None:
    """The pipeline runs without a document toolchain and declares what it made."""
    output = build_manuscript.build(
        REPO_ROOT / "docs" / "manuscript" / "config.yaml",
        tmp_path / "manuscript",
        render_documents=False,
    )
    registry = json.loads((output / "figure_registry.json").read_text(encoding="utf-8"))
    variables = json.loads((output / "manuscript_variables.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "build_manifest.json").read_text(encoding="utf-8"))

    assert registry, "the builder must declare at least one figure"
    for entry in registry:
        assert (output / entry["file"]).is_file(), f"declared but missing: {entry['file']}"
        assert (output / entry["file"]).stat().st_size > 0
    assert variables["FIGURE_COUNT"] == str(len(registry))
    assert manifest["rendered_documents"] is False
    assert manifest["rendered_pdf"] is False
    assert manifest["combined_sha256"]
    assert (output / "combined.md").is_file()
    assert (output / "references.bib").is_file()
    _check_staged_links(output, rendered=False)
    combined = output / "combined.md"
    combined.write_text(combined.read_text().replace("![", "[", 1))
    with pytest.raises(ValueError, match="figure label/path pairs"):
        build_manuscript.validate_staged_links(output, rendered=False)


def test_builder_is_deterministic_for_a_fixed_seed(tmp_path: Path) -> None:
    """Two builds of the same configuration hydrate byte-identical source."""
    first = build_manuscript.build(
        REPO_ROOT / "docs" / "manuscript" / "config.yaml",
        tmp_path / "first",
        render_documents=False,
    )
    second = build_manuscript.build(
        REPO_ROOT / "docs" / "manuscript" / "config.yaml",
        tmp_path / "second",
        render_documents=False,
    )
    first_manifest = json.loads((first / "build_manifest.json").read_text(encoding="utf-8"))
    second_manifest = json.loads((second / "build_manifest.json").read_text(encoding="utf-8"))
    assert first_manifest["combined_sha256"] == second_manifest["combined_sha256"]
    assert first_manifest["variables"] == second_manifest["variables"]


def test_builder_rebuilds_over_its_own_output_only(tmp_path: Path) -> None:
    """A previous build is replaced; an unrelated directory is refused."""
    output = tmp_path / "manuscript"
    build_manuscript.build(
        REPO_ROOT / "docs" / "manuscript" / "config.yaml", output, render_documents=False
    )
    assert build_manuscript._is_build_output(output)
    build_manuscript.build(
        REPO_ROOT / "docs" / "manuscript" / "config.yaml", output, render_documents=False
    )

    occupied = tmp_path / "not-a-build"
    occupied.mkdir()
    (occupied / "important.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to delete non-build directory"):
        build_manuscript.build(
            REPO_ROOT / "docs" / "manuscript" / "config.yaml", occupied, render_documents=False
        )
    assert (occupied / "important.txt").read_text(encoding="utf-8") == "keep me"

    empty = tmp_path / "empty"
    empty.mkdir()
    build_manuscript._prepare_output(empty)
    assert empty.is_dir() and not any(empty.iterdir())


def test_builder_cli_accepts_no_render(tmp_path: Path) -> None:
    """The documented flag combination runs and reports success."""
    exit_code = build_manuscript.main(
        [
            "--config",
            str(REPO_ROOT / "docs" / "manuscript" / "config.yaml"),
            "--output",
            str(tmp_path / "cli"),
            "--no-render",
        ]
    )
    assert exit_code == 0
    assert (tmp_path / "cli" / "build_manifest.json").is_file()


def test_manuscript_figures_reflect_the_corrected_expected_free_energy() -> None:
    """The manuscript's experiment uses the package objective, not a copy of it."""
    config = yaml.safe_load(
        (REPO_ROOT / "docs" / "manuscript" / "config.yaml").read_text(encoding="utf-8")
    )
    model, results = build_manuscript._model_and_results(config)
    energies = np.asarray(results["efe"], dtype=float)
    beliefs = np.asarray(results["efe_beliefs"], dtype=float)
    for action in range(model.num_actions):
        total, risk, ambiguity, _epistemic = model.expected_free_energy(beliefs, action)
        assert energies[action, 0] == pytest.approx(total, abs=1e-12)
        assert energies[action, 0] == pytest.approx(risk + ambiguity, abs=1e-12)
        assert energies[action, 1] == pytest.approx(risk, abs=1e-12)
        assert energies[action, 2] == pytest.approx(ambiguity, abs=1e-12)


def test_manuscript_experiment_distinguishes_its_actions() -> None:
    """The reported decomposition must actually separate the available actions.

    Evaluated at the uniform prior, both transition matrices in this experiment
    predict the same state distribution, so every action carries an identical
    decomposition and the figure conveys nothing. The builder evaluates at the
    posterior instead; this pins that the resulting figure is informative.
    """
    config = yaml.safe_load(
        (REPO_ROOT / "docs" / "manuscript" / "config.yaml").read_text(encoding="utf-8")
    )
    model, results = build_manuscript._model_and_results(config)
    energies = np.asarray(results["efe"], dtype=float)
    assert energies.shape[0] >= 2
    totals = energies[:, 0]
    assert totals.max() - totals.min() > 1e-3, "the actions must be distinguishable"
    beliefs = np.asarray(results["efe_beliefs"], dtype=float)
    assert not np.allclose(beliefs, model.D), "the posterior must differ from the prior"


def _minimal_repo(root: Path) -> None:
    """Create a tiny tracked repository the validator can run against."""
    (root / "docs" / "policy").mkdir(parents=True)
    shutil.copy(
        REPO_ROOT / "docs" / "policy" / "documentation_terms.yaml",
        root / "docs" / "policy" / "documentation_terms.yaml",
    )
    (root / "README.md").write_text("# Sample\n\nA sentence.\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)


@pytest.fixture
def manuscript_repo(tmp_path: Path) -> Path:
    _minimal_repo(tmp_path)
    builder = Path("code/scripts/build_manuscript.py")
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", builder, "docs/manuscript", ":!docs/manuscript/AGENTS.md"],
        cwd=REPO_ROOT,
        text=True,
    )
    for path in paths.rstrip("\0").split("\0"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / path, tmp_path / path)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    return tmp_path


@pytest.mark.parametrize(
    "missing",
    [
        "builder target",
        "guide link",
        "commented links",
        "escaped links",
        "directory target",
        "image link",
        "README.md",
        "config.yaml",
        "03_results.md",
        "references.bib",
        "preamble.md",
    ],
)
def test_docs_require_the_authored_manuscript_links(manuscript_repo: Path, missing: str) -> None:
    assert validate(manuscript_repo)["ok"]
    manuscript = manuscript_repo / "docs/manuscript"
    builder = Path("code/scripts/build_manuscript.py")

    guide = manuscript / "README.md"
    section = manuscript / "03_results.md"
    if missing == "guide link":
        guide.write_text(guide.read_text().replace("../../" + builder.as_posix(), "config.yaml"))
    elif missing == "commented links":
        line = next(line for line in guide.read_text().splitlines() if builder.as_posix() in line)
        guide.write_text(guide.read_text().replace(line, f"<!--\n{line}\n-->"))
    elif missing == "escaped links":
        guide.write_text(guide.read_text().replace("[", r"\["))
    elif missing == "directory target":
        guide.write_text(guide.read_text().replace("(config.yaml)", "(config.yaml/)"))
    elif missing == "image link":
        section.write_text(section.read_text().replace("![", "[", 1))
    else:
        target = manuscript_repo / builder if missing == "builder target" else manuscript / missing
        subprocess.run(
            ["git", "rm", "--cached", "-q", str(target)], cwd=manuscript_repo, check=True
        )
        assert target.is_file()
    report = validate(manuscript_repo)
    assert not report["manuscript"]["ok"]
    assert not report["ok"]


def test_downloads_must_match_an_authored_figure_in_numbered_sections(
    manuscript_repo: Path,
) -> None:
    manuscript = manuscript_repo / "docs/manuscript"
    section = manuscript / "03_results.md"
    guide = manuscript / "README.md"
    baseline = validate(manuscript_repo)
    assert baseline["ok"]
    images = baseline["markdown_links"]["deferred_manuscript_images"]
    download = f"\n[Download the figure]({images[0]})\n"
    tagged = f"\n[Download the original](./{images[0]}?raw=1#figure)\n"
    section.write_text(download + tagged + section.read_text())
    report = validate(manuscript_repo)
    assert report["ok"]
    assert report["markdown_links"]["deferred_manuscript_images"] == images

    cover = manuscript_repo / "build/manuscript/cover.png"
    cover.parent.mkdir(parents=True)
    cover.write_bytes(b"local")
    (manuscript_repo / ".gitignore").write_text("/build/\n")
    section.write_text(section.read_text() + "\n[Unknown](figures/missing.png)\n")
    guide.write_text(guide.read_text() + download + "[Cover]( ../../build/manuscript/cover.png )\n")
    report = validate(manuscript_repo)
    assert not report["ok"]
    assert {e["target"] for e in report["markdown_links"]["broken"]} == {
        "figures/missing.png",
        images[0],
        "../../build/manuscript/cover.png",
    }


def test_validator_reads_its_policy_from_the_declared_file(tmp_path: Path) -> None:
    """The term list comes from the YAML policy, not from the validator's source."""
    terms, exempt = load_term_policy(REPO_ROOT)
    assert terms, "the policy must declare at least one term"
    assert "docs/policy/documentation_terms.yaml" in exempt
    assert "code/scripts/validate_docs.py" in exempt

    with pytest.raises(FileNotFoundError):
        load_term_policy(tmp_path)

    broken = tmp_path / "broken"
    (broken / "docs" / "policy").mkdir(parents=True)
    policy = broken / "docs" / "policy" / "documentation_terms.yaml"
    policy.write_text("terms: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty list of terms"):
        load_term_policy(broken)
    policy.write_text("terms: [sample]\nexempt_paths: 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exempt_paths"):
        load_term_policy(broken)
    policy.write_text("- not a mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a mapping"):
        load_term_policy(broken)


def test_validator_flags_a_declared_term_and_honours_exemptions(tmp_path: Path) -> None:
    """A banned word fails the gate, and only exempt files may contain it."""
    root = tmp_path / "repo"
    root.mkdir()
    _minimal_repo(root)
    clean = validate(root)
    assert clean["forbidden_terms"] == []
    assert clean["term_policy"]["terms"] > 0

    terms, _exempt = load_term_policy(REPO_ROOT)
    offending = terms[0]
    (root / "page.md").write_text(f"# Page\n\nThis section is a {offending}.\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    flagged = validate(root)
    assert flagged["ok"] is False
    assert {entry["term"] for entry in flagged["forbidden_terms"]} == {offending}
    assert {entry["path"] for entry in flagged["forbidden_terms"]} == {"page.md"}


def test_validator_rejects_broken_frontmatter_and_python_examples(tmp_path: Path) -> None:
    """Both documentation checks fire on real malformed input."""
    root = tmp_path / "repo"
    root.mkdir()
    _minimal_repo(root)
    (root / "bad_frontmatter.md").write_text(
        "---\ntitle: [unclosed\n---\n\nBody.\n", encoding="utf-8"
    )
    (root / "bad_example.md").write_text(
        "# Example\n\n```python\ndef broken(:\n```\n", encoding="utf-8"
    )
    (root / "template_value.md").write_text(
        "---\nid: unique_identifier\n---\n\nBody.\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    report = validate(root)
    joined = " ".join(report["documentation_errors"])
    assert "bad_frontmatter.md" in joined
    assert "bad_example.md" in joined
    assert "template_value.md" in joined
    assert report["ok"] is False


def test_repository_passes_its_own_documentation_gate() -> None:
    """The gate is green on the repository it ships with."""
    report = validate(REPO_ROOT)
    assert report["forbidden_terms"] == [], report["forbidden_terms"]
    assert report["documentation_errors"] == [], report["documentation_errors"]
    assert report["manuscript"]["ok"] is True
    assert report["ok"] is True


def _has_document_toolchain() -> bool:
    return all(shutil.which(tool) for tool in ("pandoc", "pandoc-crossref"))


@pytest.mark.skipif(
    not _has_document_toolchain(),
    reason="requires pandoc and pandoc-crossref on PATH",
)
def test_builder_renders_html_when_the_toolchain_is_present(tmp_path: Path) -> None:
    """The Pandoc path produces a standalone document with resolved references."""
    output = build_manuscript.build(
        REPO_ROOT / "docs" / "manuscript" / "config.yaml",
        tmp_path / "rendered",
        render_pdf=False,
    )
    html = (output / "manuscript.html").read_text(encoding="utf-8")
    assert "<html" in html
    assert '<meta name="author" content="Daniel Ari Friedman"' in html
    assert "Active Inference Institute" in html
    assert 'src="cover.png"' in html
    assert (output / "cover.png").read_bytes().startswith(b"\x89PNG")
    assert "Observation and transition matrices" in html
    assert '<meta name="author" content="Active Inference Institute"' not in html
    # Unresolved cross-references and unhydrated variables must not survive.
    assert "{{" not in html
    assert "[@fig:" not in html
    assert "[@sec:" not in html
    manifest = json.loads((output / "build_manifest.json").read_text(encoding="utf-8"))
    assert manifest["rendered_documents"] is True
    assert manifest["rendered_pdf"] is False
    _check_staged_links(output, rendered=True)
    first = manifest["figures"][0]["file"]
    assert html.count(f'src="{first}"') == 1
    page = output / "manuscript.html"

    def check_links(content: str) -> None:
        # Give each variant a valid digest so only link validation can reject it.
        page.write_text(content)
        manifest["artifacts_sha256"][page.name] = hashlib.sha256(page.read_bytes()).hexdigest()
        (output / "build_manifest.json").write_text(json.dumps(manifest))
        assert build_manuscript._is_build_output(output)
        build_manuscript.validate_staged_links(output, rendered=True)

    check_links(html.replace("</body>", '<a href="./references.bib?raw=1#ref">Bib</a></body>'))
    with pytest.raises(ValueError, match="Rendered image"):
        check_links(html.replace(f'src="{first}"', 'src="cover.png"'))
    for href in (
        "../config.yaml",
        "file:///tmp/absent.csv",
        "references.bib/",
        "references.bib/.",
        "references.bib/%2E",
        "references.bib/other/..",
    ):
        with pytest.raises(ValueError, match="outside the manuscript build"):
            check_links(html.replace("</body>", f'<a href="{href}">File</a></body>'))
    with pytest.raises(ValueError, match="base"):
        check_links(html.replace("</head>", '<base href="../old/"></head>'))
    page.write_text(html + "\n")
    with pytest.raises(ValueError, match="files differ"):
        build_manuscript.validate_staged_links(output, rendered=True)


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("seed", True),
        ("horizon", True),
        ("continuous_steps", True),
        ("observations", [False]),
        ("observations", [0.5]),
        ("observations", ["1"]),
        ("observations", [-1]),
        ("observations", [2]),
    ],
)
def test_invalid_experiment_is_rejected_before_output(
    tmp_path: Path, key: str, bad: object
) -> None:
    config = yaml.safe_load((REPO_ROOT / "docs/manuscript/config.yaml").read_text())
    config["experiment"][key] = bad
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match=key):
        build_manuscript.build(path, tmp_path / "result", render_documents=False)
    assert not (tmp_path / "result").exists()


def test_manuscript_preserves_real_build_and_added_files(tmp_path: Path) -> None:
    source = REPO_ROOT / "docs/manuscript/config.yaml"
    output = build_manuscript.build(source, tmp_path / "previous", render_documents=False)
    manifest = (output / "build_manifest.json").read_bytes()
    extra = output / "notes.txt"
    extra.write_text("keep")
    with pytest.raises(ValueError, match="Refusing"):
        build_manuscript.build(source, output, render_documents=False)
    assert extra.read_text() == "keep"
    extra.unlink()
    link = tmp_path / "alias"
    link.symlink_to(output, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        build_manuscript.build(source, link, render_documents=False)
    # A config without the manuscript sources fails after computation, during staging.
    incomplete = tmp_path / "config.yaml"
    shutil.copyfile(source, incomplete)
    with pytest.raises(FileNotFoundError):
        build_manuscript.build(incomplete, output, render_documents=False)
    assert (output / "build_manifest.json").read_bytes() == manifest
    assert build_manuscript._is_build_output(output)
    (output / "references.bib").write_text("author annotations")
    with pytest.raises(ValueError, match="modified"):
        build_manuscript.build(source, output, render_documents=False)
    assert (output / "references.bib").read_text() == "author annotations"
