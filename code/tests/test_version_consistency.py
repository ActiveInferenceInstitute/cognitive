"""The declared version must agree everywhere it is published.

A package whose metadata version and runtime ``__version__`` disagree reports
one number in the build manifest and another to ``pip``, and neither is
obviously the wrong one.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import cognitive
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_PYTHON = "3.12"


def test_runtime_version_matches_project_metadata() -> None:
    metadata = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert cognitive.__version__ == metadata["project"]["version"]
    assert f'version: "{cognitive.__version__}"\n' in (REPO_ROOT / "CITATION.cff").read_text()


def test_changelog_documents_the_current_version() -> None:
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    headings = re.findall(r"^## \[([^\]]+)\]", changelog, flags=re.MULTILINE)
    assert headings, "the changelog must contain at least one version heading"
    assert cognitive.__version__ in headings, (
        f"version {cognitive.__version__} has no CHANGELOG entry; found {headings}"
    )


def test_manifest_lock_and_ci_agree_on_supported_python() -> None:
    metadata = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert metadata["project"]["requires-python"] == f">={PROJECT_PYTHON},<3.13"
    assert lock["requires-python"] == f"=={PROJECT_PYTHON}.*"

    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/quality.yml").read_text(encoding="utf-8")
    )
    for job_name in ("tests", "gnn-conformance"):
        job = workflow["jobs"][job_name]
        assert job["strategy"]["matrix"]["python-version"] == [PROJECT_PYTHON], job_name
        assert job["env"]["PYTHON_VERSION"] == "${{ matrix.python-version }}", job_name

    script = (REPO_ROOT / "run.sh").read_text(encoding="utf-8")
    assert f'PYTHON_VERSION="${{PYTHON_VERSION:-{PROJECT_PYTHON}}}"' in script


def test_documented_python_version_matches_project_contract() -> None:
    for relative in (
        "README.md",
        "docs/development/AGENTS.md",
        "docs/development/contribution_guide.md",
        "docs/tools/setup_tools.md",
        "docs/repo_docs/validation.md",
        "docs/repo_docs/unit_testing.md",
        "docs/repo_docs/getting_started.md",
        "docs/manuscript/05_experimental_setup.md",
    ):
        text = (REPO_ROOT / relative).read_text(encoding="utf-8")
        assert f"Python {PROJECT_PYTHON}" in text or f"Python >={PROJECT_PYTHON}" in text, (
            f"{relative} does not state the Python {PROJECT_PYTHON} requirement"
        )
        assert "Python 3.10" not in text, f"{relative} still advertises Python 3.10"
        assert "3.11–3.14" not in text and "Python 3.11," not in text, relative
    static_analyzer = (REPO_ROOT / "docs/tools/static_analyzer.md").read_text(encoding="utf-8")
    assert f'python_version = "{PROJECT_PYTHON}"' in static_analyzer


def test_types_arm_is_documented_as_best_effort() -> None:
    development = (REPO_ROOT / "docs/development/README.md").read_text(encoding="utf-8")
    workflow = (REPO_ROOT / ".github/workflows/quality.yml").read_text(encoding="utf-8")
    static_analyzer = (REPO_ROOT / "docs/tools/static_analyzer.md").read_text(encoding="utf-8")
    assert "best-effort" in development.lower()
    assert "best-effort" in workflow.lower()
    assert "best-effort" in static_analyzer.lower()


def test_uv_gate_version_and_compatibility_floor_agree() -> None:
    script = (REPO_ROOT / "run.sh").read_text(encoding="utf-8")
    match = re.search(r'^UV_GATE_VERSION="([^"]+)"', script, flags=re.MULTILINE)
    assert match, "run.sh must declare UV_GATE_VERSION"
    gate_version = tuple(int(part) for part in match.group(1).split("."))

    metadata = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    required = metadata.get("tool", {}).get("uv", {}).get("required-version")
    assert required is not None, "pyproject.toml must declare tool.uv required-version"
    floor = re.fullmatch(r">=(\d+(?:\.\d+)+)", required)
    assert floor, f"unexpected tool.uv required-version: {required!r}"
    floor_version = tuple(int(part) for part in floor.group(1).split("."))
    padded = floor_version + (0,) * (len(gate_version) - len(floor_version))
    assert gate_version >= padded, (
        f"run.sh gate version {match.group(1)} is below required-version {required}"
    )


def test_run_sh_reports_missing_uv_with_exit_127(tmp_path) -> None:
    bash = shutil.which("bash")
    dirname = shutil.which("dirname")
    assert bash and dirname
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "dirname").symlink_to(dirname)
    env = dict(os.environ)
    env["PATH"] = str(bin_dir)

    result = subprocess.run(
        [bash, str(REPO_ROOT / "run.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 127
    assert "requires uv 0.13.6" in result.stderr
    assert "found none on PATH" in result.stderr
