"""The declared Python support range matches the tested runtime matrix."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _advertised_minors(specifier: str) -> list[str]:
    match = re.fullmatch(r">=(3\.\d+),<(3\.\d+)", specifier)
    assert match, f"requires-python must be a bounded range, got {specifier!r}"
    low = tuple(int(part) for part in match.group(1).split("."))
    high = tuple(int(part) for part in match.group(2).split("."))
    assert low < high
    minors = []
    major, minor = low
    while (major, minor) < high:
        minors.append(f"{major}.{minor}")
        minor += 1
    return minors


def test_requires_python_is_bounded_and_matches_ci_matrix() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    specifier = project["project"]["requires-python"]
    advertised = _advertised_minors(specifier)

    workflow = yaml.safe_load((ROOT / ".github/workflows/quality.yml").read_text(encoding="utf-8"))
    for job_name in ("tests", "gnn-conformance"):
        matrix = workflow["jobs"][job_name]["strategy"]["matrix"]["python-version"]
        assert matrix == advertised, (job_name, matrix, advertised)
        steps = workflow["jobs"][job_name]["steps"]
        setup = next(step for step in steps if "setup-python-uv" in step.get("uses", ""))
        assert setup["with"]["python-version"] == "${{ matrix.python-version }}"

    run_sh = (ROOT / "run.sh").read_text(encoding="utf-8")
    assert 'PYTHON_VERSION="${PYTHON_VERSION:-3.12}"' in run_sh
    assert project["tool"]["mypy"]["python_version"] == "3.12"
    assert project["tool"]["ruff"]["target-version"] == "py312"
    assert "Python 3.11" not in (ROOT / "README.md").read_text(encoding="utf-8")
