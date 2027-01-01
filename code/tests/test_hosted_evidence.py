"""Exercise the quality workflow's two evidence contracts on actual files."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
import yaml
from scripts import hosted_evidence as evidence

CASE = "code.tests.test_gnn_conformance::test_pinned_parser_agrees_with_the_reader"
REASON = "no pinned GNN runtime named for this run"


def junit(path: Path, *, skip: str | None = None, case: str = CASE) -> Path:
    root = ET.Element("testsuites")
    suite = ET.SubElement(
        root, "testsuite", tests="1", errors="0", failures="0", skipped=str(int(skip is not None))
    )
    module, name = case.split("::")
    node = ET.SubElement(suite, "testcase", classname=module, name=name)
    if skip is not None:
        ET.SubElement(node, "skipped", type="pytest.skip", message=skip)
    ET.SubElement(node, "system-out").text = "private diagnostic"
    ET.ElementTree(root).write(path)
    return path


def test_parser_split(tmp_path: Path) -> None:
    xml = junit(tmp_path / "main.xml", skip=REASON)
    assert evidence.cases(xml, "tests", False) == {CASE: "skipped"}
    with pytest.raises(ValueError, match=CASE):
        evidence.cases(xml, "tests", True)
    with pytest.raises(ValueError, match=CASE):
        evidence.cases(xml, "gnn-conformance", True)
    assert evidence.cases(junit(tmp_path / "gnn.xml"), "gnn-conformance", True) == {CASE: "passed"}


@pytest.mark.parametrize(
    "case,reason",
    [(CASE, "a different reason"), ("other::test_render", REASON), ("other::test_render", None)],
)
def test_skip_and_missing_case_identified(tmp_path: Path, case: str, reason: str | None) -> None:
    xml = junit(tmp_path / "main.xml", case=case, skip=reason)
    with pytest.raises(ValueError, match=case if reason else CASE):
        evidence.cases(xml, "tests", False)


def test_failed_and_duplicate_cases(tmp_path: Path) -> None:
    xml = junit(tmp_path / "test.xml")
    tree = ET.parse(xml)
    suite = tree.getroot()[0]
    suite.append(suite[0])
    tree.write(xml)
    with pytest.raises(ValueError, match="duplicate"):
        evidence.cases(xml, "gnn-conformance", True)
    suite.remove(suite[0])
    ET.SubElement(suite[0], "failure")
    tree.write(xml)
    with pytest.raises(ValueError, match=CASE):
        evidence.cases(xml, "gnn-conformance", True)


@pytest.fixture
def reports(tmp_path: Path) -> Path:
    raw = tmp_path / "reports"
    raw.mkdir()
    junit(raw / "tests.xml")
    pin = json.loads(Path("specs/gnn-pin.json").read_text())
    parser = {
        "ok": True,
        "status": "pass",
        "differences": [],
        "digest_mismatches": [],
        "receipt": {
            "orientation_valid": True,
            "consistency_score": 1.0,
            "gnn_version": pin["tag"].removeprefix("v"),
        },
    }
    (raw / "parser.json").write_text(
        json.dumps(
            {
                "status": "pass",
                "exit_code": 0,
                "pin": {k: pin[k] for k in ("tag", "commit")},
                "semantics": {"ok": True, "differences": []},
                "parser": parser,
            }
        )
    )
    (raw / "environment.json").write_text(
        json.dumps(
            {"runtime_named": True, "tools": {"python": "3.12", "pytest": "9", "coverage": "7"}}
        )
    )
    (raw / "unrelated.log").write_text("private diagnostic")
    return raw


def identity() -> dict:
    return {
        "repository": "example/repo",
        "commit": "1" * 40,
        "tree": "2" * 40,
        "run_id": "123",
        "attempt": "2",
        "job": "gnn-conformance",
    }


def test_round_trip_and_tampering(reports: Path, tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    evidence.pack(reports, bundle, identity())
    assert not (bundle / "unrelated.log").exists()
    assert b"private diagnostic" not in (bundle / "tests.xml").read_bytes()
    assert CASE in evidence.verify(bundle, identity())
    with pytest.raises(ValueError, match="identity"):
        evidence.verify(bundle, dict(identity(), attempt="3"))
    parser = bundle / "parser.json"
    parser.write_text("{}")
    with pytest.raises(ValueError, match="parser.json"):
        evidence.verify(bundle, identity())
    parser.unlink()
    with pytest.raises(ValueError, match="parser.json"):
        evidence.verify(bundle, identity())


@pytest.mark.parametrize("key,value", [("status", "fail"), ("digest_mismatches", ["wrong"])])
def test_invalid_parser_receipt(reports: Path, tmp_path: Path, key: str, value: object) -> None:
    file = reports / "parser.json"
    data = json.loads(file.read_text())
    data["parser"][key] = value
    file.write_text(json.dumps(data))
    bundle = tmp_path / "bundle"
    evidence.pack(reports, bundle, identity())
    with pytest.raises(ValueError, match="parser"):
        evidence.verify(bundle, identity())


def test_short_digest_and_incomplete_bundle(reports: Path, tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    evidence.pack(reports, bundle, identity())
    file = bundle / "manifest.json"
    data = json.loads(file.read_text())
    data["sha256"]["parser.json"] = data["sha256"]["parser.json"][:-1]
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="parser.json"):
        evidence.verify(bundle, identity())
    (reports / "tests.xml").unlink()
    evidence.pack(reports, tmp_path / "partial", identity())
    assert (tmp_path / "partial" / "parser.json").exists()
    with pytest.raises(ValueError, match="tests.xml"):
        evidence.verify(tmp_path / "partial", identity())


def test_workflow_keeps_jobs_guards_and_trigger_split() -> None:
    workflow = yaml.safe_load(Path(".github/workflows/quality.yml").read_text())
    triggers = workflow[True]
    assert set(triggers) == {"pull_request", "push", "schedule", "workflow_dispatch"}
    assert triggers["push"] == {"branches": ["main"]}
    assert triggers["schedule"] == [{"cron": "17 6 * * 1"}]
    assert triggers["workflow_dispatch"] is None
    ignore = triggers["pull_request"]["paths-ignore"]
    assert "**.md" in ignore and "docs/**" in ignore
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["concurrency"]["cancel-in-progress"] is True
    for name in ("tests", "gnn-conformance"):
        job = workflow["jobs"][name]
        assert "pull_request" in job["if"]
        assert job["timeout-minutes"] > 0
        steps = job["steps"]
        assert steps[-1]["uses"] == "./.github/actions/quality-evidence"
        assert "cancelled()" in steps[-1]["if"]
        assert any("--reports" in step.get("run", "") for step in steps)
    advisory = workflow["jobs"]["pr-advisory"]
    assert "pull_request" in advisory["if"]
    assert advisory["timeout-minutes"] > 0
    runs = [step.get("run", "") for step in advisory["steps"]]
    assert any("./run.sh lint" in run for run in runs)
    assert any("./run.sh types" in run for run in runs)
    assert not any("./run.sh manuscript" in run or "mutation_check" in run for run in runs)
    gate_uv = re.search(
        r'^UV_GATE_VERSION="([^"]+)"', Path("run.sh").read_text(), flags=re.MULTILINE
    ).group(1)
    for name in ("pr-advisory", "tests", "gnn-conformance"):
        setup = next(
            step
            for step in workflow["jobs"][name]["steps"]
            if "setup-python-uv" in step.get("uses", "")
        )
        assert setup["with"]["uv-version"] == gate_uv, name
    action = yaml.safe_load(Path(".github/actions/quality-evidence/action.yml").read_text())
    steps = action["runs"]["steps"]
    pins = [step["uses"].split("@") for step in steps if "uses" in step]
    assert [name for name, _ in pins] == ["actions/upload-artifact", "actions/download-artifact"]
    assert all(len(bytes.fromhex(pin)) == 20 for _, pin in pins)
    assert "verify" in steps[-1]["run"]


def test_graph_hashes_use_produced_bytes(tmp_path: Path) -> None:
    files = {
        "cognitive-kb.nq": b"graph",
        "join-query.rq": b"query",
        "join-results.json": b"{}",
        "join-results.md": b"results",
    }
    digests = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    origin = {
        "local_sha256": digests["cognitive-kb.nq"],
        "join_query_sha256": digests["join-query.rq"],
        "result_sha256": {k: v for k, v in digests.items() if k.startswith("join-results")},
    }
    evidence.check_graph(digests, origin)
    for name in files:
        with pytest.raises(ValueError, match=name):
            evidence.check_graph({**digests, name: "0" * 64}, origin)


def test_supplemental_reports_are_isolated(tmp_path: Path) -> None:
    from scripts import gate

    before = gate.COMMANDS["test-full"]
    reports = tmp_path / "out"
    selected = gate.report_commands(before, "test-full", reports, {})
    assert selected[0][: len(before[0])] == before[0]
    assert "--cov" in before[0]
    assert not any(a.startswith("--cov-report") for a in before[0])
    assert f"--cov-report=json:{reports / 'coverage.json'}" in selected[0]
    assert f"--junitxml={reports / 'tests.xml'}" in selected[0]
    assert json.loads((reports / "environment.json").read_bytes())["runtime_named"] is False
    with pytest.raises(FileExistsError):
        gate.report_commands(before, "test-full", reports, {})
    parser_steps = gate.commands("gnn", tmp_path / "python", tmp_path, False)
    selected = gate.report_commands(parser_steps, "gnn", tmp_path / "pinned", {"GNN_ROOT": "gnn"})
    assert selected[0][-2:] == ["--report", str(tmp_path / "pinned/parser.json")]
    assert not any("--cov" in arg for arg in selected[-1])


def test_branch_coverage_summary_counts_exits() -> None:
    totals = {
        "num_statements": 100,
        "num_branches": 30,
        "covered_lines": 95,
        "covered_branches": 22,
        "missing_lines": 5,
        "missing_branches": 8,
        "num_partial_branches": 3,
    }
    report = {"meta": {"branch_coverage": True}, "totals": totals, "files": {"source.py": {}}}
    assert "90.00%" in evidence.coverage_summary(report)
    totals["missing_branches"] = 3
    with pytest.raises(ValueError, match="totals"):
        evidence.coverage_summary(report)
    report["meta"]["branch_coverage"] = False
    with pytest.raises(ValueError, match="branch coverage"):
        evidence.coverage_summary(report)


def test_parser_failure_cannot_publish_private_diagnostics(reports: Path, tmp_path: Path) -> None:
    src = reports / "parser.json"
    data = json.loads(src.read_text())
    data.update(runtime={"path": "private"}, status="not run", exit_code=2)
    data["parser"] = {"status": "not run", "reason": "private subprocess stderr"}
    src.write_text(json.dumps(data))
    (reports / "environment.json").write_text("{")
    evidence.pack(reports, tmp_path / "failed", identity())
    assert b"private" not in (tmp_path / "failed/parser.json").read_bytes()
    assert (tmp_path / "failed/tests.xml").is_file()
    with pytest.raises(ValueError, match="environment.json"):
        evidence.verify(tmp_path / "failed", identity())
