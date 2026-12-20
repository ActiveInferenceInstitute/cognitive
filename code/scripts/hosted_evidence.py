"""Collect the manual quality jobs' scoped reports, then verify the downloaded bytes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

PARSER_CASE = "code.tests.test_gnn_conformance::test_pinned_parser_agrees_with_the_reader"
SKIP_REASON = "no pinned GNN runtime named for this run"
SCHEMA = "cognitive-quality/v1"
GRAPH = {"cognitive-kb.nq", "join-query.rq", "join-results.json", "join-results.md"}
COMMON = {"tests.xml", "environment.json"}
REPORTS = {
    "tests": COMMON | GRAPH | {"coverage.json"},
    "gnn-conformance": COMMON | {"parser.json"},
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cases(xml: Path, job: str, runtime_named: bool) -> dict[str, str]:
    """Require the same parser test in both reports. Only its known skip is conditional."""
    root = ET.parse(xml).getroot()
    expected_skip = job == "tests" and not runtime_named
    results: dict[str, str] = {}
    rejected = []
    for node in root.iter("testcase"):
        key = node.attrib["classname"] + "::" + node.attrib["name"]
        if key in results:
            raise ValueError(f"duplicate test case {key}")
        skip = node.find("skipped")
        results[key] = "passed" if skip is None else "skipped"
        if (
            node.find("error") is not None
            or node.find("failure") is not None
            or skip is not None
            and not (
                expected_skip
                and key == PARSER_CASE
                and skip.get("type") == "pytest.skip"
                and skip.get("message") == SKIP_REASON
            )
        ):
            rejected.append(key)
    if rejected:
        raise ValueError("Failed or unexpectedly skipped cases: " + ", ".join(rejected))
    if results.get(PARSER_CASE) != ("skipped" if expected_skip else "passed"):
        raise ValueError(f"Missing or unexpected result for {PARSER_CASE}")
    suites = list(root.iter("testsuite"))
    if len(suites) != 1 or any(
        int(suites[0].attrib[key]) != count
        for key, count in {
            "tests": len(results),
            "errors": 0,
            "failures": 0,
            "skipped": int(expected_skip),
        }.items()
    ):
        raise ValueError("JUnit totals disagree with individual cases")
    return results


def scoped_xml(raw: Path, output: Path) -> None:
    """Keep test identities and outcomes. Exclude hostnames, captured output and tracebacks."""
    root = ET.parse(raw).getroot()
    allowed = {
        "testsuites": set(),
        "testsuite": {"name", "tests", "failures", "errors", "skipped", "time"},
        "testcase": {"classname", "name", "time"},
        "failure": set(),
        "error": set(),
        "skipped": {"type", "message"},
    }
    for node in root.iter():
        node.text = node.tail = None
        node.attrib = {k: v for k, v in node.attrib.items() if k in allowed.get(node.tag, set())}
        if node.tag == "skipped" and node.get("message") != SKIP_REASON:
            node.attrib.pop("message", None)
        for child in list(node):
            if child.tag not in allowed:
                node.remove(child)
    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)


def scoped_report(name: str, data: dict) -> dict:
    """Restrict job metadata to results. A failed probe can contain arbitrary stderr."""
    if name == "environment.json":
        tools = data["tools"]
        return {
            "runtime_named": data["runtime_named"],
            "tools": {
                k: tools[k] for k in ("python", "pytest", "pytest-cov", "coverage") if k in tools
            },
        }
    parser = data["parser"]
    receipt = parser.get("receipt", {})

    def checks(record: dict) -> dict:
        result = {"ok": record.get("ok")}
        for field in ("differences", "digest_mismatches"):
            if field in record:
                if not isinstance(record[field], list):
                    raise ValueError(f"Expected list for {field}")
                result[field] = ["redacted"] * len(record[field])
        return result

    return {
        "status": data["status"],
        "exit_code": data["exit_code"],
        "pin": {k: data["pin"][k] for k in ("tag", "commit")},
        "semantics": checks(data["semantics"]),
        "parser": {
            "status": parser["status"],
            **checks(parser),
            "receipt": {
                k: receipt.get(k) for k in ("gnn_version", "consistency_score", "orientation_valid")
            },
        },
    }


def pack(raw: Path, output: Path, identity: dict) -> None:
    """Preserve available diagnostics even on failed jobs. Only verification can pass a job."""
    output.mkdir()
    hashes = {}
    for name in sorted(REPORTS[identity["job"]]):
        src = raw / name
        if not src.is_file() or src.is_symlink():
            continue
        dest = output / name
        if name == "tests.xml":
            try:
                scoped_xml(src, dest)
            except ET.ParseError:
                continue
        elif name in {"environment.json", "parser.json"}:
            try:
                data = scoped_report(name, json.loads(src.read_bytes()))
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            dest.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
        else:
            shutil.copyfile(src, dest)
        hashes[name] = digest(dest)
    manifest = {"schema": SCHEMA, "identity": identity, "sha256": hashes}
    if "environment.json" in hashes:
        manifest["tools"] = json.loads((output / "environment.json").read_bytes())["tools"]
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def check_graph(hashes: dict, origin: dict) -> None:
    """Bind the generated graph, live query source and replay outputs to the reviewed capture."""
    expected = {
        "cognitive-kb.nq": origin["local_sha256"],
        "join-query.rq": origin["join_query_sha256"],
        **origin["result_sha256"],
    }
    for name in sorted(GRAPH):
        if hashes[name] != expected[name]:
            raise ValueError(f"Capture and replay differ for {name}")


def check_parser(report: dict) -> str:
    pin = json.loads(Path("specs/gnn-pin.json").read_bytes())
    parser = report["parser"]
    receipt = parser.get("receipt") or {}
    if not (
        report["status"] == "pass"
        and report["exit_code"] == 0
        and report["pin"] == {k: pin[k] for k in ("tag", "commit")}
        and report["semantics"]["ok"] is True
        and report["semantics"]["differences"] == []
        and parser["status"] == "pass"
        and parser["ok"] is True
        and parser["digest_mismatches"] == []
        and parser["differences"] == []
        and receipt.get("gnn_version") == pin["tag"].removeprefix("v")
        and receipt.get("orientation_valid") is True
        and receipt.get("consistency_score") == 1.0
    ):
        raise ValueError("Missing, inconsistent or failed pinned parser result")
    return f"Pinned GNN {pin['tag']} at `{pin['commit']}` passed."


def coverage_summary(report: dict) -> str:
    totals = report["totals"]
    if report["meta"]["branch_coverage"] is not True or not report["files"]:
        raise ValueError("Missing branch coverage")
    statements, branches = totals["num_statements"], totals["num_branches"]
    lines, exits = totals["covered_lines"], totals["covered_branches"]
    if not (
        0 <= lines <= statements
        and 0 <= exits <= branches
        and branches > 0
        and statements > 0
        and statements - lines == totals["missing_lines"]
        and branches - exits == totals["missing_branches"]
    ):
        raise ValueError("Inconsistent coverage totals")
    return (
        f"Main job coverage {(lines + exits) / (statements + branches):.2%} "
        f"({lines}/{statements} statements and {exits}/{branches} branch exits)."
    )


def verify(bundle: Path, identity: dict) -> str:
    """Verify an exact inventory against the checked-out source, run and job."""
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    if manifest["schema"] != SCHEMA or manifest["identity"] != identity:
        raise ValueError("Unexpected evidence schema or identity")
    hashes = manifest["sha256"]
    job = identity["job"]
    required = REPORTS[job]
    files = {p.name for p in bundle.iterdir()} - {"manifest.json"}
    missing = (files ^ required) | (set(hashes) ^ required)
    if missing:
        raise ValueError(f"Missing or unexpected evidence: {sorted(missing)}")
    for name, expected in hashes.items():
        path = bundle / name
        if (
            not re.fullmatch("[0-9a-f]{64}", expected)
            or path.is_symlink()
            or not path.is_file()
            or digest(path) != expected
        ):
            raise ValueError(f"Invalid SHA-256 for {name}")
    env = json.loads((bundle / "environment.json").read_bytes())
    if (
        env["tools"] != manifest["tools"]
        or not all(env["tools"].get(tool) for tool in ("python", "pytest", "coverage"))
        or not isinstance(env["runtime_named"], bool)
    ):
        raise ValueError("Invalid test environment")
    results = cases(bundle / "tests.xml", job, env["runtime_named"])
    passed = sum(result == "passed" for result in results.values())
    summary = [
        f"### Verified {job} evidence",
        "",
        f"{passed} passed, {len(results) - passed} skipped.",
        f"`{PARSER_CASE}` {results[PARSER_CASE]}.",
        f"Commit `{identity['commit']}`, tree `{identity['tree']}`.",
    ]
    if job == "tests":
        origin = json.loads(
            Path("docs/okn/explanations/2026-12-20-navigation/join-support.json").read_bytes()
        )["origin"]
        check_graph(hashes, origin)
        summary.append(coverage_summary(json.loads((bundle / "coverage.json").read_bytes())))
        summary.extend(f"- `{name}` SHA-256 `{hashes[name]}`" for name in sorted(GRAPH))
    else:
        if not env["runtime_named"]:
            raise ValueError("Pinned parser runtime was absent")
        summary.append(check_parser(json.loads((bundle / "parser.json").read_bytes())))
    return "\n".join(summary) + "\n"


def workflow_identity() -> dict[str, str]:
    def rev(spec: str) -> str:
        return subprocess.check_output(["git", "rev-parse", spec], text=True).strip()

    if rev("HEAD") != os.environ["GITHUB_SHA"]:
        raise ValueError("Checkout differs from workflow commit")
    return {
        "repository": os.environ["GITHUB_REPOSITORY"],
        "commit": os.environ["GITHUB_SHA"],
        "tree": rev("HEAD^{tree}"),
        "run_id": os.environ["GITHUB_RUN_ID"],
        "attempt": os.environ["GITHUB_RUN_ATTEMPT"],
        "job": os.environ["GITHUB_JOB"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["pack", "verify"])
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--reports", type=Path)
    args = parser.parse_args()
    identity = workflow_identity()
    if args.operation == "pack":
        if not args.reports:
            parser.error("pack requires --reports")
        pack(args.reports, args.bundle, identity)
    else:
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], check=True)
        summary = verify(args.bundle, identity)
        print(summary)
        if location := os.environ.get("GITHUB_STEP_SUMMARY"):
            with Path(location).open("a") as handle:
                handle.write(summary)


if __name__ == "__main__":
    main()
