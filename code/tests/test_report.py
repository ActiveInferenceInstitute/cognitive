"""The offline report preserves validated records and exposes the same diagnostics as Python."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from cognitive import analyze_trajectory, demo_recordings, write_report
from cognitive.cli import main
from cognitive.recordings import parse_trajectory
from cognitive.settings import Settings
from cognitive.simulation import example_model, run_episode
from markupsafe import Markup


def payloads(path: Path, kind: str) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    matches = re.findall(f'<script type="application/json" class="{kind}">(.*?)</script>', text)
    return [json.loads(raw) for raw in matches]


def single_step():
    return run_episode(example_model(), Settings().inference_config(), 1, seed=2**55 + 1)


def test_report_is_standalone_deterministic_and_round_trips(tmp_path):
    records = demo_recordings()
    path = write_report(records, tmp_path / "sub" / "report.html")
    assert write_report(demo_recordings(), tmp_path / "two.html").read_bytes() == path.read_bytes()
    raw = path.read_text(encoding="utf-8")
    assert "default-src 'none'" in raw
    assert "<script src=" not in raw and "<link " not in raw
    assert "function drawTimeline" in raw and "new ResizeObserver" in raw
    assert "innerHTML" not in raw
    for (name, run), data, meta in zip(
        records.items(), payloads(path, "record"), payloads(path, "metadata"), strict=True
    ):
        assert meta["name"] == name
        assert meta["scores"] == analyze_trajectory(run)
        assert parse_trajectory(data).to_dict() == run.to_dict()


def test_labels_are_text_in_both_html_and_script_contexts(tmp_path):
    text = "</script><img src=x onerror=alert(1)>&'Ω\u2028"
    run = replace(single_step(), state_labels=(text, "B"))
    output = write_report({text: run}, tmp_path / "page.html", title=Markup(text))
    document = output.read_text(encoding="utf-8")
    assert "<img" not in document and document.count("</script>") == 3
    assert "&lt;/script&gt;" in document
    assert payloads(output, "record") == [run.to_dict()]
    (meta,) = payloads(output, "metadata")
    assert meta["seed"] == str(run.seed) and meta["name"] == text


@pytest.mark.parametrize("kind", ["empty", "name", "title", "suffix", "bad-array"])
def test_rejection_preserves_prior_output(tmp_path, kind):
    run = single_step()
    if kind == "bad-array":
        run.beliefs[-1] = 0
    path = tmp_path / ("file.pdf" if kind == "suffix" else "file.html")
    path.write_bytes(b"existing")
    with pytest.raises(ValueError):
        write_report(
            {} if kind == "empty" else {" " if kind == "name" else "one": run},
            path,
            title="" if kind == "title" else "Title",
        )
    assert list(tmp_path.iterdir()) == [path] and path.read_bytes() == b"existing"


def test_failed_replace_cleans_up_its_temporary_file(tmp_path):
    destination = tmp_path / "collection.html"
    destination.mkdir()
    with pytest.raises(OSError):
        write_report({"one": single_step()}, destination)
    assert list(tmp_path.iterdir()) == [destination] and destination.is_dir()


def test_report_cli_disambiguates_stems_and_inspect_is_opt_in(tmp_path, capsys):
    run = single_step()
    files = [str(run.save_json(tmp_path / owner / "run.json")) for owner in ("a", "b")]
    output = tmp_path / "result.html"
    assert main(["report", *files, "--title", "Review", "--output", str(output), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["recordings"] == ["run", "run (2)"]
    assert payloads(output, "record") == [run.to_dict()] * 2
    assert main(["inspect", files[0], "--json"]) == 0
    basic = json.loads(capsys.readouterr().out)
    assert "diagnostics" not in basic
    assert main(["inspect", files[0], "--json", "--diagnostics"]) == 0
    assert json.loads(capsys.readouterr().out) == {**basic, "diagnostics": analyze_trajectory(run)}


def test_report_cli_preserves_inputs_and_requires_one_source_mode(tmp_path, capsys):
    path = single_step().save_json(tmp_path / "input.html")
    original = path.read_bytes()
    out = tmp_path / "out.html"
    for args in [[], ["--demo", str(path)]]:
        assert main(["report", *args, "--output", str(out)]) == 2
    assert main(["report", str(path), "--output", str(path)]) == 2
    assert path.read_bytes() == original and not out.exists()
    assert main(["report", "--demo", "--output", str(out)]) == 0
    assert len(payloads(out, "record")) == 4
    assert str(out) in capsys.readouterr().out


def test_explanation_scales_weights_and_reports_search_limit(capsys):
    args = [
        "explain",
        "--builtin",
        "corridor",
        "--beliefs",
        "1e308,1e308,0,0",
        "--prior",
        "0,3,1",
        "--set",
        "simulation.policy_limit=20",
    ]
    assert main([*args, "--json"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["beliefs"] == [0.5, 0.5, 0, 0]
    assert plan["probabilities"][0] == 0
    assert [a["prior"] for a in plan["actions"]] == [0, 0.75, 0.25]
    assert plan["truncated"] and plan["evaluated_policies"] == 20
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "truncated" in text and "best=" in text and "left" in text


@pytest.mark.parametrize("option", ["--beliefs", "--prior"])
@pytest.mark.parametrize(
    "value",
    ["1e308,1e-300", "1,-1e-500", "1,1e-500", "1,2,3", "0,0", "0,-1", "1,nan", "inf,0", "a,", ""],
)
def test_explain_rejects_invalid_weights(option, value, capsys):
    assert main(["explain", option, value]) == 2
    result = capsys.readouterr()
    assert option in result.err and not result.out


def test_report_without_graphical_backend_or_working_directory_settings(tmp_path):
    (tmp_path / "config.yaml").write_text("not: [valid", encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from cognitive.cli import main
assert main(["report", "--demo", "--output", "offline.html"]) == 0
assert "matplotlib" not in sys.modules
""",
        ],
        cwd=tmp_path,
        check=True,
        timeout=60,
    )
