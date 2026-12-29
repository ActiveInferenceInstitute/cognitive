"""Exercise the complete editorial inventory and source-bound review decisions."""

import hashlib
import json
from pathlib import Path

import pytest
from scripts.scholarship_review import (
    apply_decisions,
    build_inventory,
    main,
    reading_list,
    topic_candidates,
)

ROOT = Path(__file__).resolve().parents[2]


def test_complete_review_inventory() -> None:
    rows = build_inventory(ROOT)
    pages = [r for r in rows if r["kind"] == "page"]
    topics = [r for r in rows if r["kind"] == "topic"]
    numbers = [r for r in rows if r["kind"] == "examples"]
    assert len(pages) == 109
    assert len(topics) == 29
    assert len(numbers) == 17
    assert len({r["id"] for r in rows}) == len(rows)
    assert all(r["claim_sections"] and r["references"] for r in pages)
    assert {Path(r["path"]).stem for r in pages[:5]} == {
        "quantum_error_correction",
        "topological_quantum_field_theory",
        "lorentzian_manifolds",
        "gauge_theories",
        "causal_sets",
    }
    assert {Path(r["path"]).stem for r in pages if r["batch"] == "traditions"} >= {
        "nyaya_logic",
        "chan_zen",
        "kyoto_school",
        "ubuntu_philosophy",
        "islamic_philosophy",
    }
    ant = numbers[0]
    assert ant["id"] == "examples:biology/ant_colony_organization"
    assert {56, 75, 102, 114} <= set(ant["illustrative_lines"])
    assert {56, 75, 102, 115, 118} <= set(ant["python_numbers"])
    assert 114 not in ant["python_numbers"]  # explanatory comment, not code
    assert (
        93
        in next(r for r in numbers if r["id"].endswith("/bee_communication_systems"))[
            "prose_numbers"
        ]
    )
    assert ant["source_sha256"] == hashlib.sha256((ROOT / ant["path"]).read_bytes()).hexdigest()
    assert main(["--root", str(ROOT), "--check"]) == 0


def test_alias_collisions_mentions_and_accents(tmp_path: Path) -> None:
    kb = tmp_path / "knowledge_base"
    kb.mkdir()
    (kb / "other.md").write_text(
        "---\ntitle: K-theory\naliases: Fréchet spaces\n---\n\nFréchet spaces and K theory\n"
    )
    (kb / "k_theory.md").write_text("---\naliases: [frechet_spaces]\n---\nPreK Theoryx")
    hits = topic_candidates(tmp_path, ["frechet_spaces", "k_theory", "linear_types"])
    assert hits["linear_types"] == []
    assert [r["matches"] for r in hits["frechet_spaces"]] == [["alias"], ["alias"]]
    assert [r["matches"] for r in hits["k_theory"]] == [["stem"], ["title"]]
    assert [r["lines"] for r in hits["k_theory"]] == [[], [6]]
    before = hits["k_theory"][0]["sha256"]
    (kb / "k_theory.md").write_text("Changed evidence")
    assert topic_candidates(tmp_path, ["k_theory"])["k_theory"][0]["sha256"] != before


def test_review_requires_current_digest_and_evidence() -> None:
    row = {"kind": "topic", "id": "topic:k_theory", "source_sha256": "a" * 64}
    decision = {
        "id": row["id"],
        "source_sha256": row["source_sha256"],
        "disposition": "retain_text",
        "reviewer_role": "mathematics editor",
        "reviewed_on": "2026-12-20",
        "evidence": "other.md#L6",
        "rationale": "Different context",
    }
    assert apply_decisions([row], [decision])[0]["disposition"] == "retain_text"
    stale = apply_decisions([dict(row, source_sha256="b" * 64)], [decision])[0]
    assert stale["disposition"] == "pending"
    assert stale["prior_reviews"] == 1
    assert apply_decisions([row], [decision])[0]["prior_reviews"] == 0
    for bad in (
        {"source_sha256": "0"},
        {"reviewed_on": "bad"},
        {"id": "unknown"},
        {"evidence": "  "},
        {"disposition": "supported"},
        {"reviewer_role": None},
    ):
        with pytest.raises(ValueError):
            apply_decisions([row], [{**decision, **bad}])
    with pytest.raises(ValueError, match="duplicate"):
        apply_decisions([row], [decision, decision])


def test_scope_and_check_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "docs/development"
    folder.mkdir(parents=True)
    scope = json.loads((ROOT / "docs/development/scholarship-scope.json").read_bytes())
    scope["cohort"][2] = "knowledge_base/different.md"
    (folder / "scholarship-scope.json").write_text(json.dumps(scope))
    assert main(["--root", str(tmp_path), "--check"]) == 2
    assert "cohort" in capsys.readouterr().err


def test_partial_reviews_and_stale_queue(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "docs/development"
    folder.mkdir(parents=True)
    name = "scholarship-scope.json"
    scope = json.loads((ROOT / "docs/development" / name).read_bytes())
    scope["decisions"] = []
    for path in scope["cohort"] + scope["numeric_examples"]:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / path).read_bytes())
    (folder / name).write_text(json.dumps(scope))
    args = ["--root", str(tmp_path)]
    assert main(args + ["--template", "--batch", "priority"]) == 0
    drafts = json.loads(capsys.readouterr().out)
    assert len(drafts) == 5
    assert drafts[0]["disposition"] == ""
    draft = drafts[0]
    draft.update(
        disposition="defer",
        reviewer_role="editor",
        reviewed_on="2026-12-20",
        rationale="Needs a reference locator",
        evidence="Causal sets, section on dynamics",
    )
    scope["decisions"] = [draft]
    (folder / name).write_text(json.dumps(scope))
    assert main(args + ["--jsonl"]) == 0
    output = capsys.readouterr().out
    first = json.loads(output.splitlines()[0])
    assert first["disposition"] == "defer"
    queue = folder / "scholarship-review.jsonl"
    queue.write_text(output)
    assert main(args + ["--check"]) == 0
    path = tmp_path / first["path"]
    path.write_bytes(path.read_bytes() + b"\n")
    assert main(args + ["--check"]) == 1
    assert queue.read_text() == output
    assert main(args + ["--jsonl", "--batch", "priority"]) == 0
    stale = json.loads(capsys.readouterr().out.splitlines()[-5])
    assert stale["disposition"] == "pending"
    assert stale["prior_reviews"] == 1
    assert main(args + ["--template", "--batch", "unknown"]) == 2
    with pytest.raises(SystemExit):
        main(args + ["--batch", "priority", "--check"])
    path.write_text("# Missing bibliography")
    assert main(args + ["--check"]) == 2
    (folder / name).write_text('{"decisions":[],"decisions":[]}')
    assert main(args + ["--check"]) == 2
    assert "duplicate field" in capsys.readouterr().err


def test_reading_list_keeps_matched_suggestions_separate_and_withholds_stale_ones(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "docs/development"
    folder.mkdir(parents=True)
    path = folder / "scholarship-notes-2026-12-21.json"
    current = {
        "id": "topic:linear_types",
        "kind": "topic",
        "source_sha256": "a" * 64,
        "disposition": "pending",
    }
    other = dict(current, id="topic:k_theory")
    note = {
        "id": current["id"],
        "source_sha256": current["source_sha256"],
        "reviewed_on": "2026-12-21",
        "reviewer_role": "editorial source check",
        "evidence": "Passage at line 10",
        "rationale": "Check the context before linking.",
        "disposition": "retain_text",
    }
    path.write_text(json.dumps([note]))
    matched, missing = reading_list(tmp_path, [current, other])
    assert matched["disposition"] == "pending"
    assert matched["editorial_note"]["suggested_disposition"] == "retain_text"
    assert matched["editorial_note"]["evidence"] == note["evidence"]
    assert missing["editorial_note"] == {"status": "missing"}
    decided = dict(current, disposition="commission")
    assert reading_list(tmp_path, [decided])[0]["disposition"] == "commission"
    changed = dict(current, source_sha256="b" * 64)
    assert reading_list(tmp_path, [changed])[0]["editorial_note"] == {
        "status": "source_changed",
        "source_sha256": note["source_sha256"],
    }
    assert "editorial_note" not in current
    path.write_text(json.dumps([note, dict(note, source_sha256="b" * 64)]))
    with pytest.raises(ValueError, match="duplicate reading note"):
        reading_list(tmp_path, [current])
