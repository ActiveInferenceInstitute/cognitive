"""Exercise review inventory and reviewer input against a small real graph."""

import json
from pathlib import Path

import pytest
import yaml
from scripts.curation_queue import build_queues, check_decisions, main, scope


def page(root: Path, name: str, **metadata: object) -> Path:
    path = root / "knowledge_base" / f"{name}.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text("---\n" + yaml.safe_dump(metadata) + "---\nText.\n")
    return path


def vault(root: Path):
    mapping = {
        "target": "http://www.wikidata.org/entity/Q1",
        "relation": "closeMatch",
        "reviewed_on": "2026-10-20",
        "rationale": "Related scope",
        "evidence": "https://www.wikidata.org/wiki/Q1",
    }
    page(
        root,
        "topic",
        type="concept",
        definition="Source definition",
        wikidata="Q1",
        external_mappings=[
            mapping,
            dict(mapping, target="https://example.org/topic", relation="broadMatch"),
        ],
        semantic_relations=[
            {"type": "implements", "links": ["[[guide]]", "[[guide]]"]},
            {"type": "unknown relation", "links": ["[[other]]"]},
            {"type": "documents", "links": ["[[guide]]"]},
        ],
    )
    page(root, "other", type="concept", wikidata="Q1")
    page(
        root,
        "guide",
        type="guide",
        wikidata="Q2",
        semantic_relations=[{"type": "implements", "links": ["[[citation]]"]}],
    )
    page(root, "citation", type="citation")
    docs = root / "docs/okn"
    docs.mkdir(parents=True)
    (docs / "curation-decisions.json").write_text("{}")
    return build_queues(root)


def test_unique_assertions_cover_overlaps_repeats_and_unassigned_policy(tmp_path):
    queues = vault(tmp_path)
    rows = queues["relations"]["records"]
    assert len(rows) == len({r["id"] for r in rows}) == 3
    assert [r["batch"] for r in rows] == [1, 1, 2]
    assert all(r["relation"] != "documents" for r in rows)
    overlap = next(r for r in rows if r["source"]["path"].endswith("guide.md"))
    assert overlap["groups"] == ["guide", "citation"]
    repeat = next(r for r in rows if len(r["declarations"]) == 2)
    assert "#L" in repeat["declarations"][0]["source_url"]
    assert repeat["target"]["topic_iris"] == []
    assert rows[-1]["groups"] == []
    again = build_queues(tmp_path)
    assert again == queues
    assert str(tmp_path) not in json.dumps(queues)


def test_alignment_union_preserves_original_review_and_separate_discovery(tmp_path):
    queues = vault(tmp_path)
    alignments = queues["alignments"]
    rows = alignments["records"]
    assert len(rows) == len({r["id"] for r in rows}) == 4
    assert alignments["counts"]["overlap"] == 1
    assert sum(r["discovery"] for r in rows) == 3
    assert sum(r["mapping"] is not None for r in rows) == 2
    assert rows[0]["source"]["path"] == "knowledge_base/guide.md"
    assert rows[0]["topic"] is None
    assert rows[0]["mapping"] is None
    both = next(r for r in rows if r["mapping"] and r["discovery"])
    assert both["source"]["definition"] == "Source definition"
    assert both["mapping"]["relation"] == "closeMatch"
    assert both["mapping"]["evidence"] == "https://www.wikidata.org/wiki/Q1"
    assert len([r for r in rows if r["target"].endswith("Q1")]) == 2
    assert [r["batch"] for r in rows] == [1, 1, 2, 2]
    assert alignments["priority_pages_without_target"] == ["knowledge_base/citation.md"]


def decision(row, **updates):
    fields = dict(
        version=row["version"],
        reviewed_on="2026-12-20",
        reviewer_role="subject reviewer",
        rationale="Source and target scopes differ.",
        disposition="defer",
    )
    if row["id"].startswith("alignment-"):
        fields.update(source_scope="Local", target_scope="External", evidence="https://example.org")
    return {row["id"]: fields | updates}


def test_decisions_require_source_binding_evidence_and_supported_roles(tmp_path):
    queues = vault(tmp_path)
    rows = queues["alignments"]["records"]
    topic = next(r for r in rows if r["mapping"] and not r["discovery"])
    doc = next(r for r in rows if r["topic"] is None)
    assertion = queues["relations"]["records"][0]
    valid = (
        decision(assertion, disposition="retain_document")
        | decision(topic, disposition="broadMatch", direction="target_broader")
        | decision(doc, disposition="discovery_only")
    )
    check_decisions(queues, valid)
    for bad in (
        [],
        {"unknown": {}},
        {assertion["id"]: None},
        decision(topic, version="bad"),
        decision(assertion, disposition="exactMatch"),
        decision(assertion, reviewer_role=" "),
        decision(assertion, reviewed_on="2026-02-29"),
        decision(topic, disposition="exactMatch", evidence=""),
        decision(topic, disposition="discovery_only"),
        decision(topic, disposition="broadMatch", direction="target_narrower"),
        decision(topic, disposition="narrowMatch"),
        decision(doc, disposition="relatedMatch"),
        decision(topic, target_scope=False),
        decision(topic, evidence="an unsupported reference"),
    ):
        with pytest.raises(ValueError):
            check_decisions(queues, bad)
    # A body edit can change the evidence for a decision on either endpoint.
    with (tmp_path / "knowledge_base/guide.md").open("a") as handle:
        handle.write("Revision.\n")
    modified = build_queues(tmp_path)
    assert queues["relations"]["records"][0]["id"] == modified["relations"]["records"][0]["id"]
    with pytest.raises(ValueError, match="version"):
        check_decisions(modified, decision(assertion))


def test_cli_batches_and_stale_inventory_are_read_only(tmp_path, capsys):
    queues = vault(tmp_path)
    args = ["--root", str(tmp_path)]
    docs = tmp_path / "docs/okn"
    baseline = docs / "curation-scope.json"
    assert main([*args, "--scope"]) == 0
    rendered = capsys.readouterr().out
    assert json.loads(rendered) == scope(queues)
    baseline.write_text(rendered)
    assert main([*args, "--check"]) == 0
    capsys.readouterr()
    row = queues["relations"]["records"][0]
    decisions = docs / "curation-decisions.json"
    decisions.write_text(json.dumps(decision(row)))
    assert main([*args, "relations", "--batch", "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert [r["id"] for r in result["records"]] == [
        r["id"] for r in queues["relations"]["records"][:2]
    ]
    assert result["progress"] == {"defer": 1, "pending": 2}
    assert result["records"][0]["decision"]["disposition"] == "defer"
    assert result["records"][1]["decision"] is None
    assert main([*args, "relations", "--batch", "1", "--template"]) == 0
    draft = json.loads(capsys.readouterr().out)
    (pending,) = draft
    assert pending == queues["relations"]["records"][1]["id"]
    assert draft[pending]["disposition"] == ""
    with pytest.raises(ValueError):
        check_decisions(queues, draft)
    assert main([*args, "alignments", "--batch", "42"]) == 2
    capsys.readouterr()
    page(tmp_path, "new", type="concept", wikidata="Q9")
    assert main([*args, "--check"]) == 1
    assert len(json.loads(capsys.readouterr().out)["added"]) == 1
    assert baseline.read_text() == rendered
    decisions.write_text('{"id": {}, "id": {}}')
    assert main([*args, "relations"]) == 2
    assert "duplicate" in capsys.readouterr().err


def test_later_batches_keep_each_page_intact_and_rank_incoming_references(tmp_path):
    topics = [f"article-{i:02}" for i in range(51)]
    for number, name in enumerate(topics, 1):
        page(tmp_path, name, type="concept", wikidata=f"Q{number}")
    page(
        tmp_path,
        "hub",
        type="guide",
        semantic_relations=[
            {"type": "documents", "links": [f"[[{topic}]]" for topic in topics]},
            {"type": "implements", "links": [f"[[{topics[-1]}]]"]},
        ],
    )
    rows = build_queues(tmp_path)["alignments"]["records"]
    assert rows[0]["incoming"] == 2
    assert rows[0]["target"].endswith("Q51")
    assert rows[1]["target"].endswith("Q1")
    assert [r["batch"] for r in rows] == [1] * 25 + [2] * 25 + [3]


def test_scope_reports_removed_candidates_changed_versions_and_retained_ids(tmp_path, capsys):
    first = vault(tmp_path)
    args = ["--root", str(tmp_path), "--check"]
    docs = tmp_path / "docs/okn"
    inventory = docs / "curation-scope.json"
    inventory.write_text(json.dumps(scope(first)))
    topic = next(
        r for r in first["alignments"]["records"] if r["target"].endswith("Q1") and not r["mapping"]
    )
    page(tmp_path, "other", type="concept", wikidata="Q123")
    assert main(args) == 1
    diff = json.loads(capsys.readouterr().out)
    assert diff["removed"] == [topic["id"]]
    assert len(diff["added"]) == 1
    policy = first["relations"]["records"][-1]
    assert diff["changed"] == [policy["id"]]
    current = scope(build_queues(tmp_path))
    inventory.write_text(json.dumps(current))
    assert main(args) == 0
    rejected = tmp_path / "old.json"
    rejected.write_text(json.dumps(decision(topic, disposition="reject")))
    assert main([*args, "--decisions", str(rejected)]) == 2
    assert "unknown review ID" in capsys.readouterr().err
    inventory.write_text("[]")
    assert main(args) == 2


def test_default_cli_root_includes_in_tree_runtime(tmp_path: Path, monkeypatch, capsys):
    """A module outside the fixture vault cannot expose a relative-root inventory mismatch."""
    from scripts import export_rdf

    vault(tmp_path)
    script = tmp_path / "code/scripts/export_rdf.py"
    script.parent.mkdir(parents=True)
    for name in export_rdf.RUNTIME_SOURCE_NAMES:
        (script.parent / name).write_bytes(Path(export_rdf.__file__).with_name(name).read_bytes())
    monkeypatch.setattr(export_rdf, "__file__", str(script))
    monkeypatch.chdir(tmp_path)
    expected = scope(build_queues(tmp_path))
    assert main(["--scope"]) == 0
    assert json.loads(capsys.readouterr().out) == expected
