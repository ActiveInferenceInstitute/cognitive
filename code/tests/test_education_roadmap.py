"""Keep real roadmap exercises, ordering and concept identities reproducible."""

import hashlib
import json
import re
from pathlib import Path

import pytest
from scripts.export_education import build_bundle, main

ROOT = Path(__file__).resolve().parents[2]
ROADMAP = (ROOT / "knowledge_base/learning_roadmap.md").read_text()
GLOSSARY = (ROOT / "knowledge_base/glossary.md").read_text()


def test_roadmap_order_is_advisory_and_readings_keep_their_definitions():
    bundle = build_bundle(ROADMAP, GLOSSARY)
    pointer = json.loads((ROOT / "education-contract.json").read_text())
    assert pointer["contract"] == bundle["schema"]
    schema = (ROOT / "specs/education/schema.json").read_bytes()
    assert hashlib.sha256(schema).hexdigest() == pointer["schema_sha256"]
    (target,) = pointer["bundles"]
    assert json.loads((ROOT / target).read_text()) == bundle
    assert main(["--check"]) == 0
    units = bundle["units"]
    assert [u["title"] for u in units] == re.findall(r"(?m)^#### Week [0-9-]+: (.+)", ROADMAP)
    assert all(not u["prerequisites"] for u in units)
    first = units[0]
    assert first["objectives"][0]["statement"] == "Implement basic Bayesian updating"
    assert "cognitive.bayesian_inference" in first["glossary_terms"]
    terms = {item["term_id"]: item for item in bundle["glossary"]}
    assert set(terms) == {t for u in units for t in u["glossary_terms"]}
    assert all(t["definition"] in GLOSSARY for t in terms.values())
    assert [(e["from_unit"], e["to_unit"], e["kind"]) for e in bundle["prerequisite_edges"]] == [
        (a["unit_id"], b["unit_id"], "soft") for a, b in zip(units[:-1], units[1:], strict=True)
    ]


def test_bad_schedule_missing_exercises_or_ambiguous_term_do_not_pass():
    with pytest.raises(ValueError, match="week"):
        build_bundle(ROADMAP.replace("Week 2:", "Week 3:"), GLOSSARY)
    with pytest.raises(ValueError, match="exercise"):
        build_bundle(ROADMAP.replace("Practical Exercises", "Reading", 1), GLOSSARY)
    with pytest.raises(ValueError, match="Duplicate"):
        build_bundle(ROADMAP, GLOSSARY + GLOSSARY)
