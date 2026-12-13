"""Export the authored roadmap and matching required-reading glossary entries."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ROADMAP = "knowledge_base/learning_roadmap.md"
GLOSSARY = "knowledge_base/glossary.md"
BUNDLE = "specs/education/roadmap.json"


def _bullets(section: str, name: str) -> list[str]:
    block = section.partition(f"- **{name}**:\n")[2]
    return re.findall(r"^  - (.+)$", block.split("\n\n", 1)[0], re.MULTILINE)


def build_bundle(roadmap: str, glossary: str) -> dict[str, Any]:
    """Treat a reading sequence as guidance, with no inferred hard requirements."""
    definitions = {}
    for title, text in re.findall(r"^### (.+)\n\*\*Definition\*\*: (.+)$", glossary, re.M):
        if title in definitions:
            raise ValueError(f"Duplicate glossary entry: {title}")
        definitions[title] = text

    units: list[dict[str, Any]] = []
    terms = {}
    edges = []
    expected = 1
    blocks = roadmap.split("\n#### Week ")[1:]
    for block in blocks:
        heading, _, body = block.partition("\n")
        match = re.fullmatch(r"(\d+)(?:-(\d+))?: (.+)", heading)
        if not match or int(match[1]) != expected or int(match[2] or match[1]) < expected:
            raise ValueError(f"Unexpected week or overlapping range: {heading}")
        key = f"week-{expected:02d}"
        expected = int(match[2] or match[1]) + 1
        section = body.split("\n##", 1)[0]
        exercises = _bullets(section, "Practical Exercises")
        if not exercises or len(set(exercises)) != len(exercises):
            raise ValueError(f"Missing or repeated exercise: {heading}")
        reading = _bullets(section, "Required Reading")
        if not reading:
            raise ValueError(f"Missing reading list: {heading}")
        linked = []
        for target, label in re.findall(r"\[\[([^|\]]+)\|([^\]]+)\]\]", "\n".join(reading)):
            if label not in definitions:
                continue
            term_id = target.removeprefix("knowledge_base/").replace("/", ".")
            entry = {
                "term_id": term_id,
                "term": label,
                "definition": definitions[label],
                "source": GLOSSARY,
            }
            if terms.setdefault(term_id, entry) != entry:
                raise ValueError(f"Conflicting definitions for {target}")
            if term_id not in linked:
                linked.append(term_id)
        if units:
            edges.append(
                {
                    "from_unit": units[-1]["unit_id"],
                    "to_unit": key,
                    "kind": "soft",
                    "rationale": "These blocks are consecutive in the suggested study schedule.",
                }
            )
        units.append(
            {
                "unit_id": key,
                "title": match[3],
                "objectives": [
                    {"objective_id": f"exercise-{i}", "statement": exercise}
                    for i, exercise in enumerate(exercises, start=1)
                ],
                "glossary_terms": linked,
                "prerequisites": [],
                "source_path": ROADMAP,
            }
        )
    if not units or not terms:
        raise ValueError("The roadmap needs week blocks and matching glossary definitions")
    return {
        "schema": "education-contract/v1",
        "provenance": {
            "repository": "ActiveInferenceInstitute/cognitive",
            "generator": "uv run python -m scripts.export_education",
        },
        "units": units,
        "prerequisite_edges": edges,
        "glossary": list(terms.values()),
    }


def main(argv: list[str] | None = None) -> int:
    """Write the projection or compare it with the tracked bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    bundle = build_bundle((ROOT / ROADMAP).read_text(), (ROOT / GLOSSARY).read_text())
    payload = json.dumps(bundle, indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if (ROOT / BUNDLE).read_text() != payload:
            parser.error(f"Stale {BUNDLE}. Run {bundle['provenance']['generator']}")
    else:
        (ROOT / BUNDLE).write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
