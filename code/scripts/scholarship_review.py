"""Rebuild the editorial review queue without making scholarly decisions."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import tokenize
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from scripts.export_rdf import _markdown_paths, _require_regular_source
from scripts.kb_index import _split
from scripts.markdown_fences import iter_fenced_blocks

DOCS = Path("docs/development")
# Keep the historical cohort fixed even in a shallow checkout. Decisions are separate.
SCOPE_HASH = "b2e1665a1b16a628075dc0922ad752b7d48b7c09151770b86fbeeed858a8d3e3"
PRIORITY = {
    "quantum_error_correction",
    "topological_quantum_field_theory",
    "lorentzian_manifolds",
    "gauge_theories",
    "causal_sets",
}
# Scheduling only. A page may need more than one tradition specialist.
TRADITIONS = {
    "african_communitarianism",
    "ajivika_determinism",
    "bushido_ethics",
    "chan_zen",
    "charvaka_materialism",
    "chinese_buddhism",
    "chinese_philosophy",
    "ethnophilosophy",
    "huayan",
    "islamic_philosophy",
    "jain_philosophy",
    "kokugaku_nativism",
    "kyoto_school",
    "mono_no_aware",
    "nyaya_logic",
    "pure_land",
    "ritual_li",
    "samkhya_dualism",
    "shingon_esoteric",
    "shinto_philosophy",
    "tiantai",
    "ubuntu_philosophy",
    "vedanta_metaphysics",
    "wuwei",
    "yin_yang_theory",
    "ziran_naturalness",
}
OPTIONS = {
    "page": {"supported", "needs_sources", "revise"},
    "topic": {"retain_text", "link_existing", "commission"},
    "examples": {"keep_illustrative", "measurements_supported", "needs_locator", "revise"},
}
Row = dict[str, Any]


def _digest(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _fold(text: str) -> str:
    """Compare lexical candidates, including Fréchet and Frechet."""
    text = text.casefold()
    if not text.isascii():
        text = "".join(
            c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c)
        )
    return " ".join(text.replace("-", " ").replace("_", " ").split())


def topic_candidates(root: Path, topics: list[str]) -> dict[str, list[Row]]:
    """Keep every matching path and occurrence, including competing aliases."""
    hits: dict[str, list[Row]] = {name: [] for name in topics}
    names = {_fold(name): name for name in topics}
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b")
    for path in _markdown_paths(root / "knowledge_base"):
        if path.stem in {"catalog", "AGENTS", "README"}:
            continue
        _require_regular_source(path, root)
        data = path.read_bytes()
        text = data.decode().replace("\r\n", "\n")
        front, body = _split(text)
        aliases = front.get("aliases", [])
        if not isinstance(aliases, list):
            aliases = [aliases]
        fields = [("stem", path.stem), ("title", front.get("title"))]
        fields.extend(("alias", a) for a in aliases)
        matches: dict[str, set[str]] = {}
        for kind, value in fields:
            if isinstance(value, str) and (key := _fold(value)) in names:
                matches.setdefault(names[key], set()).add(kind)
        lines: dict[str, list[int]] = {}
        start = text.count("\n") - body.count("\n") + 1
        for line_no, line in enumerate(body.splitlines(), start):
            for key in set(pattern.findall(_fold(line))):
                lines.setdefault(names[key], []).append(line_no)
        for key in matches.keys() | lines.keys():
            hits[key].append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "matches": sorted(matches.get(key, set())),
                    "lines": lines.get(key, []),
                }
            )
    return hits


def _examples(text: str, end: int) -> Row:
    """Separate Python number tokens from adjacent labels and prose leads."""
    lines = text.splitlines()
    code: set[int] = set()
    fenced: set[int] = set()
    for b in iter_fenced_blocks(text):
        fenced.update(range(b.start_line, b.end_line + 1))
        if b.info in {"python", "py"}:
            tokens = tokenize.generate_tokens(io.StringIO(b.body).readline)
            code.update(b.start_line + t.start[0] for t in tokens if t.type == tokenize.NUMBER)
    start = next((i for i, line in enumerate(lines, 1) if line.startswith("# ")), 0)
    prose = [
        i
        for i, line in enumerate(lines, 1)
        if start < i < end
        and i not in fenced
        and not line.startswith("#")
        and re.search(r"\d", re.sub(r"^\s*\d+[.)]\s+", "", line))
    ]
    return {
        "python_numbers": sorted(code),
        "prose_numbers": prose,
        "illustrative_lines": [
            i for i, line in enumerate(lines, 1) if "illustrative" in line.casefold()
        ],
    }


def _page(root: Path, name: str, kind: str) -> Row:
    _require_regular_source(root / name, root)
    data = (root / name).read_bytes()
    text = data.decode()
    lines = text.splitlines()
    headings = [(i, line[3:]) for i, line in enumerate(lines, 1) if line.startswith("## ")]
    refs = next((i for i, h in headings if h.startswith("References")), None)
    if refs is None:
        raise ValueError(f"missing bibliography in {name}")
    row = {
        "id": f"{kind}:{name.removeprefix('knowledge_base/').removesuffix('.md')}",
        "kind": kind,
        "path": name,
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "references": refs,
    }
    if kind == "examples":
        return {**row, "batch": "numeric", **_examples(text, refs)}
    batch = Path(name).parent.name
    if Path(name).stem in PRIORITY:
        batch = "priority"
    elif Path(name).stem in TRADITIONS:
        batch = "traditions"
    sections = [
        [i, heading]
        for i, heading in headings
        if i < refs and heading.casefold() != "related concepts"
    ]
    return {**row, "batch": batch, "claim_sections": sections}


def apply_decisions(rows: list[Row], decisions: list[Row]) -> list[Row]:
    """Bind completed reviews to exact inputs. Older reviews remain visible in the ledger."""
    by_id = {r["id"]: r for r in rows}
    index: dict[str, dict[str, str]] = {}
    if not isinstance(decisions, list):
        raise ValueError("expected a decisions array")
    for d in decisions:
        required = {
            "id",
            "source_sha256",
            "disposition",
            "reviewed_on",
            "reviewer_role",
            "evidence",
            "rationale",
        }
        if (
            not isinstance(d, dict)
            or set(d) != required
            or any(not isinstance(v, str) or not v.strip() for v in d.values())
        ):
            raise ValueError("incomplete review evidence")
        key, digest = d["id"], d["source_sha256"]
        if key not in by_id or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError(f"invalid review key or digest for {key}")
        if d["disposition"] not in OPTIONS[by_id[key]["kind"]] | {"defer"}:
            raise ValueError(f"invalid disposition for {key}")
        if date.fromisoformat(d["reviewed_on"]).isoformat() != d["reviewed_on"]:
            raise ValueError("use YYYY-MM-DD for the review date")
        reviews = index.setdefault(key, {})
        if digest in reviews:
            raise ValueError(f"duplicate review for {key}")
        reviews[digest] = d["disposition"]
    result = []
    for row in rows:
        reviews = index.get(row["id"], {})
        digest = row["source_sha256"]
        result.append(
            {
                **row,
                "disposition": reviews.get(digest, "pending"),
                "prior_reviews": len(reviews) - int(digest in reviews),
            }
        )
    return result


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate field: {key}")
        result[key] = value
    return result


def build_inventory(root: Path) -> list[Row]:
    """Read the pinned scope and locate current evidence without consulting Git or a network."""
    path = root / DOCS / "scholarship-scope.json"
    _require_regular_source(path, root)
    scope = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if not isinstance(scope, dict) or "decisions" not in scope:
        raise ValueError("missing scope or decisions")
    decisions = scope.pop("decisions")
    if _digest(scope) != SCOPE_HASH:
        raise ValueError("historical cohort or scope changed")
    pages = [_page(root, name, "page") for name in scope["cohort"]]
    pages.sort(key=lambda row: {"priority": 0, "traditions": 1}.get(row["batch"], 2))
    hits = topic_candidates(root, scope["deferred_topics"])
    topics = [
        {
            "id": f"topic:{name}",
            "kind": "topic",
            "batch": "deferred",
            "source_sha256": _digest(paths),
            "candidates": paths,
        }
        for name, paths in hits.items()
    ]
    examples = [_page(root, name, "examples") for name in scope["numeric_examples"]]
    return apply_decisions(pages + topics + examples, decisions)


def reading_list(root: Path, rows: list[Row]) -> list[Row]:
    """Show dated editorial suggestions separately from current subject decisions."""
    path = root / DOCS / "scholarship-notes-2026-12-21.json"
    _require_regular_source(path, root)
    notes = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    # The dated notes follow the decision schema. Validate them in isolation
    # and discard the resulting dispositions, keeping the maintained queue intact.
    apply_decisions(rows, notes)
    by_id = {note["id"]: note for note in notes}
    if len(by_id) != len(notes):
        raise ValueError("duplicate reading note")
    readings = []
    for row in rows:
        note = by_id.get(row["id"])
        if note is None:
            editorial = {"status": "missing"}
        elif note["source_sha256"] != row["source_sha256"]:
            editorial = {"status": "source_changed", "source_sha256": note["source_sha256"]}
        else:
            editorial = {
                "status": "matched",
                "suggested_disposition": note["disposition"],
                "reviewer_role": note["reviewer_role"],
                "reviewed_on": note["reviewed_on"],
                "evidence": note["evidence"],
                "rationale": note["rationale"],
            }
        readings.append({**row, "editorial_note": editorial})
    return readings


def main(argv: list[str] | None = None) -> int:
    """Print one JSON object per line, or compare with the tracked queue."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--jsonl", action="store_true", help="emit one review record per line")
    mode.add_argument("--template", action="store_true", help="emit blank pending decisions")
    mode.add_argument(
        "--reading-list",
        action="store_true",
        help="show matching dated notes alongside each record",
    )
    parser.add_argument("--batch", help="restrict output to one batch")
    args = parser.parse_args(argv)
    if args.check and args.batch:
        parser.error("--check requires the full inventory")
    try:
        rows = build_inventory(args.root)
        if args.reading_list:
            rows = reading_list(args.root, rows)
        if args.batch:
            rows = [r for r in rows if r["batch"] == args.batch]
            if not rows:
                raise ValueError(f"unknown batch: {args.batch}")
        if args.template:
            print(
                json.dumps(
                    [
                        dict(
                            id=r["id"],
                            source_sha256=r["source_sha256"],
                            disposition="",
                            reviewer_role="",
                            reviewed_on="",
                            rationale="",
                            evidence="",
                        )
                        for r in rows
                        if r["disposition"] == "pending"
                    ],
                    indent=2,
                )
            )
            return 0
        output = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        if args.check:
            path = args.root / DOCS / "scholarship-review.jsonl"
            if not path.is_file() or path.read_bytes() != output.encode():
                print(f"Missing or stale {path}. Regenerate with --jsonl.", file=sys.stderr)
                return 1
            print("Scholarship inventory matches.")
            for batch in sorted({r["batch"] for r in rows}):
                stats = Counter(r["disposition"] for r in rows if r["batch"] == batch)
                print(batch, json.dumps(stats, sort_keys=True))
        else:
            sys.stdout.buffer.write(output.encode())
    except (ValueError, OSError, tokenize.TokenError, IndentationError) as exc:
        print(f"Cannot build scholarship inventory: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
