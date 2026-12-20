"""Inspect source-bound review batches without editing the vault or issuing network requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from scripts import export_rdf as rdf
from scripts.rdf_alignment import RELATIONS, checked_iri, reviewed_mappings
from scripts.semantic_review import ReviewContext, build_review_context

SCOPE = "curation-scope.json"
DECISIONS = "curation-decisions.json"
GROUPS_PER_BATCH = 3
PAGES_PER_BATCH = 25
Queue = dict[str, Any]
Queues = dict[str, Queue]


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _relations(view: Queue) -> Queue:
    """Assign each assertion to its first incident group, retaining every membership."""
    assertions = {row["assertion_id"]: row for row in view["assertions"]}
    memberships: dict[str, list[str]] = defaultdict(list)
    batches: dict[str, int] = {}
    for position, group in enumerate(view["endpoint_groups"]):
        for key in group["assertion_ids"]:
            memberships[key].append(group["endpoint"])
            batches.setdefault(key, position // GROUPS_PER_BATCH)
    for key in view["relation_policy_review"]:
        batches[key] = len(view["endpoint_groups"])
    # Some groups can consist entirely of previously assigned assertions.
    numbers = {value: i for i, value in enumerate(sorted(set(batches.values())), 1)}
    records = []
    for key, batch in batches.items():
        row = assertions[key]
        ends = {
            side: {
                k: view["endpoints"][row[side]][k]
                for k in (
                    "path",
                    "source_sha256",
                    "source_url",
                    "title",
                    "role_explanation",
                    "topic_iris",
                )
            }
            for side in ("source", "target")
        }
        context = {
            "id": key,
            **ends,
            "relation": row["relation"],
            "predicate": row["predicate"],
            "reason": row["reason"],
            "declarations": row["declarations"],
        }
        records.append(
            {
                **context,
                "groups": memberships[key],
                "batch": numbers[batch],
                "version": _digest(context),
            }
        )
    return {"counts": view["counts"], "records": records}


def _alignments(root: Path, ctx: ReviewContext) -> Queue:
    """Union discovery and reviewed targets per document without promoting its role."""
    incoming, mappings = rdf.alignment_counts(ctx.graph)
    index = ctx.index
    paths = {
        rdf.iri(rdf.page_iri(p.relative_to(rdf.KB_NAME).with_suffix("").as_posix())): path
        for path in ctx.sources
        if (p := Path(path)).is_relative_to(rdf.KB_NAME) and p.suffix.casefold() == ".md"
    }
    discovery = {
        page: target[1:-1]
        for page, target in index.pairs(rdf.PREFIXES["rdfs"] + "seeAlso")
        if page in paths and target.startswith("<" + rdf.WIKIDATA_ENTITY)
    }
    candidates = set(discovery) | set(mappings)
    # Use the same top pages and tiebreak as alignment_markdown, including pages
    # that have no candidate. Subsequent batches take only pages with targets.
    ranked = sorted(incoming, key=lambda p: (-incoming[p], p))[:PAGES_PER_BATCH]
    rest = sorted(candidates.difference(ranked), key=lambda p: (-incoming[p], p))
    first = [page for page in ranked if page in candidates]
    records = []
    overlap = 0
    for position, page in enumerate(first + rest):
        path = paths[page]
        rdf._require_regular_source(root / path, root)
        data = (root / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != ctx.sources[path]:
            raise ValueError(f"source changed during alignment review: {path}")
        fm, _ = rdf._split(data.decode("utf-8"))
        (url,) = index.objects(page, rdf.PREFIXES["dcterms"] + "source")
        topic = next(iter(index.objects(page, rdf.PREFIXES["schema"] + "about")), None)
        source = {
            "path": path,
            "source_url": url[1:-1],
            "source_sha256": ctx.sources[path],
            "definition": str(fm.get("definition") or ""),
            "scope_note": str(fm.get("scope_note") or ""),
        }
        reviewed = {m.target: asdict(m) for m in reviewed_mappings(fm.get("external_mappings"))}
        emitted = {(pred[1:-1], obj[1:-1]) for pred, obj in mappings.get(page, [])}
        if emitted != {
            (rdf.PREFIXES["skos"] + m["relation"], target) for target, m in reviewed.items()
        }:
            raise ValueError(f"mapping report differs from source: {path}")
        targets = set(reviewed)
        if page in discovery:
            overlap += discovery[page] in reviewed
            targets.add(discovery[page])
        batch = (
            1
            if position < len(first)
            else 1 + bool(first) + (position - len(first)) // PAGES_PER_BATCH
        )
        for target in sorted(targets):
            context = {
                "id": "alignment-" + _digest([page[1:-1], target]),
                "source": source,
                "topic": topic[1:-1] if topic else None,
                "target": target,
                "discovery": target == discovery.get(page),
                "mapping": reviewed.get(target),
            }
            records.append(
                {**context, "incoming": incoming[page], "batch": batch, "version": _digest(context)}
            )
    report = ctx.report
    reviewed_count = sum(report.mapping_relations.values())
    if (
        len(discovery) != report.discovery_pages
        or len(records) != len(discovery) + reviewed_count - overlap
    ):
        raise ValueError("candidate union differs from exporter totals")
    return {
        "counts": {
            "discoveries": len(discovery),
            "reviewed": reviewed_count,
            "reviewed_pages": report.aligned_pages,
            "overlap": overlap,
            "discovery_only": len(discovery) - overlap,
            "distinct_pairs": len(records),
            "document_only": sum(r["topic"] is None for r in records),
        },
        "priority_pages_without_target": [paths[p] for p in ranked if p not in candidates],
        "records": records,
    }


def build_queues(root: Path) -> Queues:
    """Recompute both inventories from the same graph and exact file contents."""
    ctx = build_review_context(root)
    # Retain the normalized, symlink-checked root for both source inventories.
    root = ctx.root
    queues = {"relations": _relations(ctx.queue), "alignments": _alignments(root, ctx)}
    rdf._require_stable_sources(root, ctx.sources)
    return queues


def scope(queues: Queues) -> dict[str, Any]:
    """Return a compact snapshot for code review, independent of human decisions."""
    return {
        "schema_version": 1,
        "counts": {name: q["counts"] for name, q in queues.items()},
        "versions": {r["id"]: r["version"] for q in queues.values() for r in q["records"]},
    }


def _template(row: Queue) -> dict[str, str]:
    """Leave judgment fields blank. An incomplete template is never a decision."""
    draft = {
        "version": row["version"],
        "reviewed_on": "",
        "reviewer_role": "",
        "disposition": "",
        "rationale": "",
    }
    if row["id"].startswith("alignment-"):
        draft.update(source_scope="", target_scope="", evidence="")
    return draft


def _decision(row: Queue, value: Any) -> None:
    fields = set(_template(row))
    if not isinstance(value, dict) or value.get("version") != row["version"]:
        raise ValueError("missing or stale source version")
    disposition = value.get("disposition")
    if not isinstance(disposition, str):
        raise ValueError("expected a disposition")
    allowed = {"defer"}
    if row["id"].startswith("alignment-"):
        checked_iri(value.get("evidence"))
        allowed.add("reject")
        if row["discovery"]:
            allowed.add("discovery_only")
        if row["topic"]:
            allowed.update(RELATIONS)
        if disposition in {"broadMatch", "narrowMatch"}:
            fields.add("direction")
            direction = "target_broader" if disposition == "broadMatch" else "target_narrower"
            if value.get("direction") != direction:
                raise ValueError(f"{disposition} requires {direction}")
    else:
        allowed.update({"retain_document", "propose_source_change", "request_policy_review"})
    if disposition not in allowed:
        raise ValueError(f"unsupported disposition, expected one of {sorted(allowed)}")
    if set(value) != fields or any(not isinstance(v, str) or not v.strip() for v in value.values()):
        raise ValueError(f"require nonempty strings for exactly {sorted(fields)}")
    reviewed = value["reviewed_on"]
    if date.fromisoformat(reviewed).isoformat() != reviewed:
        raise ValueError("use YYYY-MM-DD for reviewed_on")


def check_decisions(queues: Queues, decisions: Any) -> None:
    """Validate partial human reviews. A valid record cannot establish scientific truth."""
    if not isinstance(decisions, dict):
        raise ValueError("decisions must be an object keyed by review ID")
    rows = {r["id"]: r for q in queues.values() for r in q["records"]}
    for key, value in decisions.items():
        if key not in rows:
            raise ValueError(f"unknown review ID: {key}")
        try:
            _decision(rows[key], value)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate record or field: {key}")
        result[key] = value
    return result


def _progress(queue: Queue, decisions: dict, batch: int | None) -> Queue:
    rows = queue["records"]
    selected = [r for r in rows if batch is None or batch == r["batch"]]
    if batch is not None and not selected:
        raise ValueError(f"no batch {batch}")
    return {
        **queue,
        "batch_sizes": dict(Counter(r["batch"] for r in rows)),
        "progress": dict(
            Counter(
                decisions[r["id"]]["disposition"] if r["id"] in decisions else "pending"
                for r in rows
            )
        ),
        "records": [{**r, "decision": decisions.get(r["id"])} for r in selected],
    }


def _show(data: object) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("queue", nargs="?", choices=("relations", "alignments"))
    parser.add_argument("--batch", type=int, help="one-based batch within the selected queue")
    parser.add_argument("--template", action="store_true", help="print blank pending reviews")
    parser.add_argument("--decisions", type=Path, help="read a separate review file")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--scope", action="store_true", help="print a new source inventory")
    modes.add_argument(
        "--check", action="store_true", help="verify the tracked inventory and decisions"
    )
    args = parser.parse_args(argv)
    if bool(args.queue) == bool(args.scope or args.check) or (
        (args.batch is not None or args.template) and not args.queue
    ):
        parser.error("select a queue with optional --batch, or use --scope or --check")
    if args.batch is not None and args.batch < 1:
        parser.error("batch numbers start at 1")
    if args.scope and args.decisions:
        parser.error("--scope is independent of decisions")
    try:
        queues = build_queues(args.root)
        docs = args.root / rdf.DOCS_DIR
        if args.scope:
            _show(scope(queues))
            return 0
        current = scope(queues)
        if args.check:
            baseline = json.loads((docs / SCOPE).read_bytes(), object_pairs_hook=_unique)
            if not isinstance(baseline, dict) or not isinstance(baseline.get("versions"), dict):
                raise ValueError("invalid scope inventory")
            if _digest(current) != _digest(baseline):
                old, new = baseline["versions"], current["versions"]
                _show(
                    {
                        "added": sorted(new.keys() - old.keys()),
                        "removed": sorted(old.keys() - new.keys()),
                        "changed": sorted(k for k in old.keys() & new.keys() if old[k] != new[k]),
                        "counts": current["counts"],
                    }
                )
                return 1
        decisions = json.loads(
            (args.decisions or docs / DECISIONS).read_bytes(), object_pairs_hook=_unique
        )
        check_decisions(queues, decisions)
        if args.queue:
            review = _progress(queues[args.queue], decisions, args.batch)
            if args.template:
                _show({r["id"]: _template(r) for r in review["records"] if r["decision"] is None})
            else:
                _show(review)
        else:
            _show({"counts": current["counts"], "decisions": len(decisions)})
        return 0
    except (ValueError, OSError, yaml.YAMLError) as exc:
        print(f"curation queue: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
