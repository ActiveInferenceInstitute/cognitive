---
title: Inspecting captured cross-graph assertion paths
type: reference
status: stable
updated: 2026-12-20
---

# Inspecting captured cross-graph assertion paths

The [captured result](evidence/2026-12-20-navigation/join-results.md) connects a
document, its topic, a reviewed Wikidata mapping and returned external ontology
mapping/label assertions. The optional `daf-okn explain-join` workflow makes the supporting
predicates, review records and raw response locations inspectable for each path.
It produces a separately versioned report beside the capture.

The current offline example includes the complete
[support report](explanations/2026-12-20-navigation/join-support.md),
[machine-readable evidence](explanations/2026-12-20-navigation/join-support.json)
and [support manifest](explanations/2026-12-20-navigation/support-manifest.json).
The navigation capture and its explanation bind the graph after the
[Cognitive science links were corrected](interoperability.md). The earlier
[December 20 report](explanations/2026-12-20-current-corpus/join-support.md)
remains paired with the previous graph.

Use the compatible daf-okn revision pinned in
[`uv.lock`](../../uv.lock). To explain this capture offline, use the matching
Resource Description Framework (RDF) export at `output/okn/cognitive-kb.nq`.
Check its SHA-256 against `local_sha256` in the capture manifest first.
Use a new output directory when generating a report.

```bash
daf-okn explain-join --source output/okn/cognitive-kb.nq \
  --query docs/okn/queries/cross_graph_obo.rq \
  --capture docs/okn/evidence/2026-12-20-navigation \
  --output output/okn-join-support
daf-okn explain-join --source output/okn/cognitive-kb.nq \
  --query docs/okn/queries/cross_graph_obo.rq \
  --capture docs/okn/evidence/2026-12-20-navigation \
  --output output/okn-join-support --check
```

The workflow verifies capture custody and recomputed result bytes before
publishing support. The current explanation profile uses schema-3 captures and
complete local mapping reviews. Historical captures retain their original replay
contracts. See the methods repository's
[explanation contract](https://github.com/docxology/daf-okn/blob/main/docs/okn/join-explanations.md)
for exact supported terms, output schema, limits and failure behavior.

## Reading the evidence

Document source, mapping review source and remote observation time have distinct
meanings. The local review describes its specific subject/predicate/object;
review records for a different target do not support this path. The remote
mapping and label retain the graph, query, response hash and binding location
that supplied them.

The original string-valued rows may share several language/datatype solutions.
The explanation retains those alternatives and their multiplicity together,
without assigning an invented unique language to an old display row. Raw
response terms and any parser materialization differences remain distinguishable.

The path records each assertion separately. It performs no composed mapping
inference and adds no assertion to the canonical N-Quads. Remote labels alone
provide no review of the local concept's denotation. Deprecation/replacement
information was not requested by the captured label queries; that state remains
explicitly uncaptured. Hash agreement establishes consistency with the supplied
artifacts, while source review and scientific interpretation remain separate.

## Review work beyond a joined row

The [endpoint curation workflow](curation-workflow.md) and generated
[semantic review queue](semantic-review.md) show ambiguous source
interpretations involving document-only endpoints. Their group memberships can
overlap; distinct assertion coverage is reported separately. Source-declared
roles and relation direction remain preserved for a reviewer to inspect.

The [alignment queue](alignment-review.md) addresses external correspondence
review. A missing join, an unmapped topic and an unresolved conceptual
interpretation are separate dispositions; none authorizes an automatic mapping
or topic assignment.
