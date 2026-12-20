---
title: OKN evidence captures
type: documentation
status: stable
updated: 2026-12-20
---

# `docs/okn/evidence/`

Each capture keeps the SPARQL requests, responses and join reports.
`manifest.json` records the endpoint, observation time and SHA-256 digests
of the local graph, join query and each request and response.

| Capture | Manifest schema | Stored `join-query.rq` | Report digests |
|---|---|---|---|
| `2026-10-13` | Unversioned | No | No |
| `2026-10-20` | Unversioned | No | No |
| `2026-10-20-graph-methods` | 2 | Yes | Yes |
| `2026-10-23-entity-model` | 3 | Yes | Yes |
| `2026-11-16-current-corpus` | 3 | Yes | Yes |
| `2026-12-20-current-corpus` | 3 | Yes | Yes |
| `2026-12-20-navigation` | 3 | Yes | Yes |

The unversioned captures preserve a digest of the join query without a copy
of its text. Starting with schema 2, the query is stored and the manifest's
`files` inventory covers both `join-results.json` and `join-results.md`.

The two December 20 captures bind different local graphs. The `tests` job
uses `2026-12-20-navigation` for the graph with the corrected Cognitive science
links. The [offline replay instructions](../interoperability.md) describe
how to check the matching graph and query. The parent
[`../README.md`](../README.md) describes the export, and
[`../AGENTS.md`](../AGENTS.md) states what is generated.
