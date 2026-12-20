---
title: OKN evidence captures
type: documentation
status: stable
updated: 2026-12-20
---

# `docs/okn/evidence/`

Each capture has a directory named by date and, when needed, topic. The
preserved runs are `2026-10-13`, `2026-10-20`, `2026-10-20-graph-methods`,
`2026-10-23-entity-model`, `2026-11-16-current-corpus`,
`2026-12-20-current-corpus` and `2026-12-20-navigation`. Each directory
contains the queries and SPARQL responses. Its `manifest.json` records
the endpoint, observation time and SHA-256 digests of the graph, queries,
responses and reports.

The two December 20 captures bind different local graphs. The `tests` job
uses `2026-12-20-navigation` for the graph with the corrected Cognitive science
links. The [offline replay instructions](../interoperability.md) describe
how to check the matching graph and query. The parent
[`../README.md`](../README.md) describes the export, and
[`../AGENTS.md`](../AGENTS.md) states what is generated.
