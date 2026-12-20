---
title: OKN registry entry for cognitive-kb
description: The accepted cognitive-kb registry entry, its proposed update, and the handoff to lakeFS.
type: guide
status: stable
updated: 2026-12-20
---

# Registry entry for cognitive-kb

FRINK accepted the initial registration through
[pull request 535](https://github.com/frink-okn/okn-registry/pull/535) on
November 3, 2026. For a new graph, follow the
[registry contribution guide](https://registry.okn.us/registry/contribute/).
For this existing graph, start from the [current upstream file](https://github.com/frink-okn/okn-registry/blob/main/docs/registry/kgs/cognitive-kb.md)
and preserve its metadata.

## Update the evidence link

The [December 20 navigation results](evidence/2026-12-20-navigation/join-results.md)
come from joining a **local** Cognitive export with live identifier-mappings and
Ubergraph responses. [Offline replay](interoperability.md) checks the recorded
inputs and results. The registry describes the graph. Its service URLs alone
cannot identify the release behind them.

| Field or content | Responsibility for this update |
|---|---|
| Title, description, contacts, homepage and evidence links | Cognitive maintainers propose factual changes for registry review. Only the evidence text and link change here. |
| `shortname`, `template`, `stats`, `sparql`, `tpf`, `kgf` | Preserve the registry and service configuration. Coordinate any change with FRINK and RENCI. |
| `frink-options` and other upstream fields | Preserve the lakeFS and documentation paths, KGF prefixes and authoritative namespaces, comments and any newly added fields. Route proposed changes to the corresponding registry maintainers. |

1. Record the upstream commit. Check whether the evidence link already points
   to the reviewed capture or to a newer release. Stop if it does.
2. Compare the current text with the [reviewed upstream revision](https://github.com/frink-okn/okn-registry/blob/44e3c58a4524ef9878f928eecc30ec96c445a150/docs/registry/kgs/cognitive-kb.md).
   For the November evidence link, save the following diff as
   `evidence.patch` outside the registry checkout.

```diff
--- a/docs/registry/kgs/cognitive-kb.md
+++ b/docs/registry/kgs/cognitive-kb.md
@@ -48,6 +48,6 @@
 A cross-graph query follows reviewed Wikidata mappings through the OKN
 identifier-mappings graph to labeled OBO identifiers in Ubergraph. The query,
-captured responses and replayable join evidence for the current corpus are in
-[`docs/okn/evidence/2026-11-16-current-corpus`](https://github.com/ActiveInferenceInstitute/cognitive/tree/main/docs/okn/evidence/2026-11-16-current-corpus).
+captured responses and offline replay of the December 20 local export are in
+[`docs/okn/evidence/2026-12-20-navigation`](https://github.com/ActiveInferenceInstitute/cognitive/tree/main/docs/okn/evidence/2026-12-20-navigation).
 The join demonstrates identifier-based discovery while preserving the stated
 mapping predicates. The reusable capture and submission methods are maintained
```

3. From a clean registry checkout, use `git apply --check /path/to/evidence.patch`
   before `git apply /path/to/evidence.patch`. If the context has changed,
   reconcile with the registry maintainers. Inspect the complete diff and
   confirm that only the two evidence lines changed. Leave the YAML header
   byte-for-byte intact.
4. Submit only the reviewed change through the registry contribution
   workflow when authorized. Follow the separate [landing-zone handoff](landing_zone.md)
   for staging and deployment. A deployment claim requires the release receipt
   linking the source, lakeFS object, processed release and endpoint checks.

## Bundle reference

`daf-okn bundle-rdf` reads the following Markdown block. It shows the result
for the reviewed upstream revision. Use the diff above for updates to a newer
checkout. Copying this snapshot over a live entry could discard upstream work.

````markdown
---
template: overrides/kg.html
shortname: cognitive-kb
title: Cognitive Active Inference knowledge base
description: Concept pages on Active Inference and related fields, with typed and untyped relations and citation records, as SKOS/Dublin Core/schema.org RDF.
stats: https://registry.okn.us/kg-stats/cognitive-kb
homepage: https://github.com/ActiveInferenceInstitute/cognitive
sparql: https://apps.okn.us/cognitive-kb/sparql
tpf: https://apps.okn.us/kgf/cognitive-kb/latest/tpf
kgf: https://apps.okn.us/kgf/cognitive-kb
frink-options:
  lakefs-repo: cognitive-kb
  documentation-path: cognitive-kb
  kgf:
    # No roles: the federation defaults already cover every naming predicate
    # this graph uses (skos:prefLabel, dcterms:title, rdfs:label; skos:altLabel,
    # schema:alternateName; dcterms:description, rdfs:comment, skos:definition).
    semantics:
      prefixes:
        cognitive-kb: "https://purl.org/okn/frink/kg/cognitive-kb/"
      authoritative_namespaces:
        - cognitive-kb
contacts:
  - email: daniel@activeinference.institute
    github: docxology
    label: "Daniel Ari Friedman"
---

The knowledge base of the Active Inference Institute's `cognitive` repository as RDF. Every
page is a `schema:CreativeWork` document. Topic-bearing documents link through
`schema:about` and `dcterms:subject` to separate stable `/concept/<path>` SKOS
concepts in one concept scheme, grouped into domain `skos:Collection`s.
Conceptual relations have concept endpoints and explicit predicate meanings;
document references, citations, navigation, redirects and documentation relations
retain document endpoints. Ambiguous mixed-role assertions are preserved under
`https://purl.org/okn/frink/kg/cognitive-kb/relation/document/` without a SKOS
super-property. Body links use `dcterms:references`. Citation pages carry
authors, year and DOI (`schema:sameAs`). Explicit reviewed mappings use SKOS
predicates with source, rationale and review-date evidence. Unreviewed Wikidata
identifiers are `rdfs:seeAlso` discovery links. Tags point to concepts; citation
relations reuse BIBO. Provenance is `prov:wasDerivedFrom` the public
repository; repository-owned graph content is licensed under CC BY 4.0.
The graph serves public research and education by connecting explanatory concepts
and their literature across Active Inference, cognitive science, mathematics and
biology. SKOS correspondences apply to concept meanings and do not assert OWL
identity or clinical equivalence. No external grant funding is claimed.

A cross-graph query follows reviewed Wikidata mappings through the OKN
identifier-mappings graph to labeled OBO identifiers in Ubergraph. The query,
captured responses and offline replay of the December 20 local export are in
[`docs/okn/evidence/2026-12-20-navigation`](https://github.com/ActiveInferenceInstitute/cognitive/tree/main/docs/okn/evidence/2026-12-20-navigation).
The join demonstrates identifier-based discovery while preserving the stated
mapping predicates. The reusable capture and submission methods are maintained
in `docxology/daf-okn`.

Entity IRIs are under `https://purl.org/okn/frink/kg/cognitive-kb/`; the named graph is
`https://purl.org/okn/frink/kg/cognitive-kb`. A prose description, vocabulary mapping, sample
and counts are in the source repository: <https://github.com/ActiveInferenceInstitute/cognitive/tree/main/docs/okn>.
The exporter, `code/scripts/export_rdf.py`, is in the same repository.
````

## Steps

Before an authorized release, check the [submission criteria](submission_criteria.md)
and verify the [release bundle](landing_zone.md#prepare-the-release-bundle).
Preserve the earlier capture and release receipts with the source revisions they describe.
