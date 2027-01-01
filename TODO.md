---
title: Cognitive Active Inference — Backlog
type: backlog
status: active
owner: Active Inference Institute
updated: 2026-12-21
---

# Backlog

Open work only. Finished work is in [`CHANGELOG.md`](CHANGELOG.md) and git
history. Remove an item when it is done.

For the documentation, manuscript and pinned GNN prerequisites, see the
[development guide](docs/development/README.md). The
[contribution guide](docs/development/contribution_guide.md#publish-the-local-gate-result)
explains the required local `tests` status for the exact PR head. The optional
[quality workflow](.github/workflows/quality.yml) declares an advisory PR
lint/types job plus push-to-`main`, weekly schedule, and manual triggers, but
the workflow was restored to its prior disabled state while Actions billing is
unavailable. [Run 119](https://github.com/ActiveInferenceInstitute/cognitive/actions/runs/50675134344)
passed on `84e7893` on December 20, 2026. Check current availability before
planning another run.

## Knowledge base

- **Concept pages left unwritten.** Every `[[concept]]` link now resolves. About 100 of the
  names that had no page were written, with references checked against Crossref, SEP, IEP,
  nLab, Open Library or arXiv; the rest were pointed at an existing page or turned into plain
  text. These were left as plain text because they need a reviewer who can check the subject:
  `k_theory`, `motivic_integration`, `model_categories`, `dg_categories`, `linear_types`,
  `spinor_bundles`, `infinity_groupoids`, `stable_homotopy`, `cylinder_measure`,
  `frechet_spaces`, `nuclear_spaces`, `topological_vector_spaces`, `unbounded_operators`,
  `fredholm_theory`, `tensor_networks`, `quantum_propagator`, `index_theory`,
  `handle_decomposition`, `one_particle_irreducible`, `stationary_phase_approximation`,
  `causal_diamonds`, `orchestrated_reduction`, `object_oriented_ontology`,
  `speculative_materialism`, `new_materialisms`, `queer_theory`, `postcolonial_theory`,
  `racial_formation` and `nichiren_buddhism`. Write them, and link them again where the text
  now reads plainly, only with such a reviewer.
- **Review of the newly written pages.** The 109 pages written in this pass were each checked a
  second time against their sources: every reference was looked up again, about 30 pages had
  claims softened or removed where the source did not support them, and a few references were
  corrected. No subject expert has read them, and books were confirmed by author, title, year and
  publisher, not by page. Have the mathematics and physics pages (`quantum_error_correction`,
  `topological_quantum_field_theory`, `lorentzian_manifolds`, `gauge_theories`, `causal_sets`) and
  the tradition pages (`philosophy/` Indian, Chinese, Japanese, African, Islamic) read by someone
  who can check them.
- **Scholarship.** About 1,100 of roughly 1,350 older content pages list two or more
  references, and every classic work cited on them (Shannon, Pearl, Koller and Friedman,
  Broadbent, Baddeley and Hitch, Rescorla and Wagner, Wertheimer, Watson, Ryle, Miller, Tolman,
  Hebb, Jaynes, Friston 2010) has been checked against its record. The rest of the pages are
  mostly navigation, index and software-usage pages. Parameter values and "illustrative"
  numbers in the colony-biology pseudocode remain unsourced and are labelled as illustrative.
  Use the [dated passage notes](docs/development/scholarship-notes-2026-12-21.md)
  for the named pages, deferred topics and illustrative values. Subject
  reviewers still need to assess the claims and record their decisions.
- **Document relations.** Check the citation identities and ambiguous paths
  in the [dated relation review](docs/okn/relation-review-2026-12-21.md).
  Assess the proposed navigation edits separately from the questions about
  scientific interpretation. Recheck affected IDs after any accepted changes.
- **Identifier alignment for the RDF graph.** Review the two proposed
  rejections and six existing mappings flagged in the
  [dated identifier audit](docs/okn/alignment-review-2026-12-21.md).
  Label search and two language model screenings supplied the original
  Wikidata list. The second screening removed 23 of 720 candidates.
  The audit compares each remaining candidate individually. The
  [current inventory](docs/okn/curation-scope.json) still distinguishes
  `rdfs:seeAlso` discovery links from reviewed mappings. Resolve deferrals against
  target definitions and keep unsupported correspondences out of
  `external_mappings`. Apply the [same evidence requirements](docs/okn/curation-workflow.md#record-a-maintainer-decision)
  to new MeSH, mathematics and physics candidates. Reserve
  `skos:exactMatch` for supported equivalence.
