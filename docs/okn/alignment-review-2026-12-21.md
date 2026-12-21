---
title: Identifier review across the original candidate set
type: reference
status: active
updated: 2026-12-21
---

# Identifier review across the original candidate set

The clearest mismatch in [issue 69](https://github.com/ActiveInferenceInstitute/cognitive/issues/69)
is a homonym. The [memory page](../../knowledge_base/cognitive/pattern_completion.md)
describes recall from a partial cue. Its discovery link leads to a
[composition technique](https://www.wikidata.org/w/index.php?title=Q7148375&oldid=2582845198).
The item's [English article](https://en.wikipedia.org/wiki/Pattern_completion)
places it in music. Flag that link for removal. The second rejection concerns
[goal setting](../../knowledge_base/cognitive/goal_setting.md). The page
distinguishes preferred outcomes from the actions taken to reach them.
[Making a motivating plan](https://www.wikidata.org/w/index.php?title=Q199027&oldid=2576388335)
does not identify the operation of specifying those preferences.

These are AI editorial findings for maintainers. The
[comparison records](alignment-review-2026-12-21.json) give the passages,
target versions, rationale and proposed disposition for each pair. The
[maintainer ledger](curation-decisions.json), source links and exported
mappings remain unchanged. A rejection concerns the correspondence. A
deferral names a question to resolve before endorsing it. Neither removes
an existing assertion from the graph.

## What was compared

The [priority list](alignment-review.md#most-frequently-referenced-pages)
and [inventory](curation-scope.json) at
[the source revision](https://github.com/ActiveInferenceInstitute/cognitive/tree/d1f3516bb69a791b6fb3a541e228db12147d14d8/knowledge_base)
determine the order and scope. The knowledge pages match the issue's
[earlier baseline](https://github.com/ActiveInferenceInstitute/cognitive/tree/84e789335401207ff2538979cfd382db52988f5d/knowledge_base).
Each pair uses the page and the exact target IRI. The 697 discovery links
and 53 mappings on 47 mapped pages include 22 pairs in both inventories.
That gives 728 comparisons across 714 pages and 717 distinct targets.
The same item can play different roles on different pages. For example,
[the Friston hypothesis](https://www.wikidata.org/w/index.php?title=Q17014702&oldid=2500358343)
is close to the free energy principle and related to active inference.

| Input on this revision | Keep existing mapping | Keep for discovery | Defer | Reject |
|---|---:|---:|---:|---:|
| Has a mapping, including overlaps | 47 | 0 | 6 | 0 |
| Has only a discovery link | 0 | 485 | 188 | 2 |

No discovery link gained a mapping. The two guides on sensitivity analysis
and hyperparameter optimization have document roles only. For other pages,
an item can still help a reader find the subject when its scope is too
broad for substitution. Where a homonym, missing definition or incompatible
scope leaves the intended sense in doubt, see the question in `rationale`.

For Wikidata, the evidence link opens the inspected item revision. Compare
the English description, relevant statements and aliases with the source
definition and qualifications in the body. All 19 items lacking an English
description are deferred. For the remaining vocabularies the links query
live services. The recorded releases were STATO 2026-04-20, GO 2026-07-26
and ChEBI 258 in [OLS](https://www.ebi.ac.uk/ols4/), and NCIt 26.11e via
[NCI EVS](https://api-evsrest.nci.nih.gov/). Recheck the definition and
status if the service reports a different release. Obsolete or replaced
records need a fresh comparison.

## Start with the six existing mappings to recheck

The first four rows are in the highest-use batch. Consult the
[previous review](mapping-curation-2026-10-20.md) for the original reasoning.

| Local passage | Current relation and target | Evidence still needed |
|---|---|---|
| [Information theory](../../knowledge_base/mathematics/information_theory.md), lines 22–26, 70 | exactMatch [Q131222](https://www.wikidata.org/w/index.php?title=Q131222&oldid=2582264382) | Identify the measures of information. The item's broader field and alias alone do not specify them. |
| [Predictive coding](../../knowledge_base/cognitive/predictive_coding.md), lines 38, 72 | exactMatch [Q1315146](https://www.wikidata.org/w/index.php?title=Q1315146&oldid=2547375441) | Establish whether the model requires hierarchical prediction-error updates. |
| [Decision making](../../knowledge_base/cognitive/decision_making.md), line 37 | exactMatch [Q1331926](https://www.wikidata.org/w/index.php?title=Q1331926&oldid=2583765377) | Check whether the action account includes choosing a belief. |
| [Synaptic plasticity](../../knowledge_base/cognitive/synaptic_plasticity.md), lines 36, 78 | exactMatch [Q1551556](https://www.wikidata.org/w/index.php?title=Q1551556&oldid=2524748119) | Does a structural change count if strength is constant? |
| [Structural plasticity](../../knowledge_base/biology/structural_plasticity.md), lines 36–43 | broadMatch [Q849491](https://www.wikidata.org/w/index.php?title=Q849491&oldid=2584757680) | The item includes more mechanisms but names the brain. Check whether the page also includes structures elsewhere in the nervous system. |
| [Adrenaline](../../knowledge_base/biology/adrenaline.md), line 54 | exactMatch [NCIt C2292](https://api-evsrest.nci.nih.gov/api/v1/concept/ncit/C2292?include=full) | Establish which stereochemical form and preparations fall inside the term. The [ChEBI comparison](https://www.ebi.ac.uk/ols4/api/ontologies/chebi/terms?obo_id=CHEBI:28918) is a separate decision. |

Among the retained relations, 35 are exact, six close and four associative.
For the two hierarchical relations, read from the local concept to the target.

- **Narrower target.** [Variational inference](../../knowledge_base/mathematics/variational_inference.md)
  treats distribution approximation as optimization. The
  [Bayesian case](https://www.wikidata.org/w/index.php?title=Q7915794&oldid=2565963161)
  specializes the problem to posterior inference. Compare the
  [abstract by Blei, Kucukelbir and McAuliffe](https://arxiv.org/abs/1601.00670v9).
- **Broader target.** The [neuromuscular junction page](../../knowledge_base/biology/neuromuscular_junction.md)
  describes motor neurons and skeletal muscle. [GO:0031594](https://www.ebi.ac.uk/ols4/api/ontologies/go/terms?obo_id=GO:0031594)
  also includes invertebrate inhibitory and excitatory junctions.

## Priority pages with no candidate

Batch 1 compares 22 pairs on 21 of the 25 priority pages. Bayesian inference
has two targets. Consciousness retains its discovery link because the
[description](https://www.wikidata.org/w/index.php?title=Q7087&oldid=2584549156)
leaves phenomenal experience open. The four other priority pages have no
pair. On 2026-12-21 the following exact descriptor and term searches
returned no matches. This limited search leaves broader vocabulary coverage
open. A new candidate needs a definition and the same scope comparison.

| Source passage | Searches | Why the nearest wording is insufficient |
|---|---|---|
| [Precision weighting](../../knowledge_base/cognitive/precision_weighting.md), line 31 | [MeSH](https://id.nlm.nih.gov/mesh/lookup/descriptor?label=precision+weighting&match=exact&limit=10), [STATO and OBI](https://www.ebi.ac.uk/ols4/api/search?q=precision+weighting&ontology=stato%2Cobi&exact=true&obsoletes=false&rows=10) | The page weights errors by reliability. [STATO:0000416](https://www.ebi.ac.uk/ols4/api/ontologies/stato/terms?obo_id=STATO:0000416) measures positive predictive value. |
| [Predictive processing](../../knowledge_base/cognitive/predictive_processing.md), line 33 | [MeSH](https://id.nlm.nih.gov/mesh/lookup/descriptor?label=predictive+processing&match=exact&limit=10), [STATO and OBI](https://www.ebi.ac.uk/ols4/api/search?q=predictive+processing&ontology=stato%2Cobi&exact=true&obsoletes=false&rows=10) | The alias on Q1315146 cannot settle whether the brain theory and coding mechanism have the same scope. |
| [Expected free energy](../../knowledge_base/mathematics/expected_free_energy.md), line 38 | [MeSH](https://id.nlm.nih.gov/mesh/lookup/descriptor?label=expected+free+energy&match=exact&limit=10), [STATO and OBI](https://www.ebi.ac.uk/ols4/api/search?q=expected+free+energy&ontology=stato%2Cobi&exact=true&obsoletes=false&rows=10) | The policy objective is distinct from the organizing principle on Q17014702. |
| [Prediction error](../../knowledge_base/cognitive/prediction_error.md), line 30 | [MeSH](https://id.nlm.nih.gov/mesh/lookup/descriptor?label=prediction+error&match=exact&limit=10), [STATO and OBI](https://www.ebi.ac.uk/ols4/api/search?q=prediction+error&ontology=stato%2Cobi&exact=true&obsoletes=false&rows=10) | A candidate should cover the discrepancy between predicted and observed outcomes across the domains used here. |

## Reproduce a batch

From the repository root in the locked development environment, use the
[queue commands](curation-workflow.md#work-through-a-review-batch) with
the dated file. Each output row joins the source path, digest and original
mapping with the comparison by ID and evidence version. Line numbers in
`source_scope` count from the start of the file, including frontmatter.
Changing a page can invalidate its comparison. Check older notes against
the pinned source before carrying a decision forward.

```bash
uv run --no-sync python -m scripts.curation_queue --check --decisions docs/okn/alignment-review-2026-12-21.json
uv run --no-sync python -m scripts.curation_queue alignments --batch 1 --decisions docs/okn/alignment-review-2026-12-21.json
uv run --no-sync python -m scripts.curation_queue alignments --batch 29 --decisions docs/okn/alignment-review-2026-12-21.json
```

The report covers every original pair. The following totals describe the
dated comparisons. See [export statistics](statistics.md) for the live graph.

| Batch | First page | Pairs | Keep mapping | Discovery | Defer | Reject |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `cognitive/active_inference` | 22 | 17 | 1 | 4 | 0 |
| 2 | `mathematics/information_geometry` | 25 | 5 | 14 | 6 | 0 |
| 3 | `cognitive/computational_psychiatry` | 26 | 3 | 15 | 8 | 0 |
| 4 | `biology/amygdala` | 26 | 2 | 13 | 11 | 0 |
| 5 | `cognitive/model_selection` | 25 | 0 | 22 | 3 | 0 |
| 6 | `cognitive/neuroprosthetics` | 26 | 2 | 14 | 9 | 1 |
| 7 | `mathematics/pattern_formation` | 27 | 2 | 16 | 9 | 0 |
| 8 | `systems/dynamical_systems` | 25 | 1 | 19 | 5 | 0 |
| 9 | `cognitive/unsupervised_learning` | 25 | 0 | 17 | 8 | 0 |
| 10 | `biology/cortisol` | 29 | 6 | 18 | 4 | 1 |
| 11 | `philosophy/measurement_problem` | 26 | 1 | 17 | 8 | 0 |
| 12 | `research/cognitive_robotics` | 25 | 1 | 19 | 5 | 0 |
| 13 | `cognitive/contrast_sensitivity` | 25 | 0 | 15 | 10 | 0 |
| 14 | `biology/restoration_ecology` | 25 | 0 | 19 | 6 | 0 |
| 15 | `philosophy/philosophy_of_education` | 25 | 0 | 17 | 8 | 0 |
| 16 | `mathematics/hyperprior` | 25 | 1 | 19 | 5 | 0 |
| 17 | `cognitive/locus_coeruleus` | 25 | 1 | 17 | 7 | 0 |
| 18 | `cognitive/discovery_learning` | 25 | 0 | 19 | 6 | 0 |
| 19 | `mathematics/riemannian_metric` | 25 | 0 | 17 | 8 | 0 |
| 20 | `mathematics/differential_entropy` | 25 | 1 | 16 | 8 | 0 |
| 21 | `cognitive/middle_temporal` | 25 | 0 | 19 | 6 | 0 |
| 22 | `philosophy/informal_logic` | 25 | 0 | 22 | 3 | 0 |
| 23 | `mathematics/coding_theory` | 25 | 0 | 19 | 6 | 0 |
| 24 | `cognitive/ambivalence` | 25 | 0 | 18 | 7 | 0 |
| 25 | `mathematics/complex_geometry` | 25 | 0 | 19 | 6 | 0 |
| 26 | `biology/physiology` | 27 | 2 | 17 | 8 | 0 |
| 27 | `biology/metabolic_engineering` | 26 | 1 | 19 | 6 | 0 |
| 28 | `cognitive/lateral_prefrontal` | 25 | 0 | 17 | 8 | 0 |
| 29 | `mathematics/parallel_computing` | 18 | 1 | 11 | 6 | 0 |
