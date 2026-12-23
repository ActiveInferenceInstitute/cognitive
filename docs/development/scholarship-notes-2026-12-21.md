---
title: Source checks for knowledge pages, topics and teaching examples
type: reference
status: active
updated: 2026-12-21
---

# Source checks for knowledge pages, topics and teaching examples

The [155 reading notes](scholarship-notes-2026-12-21.json) identify passages
to check for [issue 70](https://github.com/ActiveInferenceInstitute/cognitive/issues/70).
For example, the two bee dance examples give different distances for the
same duration. Both examples explicitly mark their factors as illustrative. A field estimate needs a
calibration for a particular population and route.

These are AI editorial suggestions. All 155 records still await subject
review in the [maintained queue](scholarship-review.jsonl). No claim,
measurement, link or new page has been accepted. Keep the
[[docs/development/scholarship-review#Record a decision|maintainer process]]
separate from the reading notes.

## Reading order and coverage

The [addition history](scholarship-review.md#where-the-109-pages-came-from)
reproduces the same 109 paths. The knowledge pages at
[the checked revision](https://github.com/ActiveInferenceInstitute/cognitive/tree/d1f3516bb69a791b6fb3a541e228db12147d14d8/knowledge_base)
match the [issue baseline](https://github.com/ActiveInferenceInstitute/cognitive/tree/84e789335401207ff2538979cfd382db52988f5d/knowledge_base).
Each note uses the queue ID and source digest. Line numbers count from
the start of the file, including frontmatter. Page and example IDs give
the path inside the vault without the Markdown extension. Topic notes
name the matching files and then give comparison passages.

| Page batch | Seek sources | Revise wording | Defer interpretation | Total |
|---|---:|---:|---:|---:|
| Priority mathematics and physics | 1 | 4 | 0 | 5 |
| Traditions | 16 | 6 | 4 | 26 |
| Biology | 3 | 0 | 1 | 4 |
| Cognitive | 3 | 4 | 1 | 8 |
| Other mathematics | 9 | 8 | 4 | 21 |
| Other philosophy | 22 | 2 | 14 | 38 |
| Systems | 2 | 5 | 0 | 7 |
| All pages | 56 | 29 | 24 | 109 |

Start with the first two rows. Each note gives one proposed disposition
and explains which questions remain. A bibliography entry can identify a
work even when the cited edition or passage still needs checking. Locations
reported through a secondary source are leads for checking the original.

## Claims to check first

| Source lines | Comparison for a reviewer |
|---|---|
| [[knowledge_base/mathematics/causal_sets]] 37–43 | [Surya, Theorem 1](https://arxiv.org/pdf/1903.11544v2#page=9) uses a dimension restriction and a chronological map. Compare the next paragraph before restating it for causal order. Check the curvature limit and the separate assumption about fluctuations after [Benincasa and Dowker, eq. (12)](https://arxiv.org/pdf/1001.2725#page=3). |
| [[knowledge_base/mathematics/gauge_theories]] 34–51 | Test the phase and potential shifts together. [Dougherty §4.2](https://plato.stanford.edu/entries/gauge-theories/#GauArg) explains why covariance alone leaves the dynamics open. |
| [[knowledge_base/mathematics/lorentzian_manifolds]] 29–41 | Compare the Cauchy problem in [Bär, Ginoux and Pfäffle, Theorems 3.2.11–12](https://arxiv.org/pdf/0806.1036#page=91) with the distinct hypotheses for incompleteness in [Senovilla, Theorem 2.1](https://arxiv.org/pdf/2108.07296#page=2). |
| [[knowledge_base/mathematics/quantum_error_correction]] 31–39 | [Nielsen and Chuang, contents p. xi](https://assets.cambridge.org/97805216/35035/frontmatter/9780521635035_frontmatter.pdf#page=9) lists §§10.3, 10.3.1 and 10.6 at pp. 435, 438 and 474. Check the recovery condition and the threshold noise model separately in the cited edition. |
| [[knowledge_base/mathematics/topological_quantum_field_theory]] 29–41 | Compare the oriented two-dimensional result with [Lurie, Theorems 2.4.6 and 2.4.18](https://arxiv.org/pdf/0905.0465#page=43). Identify the category and tangential data in each statement. |
| [[knowledge_base/philosophy/nyaya_logic]] 32–36 | Compare [Dasti §1b(ii)](https://iep.utm.edu/nyaya/) with [Gillon §3.2](https://plato.stanford.edu/entries/logic-india/#EmerCanoSyll) and [§4.1](https://plato.stanford.edu/entries/logic-india/#Dign). Check which changes to the five-member argument are attributed to Vasubandhu and which to Dignāga. |
| [[knowledge_base/philosophy/chan_zen]] 31–38 | Separate a lineage account from the historical claim about Huayan influence. [Littlejohn §3d](https://iep.utm.edu/chinese-philosophy/) and [Van Norden and Jones §1.2](https://plato.stanford.edu/entries/buddhism-huayan/#ChinDeve) provide context. Locate an actual borrowing in a Chan text. |
| [[knowledge_base/philosophy/kyoto_school]] 29–36 | [Davis §3.3](https://plato.stanford.edu/entries/kyoto-school/#NishTopoAbsoNoth) identifies the 1934 Nishida passage by volume and translation. Check the attribution to each thinker separately, including the occasion of each wartime statement. |
| [[knowledge_base/philosophy/ubuntu_philosophy]] 30–39 | [Gyekye §4](https://plato.stanford.edu/entries/african-ethics/#MorPer) points to Menkiti (1984) p. 176. [Mangena §§3 and 6c](https://iep.utm.edu/hunhu-ubuntu-southern-african-thought/) points to two Eze passages and Battle. Check the originals and specify the communities under discussion. |
| [[knowledge_base/philosophy/islamic_philosophy]] 33–39 | [Benevich](https://plato.stanford.edu/entries/arabic-islamic-essence/) follows the essence debate. [McGinnis and Acar §1.1](https://plato.stanford.edu/entries/arabic-islamic-religion/#ReasReliKnow) compares positions on reason. A chronology for the entire tradition needs separate evidence. |

## Deferred names

All 29 names remain plain text. The queue locates 45 occurrences in 17
files and no exact normalized stem, title or alias. Broader searches for
synonyms and spelling variants need context too. For example, the Fredholm
references in [[knowledge_base/cognitive/stimulants]] name an author.

The notes recommend retaining plain text for 27 names. Two have possible
destinations to review before linking.

- For unbounded operators, compare line 78 of
  [[knowledge_base/mathematics/path_integral_verification]] with line 31 of
  [[knowledge_base/mathematics/spectral_theory]]. Does the question concern
  only the self-adjoint case already discussed nearby?
- For orchestrated reduction, compare line 1818 of
  [[knowledge_base/cognitive/free_energy_principle]] with lines 36–37 of
  [[knowledge_base/philosophy/quantum_mind]]. A reference title at line 47
  accounts for a literal hit. Check the paragraph and its objections before
  linking the theory. The later probability models have a different scope.

## Teaching notes

The [numeric batch](scholarship-review.md#teaching-values-and-measurements)
covers 303 distinct lines on 17 pages after accounting for overlaps. The
notes recommend keeping five pages illustrative, revising seven and finding
source locators for five. No page received `measurements_supported`.

### Chosen inputs and computed results

In [[knowledge_base/biology/ant_colony_organization]] lines 54–63, 75–79,
102–106 and 114–120, keep the thresholds, rates, response curve and cost
matrix labelled illustrative. With the chosen deposit, worker count and
evaporation, the recurrence approaches 5. Enumerating the 24 assignments
gives minimum cost 15 with three ties. These are consequences of the inputs.
The [model citation](https://doi.org/10.1098/rspb.1996.0229) alone cannot
identify fitted values for a colony.

In [[knowledge_base/biology/myrmecology]] lines 477–491, a trend of either
+0.9 or −0.9 with habitat loss 0.7 gives 0.82. The absolute value discards
the direction of change. Label the score as an exercise and keep it separate
from a conservation assessment under [IUCN criteria](https://www.iucnredlist.org/resources/redlistguidelines).

### Route-specific distance

Compare [[knowledge_base/biology/bee_communication_systems]] lines 66, 93,
144 and 693, [[knowledge_base/biology/apidology]] lines 145–152 and
[[knowledge_base/biology/mathematical_models_social_insects]] lines 181 and
613. For a waggle duration of 0.358 s the two illustrative factors of 1,000
and 750 metres per second give 358 m and 268.5 m.

[Esch et al. (2001)](https://www.nature.com/articles/35079072) report a mean
of 358 ms for bees visiting a feeder 11 m from the hive via a tunnel. The
outdoor calibration used ten marked foragers and a feeder at different
distances to the south. The corresponding outdoor distance was 72 m
([p. 581, Fig. 1 and discussion of Table 1](https://kar.kent.ac.uk/28309/1/Thomas_et_al._Nature_2001.pdf#page=6)).
Retain the example labels. To support the prose estimate, supply the
population, route, fitted range, slope and intercept. One point cannot
supply a general calibration.

### Quantities with different denominators

For [[knowledge_base/biology/ecological_impacts_social_insects]] lines
222–224 and 352–353, keep the following quantities distinct.

| Quantity | Scope and source |
|---|---|
| 87 of 115 crop types | Commodity crops benefiting to some degree from animal pollination, compared with 28 without an identified benefit in that group. [Klein et al. (2007), Fig. 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC1702377/) uses the 2004 crop data. |
| 35% of production by volume | Output from pollinator-dependent crops in that analysis. Only part of their yield depends on pollination. |
| 5–8% of production | Estimated global share directly attributable to animal pollination. The [IPBES assessment, Fig. SPM.3B and accompanying text](https://files.ipbes.net/ipbes-web-prod-public-files/downloads/pdf/ipbes_4_19_annex_ii_spm_pollination_en.pdf#page=8) gives an annual market value of US$235–577 billion in 2015 dollars. Count the repeated value once. |
| US$4.49 billion per year | Estimated US crop losses averted through insect control of native herbivores. [Losey and Vaughan, Table 3 and text](https://www.greatoldbroads.org/wp-content/uploads/formidable/44/Losey-Vaughan-BioScience.pdf#page=8) use 2003 farm receipts and an assumed share for beneficial insects. |

The soil ranges at lines 92 and 94–95 still need site, method, comparison
and time interval. A [meta-analysis of soil fertility](https://pubmed.ncbi.nlm.nih.gov/28369906/)
does not by itself establish infiltration, macroporosity or decomposition
at the stated magnitudes.

In [[knowledge_base/biology/conservation_biology_social_insects]] lines 86–88
and 266, the four percentages need separate studies, taxa, regions,
baselines and years. [Cameron et al. (2011), Methods and Table S1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3021065/)
compare historical records with surveys at 382 US sites in 2007–2009.
Geographic range contraction and relative abundance cannot stand in for
the fraction of habitat lost to agriculture.

## Check the notes without recording decisions

Run the following in the locked development environment from the repository
root. It compares the ID and digest sets before joining the dated file to a
fresh inventory in memory. If a page or a candidate list has changed, compare
the note with the pinned source before reusing it. The check covers binding
and required fields. The source readings still need specialist judgment.

```python
from collections import Counter
from pathlib import Path
import json

from scripts.scholarship_review import apply_decisions, build_inventory

rows = build_inventory(Path.cwd())
path = Path("docs/development/scholarship-notes-2026-12-21.json")
notes = json.loads(path.read_bytes())
assert len(rows) == len(notes) == len({n["id"] for n in notes})
assert {(r["id"], r["source_sha256"]) for r in rows} == {
    (n["id"], n["source_sha256"]) for n in notes
}
checked = apply_decisions(rows, notes)
assert all(r["disposition"] != "pending" for r in checked)
print(dict(sorted(Counter(r["disposition"] for r in checked).items())))
```
