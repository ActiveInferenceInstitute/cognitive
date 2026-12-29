---
title: Subject review of knowledge pages and teaching examples
type: guide
status: active
updated: 2026-12-29
---

# Subject review of knowledge pages and teaching examples

The [review queue](scholarship-review.jsonl) gives a subject reviewer a page,
a set of lines to inspect and a digest of the source. The
[scope and decisions](scholarship-scope.json) keep each review tied to that
source. All 155 records started pending. A maintainer must decide whether the
sources support a claim, a link belongs in the vault or a value represents a
measurement. This guide tracks [issue 70](https://github.com/ActiveInferenceInstitute/cognitive/issues/70).

The [[docs/development/scholarship-notes-2026-12-21|December reading notes]]
give page and section references, alternative readings, topic comparisons and
examples of how to distinguish assumed values from observations. These AI
editorial suggestions leave every record available for subject review.

## Pick a batch

Run these commands from the repository root in the locked development environment.

```bash
uv run --no-sync python -m scripts.scholarship_review --check
uv run --no-sync python -m scripts.scholarship_review --jsonl --batch priority
uv run --no-sync python -m scripts.scholarship_review --template --batch traditions
```

The first command checks the full inventory and reports dispositions by batch.
The second prints the five mathematics and physics records, one JSON object per
line. The third prints a JSON array of blank decisions for pending tradition
reviews. The initial array had 26 entries. Use the same options for the remaining
page batches `biology`, `cognitive`, `mathematics`, `philosophy` and `systems`,
or for `deferred` topics and `numeric` examples. Omitting `--batch` includes all
records. The commands read local files and print to the terminal.

### Compare a claim with the dated notes

Start with the priority and traditions batches, then check the deferred topics
and numeric examples. Select one batch at a time.

```bash
uv run --no-sync python -m scripts.scholarship_review --reading-list --batch priority
uv run --no-sync python -m scripts.scholarship_review --reading-list --batch traditions
uv run --no-sync python -m scripts.scholarship_review --reading-list --batch deferred
uv run --no-sync python -m scripts.scholarship_review --reading-list --batch numeric
```

Each line pairs the current record with an `editorial_note`. The top-level
`disposition` comes from the maintained review ledger. Only when the ID and
source digest match does the note include a `suggested_disposition`, source
locations and a rationale. Treat those as questions for a subject reviewer.
For `source_changed`, inspect the new passage or candidate list before
consulting the original note. A `missing` note leaves the record available
for review.

For example, compare the illustrative inputs on the ant colony page with
its model citation. A calculation from chosen rates can be correct without
establishing any observed rate. Use `--template` to prepare an independent
decision with the reviewer’s own evidence. Never replace the maintained
queue or decisions with reading-list output.

## Where the 109 pages came from

The [addition commit](https://github.com/ActiveInferenceInstitute/cognitive/commit/7d24d0c21becddf3815a6d7302034f0b677f861f)
introduced exactly 109 paths in the vault. The [second source check](https://github.com/ActiveInferenceInstitute/cognitive/commit/160053a67cb8219434493641e4885123cb866ced)
describes the editorial pass. Its changed files cover only part of the cohort.
With full history, reproduce the ordered `cohort` list with the following command.

```bash
git diff --name-only --diff-filter=A e605189cb8bc63fa680cf2adf632654d5fca3aad 7d24d0c21becddf3815a6d7302034f0b677f861f -- knowledge_base
```

The newline-terminated list has SHA-256
`532cda3f2c67024cefaed93304a08165428255a487025573077c4ef2ddb6629a`.
The scope is pinned so the check works in a shallow clone. Each page record
locates its current claim sections and bibliography by one-based line number.
The following starting questions refer to
[the original review baseline](https://github.com/ActiveInferenceInstitute/cognitive/tree/84e789335401207ff2538979cfd382db52988f5d/knowledge_base).
Use the regenerated queue if a page changes.

| Page | Lines | What to check against the cited edition or passage |
|---|---:|---|
| [[knowledge_base/mathematics/quantum_error_correction]] | 33–39 | Locate the error-correction criterion and the noise assumptions behind the threshold claim in Nielsen and Chuang. |
| [[knowledge_base/mathematics/topological_quantum_field_theory]] | 38–41 | Check the category and dimension assumptions for the Frobenius classification in Kock and the extended case in Lurie. |
| [[knowledge_base/mathematics/lorentzian_manifolds]] | 28–29, 40–41 | Check the hypotheses on Cauchy surfaces and trapped surfaces against the cited treatments and Penrose. |
| [[knowledge_base/mathematics/gauge_theories]] | 36–51 | Check the sign and coupling conventions and what follows from the invariance argument. |
| [[knowledge_base/mathematics/causal_sets]] | 36–43 | Separate the assumptions behind recovery of conformal geometry from those behind the discrete curvature approximation. |
| [[knowledge_base/philosophy/nyaya_logic]] | 31–36 | Locate the five-member argument and the historical comparison in the cited Indian philosophy sources. |
| [[knowledge_base/philosophy/chan_zen]] | 33–38 | Check where the account moves from lineage tradition to historical claims about Huayan. |
| [[knowledge_base/philosophy/kyoto_school]] | 28–36 | Identify the author, translated passage and historical context for each attributed position. |
| [[knowledge_base/philosophy/ubuntu_philosophy]] | 32–39 | Check the scope of the personhood claims and locate the differing views attributed to Menkiti, Gyekye and Eze. |
| [[knowledge_base/philosophy/islamic_philosophy]] | 32–39 | Compare the periodization and schools named in the text with the sections by Benevich and by McGinnis and Acar. |

Treat the tradition batch as a reading order. Several pages warrant perspectives
from multiple traditions. Record the specific unsupported or disputed claim,
any competing reading and the location of the supporting text in the review.

## Deferred topics

At the baseline, all 29 names occurred in the body of at least one page. The scan
located 45 lines across 17 pages and found no exact normalized stem, title or
alias. For example, `frechet_spaces` appears as “Fréchet spaces” at line 72 of
[[knowledge_base/mathematics/path_integral_verification]].
The scan ignores case and combining accents and treats spaces, hyphens and
underscores alike. It excludes catalogs, instructions and README pages. Body
hits can include links or examples and miss paraphrases or phrases spanning
lines. A lexical hit is a lead for reading. Review the surrounding text and
existing concept scope before deciding whether to keep plain text, link a
reviewed destination or request a page. No links are added by the check.

## Teaching values and measurements

The numeric batch covers 17 pages about social insects and related entomology.
The initial scan located 253 lines with Python number tokens, 41 prose lines
with digits and 19 lines containing “illustrative”. These counts overlap.
Python literals include seeds and loop bounds. Prose candidates exclude
fences, headings, list numbering and the bibliography, and can still contain
years or equations. A nearby label alone cannot classify every number.

| Source and lines | Review task |
|---|---|
| [[knowledge_base/biology/ant_colony_organization]] 54–63, 75–78, 102–106, 114–119 | Keep the uniform thresholds, evaporation and deposit rates, steepness and cost matrix explicitly illustrative. Separate the model citation at line 206 from any empirical calibration. |
| [[knowledge_base/biology/bee_communication_systems]] 93, 137–144, 693 and [[knowledge_base/biology/mathematical_models_social_insects]] 181, 613 | Separate the illustrative dance conversion from the approximate distance claim in prose. Locate the actual calibration, population and terrain before using it as a measurement. |
| [[knowledge_base/biology/conservation_biology_social_insects]] 86–88, 266 | Locate the studies, regions, baselines and time intervals for each reported habitat loss or diversity range. |
| [[knowledge_base/biology/ecological_impacts_social_insects]] 92–95, 222–224 | Check soil effects by ecosystem. Distinguish crop types, production volume and economic valuation and identify the reference year for each. |

For a measurement, record the source, units, population, method and exact
table, figure or passage. For a book include the edition and page or section.
If the source is unavailable, record the missing locator. Retain the distinction
between illustrative assumptions and observed quantities.

## Record a decision

Append a completed template entry to `decisions` in `scholarship-scope.json`.
Keep the exact `id` and `source_sha256`. Fill in `reviewer_role`, `reviewed_on`
(YYYY-MM-DD), `evidence` with claim and source locators, `rationale` and a
`disposition`. Partial reviews can use `defer` with a reason and the next
question. Available decisions depend on the record.

| Kind | Dispositions in addition to `defer` |
|---|---|
| Page | `supported`, `needs_sources`, `revise` |
| Topic | `retain_text`, `link_existing`, `commission` |
| Teaching examples | `keep_illustrative`, `measurements_supported`, `needs_locator`, `revise` |

Page and example digests cover the source bytes. A topic digest covers the
ordered candidate paths, matching fields, line numbers and file digests.
Each ID and digest accepts one decision. Retain older decisions when the
digest changes. They contribute to `prior_reviews` and the new version starts
pending. Validation checks the fields and binding. Maintainers verify reviewer
authority, the evidence and any proposed edits.

Regenerate with `uv run --no-sync python -m scripts.scholarship_review --jsonl`.
Save the output outside the checkout, inspect the diff, then replace only the
generated `docs/development/scholarship-review.jsonl`. Run the inventory check
and `./run.sh docs`. A missing or stale queue returns status 1, invalid inputs
return status 2. For accepted source edits follow the
[[docs/development/contribution_guide#Knowledge base changes|knowledge base change procedure]]
and preserve earlier graph evidence.
