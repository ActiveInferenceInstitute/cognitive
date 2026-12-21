---
title: Document relation review by endpoint group
type: reference
status: active
updated: 2026-12-21
---

# Document relation review by endpoint group

For [issue 66](https://github.com/ActiveInferenceInstitute/cognitive/issues/66),
an AI editorial reviewer read the declarations and the relevant passages at
both ends of each link. The [individual findings](relation-review-2026-12-21.json)
cover every distinct assertion in the pinned queue. Of 349 links, 254 can
stay as document references, 71 have proposed edits and 24 need a decision
about interpretation. A useful reading link can still lead to a citation
with incorrect metadata. Review the bibliographic issues separately.

Scientific priority, implementation dependencies and the choice of a new
topic remain with maintainers and subject reviewers.
No source edit, new concept, inverse edge or mapping has been applied.

## First three groups

| Endpoint | Keep as document links | Propose a source edit | Refer for interpretation |
|---|---:|---:|---:|
| Neural network implementations | 14 | 6 | 4 |
| Friston 2010 citation | 19 | 0 | 0 |
| Numerical methods guide | 7 | 6 | 4 |

- **Neural networks.** The [guide](../../knowledge_base/free_energy_principle/implementations/neural_networks.md)
  opens with a warning about its sketches. Several incoming links use the
  guide as if it defined the whole model class. Label those links as
  examples. The guide's own link to benchmarking should describe the
  reporting procedure. The destination reports no neural comparison.
  Ask which dependency was intended where a header says a brain network
  extends the guide or the Python package rests on the sketch.
- **Friston 2010.** Keep the citation record and the directions of the
  reading links. The ecological critique, the continuous-time derivation and
  the discrete tutorial all point to a common review for different reasons.
  The label `extends` does not establish agreement or a formal derivation.
  The predictive coding page's earlier reference also illustrates why
  `foundational_for` cannot determine priority.
- **Numerical methods.** The [guide](../../knowledge_base/mathematics/numerical_methods.md)
  explains probability arithmetic. Its entropy, KL and softmax links match
  the worked examples. For a concrete correction, the automatic differentiation
  page promises finite differences and error behaviour. The
  [finite difference article](../../knowledge_base/mathematics/finite_difference.md)
  actually covers those formulas. Check the intended destinations for the
  solver references before adding or retyping a relation.

## Where a link check can miss a problem

**Which page does the export cite?** Comparing the exported target and the
strict path result for each declaration gave two differences. Both use
`mathematics/free_energy_principle`. The
[exporter](../../code/scripts/export_rdf.py) calls the default
[resolver](../../code/scripts/verify_links.py), whose fallback by filename
finds the [cognitive overview](../../knowledge_base/cognitive/free_energy_principle.md).
Strict path lookup finds the [mathematics page](../../knowledge_base/mathematics/free_energy_principle.md).
Both resolvers select the latter with `knowledge_base/mathematics/free_energy_principle`.

| ID prefix | Source and proposed check |
|---|---|
| `69ea5662b660` | [Citation](../../knowledge_base/citations/friston_2012.md), line 26. Identify the paper first, then check which account the author intended. |
| `3cd00a6b2228` | [Implementation note](../../knowledge_base/research/active_inference_implementation.md), lines 15 and 131. Compare the declaration and the body together before qualifying the path. |

**Check the reader's destination.** The label “Agent Architectures” leads to
a [domain index](../../knowledge_base/free_energy_principle/AGENTS.md) on the
[robotics](../../knowledge_base/free_energy_principle/implementations/robotics.md)
(line 21), [decision making](../../knowledge_base/free_energy_principle/cognitive/decision_making.md)
(line 27) and [planning](../../knowledge_base/free_energy_principle/mathematics/expected_free_energy.md)
(line 23) pages. Label it as an index if navigation is the intent. The
[systems entry](../../knowledge_base/systems/swarm_intelligence_implementation.md)
is a redirect. Link to the [implementation guide](../../knowledge_base/swarm_intelligence_implementation.md)
directly where the examples are the reason for the link.

**Check the convention before accepting a technical relation.**

- In the robotics sketch, lines 137–139 subtract a pragmatic term. Lines
  154–157 add it after setting it to negative distance. At fixed information
  gain those choices rank distances in opposite orders. Confirm the intended
  objective before describing the sketch as an implementation.
- Compare the signed expected log likelihood in the
  [worked example](../../knowledge_base/mathematics/worked_example_vfe.md),
  lines 49–53, with the negative sign in the
  [component definitions](../../knowledge_base/mathematics/vfe_components.md),
  lines 25–33. State which sign the label “accuracy” carries.
- The [transition guide](../../knowledge_base/agents/GenericPOMDP/matrices/B_matrix.md)
  changes from a policy index at line 83 to an action in the example at
  lines 261–263. The [loop](../../knowledge_base/mathematics/active_inference_loop.md)
  labels E as policies at line 94. Its
  [destination](../../knowledge_base/agents/GenericPOMDP/matrices/E_matrix.md)
  indexes probabilities by action at lines 24–38. Check the expected shapes
  and horizon before treating the two uses as interchangeable.

## Citation identity and chronology

The audit compared all 28 citation endpoints with publication records,
including the arXiv entries for [Friston](https://arxiv.org/abs/1906.10184)
and [Tschantz et al.](https://arxiv.org/abs/2002.12636). The five records
below touch 22 distinct assertions. A correction should cover both the
frontmatter and the displayed bibliography. Retain the original record
paths to preserve incoming links.

| Record | Finding and publication evidence |
|---|---|
| [Seth and Tsakiris](../../knowledge_base/citations/seth_2021.md), lines 2–14 and 46–51 | [The named paper](https://pubmed.ncbi.nlm.nih.gov/30224233/) appeared in 2018, volume 22, issue 11, pp. 969–981, DOI [10.1016/j.tics.2018.08.008](https://doi.org/10.1016/j.tics.2018.08.008). The stored DOI identifies a [different article by Ackerman et al.](https://pubmed.ncbi.nlm.nih.gov/33293211/). |
| [Friston 2012](../../knowledge_base/citations/friston_2012.md), lines 2–12 and 39–46 | The DOI identifies [Janczyk et al. on action–effect bindings](https://pubmed.ncbi.nlm.nih.gov/23112787/). [Friston's similarly titled article](https://pmc.ncbi.nlm.nih.gov/articles/PMC3480649/) discusses the history and future of neuroimaging. Leave all three interpretations open until the intended publication and a passage supporting the claims about time are identified. |
| [Predictive coding](../../knowledge_base/citations/friston_2009.md), lines 3–4 and 36 | Include [Stefan Kiebel](https://pubmed.ncbi.nlm.nih.gov/19528002/) after Karl Friston. |
| [Active inference and learning](../../knowledge_base/citations/friston_2016_active_inference_process.md), lines 3–8 and 42–46 | Include [John O’Doherty](https://pubmed.ncbi.nlm.nih.gov/27375276/) between Schwartenbeck and Pezzulo. The [learning bibliography](../../knowledge_base/free_energy_principle/cognitive/learning.md) at line 368 also lists him. |
| [Andrews](../../knowledge_base/citations/andrews_2021.md), lines 11–12 and 40–41 | The [publisher's contents](https://link.springer.com/journal/10539/volumes-and-issues/36-3) place article 30 in volume 36, issue 3. |

Publication years alone can give a misleading sequence. The
[Tschantz et al. bibliography, page 11](https://arxiv.org/pdf/2002.12636#page=11)
cites the [2019 preprint by Sajid et al.](https://arxiv.org/abs/1909.10863).
Keep the reading link to the [journal record](../../knowledge_base/citations/sajid_2021.md).
The preprint citation leaves any dependence on the final 2021 text unproven.

## Reproduce the review

The [pinned queue](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/docs/okn/semantic-review.json)
and the knowledge pages at
[the review checkout](https://github.com/ActiveInferenceInstitute/cognitive/tree/d1f3516bb69a791b6fb3a541e228db12147d14d8)
have the same source and queue bytes. Use the [workflow](curation-workflow.md)
and pass the dated file separately. This leaves the maintainer ledger available
for independently accepted decisions.

```bash
uv run --no-sync python -m scripts.curation_queue --check --decisions docs/okn/relation-review-2026-12-21.json
uv run --no-sync python -m scripts.curation_queue relations --batch 1 --decisions docs/okn/relation-review-2026-12-21.json
uv run --no-sync python -m scripts.curation_queue relations --batch 2 --decisions docs/okn/relation-review-2026-12-21.json
```

Read `progress` across the entire queue and `records` for just the selected
batch. The first batch covers 60 of 349 distinct IDs. Of those 60, 24 also
occur in later groups. Excluding all 84 memberships leaves 350 memberships
for 289 distinct IDs. The 206 ordinary document assertions were never part
of the ambiguous set. The graph still reports all authored declarations.

## Batch order and coverage

Each row takes the next three [ranked groups](semantic-review.md#document-only-endpoint-groups)
or the last two and excludes IDs already inspected. The first endpoint
identifies where to resume a batch. “Left” counts assertions still to read
at that step. Referrals remain open for interpretation.

| Batch | First endpoint | Keep | Edit | Refer | New IDs | Left |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `free_energy_principle/implementations/neural_networks` | 40 | 12 | 8 | 60 | 289 |
| 2 | `agents/architectures_overview` | 18 | 17 | 4 | 39 | 250 |
| 3 | `citations/friston_2013` | 26 | 2 | 1 | 29 | 221 |
| 4 | `mathematics/pomdp_framework` | 19 | 9 | 0 | 28 | 193 |
| 5 | `mathematics/path_integral_implementations` | 18 | 4 | 2 | 24 | 169 |
| 6 | `swarm_intelligence_implementation` | 13 | 4 | 3 | 20 | 149 |
| 7 | `citations/friston_2009` | 11 | 3 | 0 | 14 | 135 |
| 8 | `mathematics/worked_example_vfe` | 11 | 3 | 0 | 14 | 121 |
| 9 | `citations/hohwy_2013` | 10 | 0 | 1 | 11 | 110 |
| 10 | `cognitive/active_inference_agent` | 16 | 0 | 0 | 16 | 94 |
| 11 | `mathematics/worked_example_efe` | 8 | 0 | 0 | 8 | 86 |
| 12 | `citations/pezzulo_2015` | 5 | 1 | 0 | 6 | 80 |
| 13 | `philosophy/philosophy_topics` | 10 | 0 | 0 | 10 | 70 |
| 14 | `citations/constant_2018` | 4 | 2 | 0 | 6 | 64 |
| 15 | `citations/friston_2015_knowing` | 5 | 1 | 0 | 6 | 58 |
| 16 | `citations/parr_friston_2017` | 7 | 1 | 0 | 8 | 50 |
| 17 | `free_energy_principle/AGENTS` | 4 | 4 | 0 | 8 | 42 |
| 18 | `citations/friston_2012` | 2 | 0 | 3 | 5 | 37 |
| 19 | `citations/tschantz_2020` | 5 | 0 | 1 | 6 | 31 |
| 20 | `free_energy_principle/README` | 6 | 3 | 0 | 9 | 22 |
| 21 | `agents/GenericPOMDP/matrices/A_matrix` | 4 | 0 | 0 | 4 | 18 |
| 22 | `cognitive/concept_documentation_index` | 4 | 2 | 0 | 6 | 12 |
| 23 | `mathematics/worked_examples_index` | 4 | 1 | 0 | 5 | 7 |
| 24 | `agents/GenericPOMDP/matrices/E_matrix` | 2 | 0 | 1 | 3 | 4 |
| 25 | `linking_standards` | 2 | 1 | 0 | 3 | 1 |
| 26 | `mathematics/vfe_components` | 0 | 1 | 0 | 1 | 0 |

After a source edit, use the dated revision to recover the original judgment
and review the changed evidence before carrying a recommendation forward.

## Source receipts

The table below gives the first three groups requested in the issue.
For any of the later groups, pass its batch number to the same command.
In the rationale, paths are relative to `knowledge_base/` with the `.md`
suffix omitted. Line numbers include frontmatter. Each entry gives the
declaration, supporting passages and the resolved target, in that order.

The prefix is unique among all assertion IDs at the pinned revision. Look up
the full `assertion-` key in the [findings](relation-review-2026-12-21.json).
The source link selects the declaration and the target link selects the
passage used for comparison. The `version` field also binds the target digest,
routing explanation and scalar origin. The batch command prints both file
digests, the exact relation and every group membership.

| ID prefix | Source declaration | Target passage | Proposal | Source SHA-256 |
|---|---|---|---|---|
| `b130e7d8897f` | [cognitive/adaptive_resonance_theory L18](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/cognitive/adaptive_resonance_theory.md#L18) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L31) | Edit | `8ad6747636c56b607a7898b0fca4ed28a865316df5f7c6b7d18317e798a6ee0c` |
| `8a46886b2fa3` | [cognitive/attention_networks L20](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/cognitive/attention_networks.md#L20) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L37) | Refer | `86363bdd580a76abae0b54db4ea150140cedfa72f3827d896edf1e6d1bff0aac` |
| `30eef1393baf` | [cognitive/cognitive_architecture L33](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/cognitive/cognitive_architecture.md#L33) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L94) | Keep | `54ecd3612a764c25e79417fd9a2e4ccd3764f03c38b576838ee118145bead18e` |
| `8931da77b0b1` | [cognitive/deep_learning L18](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/cognitive/deep_learning.md#L18) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L49) | Keep | `e8f96910a87dafe7cf8414fe7f2948f7a8dc88f7cd3e7723885a9a6c9cd87d9a` |
| `c3f27bb1cdde` | [cognitive/neural_computation L18](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/cognitive/neural_computation.md#L18) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L37) | Keep | `91ed1e3f4b0a3575f536d77ca33a1d027da5656da75f5eee9fd5f14b88448c6f` |
| `2ac8ea2c60da` | [free_energy_principle/cognitive/perception L26](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/cognitive/perception.md#L26) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L31) | Edit | `cd431f5b47523193ca5bc286b0f2c8d0c46ef4805cdb9ebdf16faaf002dbe82a` |
| `95994e6127dd` | [free_energy_principle/implementations/neural_networks L26](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L26) | [free_energy_principle/cognitive/learning](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/cognitive/learning.md#L34) | Keep | `f10ecb888f008db768d88a07c768ae0322139111830502ea343f9d359718f636` |
| `7f6324ce6e75` | [free_energy_principle/implementations/neural_networks L25](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L25) | [free_energy_principle/cognitive/perception](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/cognitive/perception.md#L42) | Keep | `f10ecb888f008db768d88a07c768ae0322139111830502ea343f9d359718f636` |
| `c5465f5b2370` | [free_energy_principle/implementations/neural_networks L22](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L22) | [free_energy_principle/implementations/benchmarking](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/benchmarking.md#L26) | Edit | `f10ecb888f008db768d88a07c768ae0322139111830502ea343f9d359718f636` |
| `145890359da0` | [free_energy_principle/implementations/neural_networks L19](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L19) | [free_energy_principle/implementations/python_framework](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/python_framework.md#L35) | Keep | `f10ecb888f008db768d88a07c768ae0322139111830502ea343f9d359718f636` |
| `729cae99cb15` | [free_energy_principle/implementations/neural_networks L20](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L20) | [free_energy_principle/implementations/robotics](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/robotics.md#L33) | Keep | `f10ecb888f008db768d88a07c768ae0322139111830502ea343f9d359718f636` |
| `c279542a443f` | [free_energy_principle/implementations/neural_networks L21](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L21) | [free_energy_principle/implementations/simulation](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/simulation.md#L35) | Keep | `f10ecb888f008db768d88a07c768ae0322139111830502ea343f9d359718f636` |
| `227aaa9439ce` | [free_energy_principle/implementations/neural_networks L24](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L24) | [free_energy_principle/mathematics/core_principle](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/mathematics/core_principle.md#L42) | Keep | `f10ecb888f008db768d88a07c768ae0322139111830502ea343f9d359718f636` |
| `6565dcfd7322` | [free_energy_principle/implementations/neural_networks L23](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L23) | [free_energy_principle/mathematics/variational_free_energy](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/mathematics/variational_free_energy.md#L37) | Keep | `f10ecb888f008db768d88a07c768ae0322139111830502ea343f9d359718f636` |
| `0df6c57a552a` | [free_energy_principle/implementations/python_framework L24](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/python_framework.md#L24) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L31) | Refer | `0cc8837e90f6f8db414f07c0809f83ac6d151016cd55c4aa9df119fb3a75ba08` |
| `e8c72b80ac72` | [free_energy_principle/implementations/simulation L20](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/simulation.md#L20) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L94) | Keep | `97faa2b1c905e619768ab557a1863a82a1b664d57ba6999239c1b4f319831daa` |
| `073046e5fbe1` | [mathematics/activation_function L15](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/activation_function.md#L15) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L37) | Edit | `0356a93e9b2bfb16751ee90551e36af544c22e2c9cf945f473215170b1d0e649` |
| `a74eff42c279` | [mathematics/complex_systems L18](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/complex_systems.md#L18) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L37) | Refer | `ba071f5eed52fa2eb8ca3a286bd9c89091a3ab739a87d1cf08d81f664891972b` |
| `f11e230b458f` | [mathematics/convolutional_networks L15](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/convolutional_networks.md#L15) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L569) | Keep | `c41ed0011062e1ac4e1b1d6e8dbe9957738d764456fd5ce5b2fc913ad117a1c8` |
| `450db9dde690` | [mathematics/generative_adversarial_networks L18](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/generative_adversarial_networks.md#L18) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L55) | Keep | `0c3683e97dbb16678b51e956fc76f88298f9d98d9c906e5d41f69d780cd28bc5` |
| `4b3f034f4b02` | [mathematics/network_science L19](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/network_science.md#L19) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L37) | Refer | `f430dcf5020479d5cd20c5befe2a1d8a921cc6daa7bd4ea8decb5e3d872abac9` |
| `e5f3b3109eac` | [mathematics/progressive_neural_networks L19](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/progressive_neural_networks.md#L19) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L37) | Edit | `e09ffb1a4d367da1b93ade2f82ae8809dda4c298868f2309f3369d32e254e81b` |
| `2c8b56df39a9` | [mathematics/supervised_learning L17](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/supervised_learning.md#L17) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L55) | Edit | `3d2e99f62b4538fc57455cbbe6c60cb83d2531c9d22ed67fd3b25c56578d9de2` |
| `91227299a9be` | [mathematics/transformer_networks L16](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/transformer_networks.md#L16) | [free_energy_principle/implementations/neural_networks](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/free_energy_principle/implementations/neural_networks.md#L100) | Keep | `991f897ce2e9e63fcc9b8317d339fc2a5ec135aec013cd9cb865af653b7ca5b8` |
| `eeac110e7f8d` | [citations/bruineberg_2018 L30](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/bruineberg_2018.md#L30) | [citations/friston_2010](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L53) | Keep | `fc1e567bc924665f286ce73cb7deb3a0a3748fe2ed79fe736c7f65881e92fa71` |
| `436e77b3a7b0` | [citations/buckley_2017 L31](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/buckley_2017.md#L31) | [citations/friston_2010](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L53) | Keep | `08f772280f613921baffa3430fc440513c492af89c56c8c493857ddc3c9999fa` |
| `d3948048c0c4` | [citations/clark_2013 L28](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/clark_2013.md#L28) | [citations/friston_2010](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L53) | Keep | `14eb5d423d43c08166dfea732443543532220aa1469434ee9b05645a97389b8b` |
| `8589165d84c1` | [citations/da_costa_2020 L31](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/da_costa_2020.md#L31) | [citations/friston_2010](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L53) | Keep | `8e0aad3efbf02cfbbd1c5f5297f89f3f40e6a6b0bbcde1d3fdfb83b3e9e48221` |
| `31a1c2e1143b` | [citations/friston_2010 L29](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L29) | [citations/friston_2006](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2006.md#L50) | Keep | `3313dda63b883a295d4f787befd946a620e600928c0d1a3ef04cf6d617dfa881` |
| `c82c4d5294a8` | [citations/friston_2010 L30](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L30) | [citations/friston_2009](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2009.md#L3) | Keep | `3313dda63b883a295d4f787befd946a620e600928c0d1a3ef04cf6d617dfa881` |
| `55d97ca5e93c` | [citations/friston_2010 L25](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L25) | [cognitive/active_inference](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/cognitive/active_inference.md#L69) | Keep | `3313dda63b883a295d4f787befd946a620e600928c0d1a3ef04cf6d617dfa881` |
| `13622cb362fe` | [citations/friston_2010 L26](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L26) | [cognitive/predictive_coding](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/cognitive/predictive_coding.md#L38) | Keep | `3313dda63b883a295d4f787befd946a620e600928c0d1a3ef04cf6d617dfa881` |
| `c85206014294` | [citations/friston_2010 L24](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L24) | [mathematics/free_energy_principle](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/free_energy_principle.md#L55) | Keep | `3313dda63b883a295d4f787befd946a620e600928c0d1a3ef04cf6d617dfa881` |
| `6473ca974676` | [citations/friston_2015_knowing L30](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2015_knowing.md#L30) | [citations/friston_2010](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L53) | Keep | `52fe184ef66a368588ea4651a39ad1fa1b77cdec77d2c9140c8ee62fb8a41076` |
| `3957a29ec75d` | [citations/friston_2016_active_inference_process L30](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2016_active_inference_process.md#L30) | [citations/friston_2010](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L61) | Keep | `42cc55ff249781f69d889511e9a190c687251ccd1bd2dbc3c0d88db706e89953` |
| `d76e2141a008` | [citations/friston_2017_curiosity L32](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2017_curiosity.md#L32) | [citations/friston_2010](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L53) | Keep | `5a9df204921577adf6823762f0cca1a6c6da82e540645c07a790484bed4511b5` |
| `f729a6cde6c1` | [citations/friston_2019_particular L26](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2019_particular.md#L26) | [citations/friston_2010](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L53) | Keep | `23e42cdf48618fd69d4dc6ec3bb90c3480719a9c1c4afdfaa4422873f7a41300` |
| `6b9df4c29b6f` | [citations/hohwy_2013 L24](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/hohwy_2013.md#L24) | [citations/friston_2010](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L53) | Keep | `3f0a3d6444538ad5452794c30497c9c108ea81343d8371c5d8628a380dc9b4e3` |
| `109e8f98c523` | [citations/parr_friston_2017 L29](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/parr_friston_2017.md#L29) | [citations/friston_2010](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L60) | Keep | `b0e42006252a5470b1fc6c3bb35eb18c31096f0d15d5413547e1c58b4ecd6f7d` |
| `d6102634f132` | [citations/parr_pezzulo_friston_2022 L28](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/parr_pezzulo_friston_2022.md#L28) | [citations/friston_2010](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L53) | Keep | `cd9721006aab2298d947bf9a27d5db244eb865199ea5963e3e0b76d1f5b4e8cc` |
| `19157d97d526` | [citations/pezzulo_2015 L28](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/pezzulo_2015.md#L28) | [citations/friston_2010](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L53) | Keep | `b87f5ff38b1e0f8afa36ca9e74f9608f2879dde31e36c00b6e6f626153a913b8` |
| `6fbc5c90467f` | [citations/ramstead_2018 L29](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/ramstead_2018.md#L29) | [citations/friston_2010](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L53) | Keep | `301e7a0745ffb199ed7df1004f59b84b36efc05d1067a57a0ce8d5afa6a6f82d` |
| `252bfcdde7ad` | [citations/seth_2021 L30](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/seth_2021.md#L30) | [citations/friston_2010](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/citations/friston_2010.md#L53) | Keep | `6b8dda2f463e010df5631c0ff66fff2bc15f4a8567f06d93df119ccb69adf146` |
| `dd7afda27140` | [biology/insect_flight_dynamics L25](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/biology/insect_flight_dynamics.md#L25) | [mathematics/numerical_methods](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L23) | Refer | `2c8b31f52e4470cceab2fc90e65932be661c3e8f7f012d9cab0fb19705989a13` |
| `d501c546806b` | [mathematics/adaptive_step_size L15](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/adaptive_step_size.md#L15) | [mathematics/numerical_methods](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L23) | Edit | `de2adcd30a20f4c955eed374f777ffc58a3dc6f789dbb37e96f5c806965c590b` |
| `4780d8ad6dcb` | [mathematics/automatic_differentiation L19](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/automatic_differentiation.md#L19) | [mathematics/numerical_methods](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L23) | Edit | `ab350d3ff98b3e2171d7ea0679b7d5bb560ea098a273215b771db70ea5bd2c41` |
| `1690123e23e9` | [mathematics/calculus L19](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/calculus.md#L19) | [mathematics/numerical_methods](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L23) | Keep | `1f1ad420461e5a09533e0950aaec1e5b70236906774e51edef1d782af1c189bb` |
| `e050c758fdd4` | [mathematics/computational_methods L14](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/computational_methods.md#L14) | [mathematics/numerical_methods](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L25) | Keep | `a1860ecfbbb5e1b3edfe2c1b0c2543b868c89358a447183afe900cb99579ad4b` |
| `b89c6d2c5654` | [mathematics/finite_difference L15](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/finite_difference.md#L15) | [mathematics/numerical_methods](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L23) | Refer | `979fefd22a7d2dd366a92c7702034124d6bb9613721474010f9235440195ff10` |
| `4a3d4ee47fe3` | [mathematics/finite_elements L15](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/finite_elements.md#L15) | [mathematics/numerical_methods](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L23) | Refer | `0de7d8cb4fab316e29cabd1b7644d39e8301f2cc86f4a783bb35a7b8db19a702` |
| `40dd5c9534c1` | [mathematics/numerical_methods L15](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L15) | [mathematics/entropy](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/entropy.md#L46) | Keep | `ed548db29f08eaf77b5f67f0a824108b380be1d75df2ff8dd45158d355b9d347` |
| `33d7f334e1de` | [mathematics/numerical_methods L14](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L14) | [mathematics/kl_divergence](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/kl_divergence.md#L29) | Keep | `ed548db29f08eaf77b5f67f0a824108b380be1d75df2ff8dd45158d355b9d347` |
| `c2e0f1aede3e` | [mathematics/numerical_methods L13](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L13) | [mathematics/softmax_function](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/softmax_function.md#L18) | Keep | `ed548db29f08eaf77b5f67f0a824108b380be1d75df2ff8dd45158d355b9d347` |
| `0e45eeeb327d` | [mathematics/path_integral L22](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/path_integral.md#L22) | [mathematics/numerical_methods](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L23) | Edit | `f547e419b03a370b5f6874e581c297b22a0bb6534bbc8ea85aa9551a0d392106` |
| `df337242b682` | [mathematics/path_integral_implementations L22](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/path_integral_implementations.md#L22) | [mathematics/numerical_methods](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L23) | Edit | `60367057cab1b0571d58a2e5b456671f06a9ef0cd4ec00606b8ab58046626630` |
| `b4137c9f371a` | [mathematics/scientific_computing L15](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/scientific_computing.md#L15) | [mathematics/numerical_methods](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L25) | Keep | `97f4353e4b2242f8992fffa39ed55e4dc7b99c78427991780438a736e760d986` |
| `cc5392398a2f` | [mathematics/statistical_computing_implementations L22](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/statistical_computing_implementations.md#L22) | [mathematics/numerical_methods](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L23) | Keep | `7cad8819d3f630d8283663a401df6e4e0947f0765da524c4f0b6bb8ab80f3640` |
| `d012b0c32f56` | [mathematics/symplectic_integrators L19](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/symplectic_integrators.md#L19) | [mathematics/numerical_methods](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L23) | Edit | `a65602175b75d0028de104dfd9d361b722d560349542f87cf8e2500610984150` |
| `bf5b5054d93c` | [mathematics/test_driven_development L17](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/test_driven_development.md#L17) | [mathematics/numerical_methods](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L57) | Edit | `7df37a6e1e2c395ca5e1d5acae4a614930370f85cbf05713c0bcee6abad740ce` |
| `d97ac1aa6dbe` | [systems/computational_fluid_dynamics L18](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/systems/computational_fluid_dynamics.md#L18) | [mathematics/numerical_methods](https://github.com/ActiveInferenceInstitute/cognitive/blob/84e789335401207ff2538979cfd382db52988f5d/knowledge_base/mathematics/numerical_methods.md#L23) | Refer | `958ab44186e97bde3c0c9867e5342f8fa3dec0b4ab9cef38822a1a73b86af7df` |
