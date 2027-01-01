---
title: Model specification
type: documentation
status: stable
updated: 2026-11-01
tags:
  - gnn
  - generative_model
  - validation
semantic_relations:
  - type: documents
    links:
      - "[[../README|Documentation hub]]"
      - "[[../../README|Repository README]]"
      - "[[../architecture/README|Architecture]]"
      - "[[../repo_docs/README|Repository documentation]]"
---

# Model specification

The canonical discrete model is declared in
[Generalized Notation Notation](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation)
(GNN): one plain-text document describes the likelihood, transition tensor,
preferences, priors, and planning horizon. The declaration is the canonical
statement of the model, the configuration in
[`config_examples/discrete_variational.yaml`](../../code/tools/src/models/active_inference/config_examples/discrete_variational.yaml)
stays the runtime configuration the factory reads, and
[`test_gnn_conformance.py`](../../code/tests/test_gnn_conformance.py) binds the two
together, so editing one side alone fails the suite.

The upstream parser revision is pinned. The declaration is checked with the
revision recorded in the canonical **`gnn-importer-pin/v1`** declaration,
[`specs/gnn-pin.json`](../../specs/gnn-pin.json) — GNN tag **`v6.0.0`**,
commit `fe5f9cc0d717e71e3855e0029843da4cc98ef3d4` — never with a live checkout,
and the recorded parser and validator files are digest-verified before use.

## Files

| Path | Purpose |
| --- | --- |
| [`specs/discrete_variational.gnn.md`](../../specs/discrete_variational.gnn.md) | The declaration: `A`, `B`, `C`, `D`, `E`, the variables they connect, the equations, and the ontology annotations. |
| [`specs/gnn-pin.json`](../../specs/gnn-pin.json) | The canonical `gnn-importer-pin/v1` importer pin: repository, tag, commit, recorded date, and SHA-256 digests of parser and validator files. |
| [`code/tools/src/models/active_inference/gnn_spec.py`](../../code/tools/src/models/active_inference/gnn_spec.py) | The reader. Standard library plus NumPy; no upstream import. |
| [`code/tests/test_gnn_conformance.py`](../../code/tests/test_gnn_conformance.py) | The binding between the declaration and the runtime model, with negative controls. |
| [`code/tests/gnn_parser_probe.py`](../../code/tests/gnn_parser_probe.py) | The only module that imports the upstream parser. Runs as a subprocess under the pinned interpreter and prints JSON. |
| [`code/scripts/validate_gnn_spec.py`](../../code/scripts/validate_gnn_spec.py) | The validator: semantics always, pinned parser when a runtime is named. |

## What the declaration is bound to

`ActiveInferenceFactory.create_from_yaml` builds the runtime model from the
canonical configuration, and the conformance test compares:

- `A`, `B`, `C`, `D`, and `E` values and shapes, exactly, against that model;
- the declared dimensions against `num_observations`, `num_states`, and
  `num_actions`;
- `num_hidden_states`, `num_obs`, `num_actions`, `num_timesteps`, and the
  `Time` section's `ModelTimeHorizon` against the model and the canonical
  dispatcher's `temporal_horizon`;
- the single one-step equation `G(a) = risk(a) + ambiguity(a)` (ignoring whitespace)
  and its numerical identity for both actions before applying any policy bias;
- the declared ontology annotation of every declared variable.

`DiscreteGenerativeModel` reads its `B` array as `B[s_next, s_prev, a]` and
applies `B[:, :, action]`. In the GNN file, `b_tensor_order` is
`action_next_state_previous_state`. Moving the last axis of the YAML tensor
to the front gives exactly the stored array. With two states and two actions,
both shapes are `(2, 2, 2)`, so checking the shape alone misses a swapped label.
For example, `B_file[1, 0, 0]` and `B[0, 0, 1]` both equal 0.10, the probability
of remaining dark after a flip. Reading `B_file[0, 0, 1]` instead would give
zero. The pinned parser also
reports a valid but ambiguous orientation because each action slice is doubly
stochastic. Conformance requires the reported orientation to be valid.

The remaining dispatcher keys (`method`, `policy_type`, `learning_rate`,
`precision_init`, `temperature`, `discount_factor`, `exploration_weight`,
`policy_limit`, `policy_aggregation`, `seed`) are inference settings rather than
model parameters; they stay the configuration's business and are not declared
here.

## Work one observation and action

Start with probability and statistics in the
[[knowledge_base/learning_roadmap|learning roadmap]]. Find *Bayesian Inference*
and *Generative Model* in the [[knowledge_base/glossary|glossary]], then locate
the observation likelihood `A`, the prior `D`, and the action-specific
transition `B` in the [declaration](../../specs/discrete_variational.gnn.md).

First work out the posterior after observing `bright`. Multiply the `bright`
row of `A` element by element by `D` in state order `dark, light`, then
normalize. Use that posterior as the starting belief for a prediction after
the `flip` action. Compute each next-state probability by weighting the
previous-state probabilities with the matching row of the `flip` slice of `B`.

Run the same steps through the installed model from the repository root:

```bash
uv run --locked --extra dev --python 3.12 python - <<'PY'
from pathlib import Path

import numpy as np
from cognitive import ActiveInferenceFactory

config = Path("code/tools/src/models/active_inference/config_examples/discrete_variational.yaml")
model = ActiveInferenceFactory.create_from_yaml(config).model
posterior = model.posterior(1, model.D)
after_flip = model.predict_states(posterior, action=1)
np.testing.assert_allclose(posterior, [0.10, 0.90])
np.testing.assert_allclose(after_flip, [0.82, 0.18])
print("Posterior after bright:", posterior)
print("State prediction after flip:", after_flip)
PY
```

The observation makes `light` more likely, and the specified `flip` action
makes `dark` more likely at the next step. Compare the two distributions to
see the difference between updating on evidence and predicting after an action.
Run the [GNN gate](#commands) to check the declaration, pinned parser and
runtime configuration together.

## Adoption context

The patterns and pin discipline this adoption follows are documented upstream in
the [GNN downstream adoption guide](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/fe5f9cc0d717e71e3855e0029843da4cc98ef3d4/docs/gnn/integration/downstream_adoption.md)
(at the pinned `v6.0.0` revision). This repository uses **pattern D, structure-only declaration**, with
the authored `A`, `B`, `C`, `D`, and `E` declared alongside the structure: the
document states the model, the YAML remains the runtime configuration the factory
loads, no runtime code reads the document, and a conformance test binds the two
sides so editing either alone fails the suite. What that proves: the declared
model is reviewable in one place and cannot drift from the implementation. Two
sibling repositories show the other directions:

- [ActInf_RxInfer](https://github.com/ActiveInferenceInstitute/ActInf_RxInfer) —
  a conjugate Beta-Bernoulli model read by a dependency-free Julia reader;
- [ActiveBlockference](https://github.com/ActiveInferenceInstitute/ActiveBlockference) —
  a discrete grid-world POMDP whose document is generated from the implementation.

Use the [GNN syntax specification](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/fe5f9cc0d717e71e3855e0029843da4cc98ef3d4/docs/gnn/gnn_syntax.md)
and [exemplar corpus](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/fe5f9cc0d717e71e3855e0029843da4cc98ef3d4/input/gnn_files)
for this repository's pinned GNN v6.0.0. The [GNN Syntax Track](https://github.com/ActiveInferenceInstitute/courses/blob/8ca5dc1ca10ca894203e1d366230941f62bcd6c2/course_development/gnn/README.md)
is a separate course. Its [pipeline lab](https://github.com/ActiveInferenceInstitute/courses/blob/8ca5dc1ca10ca894203e1d366230941f62bcd6c2/course_development/gnn/01_gnn_syntax/lab.md) uses the
courses repository's GNN v5.3.0 pin.

## Commands

The shared root gate requires a separately provisioned pinned parser runtime:

```bash
GNN_RUNTIME_PYTHON=/path/to/gnn-runtime/bin/python ./run.sh gnn
```

This runs the validator and conformance tests in the locked project environment,
while parser imports run under the independent interpreter. To check the tag
and provision the pinned commit explicitly, permitting network access:

```bash
./run.sh gnn --provision
```

The canonical JSON pin supplies repository, tag, commit, and parser and validator digests. A moved tag or a digest mismatch
fails conformance.

For validator diagnostics independently of the aggregate arm:

```bash
uv run --locked --extra dev --python 3.12 python -m scripts.validate_gnn_spec --gnn-runtime /path/to/gnn-runtime/bin/python --json
```

The validator returns `0` for pass, `1` for conformance failure, and `2` when
the runtime is unavailable and the parser check was not run. An unavailable
parser is never a conformance pass; the aggregate GNN gate requires it.

## What each check proves

- **Semantics** proves the declaration and the canonical configuration agree on
  the numbers, the dimensions, and the horizon. It cannot notice a fault both
  sides share, and it says nothing about the format.
- **Pinned parser** proves the document is readable by a known revision of the
  format: no parse error, no semantic error, a valid transition-tensor orientation, a consistency score of 1.0, and agreement with the reader on
  every variable and ontology annotation. Its files are digest-verified first,
  so a different revision cannot report this verdict.
- **Neither** proves the model is the right model for a task. The declaration
  describes this repository's implementation; it does not certify agreement with
  any published model.

## Changing the model

Change the declaration and the canonical configuration together, then run
`GNN_RUNTIME_PYTHON=/path/to/gnn-runtime/bin/python ./run.sh gnn`. Any figure or
example derived from the canonical configuration changes with it. Pin changes
must update the canonical JSON and the parser and validator digests together.

## Continuous integration

The independent `gnn-conformance` job in
[`quality.yml`](../../.github/workflows/quality.yml) has the display name
**`gnn conformance (pinned)`**. Preserve both identifiers. It uses
`ActiveInferenceInstitute/.github/.github/actions/setup-python-uv@7159e67315330aac8e414aebae0ad1e999a41448`
and `uv.lock` for the project environment. The parser stays in a separate
runtime provisioned from the canonical JSON, after checking that the tag still
peels to the pinned commit. `GNN_RUNTIME_PYTHON` is required for `./run.sh gnn`,
so failed provisioning cannot silently skip the parser.

Only `specs/discrete_variational.gnn.md` is parsed; the job does not discover
other declarations. See [the GNN CI pointer](../../.github/GNN.md) for scope and
[CI tools](../tools/ci_tools.md) for the optional hosted quality workflow.
The hosted workflow runs on push to `main`, a weekly schedule, and manual
dispatch; pull requests run only the advisory lint/types job. Local
conformance uses the same pinned parser requirements.
