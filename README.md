---
title: Cognitive Active Inference
type: package
status: stable
---

# Cognitive Active Inference

[![quality](https://github.com/ActiveInferenceInstitute/cognitive/actions/workflows/quality.yml/badge.svg)](https://github.com/ActiveInferenceInstitute/cognitive/actions/workflows/quality.yml)

A Python package for **Active Inference** agents, and an Obsidian vault of
linked pages that explain the mathematics, biology, cognitive science and
philosophy behind it. The package is the executable reference; the
vault is the explanation. Each side points at the other.

| I want to | Go to |
|---|---|
| Run an agent in five minutes | [Quick start](#quick-start) |
| Explain a decision and test it over repeated runs | [Experiment guide](docs/guides/experiments.md) |
| Understand how an agent decides | [How one step works](#how-one-step-works) |
| Learn the theory in order | [Reading path](#reading-path-through-the-theory) |
| Find a concept page | [`knowledge_base/catalog.md`](knowledge_base/catalog.md) |
| See what code exists | [Package map](#package-map) and [Agents](#agents) |
| Reproduce the paper | [Manuscript](#manuscript) |
| Contribute | [Contributing](#contributing) |

## Status

After provisioning the locked dependencies, the package, test suite, and
offline documentation gates do not need network access. Manuscript HTML needs
Pandoc and pandoc-crossref; PDF also needs XeLaTeX. The no-render pipeline
skips those renderers. The GNN conformance job needs the upstream parser pinned in
[`specs/gnn-pin.json`](specs/gnn-pin.json), and the OKN replay job needs the
captured cross-graph evidence in `docs/okn/evidence/`. The hosted quality
workflow is optional. The core package, the
knowledge base and the documentation gate need no credentials and no private
checkout.

## Quick start

Python 3.12:

```bash
python -m pip install -e ".[dev]"
```

### Explore a recorded decision

```bash
cognitive report --demo --output output/explorer.html
cognitive explain --builtin corridor --beliefs 1,0,0,0 --prior 1,1,1
```

Open `output/explorer.html` in a browser. Choose **Noisy sensor** and
jump to the highest Brier score. At step 32 the agent puts 98.6% of its
belief on **Light** while the world is **Dark**. Inspect the observation,
switch to **Actions**, or download that run as JSON. All four examples
are bundled in the file and work offline.

The second command explains a new decision at the west end of a corridor.
With the repository defaults, the planner evaluates 27 policies and gives
the rightward action 52.46% probability. The
[experiment guide](docs/guides/experiments.md) shows how to test a change
across paired seeds and interpret the intervals in the
[figure gallery](docs/visualization/gallery.md).

### Build a model in Python

Build a two-state model, infer beliefs after an observation, and infer a
distribution over actions:

```python
import numpy as np

from cognitive import ActiveInferenceDispatcher, DiscreteGenerativeModel, InferenceConfig, ModelState

model = DiscreteGenerativeModel(
    A=np.array([[0.9, 0.1], [0.1, 0.9]]),                      # P(o | s)
    B=np.stack([np.eye(2), np.array([[0.1, 0.9], [0.9, 0.1]])], axis=2),  # P(s' | s, a)
    C=np.array([0.0, 1.0]),                                    # log-preference over o
    D=np.array([0.5, 0.5]),                                    # prior over s
    E=np.array([0.5, 0.5]),                                    # prior over a
)
dispatcher = ActiveInferenceDispatcher(
    InferenceConfig(
        method="variational",
        policy_type="discrete",
        temporal_horizon=2,
        learning_rate=0.5,
        precision_init=1.0,
        seed=7,
    ),
    model,
)
state = ModelState(model.D.copy(), model.E.copy(), 1.0, 0.0, 0.0)
beliefs = dispatcher.dispatch_belief_update(1, state)   # q(s) after observing o = 1
state.beliefs = beliefs  # use the new posterior to evaluate actions
policies = dispatcher.dispatch_policy_inference(state)  # distribution over actions
assert np.isclose(beliefs.sum(), 1.0)
assert np.isclose(policies.sum(), 1.0)
```

### Save a run and inspect it later

The two-level controller chooses a goal every five steps while the lower
agent moves along a corridor. You can save the run on a machine without a
display and draw the figures later.

```bash
cognitive hierarchical --steps 30 --seed 7 --decision-interval 5 --output output/hierarchy
cognitive inspect output/hierarchy/hierarchy.json --json
cognitive plot output/hierarchy/hierarchy.json --step 2 --output output/redrawn-hierarchy
```

The report distinguishes agreement with the goal currently in effect from
the fraction of observations at the corridor's fixed endpoint. Use the
combined `hierarchy.json` to study both levels. The separate `trajectory.json`
contains just the lower episode. See the [command reference](docs/cli/reference.md)
for the discrete and continuous examples.

The editable install provides the following commands.

| Command | Purpose |
|---|---|
| `cognitive` | Run, inspect and plot episodes or compare parameter settings |
| `cognitive-kb-report` | Summarize and visualize the knowledge-base graph |
| `cognitive-mutation-check` | Check that tests detect selected changes to the source |
| `cognitive-benchmark` | Time the runtime components |
| `cognitive-build-manuscript` | Build the executable [manuscript](#manuscript) |
| `cognitive-validate-docs` | Run the documentation gate |
| `cognitive-verify-links` | Check `[[wiki links]]` |
| `cognitive-kb-index` | Check or regenerate the knowledge-base catalogs |
| `cognitive-export-rdf` | Export the knowledge base as RDF for the [Open Knowledge Network](docs/okn/README.md) |
| `cognitive-normalize-frontmatter` | Check or fix `semantic_relations` frontmatter |
| `cognitive-create-node` | Create a knowledge-base page from a template |

## How one step works

An agent holds beliefs `q(s)` about hidden states. Each step it updates them from
what it observed, scores every candidate policy by expected free energy `G`, and
turns those scores into a distribution over actions.

```mermaid
flowchart LR
    O["observation o"] --> BU["dispatch_belief_update"]
    Q0["beliefs q(s)"] --> BU
    BU --> Q1["posterior q(s)"]
    Q1 --> EFE["expected free energy G per policy"]
    GM["generative model A, B, C, D, E"] --> BU
    GM --> EFE
    EFE --> SM["softmax of -G / temperature, times prior E"]
    SM --> PI["distribution over actions"]
    PI --> ACT["action a"]
    ACT -. "next step" .-> O
```

The generative model is five arrays, validated on construction:

| Array | Meaning | Theory page |
|---|---|---|
| `A[o, s]` | likelihood `P(o \| s)` | [generative models](knowledge_base/mathematics/generative_models.md) |
| `B[s', s, a]` | transitions `P(s' \| s, a)` | [POMDP structure](knowledge_base/mathematics/pomdp_structure.md) |
| `C[o]` | log-preferences over observations | [expected free energy](knowledge_base/mathematics/expected_free_energy.md) |
| `D[s]` | prior over initial states | [belief updating](knowledge_base/mathematics/belief_updating.md) |
| `E[a]` | prior over actions | [policy selection](knowledge_base/mathematics/policy_selection.md) |

The dispatcher offers three inference methods and discrete policy sequences with
explicit horizons, temperatures and seeds. All of its methods return finite,
normalized distributions.

```mermaid
flowchart TB
    CFG["InferenceConfig"] --> D["ActiveInferenceDispatcher"]
    D --> V["variational"]
    D --> M["mean_field"]
    D --> S["sampling"]
    V --> OUT["normalized beliefs and policies"]
    M --> OUT
    S --> OUT
```

Method background: [variational inference](knowledge_base/mathematics/variational_inference.md),
[variational free energy](knowledge_base/mathematics/variational_free_energy.md),
[message passing](knowledge_base/mathematics/message_passing.md),
[precision](knowledge_base/mathematics/precision_parameter.md).

### Expected free energy

`expected_free_energy` returns the canonical objective and its parts:

```text
G = D_KL(q(o) || p*(o))  +  E_q(s)[H(P(o | s))]
    \_____ risk _____/     \____ ambiguity ____/
```

Ambiguity equals `H[q(o)] - I(s; o)`, so the expected information gain is already
inside it. The package returns the gain as a fourth value for inspection and does
not subtract it from the total a second time. `InferenceConfig.exploration_weight`
adds an explicit information-seeking bias; it defaults to `0.0`.
Derivation and intuition:
[expected free energy](knowledge_base/mathematics/expected_free_energy.md),
[in the free energy principle](knowledge_base/free_energy_principle/mathematics/expected_free_energy.md),
[information gain](knowledge_base/mathematics/information_gain.md),
[KL divergence](knowledge_base/mathematics/kl_divergence.md).

## Package map

```mermaid
flowchart TB
    subgraph pkg ["cognitive  (code/tools/src)"]
        MODELS["models/active_inference<br/>dispatcher, generative model,<br/>base model, homeostatic control"]
        MATS["models/matrices<br/>MatrixOps, MatrixLoader"]
        UTILS["utils<br/>matrix_utils, create_node,<br/>network visualization"]
        VIZ["visualization<br/>MatrixPlotter, StateSpacePlotter"]
        RUN["simulation and episodes"]
        READ["recordings"]
        BENCH["benchmarks"]
    end
    subgraph things ["Things  (code/Things)"]
        SP["Simple_POMDP"]
        CG["Continuous_Generic"]
    end
    subgraph scripts ["scripts  (code/scripts)"]
        GATES["validate_docs, verify_links,<br/>check_markdown_links,<br/>kb_index, export_rdf,<br/>normalize_frontmatter"]
        MS["build_manuscript"]
        MUT["mutation_check"]
    end
    RUN --> MODELS
    RUN --> CG
    RUN --> JSON[("Saved episodes")]
    JSON --> READ
    READ --> VIZ
    MODELS --> MATS
    MODELS --> UTILS
    SP --> UTILS
    VIZ --> UTILS
    GATES --> KB[("knowledge_base/")]
    MS --> MAN[("docs/manuscript/")]
```

| Component | Read |
|---|---|
| `cognitive` package | [`code/tools/src/README.md`](code/tools/src/README.md), [`docs/api/README.md`](docs/api/README.md) |
| Dispatcher and models | [`code/tools/src/models/active_inference/README.md`](code/tools/src/models/active_inference/README.md) |
| Tests | [`code/tests/README.md`](code/tests/README.md), [`docs/tools/mutation_testing.md`](docs/tools/mutation_testing.md) |
| Configuration | [`config.yaml`](config.yaml), [`docs/config/README.md`](docs/config/README.md) |
| Every folder | [`project_structure.md`](project_structure.md) |

## Agents

[`code/Things/`](code/Things/README.md) is installed as the `Things` package. Two
of its folders contain code; the others are design notes with no importable
Python.

| Agent | Kind | What it is |
|---|---|---|
| [`Simple_POMDP`](code/Things/Simple_POMDP/README.md) | code | Discrete POMDP agent configured from a YAML path or dict; seeded, validated, with persistence, histories and expected-free-energy components |
| [`Continuous_Generic`](code/Things/Continuous_Generic/README.md) | code | Precision-weighted generalized-coordinate updates; multi-frame GIF animation through `ContinuousVisualizer` |
| [`Generic_POMDP`](code/Things/Generic_POMDP/README.md) | design notes | Matrix-configured discrete agent design |
| [`Generic_Thing`](code/Things/Generic_Thing/README.md) | design notes | The abstract definition of an agent |
| [`Ant_Colony`](code/Things/Ant_Colony/README.md) | design notes | Stigmergic foraging concept |
| [`BioFirm`](code/Things/BioFirm/README.md), [`KG_Multi_Agent`](code/Things/KG_Multi_Agent/README.md), [`Path_Network`](code/Things/Path_Network/README.md) | design notes | A firm as an agent; agents on a knowledge graph; agents on a dynamic network |

Theory behind them:
[POMDP framework](knowledge_base/mathematics/pomdp_framework.md),
[generalized coordinates](knowledge_base/mathematics/generalized_coordinates.md),
[continuous-time models](knowledge_base/mathematics/continuous_time_models.md),
[Markov blankets](knowledge_base/mathematics/markov_blanket.md),
[swarm intelligence](knowledge_base/cognitive/swarm_intelligence.md),
[ant colony organization](knowledge_base/biology/ant_colony_organization.md).

## The knowledge base

Start at [`knowledge_base/catalog.md`](knowledge_base/catalog.md). It lists every
domain, and each domain's `catalog.md` lists every page with its opening line.
The catalogs are generated by `kb_index.py`; do not edit them. The
[glossary](knowledge_base/glossary.md) defines the vocabulary, and
[linking standards](knowledge_base/linking_standards.md) say how pages connect. The pages
and their links are also published as an RDF graph (SKOS, Dublin Core, schema.org and PROV)
for the Open Knowledge Network; see [`docs/okn`](docs/okn/README.md).
The [education bundle](specs/education/roadmap.json) turns the
[learning roadmap](knowledge_base/learning_roadmap.md) into a portable study plan.
Each unit starts at the numbered week in its identifier. Its objectives are the
original practical exercises. For example, the first block asks learners to
implement Bayesian updating. The sequence is advisory. It says nothing about
mastery or whether anyone must finish a block before opening the next one.

Only required-reading links whose labels match a glossary heading receive a
definition. The identifier preserves the linked path below `knowledge_base/`
using dots between segments, so `cognitive.bayesian_inference` retains its domain.
The [contract pointer](education-contract.json) binds this projection to the
[shared schema](specs/education/schema.json). Run
`uv run python -m scripts.export_education` after editing either source and
`uv run python -m scripts.export_education --check` to check the committed result.

The [RDF entity model](docs/okn/entity-model.md) distinguishes Markdown documents
from the concepts they describe. Document metadata and citations stay on page
resources; concept relationships and reviewed mappings use separate topic resources.
The [keyword review](docs/okn/keyword-curation-2026-10-23.md) records reuse of
established subject terms and the tags retained locally because their scope is uncertain.
The [endpoint curation workflow](docs/okn/curation-workflow.md) groups ambiguous
source assertions for review. [Join support](docs/okn/join-support.md) makes local
mapping reviews and captured remote assertion origins inspectable offline.

```mermaid
flowchart TB
    FEP["free_energy_principle<br/>the unifying principle"]
    MATH["mathematics<br/>probability, information theory,<br/>inference, control"]
    COG["cognitive<br/>perception, action, memory,<br/>decision making, social cognition"]
    BIO["biology<br/>ecology, evolution,<br/>collective behaviour"]
    SYS["systems<br/>complexity, emergence,<br/>self-organization"]
    PHIL["philosophy<br/>epistemology, enactivism,<br/>mind"]
    AG["agents<br/>architectures and designs"]
    ONT["ontology<br/>shared vocabulary"]
    RES["research<br/>directions and applications"]
    CIT["citations<br/>references"]
    BF["BioFirm<br/>biological firm theory"]
    FEP --> MATH
    FEP --> COG
    FEP --> BIO
    MATH --> AG
    COG --> AG
    BIO --> SYS
    SYS --> COG
    PHIL --> FEP
    ONT -.-> MATH
    ONT -.-> COG
    RES -.-> AG
    CIT -.-> FEP
    BF --> BIO
```

| Domain | Scope | Enter at |
|---|---|---|
| `free_energy_principle` | The principle, its mathematics, applications across biology, cognition and systems | [README](knowledge_base/free_energy_principle/README.md), [catalog](knowledge_base/free_energy_principle/catalog.md) |
| `mathematics` | Probability, information theory, variational inference, POMDPs, control | [README](knowledge_base/mathematics/README.md), [catalog](knowledge_base/mathematics/catalog.md) |
| `cognitive` | Perception, attention, memory, decision making, social and collective cognition | [README](knowledge_base/cognitive/README.md), [catalog](knowledge_base/cognitive/catalog.md) |
| `biology` | Ecology, evolution, colony organization, communication | [README](knowledge_base/biology/README.md), [catalog](knowledge_base/biology/catalog.md) |
| `systems` | Complexity, emergence, self-organization, networks | [README](knowledge_base/systems/README.md), [catalog](knowledge_base/systems/catalog.md) |
| `philosophy` | Epistemology, enactivism, philosophy of mind and science | [README](knowledge_base/philosophy/README.md), [catalog](knowledge_base/philosophy/catalog.md) |
| `agents` | Agent architectures and the POMDP framework | [README](knowledge_base/agents/README.md), [catalog](knowledge_base/agents/catalog.md) |
| `ontology` | Cross-domain vocabulary | [README](knowledge_base/ontology/README.md), [catalog](knowledge_base/ontology/catalog.md) |
| `research` | Research directions and implementation notes | [README](knowledge_base/research/README.md), [catalog](knowledge_base/research/catalog.md) |
| `citations` | Reference lists and sources | [README](knowledge_base/citations/README.md), [catalog](knowledge_base/citations/catalog.md) |
| `BioFirm` | Biological firm theory in Active Inference terms | [README](knowledge_base/BioFirm/README.md), [catalog](knowledge_base/BioFirm/catalog.md) |

The vault explains concepts; **executable behavior is defined by the package and
its tests**. Pages may use pseudocode to illustrate an idea, and that code is not
package API.

### Reading path through the theory

```mermaid
flowchart LR
    A["Bayes' theorem"] --> B["Variational inference"]
    B --> C["Variational free energy"]
    C --> D["Free energy principle"]
    D --> E["Generative models"]
    E --> F["Expected free energy"]
    F --> G["Policy selection"]
    G --> H["Active inference as a POMDP"]
    H --> I["Run it: Quick start"]
```

1. [Bayes' theorem](knowledge_base/mathematics/bayes_theorem.md)
2. [Variational inference](knowledge_base/mathematics/variational_inference.md)
3. [Variational free energy](knowledge_base/mathematics/variational_free_energy.md)
4. [Free energy principle](knowledge_base/mathematics/free_energy_principle.md)
5. [Generative models](knowledge_base/mathematics/generative_models.md)
6. [Expected free energy](knowledge_base/mathematics/expected_free_energy.md)
7. [Policy selection](knowledge_base/mathematics/policy_selection.md)
8. [Active inference as a POMDP](knowledge_base/mathematics/active_inference_pomdp.md)

Longer routes by background: [learning roadmap](knowledge_base/learning_roadmap.md),
[guides and learning paths](docs/guides/README.md). From the cognitive side:
[active inference](knowledge_base/cognitive/active_inference.md),
[predictive coding](knowledge_base/cognitive/predictive_coding.md),
[the Bayesian brain](knowledge_base/cognitive/bayesian_brain.md),
[hierarchical models](knowledge_base/cognitive/hierarchical_models.md).

## Documentation

[`docs/README.md`](docs/README.md) is the curated documentation hub for the
implemented package and the process around it. The separate generated
[`docs/documentation-index.md`](docs/documentation-index.md) lists long-lived
Markdown recursively, including the manuscript and tools sub-trees, while
excluding agent instructions and the index itself.

| Folder | Contents |
|---|---|
| [`docs/api/`](docs/api/README.md) | Exports, signatures, executed examples, version policy |
| [`docs/guides/`](docs/guides/README.md) | Application notes and learning paths |
| [`docs/cli/`](docs/cli/README.md) | Simulation, explanation, diagnostics, comparisons, reports and benchmarks |
| [`docs/visualization/`](docs/visualization/README.md) | Figure gallery for simulations and the knowledge base |
| [`docs/architecture/`](docs/architecture/README.md) | How settings, simulation, plots and the command fit together |
| [`docs/config/settings.md`](docs/config/settings.md) | Every setting, its default and its layering |
| [`examples/`](examples/README.md) | Discrete, continuous and hierarchical episodes, sweeps and graph reports |
| [`docs/examples/`](docs/examples/README.md) | Example pages |
| [`docs/tools/`](docs/tools/README.md) | One page per shipped tool or gate |
| [`docs/development/`](docs/development/contribution_guide.md) | Development loop and contribution rules |
| [`docs/repo_docs/`](docs/repo_docs/getting_started.md) | Setup, documentation standards, linking, naming, testing |
| [`docs/implementation/rxinfer/`](docs/implementation/rxinfer/README.md) | Notes on RxInfer.jl, an external project |
| [`docs/policy/`](docs/policy/README.md) | The term policy the documentation gate enforces |

## Manuscript

[`docs/manuscript/`](docs/manuscript/README.md) is a complete executable paper.
Every number and figure is generated from the package, so the text cannot drift
from the code.

```mermaid
flowchart LR
    CFG["config.yaml"] --> B["cognitive-build-manuscript"]
    SRC["numbered sections<br/>references.bib"] --> B
    PKG["cognitive and Things APIs"] --> B
    B --> FIG["figures and<br/>manuscript_variables.json"]
    FIG --> MD["combined.md"]
    MD --> H["manuscript.html"]
    MD --> P["manuscript.pdf"]
    B --> MAN["build_manifest.json"]
```

```bash
./run.sh manuscript        # no-render checks, then HTML
./run.sh manuscript --pdf  # also render PDF (requires XeLaTeX)
```

## Quality gates

Use the shared root entry point; bare `./run.sh` defaults to `test`:

```bash
./run.sh lint             # Ruff lint + format check + compileall
./run.sh types            # best-effort mypy (suppressed codes in pyproject.toml)
./run.sh test             # selected core-model tests only; no coverage
./run.sh test-full        # entire suite with branch coverage
./run.sh docs             # docs, index freshness, OKN checks
./run.sh evidence         # release-time gate-evidence freshness check
./run.sh gnn              # validator + conformance; requires pinned runtime
./run.sh manuscript       # no-render pipeline + HTML; --pdf adds PDF
```

The entry point invokes
`uv run --locked --extra dev --python "${PYTHON_VERSION:-3.12}" python code/scripts/gate.py ARM`
using `uv.lock`. The project and both hosted jobs require Python 3.12.
GNN needs `GNN_RUNTIME_PYTHON` pointing to the independently
provisioned pinned parser; `./run.sh gnn --provision` explicitly enables its
network provisioning. See [development resources](docs/development/README.md)
for prerequisites and additional benchmark and mutation commands.

`test-full` measures branch coverage across the configured source tree, not a
chosen subset ([why](docs/tools/coverage_tools.md)). The docs arm includes
frontmatter, links, Python fences, catalogs, public exports, term policy,
manuscript references, documentation-index freshness, and OKN submission,
quality, and semantic-review checks. It does not check the recorded gate
evidence; the `evidence` arm does that at release time.

CI ([`quality.yml`](.github/workflows/quality.yml), described in
[CI tools](docs/tools/ci_tools.md)) runs an advisory `pr-advisory` lint/types
job on pull requests (documentation-only changes are ignored by `paths-ignore`)
and keeps the heavy jobs off PRs. On push to `main`, a weekly schedule, and
manual dispatch, its `Hosted quality (optional)` job runs core gates,
manuscript HTML, benchmarks, captured OKN replay, mutation qualification,
and package checks. The independent `gnn-conformance` job keeps its display name
`gnn conformance (pinned)` and separate parser interpreter. All jobs use
`ActiveInferenceInstitute/.github/.github/actions/setup-python-uv@7159e67315330aac8e414aebae0ad1e999a41448`
and the lockfile. The required `tests` status comes from the
[local merge gate](docs/development/contribution_guide.md#publish-the-local-gate-result).

Tests write artifacts to temporary directories. Local measurement provenance
and results belong in the generated
[gate measurements](docs/development/gate-measurements.md), sourced from
[gate-measurements.json](docs/development/gate-measurements.json), rather than
copied counts or timings in guides. The term policy is in
[`docs/policy/documentation_terms.yaml`](docs/policy/documentation_terms.yaml).

## Contributing

- Read [`AGENTS.md`](AGENTS.md) and [`docs/development/contribution_guide.md`](docs/development/contribution_guide.md).
- New pages follow [`knowledge_base/linking_standards.md`](knowledge_base/linking_standards.md):
  YAML frontmatter with quoted `semantic_relations` links, and `[[wiki links]]` only
  to pages that exist.
- After adding or renaming a documentation page, regenerate the flat index with
  `uv run --locked --extra dev --python 3.12 python code/scripts/docs_index.py --write .`.
  For knowledge-base pages, regenerate `kb_index.py --write .` in the same locked
  environment. Then run `./run.sh docs`.
- Release notes are in [`CHANGELOG.md`](CHANGELOG.md); open work is tracked in the
  backlog file at the repository root.

## License

Code is MIT ([`LICENSE`](LICENSE)). Repository-owned knowledge-base content and
RDF graph exports are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
under [`LICENSE-KNOWLEDGE-BASE.md`](LICENSE-KNOWLEDGE-BASE.md).
Documentation outside the knowledge base remains CC BY-NC-SA 4.0.

## InstituteOS sidecar

This repository carries a committed [`.aii/`](.aii/README.md) sidecar with curated
InstituteOS metadata (`aii-sidecar/v1`): category, maturity, ecosystem relations,
key artifacts, provenance, and portable tasks. InstituteOS reads this metadata.

## Active Inference Skills

See the [repository skill bundle](skills/README.md) for portable procedures, their source revisions, and installation instructions.
