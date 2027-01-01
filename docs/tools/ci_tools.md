---
title: CI tools
type: tool
status: stable
updated: 2026-12-31
created: 2026-08-02
tags:
  - ci
  - continuous_integration
  - tools
semantic_relations:
  - type: documents
    links:
      - "[[docs/development/README|Development resources]]"
---

# CI tools

The CI workflow is [quality.yml](../../.github/workflows/quality.yml), named
`quality`. It runs the cheap advisory `pr-advisory` job on pull requests and
keeps the heavy jobs off the PR critical path: `pull_request` ignores
documentation-only changes through `paths-ignore`, while `push` to `main`, a
weekly `schedule`, and `workflow_dispatch` run the `tests` job with display
name `Hosted quality (optional)` and the independent `gnn-conformance` job.
Both heavy jobs skip `pull_request` events. Superseded runs on the same ref
are cancelled by workflow concurrency.

## Shared environment and entry point

All three jobs use
`ActiveInferenceInstitute/.github/.github/actions/setup-python-uv@7159e67315330aac8e414aebae0ad1e999a41448`
with `uv-version: "0.13.6"` (the `UV_GATE_VERSION` required by `run.sh`) and
the committed `uv.lock`. Every job selects the only supported project
minor, Python 3.12, through `PYTHON_VERSION`. CI calls the same root `./run.sh`
entry point as local development, which invokes
`uv run --locked --extra dev --python "$PYTHON_VERSION" python code/scripts/gate.py ARM`.
`PYTHON_VERSION` defaults to `3.12` locally. The pinned GNN parser retains
its independent interpreter; it is not installed into the project environment.

## `pr-advisory`

The advisory PR job is named `PR advisory lint/types (non-required)`. It runs
only on `pull_request` events that survive the documentation-only
`paths-ignore` filter. A scope step compares the pull request base with the
checked-out merge commit using `git diff --quiet -w --ignore-blank-lines`;
when the diff is empty or whitespace-only, the lint and types steps are
skipped. Otherwise it runs `./run.sh lint` and `./run.sh types` only, with a
15-minute timeout. Benchmarks, mutation qualification, manuscript rendering,
wheel smoke tests, OKN replay and `gnn-conformance` never run on pull
requests. The check is advisory and is not a merge gate.

## `tests`

The consolidated job runs on push to `main`, the weekly schedule, and manual
dispatch; it does not run on pull requests. It runs the `lint`, `types`,
`test-full`, `docs`, and
`manuscript` arms. These cover Ruff lint and formatting checks, compileall,
best-effort mypy (some error categories stay suppressed in `pyproject.toml`),
the entire pytest suite with branch coverage, documentation and OKN checks, and
the no-render and HTML manuscript builds. The job verifies the
pinned Pandoc and pandoc-crossref downloads and installs both before pytest
so that the HTML regression runs with coverage. The log includes skip reasons
and the slowest test phases. PDF rendering is opt-in
with `./run.sh manuscript --pdf` and requires XeLaTeX.

The job also retains benchmark, captured OKN evidence replay and assertion-path
explanation checks, mutation qualification, and distribution build/install and
console-entry-point checks. These are no longer separate project-install jobs.
Build and package-validation tools are locked development dependencies.
The final replay steps use `uv run --locked --extra dev --extra replay`:
the optional extra locks `daf-okn` and `rdflib==7.6.0` without adding the
replay environment to ordinary local gate invocations.
The default local `./run.sh` instead selects `test`: only the core-model files
listed in [Development resources](../development/README.md), with
`-m 'not visualization'` and no coverage. This is narrower feedback, not an
equivalent substitute for full-suite coverage or workload. The before fast
sample reconstructs the same selection against the original source; there was
no separately named fast CI arm before this entry point.

## `gnn-conformance`

Its display name is **`gnn conformance (pinned)`**. Preserve both this display
name and the `gnn-conformance` job key for check consumers. It runs on push
to `main`, the weekly schedule, and manual dispatch, never on pull requests.

The job reads the canonical `gnn-importer-pin/v1` declaration in
[`specs/gnn-pin.json`](../../specs/gnn-pin.json), checks that its tag still peels
to its commit, and provisions the parser in a separate runtime. With
`GNN_RUNTIME_PYTHON` set, `./run.sh gnn` validates the single declaration
`specs/discrete_variational.gnn.md` and runs its conformance tests. Parser file
digests are verified before accepting its verdict. Missing provisioning fails
rather than counting as a pass. See [GNN conformance](../../.github/GNN.md) for
the exact pin and scope.

## How the two test reports fit together

The two jobs run in parallel. Each checks its own JUnit report against the
same required test ID,
`code.tests.test_gnn_conformance::test_pinned_parser_agrees_with_the_reader`.
In the full suite the only permitted skip is that test with the exact
reason `no pinned GNN runtime named for this run` when neither runtime
variable names a parser. A configured runtime requires a pass. The separate
pinned job requires this case to pass, checks the parser result against
the pinned commit and version, and accepts no skips. An absent case,
unexpected skip or digest mismatch fails verification.

To reconcile one run and attempt, match the repository, commit and tree,
then take the union of passed `classname::name` IDs. Most GNN cases occur
in both reports. Adding both job totals double counts those cases.
Only the full suite measures coverage. Its denominator includes statements
and branch exits. The pinned job contributes no coverage data. The same
conditional paths can yield different local coverage with a runtime named.

## Downloadable evidence

Open the manual workflow run and choose its `quality-JOB-RUN-ATTEMPT`
artifacts. Each job requests 14 days of retention and downloads its own
upload. It checks the original manifest against the download, verifies the
SHA-256 of each expected file and reports the result in the job summary.
The artifact and manifest checks also run after a preceding failure when
the runner can still collect reports. A partial bundle is diagnostic only.

| Report | Contents |
|---|---|
| Both jobs | Source commit and tree, run and attempt, tool versions, per-file digests, runtime presence and JUnit case results. Captured streams and tracebacks stay out of the artifact. |
| Full suite | Branch coverage JSON, exported N-Quads, join query and replay results checked against the reviewed capture. |
| Pinned parser | Validator result including pin, digest checks, agreement and orientation. |

For local diagnostics, choose fresh output paths outside the checkout.
These options add reports without changing test selection or the coverage floor.

```bash
./run.sh test-full --reports "$RUN_DIR/full"
GNN_RUNTIME_PYTHON="$PARSER_PYTHON" ./run.sh gnn --reports "$RUN_DIR/pinned"
```

To recheck a downloaded bundle from the matching checkout, set the five
standard GitHub environment values from the trusted run record. For example,
with `BUNDLE` pointing at the unpacked full-suite artifact, run

```bash
GITHUB_REPOSITORY=ActiveInferenceInstitute/cognitive GITHUB_JOB=tests \
GITHUB_SHA="$COMMIT" GITHUB_RUN_ID="$RUN_ID" GITHUB_RUN_ATTEMPT="$ATTEMPT" \
python3.12 code/scripts/hosted_evidence.py verify "$BUNDLE"
```

Use `GITHUB_JOB=gnn-conformance` for the pinned artifact. Check the archive
digest against the run record before unpacking. A manifest stored alongside
its files can detect corruption but cannot establish their origin on its own.

## Execution evidence

Hosted checks are informational and can fail when Actions billing is
unavailable. The required `tests` status is published after the
[local merge gate](../development/contribution_guide.md#publish-the-local-gate-result)
passes on the exact candidate.
Local measurements and their provenance live only in the generated
[gate measurements](../development/gate-measurements.md), sourced from
[gate-measurements.json](../development/gate-measurements.json).
