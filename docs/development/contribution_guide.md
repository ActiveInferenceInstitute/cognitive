---
title: Contribution guide
type: guide
status: stable
updated: 2026-10-09
---

# Contribution guide

## Setup

Follow the [[docs/repo_docs/getting_started|getting-started guide]] to open a
fresh checkout in the locked development environment, which supports only
Python 3.12. The shared runner defaults to `3.12`; use `PYTHON_VERSION` to
select a specific 3.12 interpreter.

## Implementation requirements

Changes to runtime behavior should include a regression test, explicit input
validation, a documented public import path, and an update to the executable
manuscript when the mathematical contract changes. Random behavior must accept
an explicit seed. File outputs must be supplied by the caller or resolved from
the configuration file.

Tests should exercise real numerical paths and inspect actual outputs. Use
`tmp_path` for generated files. Do not leave reports, figures, or build trees
in the repository.

## Required checks

A maintainer reviews the current pull request diff and resolves outstanding
review findings before merging. Run the applicable gates from a clean checkout
of that exact head commit. Documentation-only changes require `./run.sh docs`.
Changes to code, tests, dependency pins or workflows require these gates.

```bash
./run.sh lint
./run.sh types  # best-effort mypy; suppressed codes are documented in pyproject.toml
./run.sh test-full
./run.sh docs
```

`test-full` enforces the branch coverage floor in `pyproject.toml`. For faster
feedback, `./run.sh test` runs the selected core-model tests. The
[[docs/development/README|development guide]] describes the local arms and the
additional checks. Run the pinned GNN conformance gate for changes to the model
specification, its runtime contract or the parser pin. For changes to the graph
export or join query, also replay the capture and verify its explanation.

## Publish the local gate result

The required GitHub status `tests` reports the verified local result for the
exact pull request head. Keep the passing source-bound receipts with the full
commit SHA, commands and exit results. Recheck the live head before publishing.
A new commit needs its own verification. The hosted quality workflow runs an
advisory lint/types job on pull requests and the heavy suite on push to
`main`, a weekly schedule, and manual dispatch; it reports separate
informational checks.

An authorized maintainer publishes `tests` using the GitHub commit status API.
Verify the returned commit and context, then read back the result on the
current candidate before merging through the approved pull request path.

After merging, identify the exact live `main` commit and compare its tree SHA
with the verified head's tree SHA. Run `./run.sh docs` on the integrated commit.
Also run `./run.sh test` when code or workflow files changed. If the trees differ,
repeat any additional applicable gates on the integrated tree. Record the exact
integrated SHA and gate results before retiring the topic work.

## Knowledge base changes

Regenerate the affected catalogs after adding, renaming or retitling pages.
When a change affects the RDF export, refresh the generated graph documentation
and semantic review before running the docs gate. Follow the
[[docs/development/README#Documentation maintenance|maintenance instructions]]
and the [[docs/okn/README|OKN export guide]].

The replay check uses a capture bound to the N-Quads and join query
hashes. If either changes, prepare a new capture and matching explanation,
preserve the earlier evidence, and update the workflow to replay the new capture.
See the [[docs/okn/evidence/README|capture guide]] and
[[docs/okn/join-support|join explanation guide]].

Keep commits focused and include the observed validation results in the pull
request description.
