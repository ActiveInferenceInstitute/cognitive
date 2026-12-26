---
title: CI workflows
type: documentation
status: stable
updated: 2026-11-12
---

# `.github/workflows/`

[quality.yml](quality.yml) runs only on manual dispatch. Check the workflow
state before dispatching. When enabled, run it on the integrated branch with
`gh workflow run quality.yml --ref main`. Verify the run's head SHA against
the intended commit.

The quality job verifies the SHA-256 digests of the pinned Pandoc and
pandoc-crossref releases before installation. Update each version and its
digest together. Installing both tools before pytest exercises the HTML
render test. The log lists skipped tests and the ten slowest test phases.

| Job key | Display name / scope |
|---|---|
| `tests` | `Hosted quality (optional)`: consolidated lint, best-effort types, full-suite branch coverage, docs and OKN checks, manuscript no-render and HTML, benchmarks, evidence replay, mutation qualification, and package checks. |
| `gnn-conformance` | `gnn conformance (pinned)`: the single `specs/discrete_variational.gnn.md` declaration against the parser pinned by `specs/gnn-pin.json`, in an independent interpreter. |

Both jobs use
`ActiveInferenceInstitute/.github/.github/actions/setup-python-uv@7159e67315330aac8e414aebae0ad1e999a41448`
and `uv.lock`. Each job runs once on Python 3.12, the only minor version
supported by the project manifest and lockfile. Shared gates run through root
`./run.sh`, which invokes
`uv run --locked --extra dev --python "${PYTHON_VERSION:-3.12}" python code/scripts/gate.py ARM`.
The GNN parser environment stays separate from the project environment. Each
job retains its own evidence artifact for the run attempt.

`concurrency` cancels a superseded run on the same ref. Preserve the
`gnn-conformance` key and `gnn conformance (pinned)` display name.
See [CI tools](../../docs/tools/ci_tools.md) and [GNN conformance](../GNN.md).

Hosted job results are informational and can fail when Actions billing is
unavailable. CodeQL may report separate checks. The required `tests` status
comes from the [verified local merge gate](../../docs/development/contribution_guide.md#publish-the-local-gate-result).
