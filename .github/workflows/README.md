---
title: CI workflows
type: documentation
status: stable
updated: 2026-12-31
---

# `.github/workflows/`

[quality.yml](quality.yml) is the only CI workflow. Its triggers split cheap
pull-request feedback from the heavy suite:

- `pull_request` ignores documentation-only changes through `paths-ignore` and
  runs only the advisory `pr-advisory` job. That job runs `./run.sh lint` and
  `./run.sh types`, and skips both when the diff is whitespace-only.
- `push` to `main`, a weekly `schedule` (`17 6 * * 1`), and `workflow_dispatch`
  run the heavy `tests` and `gnn-conformance` jobs. Both jobs skip
  `pull_request` events.

The PR check is advisory and non-required. Check the workflow state before
dispatching; the workflow has been disabled manually when Actions billing is
unavailable. When enabled, run it on the integrated branch with
`gh workflow run quality.yml --ref main`. Verify the run's head SHA against
the intended commit.

The `tests` job verifies the SHA-256 digests of the pinned Pandoc and
pandoc-crossref releases before installation. Update each version and its
digest together. Installing both tools before pytest exercises the HTML
render test. The log lists skipped tests and the ten slowest test phases.

| Job key | Display name / scope |
|---|---|
| `pr-advisory` | `PR advisory lint/types (non-required)`: pull requests only; `./run.sh lint` and `./run.sh types` after a non-whitespace diff check. |
| `tests` | `Hosted quality (optional)`: consolidated lint, best-effort types, full-suite branch coverage, docs and OKN checks, manuscript no-render and HTML, benchmarks, evidence replay, mutation qualification, and package checks. Push to `main`, schedule, and manual dispatch only. |
| `gnn-conformance` | `gnn conformance (pinned)`: the single `specs/discrete_variational.gnn.md` declaration against the parser pinned by `specs/gnn-pin.json`, in an independent interpreter. Push to `main`, schedule, and manual dispatch only. |

All three jobs use
`ActiveInferenceInstitute/.github/.github/actions/setup-python-uv@7159e67315330aac8e414aebae0ad1e999a41448`
with `uv-version: "0.13.6"`, matching `UV_GATE_VERSION` in `run.sh`, and
`uv.lock`. Each job runs on Python 3.12, the only minor version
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
