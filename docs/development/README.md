---
title: Development resources
type: documentation
status: stable
updated: 2026-12-29
---

# Development resources

The project supports only Python 3.12 (`>=3.12,<3.13` in `pyproject.toml`).
Use the shared root entry point for local work and CI. It invokes
`uv run --locked --extra dev --python "$PYTHON_VERSION" python code/scripts/gate.py ARM`
against `uv.lock`, without a separate editable installation step.
`PYTHON_VERSION` defaults to `3.12` and can select a specific 3.12 interpreter.

## Shared gates

Run from the repository root:

```bash
./run.sh                 # defaults to test
./run.sh lint
./run.sh types
./run.sh test
./run.sh test-full
./run.sh docs
./run.sh gnn
./run.sh manuscript
```

| Arm | Scope |
|---|---|
| `lint` | Ruff lint, Ruff format check, and compileall. It checks formatting without rewriting files. |
| `types` | Best-effort mypy over the configured package, agents, and repository scripts; suppressed error categories are listed in `pyproject.toml`, so a green run is not a full type-correctness proof. |
| `test` | Selected core-model test files listed below, with `-m 'not visualization'`, without coverage. |
| `test-full` | The entire suite, including visualization, with branch coverage over the configured source tree and its configured floor. |
| `docs` | `validate_docs.py`, documentation-index freshness, OKN submission and quality checks, semantic review and editorial queue freshness. |
| `gnn` | The GNN validator and conformance tests using the separately provisioned pinned parser interpreter. |
| `manuscript` | The no-render pipeline followed by HTML rendering; add `--pdf` to include PDF rendering. |

The default `test` arm provides narrower core-model feedback, using only:

- `code/tests/test_active_inference_api.py`
- `code/tests/test_dispatcher_semantics.py`
- `code/tests/test_simple_pomdp.py`
- `code/tests/test_math_oracles.py`

It also applies `-m 'not visualization'` and does not collect coverage.
This selection is not equivalent to the full suite's coverage or workload and
does not replace `test-full`. Coverage scope for `test-full` is defined in
`pyproject.toml`; do not narrow it with a `--cov=<path>` override.
See [coverage tools](../tools/coverage_tools.md).

The generated report records command selections and exit codes for both
revisions. The selected files can gain tests between revisions. Compare
the test counts as well as the durations.

The docs arm runs `docs_index.py --check` to check generated navigation
without rewriting it. It does not check the measured gate evidence: a
Dependabot `uv.lock` bump or a gate-script edit must not fail everyday docs
runs.

The `evidence` arm is the release-time check. Run it before tagging a release:

```bash
./run.sh evidence
```

It runs `gate_evidence.py --check` and fails, naming each changed gate source,
until the measurements are re-recorded with `gate_evidence.py --refresh` (see
below). Any change to a bound source (`uv.lock`, `pyproject.toml`, `run.sh`,
the quality workflow or a gate script) makes the evidence stale by design.
Run this release check locally. The optional hosted workflow does not
publish the required pull request status.

### Provisioned tools

The GNN arm requires `GNN_RUNTIME_PYTHON` to name the pinned parser's Python
interpreter. Provisioning is an explicit network operation:

```bash
./run.sh gnn --provision
GNN_RUNTIME_PYTHON=/path/to/gnn-runtime/bin/python ./run.sh gnn
```

The pin and parser-integrity contract are documented in
[Model specification](../config/gnn.md). An unavailable parser is not a conformance pass.

The manuscript arm needs Pandoc and pandoc-crossref for HTML; `--pdf` also
requires XeLaTeX. For a no-render-only invocation and renderer setup, see the
[manuscript guide](../manuscript/README.md).

## Documentation maintenance

`validate_docs.py` checks frontmatter, Python fences, public exports, term
policy, explicit wiki paths, Markdown links, knowledge-base catalogs, manuscript references,
and committed RDF documentation. The root docs arm adds the OKN submission,
quality, and semantic-review checks. The term policy lives in
[`../policy/documentation_terms.yaml`](../policy/documentation_terms.yaml).
Heading-anchor mismatches reported by the link tools remain advisory.
To check bare concept names as well as explicit paths, run
`cognitive-verify-links . --strict-wiki-links --strict-paths --json`.
Both link scanners omit the generated root `build/` tree.

The docs gate checks the manuscript guide's links to the tracked builder and
configuration. It also compares image links in numbered sections with the
builder's declared figure paths. A download link in a numbered section
must match an authored figure. These checks run without building the manuscript.
The manuscript gate checks each new stage against its own `combined.md`,
figure registry and file hashes. In HTML, the cover precedes the figures in
authored order and local file links must point into the same build.

The docs gate also checks the [semantic and alignment queues](../okn/curation-workflow.md)
and the [scholarship review inventory](scholarship-review.md). Regenerate the
affected inventories after changing source pages. Maintainers record scientific
judgments separately. Passing these checks establishes that the review data
matches its sources.

The [documentation hub](../README.md) is curated navigation; the separate
[documentation index](../documentation-index.md) is generated recursively from
long-lived Markdown under `docs/`, excluding agent instructions and the index
itself. It includes the generated gate-measurement page. Refresh the appropriate
catalogs after adding or renaming a page, then run the shared docs gate:

```bash
uv run --locked --extra dev --python 3.12 python code/scripts/docs_index.py --write .
uv run --locked --extra dev --python 3.12 python code/scripts/kb_index.py --write .
./run.sh docs
```

Use `docs_index.py --check .` to check the flat index without writing it.
The knowledge-base catalogs and the documentation index cover different trees.
Generated gate measurements are recorded in
[`gate-measurements.md`](gate-measurements.md), from
[`gate-measurements.json`](gate-measurements.json); keep measured counts and
execution timings there rather than copying them into guides.

### Refresh stale release evidence

If the gate reports changed sources, measure the current candidate in a
clean checkout with the pinned uv version and the locked Python 3.12
environment. Preserve the old report in version control. Reusing old
timings under new source hashes would attribute the measurements to code
that did not run.

For a fresh baseline without a comparison, measure the same local arms
serially. Use a new directory so an earlier run cannot supply a missing
record or log. Start from the repository root.

```bash
(
  set -eu
  revision=$(git rev-parse HEAD)
  git diff --quiet HEAD --
  mkdir -p output/gate-measurements
  records=$(mktemp -d output/gate-measurements/candidate.XXXXXX)
  printf 'Measurement records in %s\n' "$records"
  for arm in lint types test; do
    ./run.sh "$arm" --record "$records/before.json" > "$records/before-$arm.log" 2>&1
  done
  test "$(git rev-parse HEAD)" = "$revision"
  git diff --quiet HEAD --
  uv run --locked --extra dev --python 3.12 python code/scripts/gate_evidence.py --refresh \
    --before "$records/before.json" --baseline-revision "$revision" \
    --baseline-note "Single candidate baseline. No comparison run was measured."
  ./run.sh evidence
)
```

If any arm fails, inspect its log and repeat from a fresh directory after
fixing the cause. Review the two generated files together. Check the
commands and exit codes against the saved logs. Commit both files and run
`./run.sh evidence` again on the release commit. The baseline covers the
selected arms only. Follow the [[docs/development/contribution_guide#Required checks|merge checks]]
separately.

### Compare two revisions

For a future comparison, preserve a before record before editing, then record
the after phase serially on the same host. Each arm accepts `--record FILE`;
redirect its output to a sibling `PHASE-ARM.log` to retain test and coverage
observations. Provision dependencies and the pinned parser before timing.
Do not compare different selections as equivalent work or use failed arms
to claim a speedup.

```bash
mkdir -p output/gate-measurements
BASELINE_REVISION=$(git rev-parse HEAD)
./run.sh test --record output/gate-measurements/before.json > output/gate-measurements/before-test.log 2>&1
# After editing and recording every after arm:
uv run --locked --extra dev python code/scripts/gate_evidence.py --refresh \
  --before output/gate-measurements/before.json \
  --after output/gate-measurements/after.json \
  --baseline-revision "$BASELINE_REVISION"
uv run --locked --extra dev python code/scripts/gate_evidence.py --check
```

The refresh script derives the Markdown from the preserved JSON and logs and
binds it to the gate sources. A source change makes the checked evidence stale;
keep the original records instead of editing measured values.


## Additional checks and CI

The benchmark and mutation checks remain available independently:

```bash
uv run --locked --extra dev --python 3.12 cognitive-benchmark --repetitions 1 --output "${TMPDIR:-/tmp}/benchmarks.json"
uv run --locked --extra dev --python 3.12 python -m scripts.mutation_check
```

The mutation check changes source temporarily and must run alone after other
tests finish. It checks that the suite rejects each declared source mutation;
see [mutation testing](../tools/mutation_testing.md).

Build and package-validation tools are locked development dependencies. The
captured OKN replay uses the optional `replay` extra, including pinned
`daf-okn` and `rdflib==7.6.0`, through
`uv run --locked --extra dev --extra replay` only for replay steps.

Use temporary directories for figures, animations, benchmark JSON, and
manuscript renders. The [quality workflow](../../.github/workflows/quality.yml)
runs an advisory lint/types job on pull requests (documentation-only changes
are ignored by `paths-ignore`) and reserves the heavy suite for push to
`main`, a weekly schedule, and manual dispatch. It defines `Hosted quality
(optional)` under the `tests` job key and an independent `gnn-conformance`
job with display name `gnn conformance (pinned)`. All jobs use the locked
project environment and the shared setup action; the parser keeps its
separate interpreter.
See [CI tools](../tools/ci_tools.md) for the job contract, the conditional
parser test and the per-attempt evidence bundles.

The [contribution guide](contribution_guide.md#publish-the-local-gate-result)
describes how exact-commit local results satisfy the required `tests` status.
Both hosted jobs select Python 3.12 for the project environment through
`PYTHON_VERSION`; their results are informational.
