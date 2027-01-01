---
title: CI workflow instructions
type: agents
status: stable
updated: 2026-12-20
---

# AGENTS.md — `.github/workflows/`

- Keep the pinned `pandoc` and `pandoc-crossref` versions a pair; a crossref
  binary loads only under the Pandoc it was built against.
- A skipped render or an unprovisioned GNN runtime must fail, never pass. The
  manuscript step asserts `rendered_documents is True`.
- New console entry points belong in the `tests` job's wheel smoke loop as well as in
  `pyproject.toml`.
- Keep the `tests` job's replay capture path in step with
  `docs/okn/evidence/2026-12-20-navigation`.
- Keep `pr-advisory` limited to `./run.sh lint` and `./run.sh types`; heavy
  checks stay in `tests`/`gnn-conformance` and both heavy jobs keep their
  `pull_request` exclusion.
- Pass `uv-version` equal to `UV_GATE_VERSION` in `run.sh` (currently `0.13.6`)
  to every `setup-python-uv` step; the composite default does not match it.
- Parent rules: [../../AGENTS.md](../../AGENTS.md).
