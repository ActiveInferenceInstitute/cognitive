---
title: Setup tools
type: tool
status: stable
updated: 2026-10-10
created: 2026-08-02
tags:
  - setup
  - install
  - tools
semantic_relations:
  - type: documents
    links:
      - "[[../repo_docs/getting_started|Getting started]]"
---

# Setup tools

Use Python 3.12 (`>=3.12,<3.13` in `pyproject.toml`). With `python` pointing
to that interpreter, install the project in editable mode:

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
```

The editable install exposes the `cognitive`, `Things`, and `scripts`
packages and the `cognitive-*` console commands. See
`docs/repo_docs/getting_started.md` for the full setup and verification
steps.
