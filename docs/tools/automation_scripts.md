---
title: Automation scripts
type: tool
status: stable
updated: 2026-10-10
created: 2026-08-02
tags:
  - automation
  - scripts
  - tools
semantic_relations:
  - type: documents
    links:
      - "[[dev_scripts|Development scripts]]"
      - "[[../repo_docs/README|Repository documentation]]"
---

# Automation scripts

The repository's automation is the executable scripts it ships — there are
no external automation services.

## Repository scripts (`code/scripts/`)

- `validate_docs.py` — documentation gate (frontmatter, Python blocks,
  exports, links, manuscript).
- `verify_links.py` — explicit wiki-link audit.
- `check_markdown_links.py` — standard Markdown link and anchor audit.
- `normalize_frontmatter.py` — `semantic_relations` link quoting
  (`--check` / `--write`).
- `kb_index.py` — knowledge-base catalog generation (`--check` / `--write`).
- `build_manuscript.py` — manuscript build pipeline.
- `mutation_check.py` — mutation gate.

## Documentation helpers (`docs/repo_docs/repo_scripts/`)

- `list_file_directory.py` — repository-wide file inventory.
- `fix_links.py` — broken/ambiguous link analysis and repair.
- `markdown_autofix.py` and `markdown_autofix_low_risk.py` — formatting
  fixes.
- `link_fix_prompt.md` — guidance for link repairs.

Run any script with `python <path> --help` for its options. Use `./run.sh` for
the shared local gates. The optional hosted workflow
(`.github/workflows/quality.yml`) runs an advisory lint/types check on pull
requests and the heavy quality suite on push to `main`, schedule, and manual
dispatch.
