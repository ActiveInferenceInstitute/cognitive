---
title: Link checker
type: tool
status: stable
updated: 2026-12-21
tags:
  - links
  - tools
semantic_relations:
  - type: documents
    links:
      - "[[docs/tools/advanced_linking|Advanced linking]]"
      - "[[docs/tools/doc_validator|Documentation validator]]"
---

# Link checker

`code/scripts/verify_links.py` validates Obsidian wiki links without treating
every unresolved concept as a broken file reference.

By default, a missing file such as `[[missing.md]]` fails the check. An
unresolved bare name such as `[[active_inference]]` counts as a skipped
concept. A path such as `[[systems/network_theory]]` can resolve by the
final name alone, even when the directory is wrong.

```bash
cognitive-verify-links .
cognitive-verify-links . --strict-wiki-links
cognitive-verify-links . --strict-paths --json
```

Use `--strict-wiki-links` to require bare names to resolve. Use
`--strict-paths` to require paths to match indexed files relative to the
source page or scan root. For pages under `knowledge_base/`, the audit
also tries paths relative to that vault. These checks can flag intentional
Obsidian shortcuts.
The repository documentation gate enables strict path matching. Both link
scanners skip the root `build/` directory so the optional parser environment
does not add third-party pages to a repository check.

Review the intended destination before changing a link. The flags can be
combined and are also available as `strict_wiki_links=True` and
`strict_paths=True` in `scripts.verify_links.verify_link_report`.

In the JSON report, `broken_links` lists the source page, original link and
target for each failure. Broken links and unreadable inputs cause exit 1.
A missing heading, including a same-page reference like `[[#Overview]]`,
appears in `anchor_warnings` and does not change the exit status.

## Standard Markdown links

When run at the checkout root, `code/scripts/check_markdown_links.py` checks
inline links and images against the Git index. A destination must exist
relative to the page and be tracked, even when a generated copy is present
on disk. For generated files, link to the tracked builder and give the
output path as inline code.

Numbered manuscript sections can display generated images of the form
`figures/name.png` and link to those same images for download. The JSON
report lists image declarations under `deferred_manuscript_images` and
includes both kinds of links in the total count.
See [[docs/development/README|the development guide]] for the source and
staged checks.
