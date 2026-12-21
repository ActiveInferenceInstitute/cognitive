"""Validate standard Markdown links and anchors.

Obsidian wiki links (``[[target]]``) are checked by ``verify_links.py``.
This script checks the other Markdown link family: ``[text](target)`` and
``![alt](target)`` references, including ``file.md#anchor`` fragments.

Rules
-----
- In a Git checkout, file targets must be tracked and resolve relative to the
  document. Standalone directories also support paths from the scan root.
- ``#anchor`` fragments are validated against GitHub-flavored heading slugs of
  the target file (reported as warnings: slug rules are renderer-dependent).
- Numbered manuscript sections can display or link to the figures produced
  by the builder. The authoring guide is a public page.

The report is also produced by ``validate_docs.py``, which treats broken file
links as documentation errors.
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

try:
    from scripts.markdown_fences import strip_fenced_blocks
except ImportError:  # run as a file: the script directory is on sys.path
    from markdown_fences import strip_fenced_blocks  # type: ignore[no-redef]

INLINE_CODE_PATTERN = re.compile(r"`[^`\n]+`")
LATEX_PATTERN = re.compile(r"\$[^$\n]*\$")
HTML_COMMENT = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)
LINK_PATTERN = re.compile(
    r"(?<!\\)(?:\\\\)*"  # Only an even number of preceding backslashes leaves a link.
    r"(!?\[[^\]]*\]\(\s*(<[^<>\r\n]+>|[^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\s*\))"
)

IGNORED_DIRECTORIES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "node_modules",
    "Output",
    "output",
    "outputs",
    "venv",
}

# Manuscript figure references are produced by the build script.
MANUSCRIPT_DIR = Path("docs") / "manuscript"


@dataclass
class MarkdownLinkReport:
    checked_links: int = 0
    broken_links: list[dict[str, str]] = field(default_factory=list)
    anchor_warnings: list[dict[str, str]] = field(default_factory=list)
    indexed_markdown_files: int = 0
    # Files that could not be read. Their links were not checked, so a report
    # with entries here is not a clean report.
    unreadable_files: list[dict[str, str]] = field(default_factory=list)
    # The documentation gate also requires specific links to remain present.
    linked_files: dict[Path, set[Path]] = field(default_factory=dict)
    manuscript_images: list[str] = field(default_factory=list)


def tracked_files(root: Path) -> list[Path]:
    """List index entries even when a tracked file is missing from disk."""
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"], check=True, capture_output=True
    )
    return [root / item for item in result.stdout.decode().split("\0") if item]


def _iter_markdown_files(root_dir: Path):
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [name for name in dirnames if name not in IGNORED_DIRECTORIES]
        current_dir = Path(dirpath)
        # The repository's pinned GNN interpreter lives in build/gnn-runtime.
        if current_dir == root_dir and "build" in dirnames:
            dirnames.remove("build")
        for filename in filenames:
            if filename.lower().endswith(".md"):
                yield current_dir / filename


def _strip_code(content: str) -> str:
    return INLINE_CODE_PATTERN.sub("", strip_fenced_blocks(content))


def gfm_slug(heading: str) -> str:
    """GitHub-flavored heading slug (lowercase; keep word chars and hyphens)."""
    slug = heading.strip().lower()
    slug = re.sub(r"[^\w\s-]", "", slug, flags=re.UNICODE)
    slug = re.sub(r"\s+", "-", slug)
    slug = re.sub(r"-+", "-", slug)
    return slug.strip("-")


def _heading_slugs(path: Path) -> set[str]:
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return set()
    slugs: set[str] = set()
    # A "# comment" inside a fenced block is not a heading and cannot be an anchor.
    for line in strip_fenced_blocks(content).splitlines():
        match = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match:
            slugs.add(gfm_slug(match.group(2)))
    return slugs


def _is_external(target: str) -> bool:
    return target.startswith(
        ("http://", "https://", "mailto:", "tel:", "ftp://", "//")
    ) or target.startswith(("@ref", "@id"))


def local_file_path(target: str) -> str | None:
    """Decode a relative URL without normalizing a directory into a file."""
    path = unquote(target.partition("#")[0].partition("?")[0])
    if posixpath.isabs(path) or posixpath.basename(path) in {"", ".", ".."}:
        return None
    return posixpath.normpath(path)


def verify_markdown_link_report(
    root_dir: str | Path, *, tracked: set[Path] | None = None
) -> MarkdownLinkReport:
    """Check Git-tracked links or scan a standalone directory without an index."""
    root_path = Path(root_dir).resolve()
    report = MarkdownLinkReport()
    if not root_path.is_dir():
        report.unreadable_files.append({"source": str(root_path), "error": "Not a directory"})
        return report
    if tracked is None and (root_path / ".git").exists():
        tracked = set(tracked_files(root_path))
    files = (
        sorted(path for path in tracked if path.suffix.lower() == ".md")
        if tracked is not None
        else list(_iter_markdown_files(root_path))
    )
    report.indexed_markdown_files = len(files)
    figure_downloads: list[tuple[str, str, str]] = []

    for filepath in files:
        rel_source = filepath.relative_to(root_path).as_posix()
        try:
            content = filepath.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            report.unreadable_files.append({"source": rel_source, "error": str(exc)})
            continue
        content = LATEX_PATTERN.sub("", HTML_COMMENT.sub("\n", _strip_code(content)))
        own_slugs = _heading_slugs(filepath)

        for link, target in LINK_PATTERN.findall(content):
            if target.startswith("<") and target.endswith(">"):
                target = target[1:-1]
            if not target or target.startswith("#"):
                if target and target != "#":
                    slug = target[1:]
                    if slug not in own_slugs:
                        report.anchor_warnings.append(
                            {
                                "source": rel_source,
                                "link": target,
                                "kind": "same-file anchor",
                                "detail": f"no heading with slug '{slug}'",
                            }
                        )
                continue
            if _is_external(target):
                continue
            if "\\" in target:
                continue  # LaTeX or escaped syntax, not a link
            if target.startswith("{{"):
                continue  # template syntax

            report.checked_links += 1
            image = link.startswith("![")

            if filepath.parent == root_path / MANUSCRIPT_DIR and filepath.match("[0-9][0-9]_*.md"):
                figure = target if image else local_file_path(target)
                if figure and re.fullmatch(r"figures/[A-Za-z0-9_-]+\.png", figure):
                    if image:
                        report.manuscript_images.append(figure)
                    else:
                        figure_downloads.append((rel_source, link, target))
                    continue

            anchor = None
            if "#" in target:
                path_part, _, anchor = target.partition("#")
            else:
                path_part = target

            resolved = _resolve(path_part, filepath.parent, root_path, tracked)
            if resolved is None:
                report.broken_links.append(
                    {
                        "source": rel_source,
                        "link": link,
                        "target": target,
                        "kind": "file not found",
                        "detail": (
                            f"no tracked file '{path_part}' relative to this page"
                            if tracked is not None
                            else f"no such file '{path_part}'"
                        ),
                    }
                )
                continue

            if not image:
                report.linked_files.setdefault(filepath, set()).add(resolved)
            if anchor:
                target_slugs = _heading_slugs(resolved)
                if anchor not in target_slugs:
                    report.anchor_warnings.append(
                        {
                            "source": rel_source,
                            "link": link,
                            "target": target,
                            "kind": "anchor",
                            "detail": (
                                f"'{anchor}' is not a heading slug of "
                                f"{resolved.relative_to(root_path).as_posix()}"
                            ),
                        }
                    )

    # Downloads can precede their image but cannot replace an image declaration.
    for source, link, target in figure_downloads:
        if local_file_path(target) not in report.manuscript_images:
            report.broken_links.append(
                {
                    "source": source,
                    "link": link,
                    "target": target,
                    "kind": "file not found",
                    "detail": "no matching manuscript image",
                }
            )
    return report


def _resolve(
    path_part: str, source_dir: Path, root_path: Path, tracked: set[Path] | None
) -> Path | None:
    if tracked is not None:
        relative = local_file_path(path_part)
        if relative is None:
            return None
        # Normalize ".." lexically so a local symlink cannot confer index membership.
        target = Path(os.path.normpath(source_dir / relative))
        return target if target in tracked and target.is_file() else None
    candidates = [source_dir / path_part, root_path / path_part]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate standard Markdown links and anchors.",
    )
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the complete machine-readable report as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = verify_markdown_link_report(args.root)
    if args.json:
        print(
            json.dumps(
                {
                    "checked_links": report.checked_links,
                    "deferred_manuscript_images": report.manuscript_images,
                    "broken_links": report.broken_links,
                    "anchor_warnings": report.anchor_warnings,
                    "indexed_markdown_files": report.indexed_markdown_files,
                    "unreadable_files": report.unreadable_files,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return int(bool(report.broken_links or report.unreadable_files))

    print(f"Indexed {report.indexed_markdown_files} markdown files.")
    print(f"Checked {report.checked_links} standard Markdown links.")
    if report.manuscript_images:
        print(f"Deferred {len(report.manuscript_images)} images to the manuscript build.")
    if report.unreadable_files:
        print(f"Could not read {len(report.unreadable_files)} files; their links were not checked:")
        for unreadable in report.unreadable_files:
            print(f"  Source: {unreadable['source']}")
            print(f"  Error: {unreadable['error']}")
            print("-" * 20)
        if not report.broken_links:
            return 1
    if report.broken_links:
        print(f"Found {len(report.broken_links)} broken links:")
        for broken in report.broken_links:
            print(f"  Source: {broken['source']}")
            print(f"  Link: {broken['link']}")
            print(f"  Detail: {broken['detail']}")
            print("-" * 20)
        return 1
    if report.anchor_warnings:
        print(
            f"Found {len(report.anchor_warnings)} anchor warnings "
            "(heading-slug mismatches; renderer-dependent)."
        )
    print("All standard Markdown file links verified successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
