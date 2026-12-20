"""Measure and draw the knowledge base as a graph.

The RDF export (``export_rdf``) turns every page and link into triples. This
script projects those triples into document connectivity and reports how the
vault is connected: how big each domain is, how much of its linking stays
inside the domain, which pages are hubs, how the degree distribution falls
off, and which relation names carry the typed edges. Building the graph from
the exported triples rather than from the Markdown keeps the report honest
about what the published graph contains. Topic relations are projected through
their owning documents; this is not an RDF identity model. Documents, topics,
keywords and domains remain separate resources in the export.

Usage::

    python -m scripts.kb_report                      # JSON, Markdown, figures: output/kb_report
    python -m scripts.kb_report --no-figures         # numbers only
    python -m scripts.kb_report --output /tmp/report --format svg

The report is derived data and is not committed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any
from urllib.parse import unquote

import networkx as nx

try:
    from scripts import export_rdf as rdf
except ImportError:  # run as a file: the script directory is on sys.path
    import export_rdf as rdf  # type: ignore[no-redef]

REPORT_SCHEMA_VERSION = 1
TOP = 15

_SHORT = {
    rdf.PREFIXES["skos"] + "related": "related",
    rdf.PREFIXES["skos"] + "broader": "broader",
    rdf.PREFIXES["skos"] + "narrower": "narrower",
    rdf.PREFIXES["skos"] + "broaderTransitive": "broaderTransitive",
    rdf.PREFIXES["skos"] + "narrowerTransitive": "narrowerTransitive",
    rdf.PREFIXES["dcterms"] + "isPartOf": "isPartOf",
    rdf.PREFIXES["dcterms"] + "hasPart": "hasPart",
    rdf.PREFIXES["dcterms"] + "references": "references",
    rdf.PREFIXES["dcterms"] + "isReplacedBy": "isReplacedBy",
    rdf.PREFIXES["bibo"] + "cites": "cites",
    rdf.PREFIXES["bibo"] + "citedBy": "citedBy",
}


def _bare(term: str) -> str:
    return term[1:-1] if term.startswith("<") else term


def _page_id(iri_text: str) -> str | None:
    return unquote(iri_text[len(rdf.PAGE) :]) if iri_text.startswith(rdf.PAGE) else None


def _literal(term: str) -> str:
    return term[1 : term.rindex('"')].replace('\\"', '"').replace("\\\\", "\\")


def knowledge_graph(repo_root: Path) -> nx.DiGraph:
    """Document connectivity projection of ``repo_root``'s exported RDF.

    Node attributes: ``title``, ``domain`` (top-level folder, ``""`` for a
    page at the top) and ``kind`` (``concept`` for a topic-bearing document,
    ``navigation`` for a CollectionPage, or ``other`` for citation/editorial
    and other documents). The ``concept`` kind does not type a document as an
    RDF Concept. About/subject links identify topic ownership, not edges.
    Topic relations and domain memberships project onto their owning documents;
    document-only pages retain their source-path domain. Keywords and external
    mappings are not document nodes or connectivity edges.
    An edge carries ``relations``, the set of relation names that link the pair
    in that direction (``references`` for a body link, ``related`` for
    ``skos:related``, the local name for a graph-defined relation, retaining
    ``document/`` for document-scoped assertions). Multiple names share an edge.
    """
    triples, _ = rdf.build_graph(repo_root)
    graph = nx.DiGraph()
    titles: dict[str, str] = {}
    kinds: dict[str, str] = {}
    topic_documents: dict[str, str] = {}
    domains: dict[str, str] = {}
    edges: dict[tuple[str, str], set[str]] = defaultdict(set)
    type_predicate = rdf.RDF_TYPE
    title_predicate = rdf.PREFIXES["dcterms"] + "title"
    topic_predicates = {rdf.PREFIXES["schema"] + "about", rdf.PREFIXES["dcterms"] + "subject"}
    member = rdf.PREFIXES["skos"] + "member"
    for subject, predicate, obj in triples.triples:
        predicate_iri = _bare(predicate)
        source = _page_id(_bare(subject))
        if source is None:
            continue
        if predicate_iri == title_predicate:
            titles[source] = _literal(obj)
        elif predicate_iri == type_predicate:
            if _bare(obj) == rdf.PREFIXES["schema"] + "CollectionPage":
                kinds[source] = "navigation"
        elif predicate_iri in topic_predicates and _bare(obj).startswith(rdf.CONCEPT):
            topic_documents[_bare(obj)] = source
            kinds.setdefault(source, "concept")
    for subject, predicate, obj in triples.triples:
        predicate_iri = _bare(predicate)
        target = topic_documents.get(_bare(obj), _page_id(_bare(obj)))
        if predicate_iri == member and _bare(subject).startswith(rdf.DOMAIN):
            if target is not None:
                domains[target] = unquote(_bare(subject)[len(rdf.DOMAIN) :])
            continue
        source = topic_documents.get(_bare(subject), _page_id(_bare(subject)))
        if source not in titles or target not in titles:
            continue
        if predicate_iri in _SHORT:
            name = _SHORT[predicate_iri]
        elif predicate_iri.startswith(rdf.RELATION):
            name = predicate_iri[len(rdf.RELATION) :]
        else:
            continue
        edges[(source, target)].add(name)
    for page in titles:
        graph.add_node(
            page,
            title=titles[page],
            domain=domains.get(page, page.split("/", 1)[0] if "/" in page else ""),
            kind=kinds.get(page, "other"),
        )
    for (source, target), names in edges.items():
        graph.add_edge(source, target, relations=sorted(names))
    return graph


def _degree_table(graph: nx.DiGraph, degrees: Any) -> list[dict[str, Any]]:
    ranked = sorted(degrees, key=lambda item: (-item[1], item[0]))[:TOP]
    return [
        {
            "page": page,
            "title": graph.nodes[page]["title"],
            "domain": graph.nodes[page]["domain"],
            "degree": degree,
        }
        for page, degree in ranked
    ]


def compute_report(graph: nx.DiGraph) -> dict[str, Any]:
    """Structural measurements of the page graph, JSON-serializable."""
    nodes = graph.number_of_nodes()
    edges = graph.number_of_edges()
    if nodes == 0:
        raise ValueError("the knowledge graph has no pages")
    weak = sorted((len(c) for c in nx.weakly_connected_components(graph)), reverse=True)
    undirected = graph.to_undirected()
    domain_pages: Counter[str] = Counter(d["domain"] for _, d in graph.nodes(data=True))
    within: Counter[str] = Counter()
    leaving: Counter[str] = Counter()
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for source, target in graph.edges:
        a, b = graph.nodes[source]["domain"], graph.nodes[target]["domain"]
        matrix[a][b] += 1
        (within if a == b else leaving)[a] += 1
    relations: Counter[str] = Counter()
    for _, _, data in graph.edges(data=True):
        relations.update(data["relations"])
    in_degrees = [degree for _, degree in graph.in_degree()]
    domains = []
    for name in sorted(domain_pages, key=lambda key: (-domain_pages[key], key)):
        outgoing = within[name] + leaving[name]
        domains.append(
            {
                "domain": name or "(top level)",
                "pages": domain_pages[name],
                "outgoing_links": outgoing,
                "share_within_domain": (within[name] / outgoing) if outgoing else 0.0,
            }
        )
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "pages": nodes,
        "links": edges,
        "kinds": dict(Counter(d["kind"] for _, d in graph.nodes(data=True))),
        "density": nx.density(graph),
        "reciprocity": nx.reciprocity(graph) if edges else 0.0,
        "mean_out_degree": edges / nodes,
        "max_in_degree": max(in_degrees),
        "median_in_degree": float(median(in_degrees)),
        "isolated_pages": sorted(nx.isolates(graph)),
        "weak_components": len(weak),
        "largest_component": weak[0],
        "transitivity": nx.transitivity(undirected),
        "domains": domains,
        "domain_links": {a: dict(row) for a, row in matrix.items()},
        "relations": dict(sorted(relations.items(), key=lambda pair: (-pair[1], pair[0]))),
        "top_in_degree": _degree_table(graph, graph.in_degree()),
        "top_out_degree": _degree_table(graph, graph.out_degree()),
        "in_degree_histogram": dict(sorted(Counter(in_degrees).items())),
    }


def report_markdown(report: dict[str, Any]) -> str:
    """A human-readable summary of ``report``."""
    lines = [
        "# Knowledge base connectivity",
        "",
        "This document connectivity projection maps topic relations to their owning "
        "documents and retains document links. It is not an RDF identity model. "
        "The concept kind denotes a topic-bearing document; about/subject links "
        "do not create connectivity edges. Domains include all documents by folder; "
        "document/ relation names retain document-scoped assertions.",
        "",
        f"{report['pages']} pages and {report['links']} links "
        f"(density {report['density']:.4f}, reciprocity {report['reciprocity']:.3f}, "
        f"transitivity {report['transitivity']:.3f}).",
        f"{report['weak_components']} weakly connected component(s); the largest holds "
        f"{report['largest_component']} pages. {len(report['isolated_pages'])} page(s) have no "
        "links in or out.",
        "",
        "## Domains",
        "",
        "| Domain | Pages | Outgoing links | Share staying in domain |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {row['domain']} | {row['pages']} | {row['outgoing_links']} | "
        f"{row['share_within_domain']:.0%} |"
        for row in report["domains"]
    ]
    lines += [
        "",
        "## Most linked-to pages",
        "",
        "| Page | Domain | Incoming links |",
        "|---|---|---|",
    ]
    lines += [
        f"| {row['title']} | {row['domain'] or '(top level)'} | {row['degree']} |"
        for row in report["top_in_degree"]
    ]
    lines += ["", "## Relations", "", "| Relation | Edges |", "|---|---|"]
    lines += [f"| {name} | {count} |" for name, count in report["relations"].items()]
    return "\n".join(lines) + "\n"


def _in_degree_survival(report: dict[str, Any]) -> tuple[list[int], list[float]]:
    """Fraction of all pages with at least k incoming links, for observed positive k."""
    # JSON object keys are strings and may have been sorted lexicographically.
    histogram = {int(k): n for k, n in report["in_degree_histogram"].items()}
    degrees = sorted(k for k in histogram if k > 0)
    remaining = report["pages"] - histogram.get(0, 0)
    fractions = []
    for degree in degrees:
        fractions.append(remaining / report["pages"])
        remaining -= histogram[degree]
    return degrees, fractions


def _domain_matrix(report: dict[str, Any]) -> Any:
    """Arrange counts in report order, including the root's empty-string domain key."""
    import numpy as np

    names = [row["domain"] for row in report["domains"]]
    keys = ["" if name == "(top level)" else name for name in names]
    links = report["domain_links"]
    return np.array([[links.get(a, {}).get(b, 0) for b in keys] for a in keys])


def draw_figures(
    graph: nx.DiGraph, report: dict[str, Any], output: Path, *, image_format: str, dpi: int
) -> list[Path]:
    """Draw page connectivity, domain totals, complete flow counts and named relations."""
    import numpy as np
    from cognitive.visualization import _style as style
    from cognitive.visualization.trajectory_plots import save_figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    output.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def save(fig: Any, name: str) -> None:
        written.append(save_figure(fig, output / f"{name}.{image_format}", dpi=dpi))

    def empty(ax: Any) -> None:
        ax.set(xticks=[], yticks=[])
        ax.text(
            0.5,
            0.5,
            "No links between pages",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color=style.MUTED,
        )

    degrees, survival = _in_degree_survival(report)
    fig = style.figure(
        "Incoming links per page",
        f"{report['pages']:,} pages     ·     Median   {report['median_in_degree']:g}"
        f"     ·     Maximum   {report['max_in_degree']:,}",
        9,
        5.4,
    )
    ax = fig.subplots()
    style.panel(ax, "Share of all pages with at least k incoming links", grid=False)
    if degrees:
        ax.set(xscale="log", yscale="log", xlabel="Incoming links k   ·   logarithmic scale")
        ax.step(degrees, survival, where="pre", color=style.TEAL, lw=1.25, marker="o", ms=4)
        ax.set(xlim=(0.9, degrees[-1] * 1.15), ylim=(survival[-1] * 0.75, 1.15))
        ax.yaxis.set_major_formatter(lambda share, _: f"{share * 100:g}%")
        ax.xaxis.set_major_formatter(lambda count, _: f"{count:g}")
        ax.grid(which="major", color=style.RULE, lw=0.8)
    else:
        empty(ax)
    save(fig, "in_degree_distribution")

    rows = report["domains"]
    labels = [style.short(row["domain"]) for row in rows]
    positions = np.arange(len(rows))
    fig = style.figure(
        "Pages and links by domain",
        "The percentage shows how often a link from a domain stays in that domain.",
        11,
        max(3.4, 2.1 + len(rows) * 0.37),
    )
    sizes, shares = fig.subplots(1, 2, sharey=True, width_ratios=(1.4, 1))
    for ax, title in ((sizes, "Page count"), (shares, "Within-domain links")):
        style.panel(ax, title, grid=False)
        ax.grid(axis="x", color=style.RULE, lw=0.8)
    sizes.set_yticks(positions, labels, parse_math=False)
    sizes.invert_yaxis()
    pages = [row["pages"] for row in rows]
    bars = sizes.barh(positions, pages, height=0.6, color=style.TEAL)
    sizes.bar_label(bars, labels=[f"{n:,}" for n in pages], color=style.INK, fontsize=9, padding=5)
    sizes.set_xlim(0, max(pages) * 1.16)
    sizes.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    shares.set(xlim=(-0.03, 1.24), xticks=np.linspace(0, 1, 5))
    shares.xaxis.set_major_formatter(PercentFormatter(1))
    for i, row in enumerate(rows):
        fraction = row["share_within_domain"]
        label = "No outgoing links"
        if row["outgoing_links"]:
            shares.hlines(i, 0, fraction, color="#b8e1d6", lw=3)
            shares.plot(fraction, i, "o", color=style.INK, ms=6)
            label = f"{fraction:.0%}"
        shares.annotate(
            label,
            (fraction, i),
            (8, 0),
            textcoords="offset points",
            va="center",
            color=style.INK,
            fontsize=9,
        )
    save(fig, "domain_sizes")

    matrix = _domain_matrix(report)
    peak = max(1, int(matrix.max()))
    extent = np.log1p(peak)
    side = min(14, max(8.5, 4.5 + 0.43 * len(rows)))
    fig = style.figure(
        "Links between domains",
        "Read from row to column. Darker cells indicate more links on a logarithmic scale.",
        side + 1,
        side,
    )
    ax = fig.subplots()
    style.panel(ax, "", grid=False)
    ax.set_ylabel("Source domain")
    image = ax.imshow(
        np.log1p(matrix), vmin=0, vmax=extent, cmap=style.PROBABILITY, interpolation="nearest"
    )
    selected = style.ticks(len(rows), 24)
    names = [labels[i] for i in selected]
    ax.set_xticks(
        selected, names, rotation=45, ha="right", rotation_mode="anchor", parse_math=False
    )
    ax.set_yticks(selected, names, parse_math=False)
    ax.set_xlabel("Target domain")
    if len(rows) <= 15:
        for (i, j), count in np.ndenumerate(matrix):
            if count:
                ax.text(
                    j,
                    i,
                    f"{count:,}",
                    va="center",
                    ha="center",
                    fontsize=8,
                    color="white" if np.log1p(count) / extent >= 0.68 else "black",
                )
    ticks = [0, *[10**i for i in range(len(str(peak)))]]
    if peak >= 2 * ticks[-1]:
        ticks.append(peak)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.65, pad=0.035, label="Links")
    colorbar.outline.set_visible(False)
    colorbar.set_ticks(np.log1p(ticks), labels=[f"{tick:,}" for tick in ticks])
    colorbar.ax.tick_params(length=0, labelsize=9, colors=style.MUTED)
    save(fig, "domain_links")

    relations = sorted(report["relations"].items(), key=lambda pair: (-pair[1], pair[0]))[:20]
    fig = style.figure(
        "Links by relation",
        "Each row counts a relation once per link. A link may carry several relations.",
        10,
        max(3.4, 2.1 + 0.33 * len(relations)),
    )
    ax = fig.subplots()
    style.panel(ax, "Most frequent relations", grid=False)
    if relations:
        counts = [count for _, count in relations]
        positions = np.arange(len(relations))
        ax.set(
            xscale="log",
            xlim=(0.85, max(2, max(counts) * 2.8)),
            xlabel="Links   ·   logarithmic scale",
        )
        ax.set_yticks(positions, [style.short(name, 30) for name, _ in relations], parse_math=False)
        ax.xaxis.set_major_formatter(lambda n, _: f"{n:,.0f}")
        ax.grid(axis="x", color=style.RULE, lw=0.8)
        ax.invert_yaxis()
        ax.hlines(positions, 1, counts, color="#b8e1d6", lw=2.5)
        ax.scatter(counts, positions, s=30, color=style.TEAL, zorder=3)
        for i, count in enumerate(counts):
            ax.annotate(
                f"{count:,}",
                (count, i),
                (8, 0),
                textcoords="offset points",
                color=style.INK,
                va="center",
                fontsize=9,
            )
    else:
        empty(ax)
    save(fig, "relations")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure and draw the knowledge-base graph.")
    parser.add_argument("root", nargs="?", default=".", help="repository root")
    parser.add_argument("--output", default="output/kb_report", help="directory for the results")
    parser.add_argument("--format", default="png", choices=["png", "svg", "pdf"])
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--no-figures", action="store_true", help="write only the numbers")
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    root = Path(args.root).resolve()
    output = Path(args.output)
    output = output if output.is_absolute() else root / output

    try:
        graph = knowledge_graph(root)
        report = compute_report(graph)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "report.md").write_text(report_markdown(report), encoding="utf-8")
    written = [output / "report.json", output / "report.md"]
    if not args.no_figures:
        import matplotlib

        matplotlib.use("Agg")
        written += draw_figures(graph, report, output, image_format=args.format, dpi=args.dpi)
    print(
        f"{report['pages']} pages, {report['links']} links, "
        f"{report['weak_components']} component(s)"
    )
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
