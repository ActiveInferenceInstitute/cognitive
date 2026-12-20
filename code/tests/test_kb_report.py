"""The knowledge-base report: graph construction, measurements, figures, command line."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from urllib.parse import unquote

import networkx as nx
import pytest
import yaml
from scripts import export_rdf as rdf
from scripts import kb_report as report_module

REPO_ROOT = Path(__file__).resolve().parents[2]


def page(path: Path, front: dict | None, body: str = "\nBody.\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"---\n{yaml.safe_dump(front, sort_keys=False)}---\n" if front is not None else ""
    path.write_text(header + body, encoding="utf-8")


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    kb = tmp_path / "knowledge_base"
    page(
        kb / "math" / "entropy.md",
        {
            "title": "Entropy",
            "type": "concept",
            "created": date(2026, 1, 1),
            "semantic_relations": [
                {"type": "implements", "links": ["[[kl]]"]},
                {"type": "relates", "links": ["[[free_energy]]"]},
            ],
        },
        "\nSee [[kl]] and [[bayes]].\n",
    )
    page(kb / "math" / "kl.md", {"title": "KL", "type": "concept"}, "\n[[entropy]]\n")
    page(kb / "math" / "bayes.md", {"title": "Bayes", "type": "concept"})
    page(kb / "math" / "README.md", {"title": "Math", "type": "index"}, "\n[[entropy]]\n")
    page(
        kb / "bio" / "free_energy.md", {"title": "Free energy", "type": "concept"}, "\n[[bayes]]\n"
    )
    page(kb / "bio" / "lonely.md", {"title": "Lonely", "type": "concept"})
    page(kb / "top.md", {"title": "Top", "type": "concept"})
    return tmp_path


def test_the_graph_has_pages_domains_kinds_and_unique_directed_links(vault: Path) -> None:
    graph = report_module.knowledge_graph(vault)
    assert set(graph.nodes) == {
        "math/entropy",
        "math/kl",
        "math/bayes",
        "math/README",
        "bio/free_energy",
        "bio/lonely",
        "top",
    }
    assert graph.nodes["math/entropy"] == {"title": "Entropy", "domain": "math", "kind": "concept"}
    assert graph.nodes["math/README"]["kind"] == "navigation"
    assert graph.nodes["math/README"]["domain"] == "math"
    assert graph.nodes["top"]["domain"] == ""
    assert list(nx.selfloop_edges(graph)) == []
    # entropy -> kl is both a typed relation and a body link: one edge with two names
    assert graph.edges["math/entropy", "math/kl"]["relations"] == ["implements", "references"]
    assert graph.edges["math/entropy", "bio/free_energy"]["relations"] == ["related"]
    assert graph.has_edge("math/kl", "math/entropy")
    assert not graph.has_edge("math/bayes", "math/entropy")


def test_projection_keeps_topic_directions_and_document_assertions(vault: Path) -> None:
    kb = vault / "knowledge_base"
    page(
        kb / "math" / "entropy.md",
        {
            "title": "Entropy",
            "type": "concept",
            "tags": ["mathematics", "local_keyword"],
            "semantic_relations": [
                {"type": name, "links": ["[[kl]]"]}
                for name in ("implements", "foundation_for", "skos:broader", "unreviewed")
            ]
            + [
                {"type": "foundation", "links": ["[[free_energy]]"]},
                {"type": "cites", "links": ["[[citations/paper]]"]},
                {"type": "documents", "links": ["[[guides/manual]]"]},
            ],
        },
        "\n[[kl]]\n",
    )
    page(
        kb / "citations" / "paper.md",
        {
            "title": "Paper",
            "type": "citation",
            "semantic_relations": [{"type": "cited_by", "links": ["[[entropy]]"]}],
        },
    )
    page(
        kb / "citations" / "old.md",
        {"title": "Old citation", "type": "citation_redirect", "redirect": "[[paper]]"},
    )
    page(
        kb / "guides" / "manual.md",
        {
            "title": "Manual",
            "type": "guide",
            "processing_priority": "high",
            "semantic_relations": [{"type": "implements", "links": ["[[kl]]"]}],
        },
    )
    page(kb / "guides" / "editorial.md", {"type": "unreviewed_editorial_type"})
    page(kb / "guides" / "untyped.md", None)

    graph = report_module.knowledge_graph(vault)
    assert set(graph) == {
        "math/entropy",
        "math/kl",
        "math/bayes",
        "math/README",
        "bio/free_energy",
        "bio/lonely",
        "top",
        "citations/paper",
        "citations/old",
        "guides/manual",
        "guides/editorial",
        "guides/untyped",
    }
    assert list(nx.selfloop_edges(graph)) == []
    assert graph.edges["math/entropy", "math/kl"]["relations"] == [
        "broader",
        "document/unreviewed",
        "foundation_for",
        "implements",
        "references",
    ]
    assert graph.edges["math/entropy", "bio/free_energy"]["relations"] == ["foundation"]
    assert not graph.has_edge("bio/free_energy", "math/entropy")
    assert graph.edges["math/entropy", "citations/paper"]["relations"] == ["cites"]
    assert graph.edges["citations/paper", "math/entropy"]["relations"] == ["citedBy"]
    assert graph.edges["math/entropy", "guides/manual"]["relations"] == ["document/documents"]
    assert graph.edges["guides/manual", "math/kl"]["relations"] == ["document/implements"]
    assert graph.edges["citations/old", "citations/paper"]["relations"] == ["isReplacedBy"]
    for document in (
        "citations/paper",
        "citations/old",
        "guides/manual",
        "guides/editorial",
        "guides/untyped",
    ):
        assert graph.nodes[document]["kind"] == "other"
        assert graph.nodes[document]["domain"] == document.split("/")[0]
    result = report_module.compute_report(graph)
    assert result["kinds"] == {"concept": 6, "navigation": 1, "other": 5}
    assert result["relations"]["foundation_for"] == result["relations"]["cites"] == 1
    assert {row["domain"]: row["pages"] for row in result["domains"]} == {
        "math": 4,
        "bio": 2,
        "citations": 2,
        "guides": 3,
        "(top level)": 1,
    }


def test_measurements_match_a_hand_count(vault: Path) -> None:
    graph = report_module.knowledge_graph(vault)
    result = report_module.compute_report(graph)
    assert result["pages"] == 7 and result["links"] == 6
    assert result["isolated_pages"] == ["bio/lonely", "top"]
    assert result["weak_components"] == 3 and result["largest_component"] == 5
    assert result["max_in_degree"] == 2  # bayes is linked from entropy and free_energy
    assert result["reciprocity"] == pytest.approx(2 / 6)  # entropy <-> kl
    assert result["relations"] == {"references": 5, "implements": 1, "related": 1}
    assert result["kinds"] == {"concept": 6, "navigation": 1}
    by_domain = {row["domain"]: row for row in result["domains"]}
    assert by_domain["math"]["pages"] == 4 and by_domain["math"]["outgoing_links"] == 5
    assert by_domain["math"]["share_within_domain"] == pytest.approx(4 / 5)
    assert by_domain["(top level)"]["outgoing_links"] == 0
    assert result["domain_links"]["math"]["bio"] == 1
    assert result["top_in_degree"][0] == {
        "page": "math/bayes",
        "title": "Bayes",
        "domain": "math",
        "degree": 2,
    }
    assert result["in_degree_histogram"] == {0: 3, 1: 2, 2: 2}


def test_domain_matrix_keeps_links_to_and_from_top_level_pages(vault: Path) -> None:
    graph = report_module.knowledge_graph(vault)
    graph.add_edge("top", "math/kl", relations=["references"])
    graph.add_edge("bio/lonely", "top", relations=["references"])
    result = report_module.compute_report(graph)
    matrix = report_module._domain_matrix(result)
    assert [row["domain"] for row in result["domains"]] == ["math", "bio", "(top level)"]
    assert matrix.tolist() == [[4, 1, 0], [1, 0, 1], [1, 0, 0]]
    assert matrix.sum() == result["links"]


def test_markdown_summary_names_the_domains_hubs_and_relations(vault: Path) -> None:
    result = report_module.compute_report(report_module.knowledge_graph(vault))
    text = report_module.report_markdown(result)
    assert "7 pages and 6 links" in text and "2 page(s) have no links" in text
    assert "| math | 4 | 5 | 80% |" in text
    assert "| Bayes | math | 2 |" in text and "| references | 5 |" in text
    assert "document connectivity projection" in text.lower()
    assert "RDF identity" in text


def test_an_empty_graph_is_an_error() -> None:
    with pytest.raises(ValueError, match="no pages"):
        report_module.compute_report(nx.DiGraph())


def test_command_line_writes_numbers_and_four_figures(vault: Path, tmp_path: Path) -> None:
    out = tmp_path / "report"
    assert report_module.main([str(vault), "--output", str(out), "--format", "svg"]) == 0
    assert json.loads((out / "report.json").read_text())["pages"] == 7
    assert (out / "report.md").is_file()
    for name in ("in_degree_distribution", "domain_sizes", "domain_links", "relations"):
        assert (
            (out / f"{name}.svg").read_text(encoding="utf-8").lstrip().startswith(("<?xml", "<svg"))
        )


def test_no_figures_writes_only_the_numbers_and_relative_output_is_under_the_root(
    vault: Path,
) -> None:
    assert report_module.main([str(vault), "--no-figures", "--output", "results"]) == 0
    assert sorted(path.name for path in (vault / "results").iterdir()) == [
        "report.json",
        "report.md",
    ]


def test_the_real_knowledge_base_is_one_connected_graph_with_its_exported_pages() -> None:
    graph = report_module.knowledge_graph(REPO_ROOT)
    triples, export = rdf.build_graph(REPO_ROOT)
    documents = {
        subject: unquote(subject[len(rdf.PAGE) + 1 : -1])
        for subject, predicate, obj in triples.triples
        if predicate == rdf.iri(rdf.RDF_TYPE)
        and obj == rdf.iri(rdf.PREFIXES["schema"] + "CreativeWork")
    }
    topics = {
        obj: documents[subject]
        for subject, predicate, obj in triples.triples
        if subject in documents and predicate == rdf.iri(rdf.PREFIXES["schema"] + "about")
    }
    assert set(graph) == set(documents.values())
    assert graph.number_of_nodes() == export.pages
    assert len(topics) == export.concepts
    assert {node for node, data in graph.nodes(data=True) if data["kind"] == "concept"} == set(
        topics.values()
    )
    assert list(nx.selfloop_edges(graph)) == []
    concept_edges = [
        (topics[subject], predicate[1:-1], topics[obj])
        for subject, predicate, obj in triples.triples
        if subject in topics and obj in topics
    ]
    assert concept_edges
    for source, predicate, target in concept_edges:
        name = predicate.removeprefix(rdf.RELATION).removeprefix(rdf.PREFIXES["skos"])
        assert name in graph.edges[source, target]["relations"]
    memberships = [
        (topics[obj], unquote(subject[len(rdf.DOMAIN) + 1 : -1]))
        for subject, predicate, obj in triples.triples
        if predicate == rdf.iri(rdf.PREFIXES["skos"] + "member") and obj in topics
    ]
    assert memberships
    for document, domain in memberships:
        assert graph.nodes[document]["domain"] == domain
    result = report_module.compute_report(graph)
    assert result["kinds"]["navigation"] == export.navigation_pages
    assert {
        row["domain"]: row["pages"] for row in result["domains"] if row["domain"] != "(top level)"
    } == dict(export.domains)
    assert result["links"] <= export.typed_edges + export.link_edges
    assert result["largest_component"] > 0.99 * result["pages"]
    assert {"cognitive", "mathematics"} <= {row["domain"] for row in result["domains"]}


def test_even_median_and_share_of_all_pages(vault: Path) -> None:
    graph = report_module.knowledge_graph(vault)
    graph.add_node("another", title="Another", domain="", kind="concept")
    result = report_module.compute_report(graph)
    # Incoming links sorted by page count: 0, 0, 0, 0, 1, 1, 2, 2.
    assert result["median_in_degree"] == 0.5
    assert report_module._in_degree_survival(result) == ([1, 2], [0.5, 0.25])

    # A saved histogram can arrive in lexicographic key order.
    saved = {"pages": 5, "in_degree_histogram": {"0": 1, "10": 1, "2": 3}}
    assert report_module._in_degree_survival(saved) == ([2, 10], [0.8, 0.2])


def test_top_level_only_vault_draws_figures_without_edges(tmp_path: Path) -> None:
    page(tmp_path / "knowledge_base" / "a.md", {"title": "A", "type": "concept"})
    assert report_module.main([str(tmp_path), "--output", "results", "--format", "svg"]) == 0
    out = tmp_path / "results"
    assert "(top level)" in (out / "domain_links.svg").read_text()
    assert "No outgoing links" in (out / "domain_sizes.svg").read_text()
    for name in ("in_degree_distribution", "relations"):
        assert "No links between pages" in (out / f"{name}.svg").read_text()
    assert len(list(out.glob("*.svg"))) == 4


def test_cli_rejects_invalid_dpi_or_empty_graph_before_writing(tmp_path: Path, capsys) -> None:
    (tmp_path / "knowledge_base").mkdir()
    for args, message in [(["--dpi", "0"], "--dpi"), ([], "no pages")]:
        with pytest.raises(SystemExit) as error:
            report_module.main([str(tmp_path), *args])
        assert error.value.code == 2
        assert message in capsys.readouterr().err
    assert not (tmp_path / "output").exists()
