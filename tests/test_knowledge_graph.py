import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import networkx as nx
import pytest
from langchain_core.documents import Document

import graph_store


def test_extracts_and_persists_provenance(tmp_path, monkeypatch):
    source_dir = tmp_path / "pdf"
    source_dir.mkdir()
    source_path = source_dir / "handbook.pdf"
    source_path.write_bytes(b"source revision one")
    monkeypatch.setattr(graph_store, "BASE_DIR", tmp_path)
    monkeypatch.setattr(graph_store, "PDF_DIR", source_dir)
    monkeypatch.setattr(graph_store, "DOCX_DIR", tmp_path / "docx")
    monkeypatch.setattr(graph_store, "EXCEL_DIR", tmp_path / "excel")
    monkeypatch.setattr(graph_store, "GRAPH_FILE", tmp_path / "knowledge_graph.json")
    monkeypatch.setattr(
        graph_store,
        "_load_chunks",
        lambda path: [Document(page_content="Alice owns Dinah.")],
    )
    llm = Mock()
    llm.invoke.return_value = SimpleNamespace(
        content='{"triples":[{"entity":"Alice","relation":"owns","target":"Dinah"}]}'
    )

    graph = graph_store.synchronize_knowledge_graph(llm)

    assert graph.number_of_edges() == 1
    edge = next(iter(graph.edges(data=True)))[2]
    assert edge["source_file"] == "pdf/handbook.pdf"
    assert edge["chunk_id"] == "pdf/handbook.pdf::0"
    saved = json.loads(graph_store.GRAPH_FILE.read_text(encoding="utf-8"))
    assert saved["source_hashes"]["pdf/handbook.pdf"]


def test_changed_source_replaces_its_triples_and_unchanged_source_is_skipped(
    tmp_path, monkeypatch
):
    source_dir = tmp_path / "pdf"
    source_dir.mkdir()
    source_path = source_dir / "handbook.pdf"
    source_path.write_bytes(b"source revision one")
    monkeypatch.setattr(graph_store, "BASE_DIR", tmp_path)
    monkeypatch.setattr(graph_store, "PDF_DIR", source_dir)
    monkeypatch.setattr(graph_store, "DOCX_DIR", tmp_path / "docx")
    monkeypatch.setattr(graph_store, "EXCEL_DIR", tmp_path / "excel")
    monkeypatch.setattr(graph_store, "GRAPH_FILE", tmp_path / "knowledge_graph.json")
    monkeypatch.setattr(
        graph_store,
        "_load_chunks",
        lambda path: [Document(page_content=path.read_bytes().decode())],
    )
    llm = Mock()
    llm.invoke.side_effect = [
        SimpleNamespace(
            content='{"triples":[{"entity":"Alice","relation":"owns","target":"Dinah"}]}'
        ),
        SimpleNamespace(
            content='{"triples":[{"entity":"Alice","relation":"meets","target":"Bob"}]}'
        ),
    ]

    first_graph = graph_store.synchronize_knowledge_graph(llm)
    graph_store.synchronize_knowledge_graph(llm)
    source_path.write_bytes(b"source revision two")
    updated_graph = graph_store.synchronize_knowledge_graph(llm)

    assert first_graph.has_edge("alice", "dinah")
    assert not updated_graph.has_edge("alice", "dinah")
    assert updated_graph.has_edge("alice", "bob")
    assert llm.invoke.call_count == 2


def test_failed_source_drops_stale_triples_and_other_sources_still_update(
    tmp_path, monkeypatch
):
    source_dir = tmp_path / "pdf"
    source_dir.mkdir()
    first_path = source_dir / "a.pdf"
    second_path = source_dir / "b.pdf"
    first_path.write_bytes(b"first revision")
    second_path.write_bytes(b"first revision")
    monkeypatch.setattr(graph_store, "BASE_DIR", tmp_path)
    monkeypatch.setattr(graph_store, "PDF_DIR", source_dir)
    monkeypatch.setattr(graph_store, "DOCX_DIR", tmp_path / "docx")
    monkeypatch.setattr(graph_store, "EXCEL_DIR", tmp_path / "excel")
    monkeypatch.setattr(graph_store, "GRAPH_FILE", tmp_path / "knowledge_graph.json")
    monkeypatch.setattr(
        graph_store,
        "_load_chunks",
        lambda path: [Document(page_content=path.read_bytes().decode())],
    )
    llm = Mock()
    llm.invoke.side_effect = [
        SimpleNamespace(
            content='{"triples":[{"entity":"OldA","relation":"knows","target":"PersonA"}]}'
        ),
        SimpleNamespace(
            content='{"triples":[{"entity":"OldB","relation":"knows","target":"PersonB"}]}'
        ),
    ]
    graph_store.synchronize_knowledge_graph(llm)

    first_path.write_bytes(b"second revision")
    second_path.write_bytes(b"second revision")
    llm.invoke.side_effect = [
        SimpleNamespace(content="not valid JSON"),
        SimpleNamespace(
            content='{"triples":[{"entity":"NewB","relation":"knows","target":"PersonB"}]}'
        ),
    ]

    updated_graph = graph_store.synchronize_knowledge_graph(llm)
    report = graph_store.get_sync_report()
    saved = json.loads(graph_store.GRAPH_FILE.read_text(encoding="utf-8"))

    assert not updated_graph.has_edge("olda", "persona")
    assert not updated_graph.has_edge("oldb", "personb")
    assert updated_graph.has_edge("newb", "personb")
    assert "invalid JSON" in report["pdf/a.pdf"]["error"]
    assert report["pdf/b.pdf"]["triples"] == 1
    assert "pdf/a.pdf" not in saved["source_hashes"]
    assert "pdf/b.pdf" in saved["source_hashes"]

    graph_store.synchronize_knowledge_graph(llm)
    assert llm.invoke.call_count == 4
    assert "invalid JSON" in graph_store.get_sync_report()["pdf/a.pdf"]["error"]

    first_path.write_bytes(b"third revision")
    llm.invoke.side_effect = None
    llm.invoke.return_value = SimpleNamespace(
        content='{"triples":[{"entity":"NewA","relation":"knows","target":"PersonA"}]}'
    )
    recovered_graph = graph_store.synchronize_knowledge_graph(llm)

    assert recovered_graph.has_edge("newa", "persona")
    assert not graph_store.get_sync_report()["pdf/a.pdf"]["error"]


def test_deleting_a_source_removes_its_triples_without_an_llm(tmp_path, monkeypatch):
    source_dir = tmp_path / "pdf"
    source_dir.mkdir()
    source_path = source_dir / "handbook.pdf"
    source_path.write_bytes(b"document")
    monkeypatch.setattr(graph_store, "BASE_DIR", tmp_path)
    monkeypatch.setattr(graph_store, "PDF_DIR", source_dir)
    monkeypatch.setattr(graph_store, "DOCX_DIR", tmp_path / "docx")
    monkeypatch.setattr(graph_store, "EXCEL_DIR", tmp_path / "excel")
    monkeypatch.setattr(graph_store, "GRAPH_FILE", tmp_path / "knowledge_graph.json")
    monkeypatch.setattr(
        graph_store,
        "_load_chunks",
        lambda path: [Document(page_content="Alice owns Dinah.")],
    )
    llm = Mock()
    llm.invoke.return_value = SimpleNamespace(
        content='{"triples":[{"entity":"Alice","relation":"owns","target":"Dinah"}]}'
    )
    graph_store.synchronize_knowledge_graph(llm)

    source_path.unlink()
    updated_graph = graph_store.synchronize_knowledge_graph(None)

    assert updated_graph.number_of_edges() == 0
    assert graph_store.get_sync_report()["pdf/handbook.pdf"]["action"] == "deleted"


def test_matches_entities_and_traverses_at_most_two_hops():
    graph = nx.MultiDiGraph()
    graph.add_node("alice", name="Alice")
    graph.add_node("dinah", name="Dinah")
    graph.add_node("bob", name="Bob")
    graph.add_node("carol", name="Carol")
    graph.add_edge(
        "alice", "dinah", relation="owns", source_file="a.pdf", chunk_id="a.pdf::0"
    )
    graph.add_edge(
        "dinah", "bob", relation="knows", source_file="b.pdf", chunk_id="b.pdf::0"
    )
    graph.add_edge(
        "bob", "carol", relation="visits", source_file="c.pdf", chunk_id="c.pdf::0"
    )

    assert graph_store.match_entities(graph, "Where is Alice mentioned?") == ["alice"]
    results = graph_store.traverse_graph(graph, "Alice", max_hops=5)

    assert [item["hops"] for item in results] == [1, 2]
    assert {item["source_file"] for item in results} == {"a.pdf", "b.pdf"}


def test_temporary_graph_uses_evaluation_documents_without_writing_active_graph(
    tmp_path, monkeypatch
):
    active_graph_file = tmp_path / "knowledge_graph.json"
    active_graph_file.write_text("active graph sentinel", encoding="utf-8")
    monkeypatch.setattr(graph_store, "GRAPH_FILE", active_graph_file)
    extracted_chunks = []

    def extract(content, llm):
        extracted_chunks.append(content)
        return [("Alice", "owns", "Dinah")]

    monkeypatch.setattr(graph_store, "_extract_triples", extract)
    documents = [
        Document(
            page_content="Alice owns Dinah.",
            metadata={"source_file": "guide.docx"},
        ),
        Document(
            page_content="Bob visits Carol.",
            metadata={"source_file": "notes.pdf"},
        ),
    ]

    graph = graph_store.build_temporary_knowledge_graph(documents, object())

    assert len(extracted_chunks) == 2
    assert graph.number_of_edges() == 2
    assert {
        attributes["source_file"]
        for _, _, attributes in graph.edges(data=True)
    } == {"guide.docx", "notes.pdf"}
    assert {
        attributes["chunk_id"]
        for _, _, attributes in graph.edges(data=True)
    } == {"guide.docx::0", "notes.pdf::0"}
    assert active_graph_file.read_text(encoding="utf-8") == "active graph sentinel"


def test_rejects_invalid_extraction_schema():
    llm = Mock()
    llm.invoke.return_value = SimpleNamespace(content='{"triples":[{"subject":"A"}]}')

    with pytest.raises(ValueError, match="required schema"):
        graph_store._extract_triples("Text.", llm)
