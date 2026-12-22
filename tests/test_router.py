import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import networkx as nx
import pytest
from langchain_core.documents import Document


@pytest.fixture
def prompt_module(monkeypatch):
    embedder_stub = types.ModuleType("embedder")
    embedder_stub.BASE_DIR = Path(__file__).resolve().parents[1]
    embedder_stub.PDF_DIR = embedder_stub.BASE_DIR / "pdf"
    embedder_stub.DOCX_DIR = embedder_stub.BASE_DIR / "docx"
    embedder_stub.EXCEL_DIR = embedder_stub.BASE_DIR / "excel"
    embedder_stub.PORTAL_CACHE_DIR = embedder_stub.BASE_DIR / "portal_cache"
    embedder_stub.get_retriever = lambda: None
    embedder_stub.get_index_error = lambda: None
    embedder_stub.get_index_report = lambda: {}
    embedder_stub.get_portal_retriever = lambda: None
    monkeypatch.setitem(sys.modules, "embedder", embedder_stub)
    sys.modules.pop("prompt", None)
    module = importlib.import_module("prompt")
    yield module
    sys.modules.pop("prompt", None)


def _mock_answer(monkeypatch, prompt_module, answer):
    llm = Mock()
    llm.invoke.return_value = SimpleNamespace(content=answer)
    monkeypatch.setattr(prompt_module, "_create_llm", lambda: llm)
    return llm


def test_document_route_returns_document_sources_and_logs_route(
    prompt_module, monkeypatch, capsys
):
    document = Document(
        page_content="The handbook says employees receive safety training.",
        metadata={"source": "C:\\docs\\handbook.pdf", "page": 2},
    )
    retriever = Mock()
    retriever.invoke.return_value = [document]
    monkeypatch.setattr(prompt_module, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(prompt_module, "document_retriever", retriever)
    monkeypatch.setattr(prompt_module, "knowledge_graph", nx.MultiDiGraph())
    _mock_answer(monkeypatch, prompt_module, "The handbook includes safety training.")

    result = prompt_module.handle_user_query("What does the handbook say?")

    assert result["route"] == "document"
    assert result["sources"] == ["handbook.pdf, page 3"]
    captured = capsys.readouterr()
    assert "[Route] document" in captured.out
    assert "[Sources] handbook.pdf, page 3" in captured.out


def test_graph_route_uses_two_hop_graph_evidence(prompt_module, monkeypatch):
    graph = nx.MultiDiGraph()
    graph.add_node("alice", name="Alice")
    graph.add_node("dinah", name="Dinah")
    graph.add_edge(
        "alice", "dinah", relation="owns", source_file="pdf/story.pdf",
        chunk_id="pdf/story.pdf::0",
    )
    retriever = Mock()
    monkeypatch.setattr(prompt_module, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(prompt_module, "knowledge_graph", graph)
    monkeypatch.setattr(prompt_module, "document_retriever", retriever)
    llm = _mock_answer(monkeypatch, prompt_module, "Alice owns Dinah.")

    result = prompt_module.handle_user_query("Who owns Dinah?")

    assert result["route"] == "graph"
    assert result["sources"] == ["pdf/story.pdf (chunk pdf/story.pdf::0)"]
    retriever.invoke.assert_not_called()
    assert "Alice --owns--> Dinah" in llm.invoke.call_args.args[0][0].content


def test_portal_route_says_unavailable_while_fetching_is_disabled(
    prompt_module, monkeypatch
):
    portal_retriever = Mock()
    monkeypatch.setattr(prompt_module, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(prompt_module, "PORTAL_FETCH_ENABLED", False)
    monkeypatch.setattr(
        prompt_module,
        "get_portal_retriever",
        lambda: portal_retriever,
    )
    llm = _mock_answer(monkeypatch, prompt_module, "This answer must not be used.")

    result = prompt_module.handle_user_query(
        "What does the university admissions website say?"
    )

    assert result["route"] == "portal"
    assert "Portal data is unavailable" in result["answer"]
    assert result["sources"] == []
    llm.invoke.assert_not_called()


def test_portal_route_uses_only_the_portal_retriever(prompt_module, monkeypatch):
    portal_document = Document(
        page_content="The admissions page describes application dates.",
        metadata={"source": "https://manavrachna.edu.in/admissions/faq"},
    )
    portal_retriever = Mock()
    portal_retriever.invoke.return_value = [portal_document]
    document_retriever = Mock()
    monkeypatch.setattr(prompt_module, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(prompt_module, "PORTAL_FETCH_ENABLED", True)
    monkeypatch.setattr(prompt_module, "document_retriever", document_retriever)
    monkeypatch.setattr(
        prompt_module, "get_portal_retriever", lambda: portal_retriever
    )
    _mock_answer(monkeypatch, prompt_module, "The page describes application dates.")

    result = prompt_module.handle_user_query(
        "What does the university admissions website say?"
    )

    assert result["route"] == "portal"
    assert result["sources"] == ["https://manavrachna.edu.in/admissions/faq"]
    portal_retriever.invoke.assert_called_once_with(
        "What does the university admissions website say?"
    )
    document_retriever.invoke.assert_not_called()


def test_combined_route_uses_documents_graph_and_mocked_portal_retriever(
    prompt_module, monkeypatch
):
    document = Document(
        page_content="The handbook describes the scholarship policy.",
        metadata={"source": "handbook.docx"},
    )
    portal_document = Document(
        page_content="Admissions page content supplied by a test mock.",
        metadata={"source": "https://manavrachna.edu.in/admissions/faq"},
    )
    document_retriever = Mock()
    document_retriever.invoke.return_value = [document]
    portal_retriever = Mock()
    portal_retriever.invoke.return_value = [portal_document]
    graph = nx.MultiDiGraph()
    graph.add_node("dinah", name="Dinah")
    graph.add_node("alice", name="Alice")
    graph.add_edge(
        "alice", "dinah", relation="owns", source_file="story.pdf",
        chunk_id="story.pdf::1",
    )
    monkeypatch.setattr(prompt_module, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(prompt_module, "PORTAL_FETCH_ENABLED", True)
    monkeypatch.setattr(prompt_module, "document_retriever", document_retriever)
    monkeypatch.setattr(prompt_module, "knowledge_graph", graph)
    monkeypatch.setattr(
        prompt_module, "get_portal_retriever", lambda: portal_retriever
    )
    llm = _mock_answer(monkeypatch, prompt_module, "Combined answer.")

    result = prompt_module.handle_user_query(
        "Compare the uploaded handbook with university admissions and the graph relation for Dinah."
    )

    assert result["route"] == "combined"
    assert set(result["sources"]) == {
        "handbook.docx",
        "https://manavrachna.edu.in/admissions/faq",
        "story.pdf (chunk story.pdf::1)",
    }
    context = "\n".join(message.content for message in llm.invoke.call_args.args[0])
    assert "Admissions page content supplied by a test mock." in context
    assert "Graph evidence: Alice --owns--> Dinah" in context


def test_unanswerable_query_returns_fallback_without_guessing(
    prompt_module, monkeypatch
):
    retriever = Mock()
    retriever.invoke.return_value = []
    monkeypatch.setattr(prompt_module, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(prompt_module, "document_retriever", retriever)
    monkeypatch.setattr(prompt_module, "knowledge_graph", nx.MultiDiGraph())
    llm = _mock_answer(monkeypatch, prompt_module, "An unsupported guess.")

    result = prompt_module.handle_user_query("Tell me a secret fact about Mars.")

    assert result["route"] == "unanswerable"
    assert result["answer"] == prompt_module.FALLBACK_ANSWER
    assert result["sources"] == []
    llm.invoke.assert_not_called()


def test_file_sync_reports_counts_and_redacts_configured_secret(
    prompt_module, monkeypatch, capsys
):
    graph = nx.MultiDiGraph()
    graph.add_edge(
        "alice",
        "dinah",
        relation="owns",
        source_file="docx/guide.docx",
        chunk_id="docx/guide.docx::0",
    )
    monkeypatch.setattr(prompt_module, "knowledge_graph", graph)
    monkeypatch.setattr(prompt_module, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(
        prompt_module,
        "get_index_report",
        lambda: {
            "docx/guide.docx": {
                "chunks": 2,
                "vectors": 2,
                "error": "",
                "action": "updated",
            }
        },
    )
    monkeypatch.setattr(
        prompt_module,
        "get_sync_report",
        lambda: {
            "docx/guide.docx": {
                "chunks": 1,
                "triples": 1,
                "error": "provider error included test-key",
                "action": "updated",
            }
        },
    )

    report = prompt_module._record_file_updates()
    output = capsys.readouterr().out

    assert report["docx/guide.docx"]["chunks"] == 2
    assert report["docx/guide.docx"]["vectors"] == 2
    assert report["docx/guide.docx"]["triples"] == 1
    assert "chunks=2 vectors=2 triples=1" in output
    assert "[redacted]" in output
    assert "test-key" not in output
