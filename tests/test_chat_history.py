import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage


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


def test_follow_up_is_rewritten_using_recent_history(prompt_module, monkeypatch):
    rewriter = Mock()
    rewriter.invoke.return_value = SimpleNamespace(content="Who is Dinah?")
    answer_llm = Mock()
    answer_llm.invoke.return_value = SimpleNamespace(content="Alice's cat.")
    retriever = Mock()
    retriever.invoke.return_value = [
        Document(page_content="Alice owns Dinah.", metadata={"source": "story.pdf"})
    ]
    llm_factory = Mock(side_effect=[rewriter, answer_llm])
    monkeypatch.setattr(prompt_module, "document_retriever", retriever)
    monkeypatch.setattr(prompt_module, "_create_llm", llm_factory)
    monkeypatch.setattr(prompt_module, "GROQ_API_KEY", "test-key")
    history = [
        HumanMessage(content="What is Alice's cat called?"),
        AIMessage(content="Her cat is Dinah."),
    ]

    prompt_module.handle_user_query("Who is she?", history)

    retriever.invoke.assert_called_once_with("Who is Dinah?")
    sent_messages = rewriter.invoke.call_args.args[0]
    assert "Her cat is Dinah." in sent_messages[1].content
    assert "Who is she?" in sent_messages[1].content


def test_standalone_question_skips_rewrite(prompt_module, monkeypatch):
    answer_llm = Mock()
    answer_llm.invoke.return_value = SimpleNamespace(content="Answer.")
    retriever = Mock()
    retriever.invoke.return_value = [
        Document(page_content="Relevant answer context.", metadata={"source": "doc.pdf"})
    ]
    monkeypatch.setattr(prompt_module, "document_retriever", retriever)
    monkeypatch.setattr(prompt_module, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(prompt_module, "_create_llm", lambda: answer_llm)

    prompt_module.handle_user_query("What is the capital of France?")

    retriever.invoke.assert_called_once_with(
        "What is the capital of France?"
    )
