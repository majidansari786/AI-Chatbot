import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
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


def test_generate_follow_up_questions_returns_up_to_three(prompt_module, monkeypatch):
    llm = Mock()
    llm.invoke.return_value = SimpleNamespace(
        content="Who is Dinah?\nWhere does Alice live?\nWhat else did Alice do?"
    )
    monkeypatch.setattr(prompt_module, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(prompt_module, "_create_llm", lambda: llm)

    questions = prompt_module.generate_follow_up_questions(
        "Alice's cat is Dinah.", context="story.pdf"
    )

    assert questions == [
        "Who is Dinah?",
        "Where does Alice live?",
        "What else did Alice do?",
    ]
    sent_messages = llm.invoke.call_args.args[0]
    assert "Alice's cat is Dinah." in sent_messages[1].content
    assert "story.pdf" in sent_messages[1].content


def test_generate_follow_up_questions_strips_numbering(prompt_module, monkeypatch):
    llm = Mock()
    llm.invoke.return_value = SimpleNamespace(
        content="1. Who is Dinah?\n2. Where does Alice live?\n3. What else did Alice do?"
    )
    monkeypatch.setattr(prompt_module, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(prompt_module, "_create_llm", lambda: llm)

    questions = prompt_module.generate_follow_up_questions("Alice's cat is Dinah.")

    assert questions == [
        "Who is Dinah?",
        "Where does Alice live?",
        "What else did Alice do?",
    ]


def test_generate_follow_up_questions_caps_at_three(prompt_module, monkeypatch):
    llm = Mock()
    llm.invoke.return_value = SimpleNamespace(
        content="One.\nTwo.\nThree.\nFour.\nFive."
    )
    monkeypatch.setattr(prompt_module, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(prompt_module, "_create_llm", lambda: llm)

    questions = prompt_module.generate_follow_up_questions("Alice's cat is Dinah.")

    assert len(questions) == 3
    assert questions == ["One.", "Two.", "Three."]


def test_generate_follow_up_questions_empty_without_api_key(prompt_module, monkeypatch):
    monkeypatch.setattr(prompt_module, "GROQ_API_KEY", None)
    assert prompt_module.generate_follow_up_questions("Some answer.") == []


def test_generate_follow_up_questions_empty_on_llm_error(prompt_module, monkeypatch):
    llm = Mock()
    llm.invoke.side_effect = RuntimeError("model failure")
    monkeypatch.setattr(prompt_module, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(prompt_module, "_create_llm", lambda: llm)

    assert prompt_module.generate_follow_up_questions("Some answer.") == []
