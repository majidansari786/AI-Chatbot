import csv
from pathlib import Path
from types import SimpleNamespace

import pytest
import networkx as nx
from langchain_core.documents import Document

import embedder
import evaluate


class FakeRateLimitError(Exception):
    status_code = 429

    def __init__(self, retry_after="2"):
        super().__init__("rate limited")
        self.response = SimpleNamespace(
            headers={"retry-after": retry_after}
        )


class FakeClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds


def _question_row(question="test question", evidence_text="supporting evidence"):
    return {
        "question": question,
        "expected_answer": "expected text",
        "source_file": "guide.docx",
        "evidence_text": evidence_text,
        "answerable": "true",
        "expected_route": "document",
        "input_error": "",
    }


def _document_route():
    return ("document", {"document": True, "graph": False, "portal": False})


def test_relevance_uses_evidence_text_not_chunk_identifiers():
    relevant_first = Document(
        page_content="A sentence contains the supporting evidence here.",
        metadata={"chunk_id": "unrelated-id"},
    )
    relevant_second = Document(
        page_content="The supporting evidence appears again.",
        metadata={"source_file": "different-file.docx"},
    )
    irrelevant = Document(
        page_content="No matching phrase is present.",
        metadata={"chunk_id": "supporting evidence"},
    )

    precision, recall, note = evaluate._retrieval_metrics(
        "supporting evidence",
        [relevant_first, irrelevant],
        [relevant_first, relevant_second, irrelevant],
    )

    assert precision == 0.25
    assert recall == 0.5
    assert note == ""


def test_rate_limit_backoff_is_not_counted_as_query_latency():
    clock = FakeClock()
    document = Document(
        page_content="The supporting evidence is in this document.",
        metadata={"source_file": "guide.docx"},
    )

    class Retriever:
        def invoke(self, query):
            return [document]

    class LLM:
        attempts = 0

        def invoke(self, messages):
            self.attempts += 1
            clock.value += 0.25
            if self.attempts == 1:
                raise FakeRateLimitError()
            clock.value += 0.5
            return SimpleNamespace(content="Answer based on the evidence.")

    result = evaluate._evaluate_question(
        _question_row(),
        Retriever(),
        [document],
        nx.MultiDiGraph(),
        500,
        50,
        LLM(),
        clock=clock,
        sleep_fn=clock.sleep,
        route_decision=_document_route(),
    )

    assert result["retry_count"] == 1
    assert result["retry_wait_seconds"] == 2.0
    assert result["latency_seconds"] == 1.0
    assert result["answer"] == "Answer based on the evidence."


def test_exhausted_rate_limit_retries_are_reported_and_excluded_from_latency():
    clock = FakeClock()
    document = Document(
        page_content="The supporting evidence is in this document.",
        metadata={"source_file": "guide.docx"},
    )

    class Retriever:
        def invoke(self, query):
            return [document]

    class LLM:
        def invoke(self, messages):
            clock.value += 0.25
            raise FakeRateLimitError(retry_after=None)

    result = evaluate._evaluate_question(
        _question_row(),
        Retriever(),
        [document],
        nx.MultiDiGraph(),
        500,
        50,
        LLM(),
        clock=clock,
        sleep_fn=clock.sleep,
        route_decision=_document_route(),
    )

    assert result["retry_count"] == evaluate.MAX_RATE_LIMIT_RETRIES
    assert result["retry_wait_seconds"] == 14.0
    assert result["latency_seconds"] == 1.0
    assert "RateLimitRetriesExceeded" in result["error"]


def test_invalid_question_is_not_included_in_latency_statistics():
    clock = FakeClock()
    row = _question_row()
    row["input_error"] = "answerable must be true or false"

    class Retriever:
        def invoke(self, query):
            pytest.fail("invalid rows should not be retrieved")

    result = evaluate._evaluate_question(
        row,
        Retriever(),
        [],
        nx.MultiDiGraph(),
        500,
        50,
        llm=None,
        clock=clock,
        sleep_fn=clock.sleep,
        route_decision=_document_route(),
    )

    assert result["error"] == "answerable must be true or false"
    assert result["latency_seconds"] == ""


def test_evaluation_documents_and_results_must_be_separate(tmp_path):
    with pytest.raises(ValueError, match="separate directories"):
        evaluate._validate_isolated_paths(tmp_path, tmp_path / "results")


def test_mocked_evaluation_writes_all_configs_and_reports_failed_queries(
    tmp_path, monkeypatch
):
    documents_dir = tmp_path / "evaluation_documents"
    documents_dir.mkdir()
    questions_file = tmp_path / "questions.csv"
    with questions_file.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=evaluate.QUESTION_FIELDS)
        writer.writeheader()
        writer.writerow({
            "question": "successful question",
            "expected_answer": "Expected only for review",
            "source_file": "guide.docx",
            "evidence_text": "evidence absent from the corpus",
            "answerable": "true",
            "expected_route": "document",
        })
        writer.writerow({
            "question": "failing question",
            "expected_answer": "",
            "source_file": "",
            "evidence_text": "not in corpus",
            "answerable": "false",
            "expected_route": "unanswerable",
        })
        writer.writerow({
            "question": "What is on the university scholarship portal?",
            "expected_answer": "",
            "source_file": "",
            "evidence_text": "portal evidence",
            "answerable": "true",
            "expected_route": "portal",
        })
        writer.writerow({
            "question": "Compare the graph and portal information.",
            "expected_answer": "",
            "source_file": "",
            "evidence_text": "combined evidence",
            "answerable": "true",
            "expected_route": "combined",
        })
        writer.writerow({
            "question": "Who owns Dinah?",
            "expected_answer": "Alice owns Dinah.",
            "source_file": "guide.docx",
            "evidence_text": "Alice owns Dinah",
            "answerable": "true",
            "expected_route": "graph",
        })
        writer.writerow({
            "question": "Compare the uploaded document and graph relation for Dinah.",
            "expected_answer": "The handbook and graph describe Dinah.",
            "source_file": "guide.docx",
            "evidence_text": "supporting evidence",
            "answerable": "true",
            "expected_route": "combined",
        })

    app_index_dir = tmp_path / "app-faiss-index"
    app_index_dir.mkdir()
    app_index_file = app_index_dir / "index.faiss"
    app_index_file.write_bytes(b"app-index-sentinel")
    monkeypatch.setattr(embedder, "FAISS_DIR", app_index_dir)
    document = Document(
        page_content="This document contains supporting evidence.",
        metadata={"source_file": "guide.docx"},
    )
    monkeypatch.setattr(
        evaluate,
        "_load_evaluation_documents",
        lambda path: [document],
    )
    graph = nx.MultiDiGraph()
    graph.add_node("alice", name="Alice")
    graph.add_node("dinah", name="Dinah")
    graph.add_edge(
        "alice",
        "dinah",
        relation="owns",
        source_file="guide.docx",
        chunk_id="guide.docx::0",
    )
    monkeypatch.setattr(
        evaluate,
        "build_temporary_knowledge_graph",
        lambda documents, llm: graph,
    )
    temporary_index_dirs = []

    class Retriever:
        def invoke(self, question):
            return [document]

    def build_index(documents, chunk_size, chunk_overlap, index_dir):
        temporary_index_dirs.append(Path(index_dir))
        return Retriever(), [document]

    monkeypatch.setattr(evaluate, "_build_temporary_index", build_index)

    class LLM:
        def invoke(self, messages):
            question = messages[-1].content
            if "failing question" in question:
                raise RuntimeError("mock answer failure")
            return SimpleNamespace(content="Mock answer.")

    results_dir = tmp_path / "evaluation_runs"
    outcome = evaluate.run_evaluation(
        questions_file,
        documents_dir,
        results_dir,
        llm=LLM(),
    )

    assert len(outcome["results"]) == 18
    assert len(outcome["summaries"]) == len(evaluate.CHUNK_CONFIGS) * 6
    assert all(
        row["chosen_route"] == "document"
        for row in outcome["results"]
        if row["expected_route"] in {"document", "unanswerable"}
    )
    assert all(
        row["chosen_route"] == "graph"
        for row in outcome["results"]
        if row["expected_route"] == "graph"
    )
    assert all(
        row["chosen_route"] == "portal"
        and row["evaluation_status"] == "NOT EVALUATED"
        and row["evaluation_scope"] == "N/A"
        and row["answer"] == ""
        and row["retrieved_chunks"] == "[]"
        and row["latency_seconds"] == ""
        and row["precision_at_4"] == ""
        and row["recall_at_4"] == ""
        for row in outcome["results"]
        if row["question"] == "What is on the university scholarship portal?"
    )
    assert all(
        row["chosen_route"] == "combined"
        and row["evaluation_status"] == "NOT EVALUATED"
        for row in outcome["results"]
        if row["question"] == "Compare the graph and portal information."
    )
    graph_only_rows = [
        row for row in outcome["results"] if row["question"] == "Who owns Dinah?"
    ]
    assert all(
        row["evaluation_status"] == "EVALUATED"
        and row["precision_at_4"] == ""
        and "not requested" in row["metric_note"]
        and "Alice" in row["graph_evidence"]
        for row in graph_only_rows
    )
    combined_document_graph_rows = [
        row
        for row in outcome["results"]
        if row["question"]
        == "Compare the uploaded document and graph relation for Dinah."
    ]
    assert all(
        row["evaluation_status"] == "EVALUATED"
        and row["precision_at_4"] != ""
        and "Alice" in row["graph_evidence"]
        for row in combined_document_graph_rows
    )
    assert all(row["correctness"] == "" for row in outcome["results"])
    assert all(row["groundedness"] == "" for row in outcome["results"])
    assert all(
        row["error"] == ""
        and "not found" in row["metric_note"]
        for row in outcome["results"]
        if row["question"] == "successful question"
    ), [
        (row["error"], row["metric_note"])
        for row in outcome["results"]
        if row["question"] == "successful question"
    ]
    assert all(
        "mock answer failure" in row["error"]
        for row in outcome["results"]
        if row["question"] == "failing question"
    )
    assert all(
        row["failed_queries"] == 1
        for row in outcome["summaries"]
        if row["route_category"] == "unanswerable"
    )
    assert all(
        row["routing_accuracy"] == 0.0
        for row in outcome["summaries"]
        if row["route_category"] == "unanswerable"
    )
    assert all(
        row["routing_accuracy"] == 1.0
        for row in outcome["summaries"]
        if row["route_category"] in {"document", "portal", "combined", "graph"}
    )
    assert all(
        row["failed_queries"] == 1
        for row in outcome["summaries"]
        if row["route_category"] == "overall"
    )
    assert all(
        row["not_evaluated_questions"] == 1
        and row["routing_evaluated_questions"] == 1
        and row["failed_queries"] == 0
        and row["precision_at_4"] == "N/A"
        and row["recall_at_4"] == "N/A"
        for row in outcome["summaries"]
        if row["route_category"] == "portal"
    )
    assert all(
        row["question_count"] == 2
        and row["not_evaluated_questions"] == 1
        and row["evaluated_questions"] == 1
        and row["graph_evidence_count"] == 1
        for row in outcome["summaries"]
        if row["route_category"] == "combined"
    )
    assert all(
        row["question_count"] == 1
        and row["graph_evidence_count"] == 1
        and row["precision_at_4"] == "N/A"
        for row in outcome["summaries"]
        if row["route_category"] == "graph"
    )
    assert app_index_file.read_bytes() == b"app-index-sentinel"
    assert len(set(temporary_index_dirs)) == len(evaluate.CHUNK_CONFIGS)
    assert outcome["results_path"].is_file()
    assert outcome["summary_path"].is_file()
    assert outcome["graph_evidence_path"].is_file()
    with outcome["graph_evidence_path"].open(
        encoding="utf-8-sig"
    ) as graph_evidence_file:
        saved_facts = list(csv.DictReader(graph_evidence_file))
    assert len(saved_facts) == 6
    assert all(fact["chunk_id"] == "guide.docx::0" for fact in saved_facts)
    with outcome["results_path"].open(encoding="utf-8-sig") as results_file:
        saved_rows = list(csv.DictReader(results_file))
    assert saved_rows[0]["correctness"] == ""


def test_portal_only_evaluation_skips_model_and_retrieval(tmp_path, monkeypatch):
    documents_dir = tmp_path / "evaluation_documents"
    documents_dir.mkdir()
    questions_file = tmp_path / "questions.csv"
    with questions_file.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=evaluate.QUESTION_FIELDS)
        writer.writeheader()
        writer.writerow({
            "question": "What is on the university portal?",
            "expected_answer": "",
            "source_file": "",
            "evidence_text": "",
            "answerable": "true",
            "expected_route": "portal",
        })

    document = Document(page_content="Evaluation fixture.")
    monkeypatch.setattr(
        evaluate,
        "_load_evaluation_documents",
        lambda path: [document],
    )
    monkeypatch.setattr(
        evaluate,
        "build_temporary_knowledge_graph",
        lambda documents, llm: nx.MultiDiGraph(),
    )

    monkeypatch.setattr(
        evaluate,
        "_build_temporary_index",
        lambda *args: pytest.fail(
            "portal-only rows should not build a retrieval index"
        ),
    )
    class UnusedLLM:
        def invoke(self, messages):
            pytest.fail("portal-only rows must not generate an answer")

    outcome = evaluate.run_evaluation(
        questions_file,
        documents_dir,
        tmp_path / "evaluation_runs",
        llm=UnusedLLM(),
    )

    assert all(
        result["evaluation_status"] == "NOT EVALUATED"
        and result["answer"] == ""
        and result["latency_seconds"] == ""
        for result in outcome["results"]
    )
    assert all(
        summary["not_evaluated_questions"] == 1
        and summary["failed_queries"] == 0
        for summary in outcome["summaries"]
        if summary["route_category"] == "portal"
    )


def test_questions_template_has_headers_but_no_invented_questions():
    with evaluate.QUESTIONS_FILE.open("r", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        assert reader.fieldnames == list(evaluate.QUESTION_FIELDS)
        assert list(reader) == []
    with pytest.raises(ValueError, match="only the header"):
        evaluate._read_questions(evaluate.QUESTIONS_FILE)
