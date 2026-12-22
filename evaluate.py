import argparse
import csv
import json
import math
import os
import re
import statistics
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import RateLimitError

import embedder
from chat_core import (
    GROQ_BASE_URL,
    MODEL_MAX_TOKENS,
    MODEL_NAME,
    MODEL_TEMPERATURE,
    create_answer_llm,
    run_routed_query,
    select_route,
)
from graph_store import (
    build_temporary_knowledge_graph,
    match_entities,
    traverse_graph,
)

BASE_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = BASE_DIR / "questions.csv"
EVALUATION_DOCUMENTS_DIR = BASE_DIR / "evaluation_documents"
RESULTS_DIR = BASE_DIR / "evaluation_runs"
CHUNK_CONFIGS = ((500, 50), (1000, 100), (1500, 200))
ROUTE_CATEGORIES = ("document", "graph", "portal", "combined", "unanswerable")
PORTAL_FETCHING_ENABLED = False
TOP_K = 4
MAX_RATE_LIMIT_RETRIES = 3
RATE_LIMIT_BACKOFF_SECONDS = 2.0

QUESTION_FIELDS = (
    "question",
    "expected_answer",
    "source_file",
    "evidence_text",
    "answerable",
    "expected_route",
)
RESULT_FIELDS = (
    "chunk_size",
    "chunk_overlap",
    "question",
    "expected_answer",
    "source_file",
    "evidence_text",
    "answerable",
    "expected_route",
    "chosen_route",
    "final_route",
    "route_correct",
    "evaluation_status",
    "evaluation_scope",
    "retrieved_chunks",
    "graph_evidence",
    "sources",
    "answer",
    "latency_seconds",
    "retry_wait_seconds",
    "retry_count",
    "precision_at_4",
    "recall_at_4",
    "metric_note",
    "correctness",
    "groundedness",
    "error",
)
SUMMARY_FIELDS = (
    "chunk_size",
    "chunk_overlap",
    "route_category",
    "question_count",
    "evaluated_questions",
    "not_evaluated_questions",
    "successful_answers",
    "failed_queries",
    "routing_correct",
    "routing_evaluated_questions",
    "routing_accuracy",
    "graph_evidence_count",
    "precision_at_4",
    "recall_at_4",
    "median_latency_seconds",
    "p95_latency_seconds",
    "rate_limit_retries",
    "answer_retrieval_scope",
    "temporary_graph_triples",
    "graph_build_retries",
    "graph_build_retry_wait_seconds",
    "model_name",
    "model_base_url",
    "retrieval_top_k",
    "temperature",
    "max_tokens",
)

GRAPH_EVIDENCE_FIELDS = (
    "chunk_size",
    "chunk_overlap",
    "question",
    "entity",
    "relation",
    "target",
    "source_file",
    "chunk_id",
    "hops",
)


class RateLimitRetriesExceeded(RuntimeError):
    def __init__(self, error, retry_count, retry_wait_seconds):
        super().__init__(str(error))
        self.retry_count = retry_count
        self.retry_wait_seconds = retry_wait_seconds


def _overlaps(first, second):
    return first == second or first in second.parents or second in first.parents


def _validate_isolated_paths(documents_dir, results_dir):
    documents_dir = Path(documents_dir).resolve()
    results_dir = Path(results_dir).resolve()
    if _overlaps(documents_dir, results_dir):
        raise ValueError(
            "Evaluation documents and results must use separate directories."
        )
    protected_paths = (
        embedder.PDF_DIR,
        embedder.DOCX_DIR,
        embedder.EXCEL_DIR,
        embedder.FAISS_DIR,
        embedder.PORTAL_CACHE_DIR,
        embedder.PORTAL_FAISS_DIR,
        BASE_DIR / "knowledge_graph.json",
        BASE_DIR / "evaluation_results.csv",
    )
    for protected in protected_paths:
        protected = protected.resolve()
        if _overlaps(documents_dir, protected):
            raise ValueError(
                f"Evaluation documents must be separate from application data: {documents_dir}"
            )
        if _overlaps(results_dir, protected):
            raise ValueError(
                f"Evaluation results must be separate from application data: {results_dir}"
            )
    return documents_dir, results_dir


def _load_evaluation_documents(documents_dir):
    supported_suffixes = {".pdf", ".docx", ".xlsx", ".xls"}
    paths = sorted(
        path
        for path in Path(documents_dir).rglob("*")
        if path.is_file() and path.suffix.casefold() in supported_suffixes
    )
    if not paths:
        raise FileNotFoundError(
            f"No PDF, DOCX, or Excel files found in {documents_dir}."
        )

    documents = []
    errors = []
    for path in paths:
        source_file = path.relative_to(documents_dir).as_posix()
        try:
            loaded = embedder._load_source_documents(path)
        except Exception as exc:
            errors.append(f"{source_file}: {type(exc).__name__}: {exc}")
            continue
        for document in loaded:
            document.metadata = {
                **document.metadata,
                "source": str(path),
                "source_file": source_file,
            }
        documents.extend(loaded)

    if errors:
        raise RuntimeError(
            "Could not load the complete evaluation corpus: " + "; ".join(errors)
        )
    if not documents:
        raise ValueError("The evaluation documents did not contain indexable text.")
    return documents


def _parse_answerable(value):
    normalized = str(value or "").strip().casefold()
    if normalized in {"true", "1", "yes"}:
        return "true"
    if normalized in {"false", "0", "no"}:
        return "false"
    return None


def _parse_route(value):
    normalized = str(value or "").strip().casefold()
    return normalized if normalized in ROUTE_CATEGORIES else None


def _read_questions(path):
    with Path(path).open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError("questions.csv must contain a header row.")
        missing_fields = [field for field in QUESTION_FIELDS if field not in reader.fieldnames]
        if missing_fields:
            raise ValueError(
                "questions.csv is missing required columns: "
                + ", ".join(missing_fields)
            )
        rows = []
        for row_number, raw_row in enumerate(reader, start=2):
            row = {
                field: str(raw_row.get(field) or "").strip()
                for field in QUESTION_FIELDS
            }
            row["row_number"] = row_number
            row["answerable"] = _parse_answerable(row["answerable"]) or row["answerable"]
            errors = []
            if not row["question"]:
                errors.append("question is required")
            if _parse_answerable(row["answerable"]) is None:
                errors.append("answerable must be true/false, yes/no, or 1/0")
            parsed_route = _parse_route(row["expected_route"])
            if parsed_route is None:
                errors.append(
                    "expected_route must be one of: "
                    + ", ".join(ROUTE_CATEGORIES)
                )
            else:
                row["expected_route"] = parsed_route
            row["input_error"] = "; ".join(errors)
            rows.append(row)
    if not rows:
        raise ValueError(
            f"{path} contains only the header. Add evaluation questions before running."
        )
    return rows


def _normalize_match_text(text):
    return re.sub(r"\s+", " ", str(text or "")).casefold().strip()


def _retrieval_metrics(evidence_text, retrieved_documents, corpus_chunks):
    evidence = _normalize_match_text(evidence_text)
    if not evidence:
        return "", "", "evidence_text is blank; retrieval metrics are unavailable"

    relevant_in_corpus = sum(
        evidence in _normalize_match_text(chunk.page_content)
        for chunk in corpus_chunks
    )
    if not relevant_in_corpus:
        return "", "", "evidence_text was not found in the evaluation corpus"

    relevant_retrieved = sum(
        evidence in _normalize_match_text(document.page_content)
        for document in retrieved_documents
    )
    return (
        relevant_retrieved / TOP_K,
        relevant_retrieved / relevant_in_corpus,
        "",
    )


def _is_rate_limit(error):
    return isinstance(error, RateLimitError) or getattr(error, "status_code", None) == 429


def _retry_delay(error, retry_number):
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) or {}
    retry_after = headers.get("retry-after")
    if retry_after is not None:
        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            pass
    return RATE_LIMIT_BACKOFF_SECONDS * (2**retry_number)


def _invoke_with_rate_limit_retries(llm, messages, sleep_fn):
    retry_count = 0
    retry_wait_seconds = 0.0
    while True:
        try:
            response = llm.invoke(messages)
            answer = getattr(response, "content", None)
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("The answer model returned an empty response.")
            return answer.strip(), retry_count, retry_wait_seconds
        except Exception as exc:
            if not _is_rate_limit(exc):
                raise
            if retry_count >= MAX_RATE_LIMIT_RETRIES:
                raise RateLimitRetriesExceeded(
                    exc,
                    retry_count,
                    retry_wait_seconds,
                ) from exc
            delay = _retry_delay(exc, retry_count)
            sleep_fn(delay)
            retry_wait_seconds += delay
            retry_count += 1


def _safe_error(error, api_key=None):
    message = f"{type(error).__name__}: {error}"
    if api_key:
        message = message.replace(api_key, "[redacted]")
    return message


class _RetryingLLM:
    def __init__(self, llm, sleep_fn, metrics):
        self.llm = llm
        self.sleep_fn = sleep_fn
        self.metrics = metrics

    def invoke(self, messages):
        try:
            answer, retry_count, retry_wait_seconds = _invoke_with_rate_limit_retries(
                self.llm,
                messages,
                self.sleep_fn,
            )
        except RateLimitRetriesExceeded as exc:
            self.metrics["retry_count"] += exc.retry_count
            self.metrics["retry_wait_seconds"] += exc.retry_wait_seconds
            raise
        self.metrics["retry_count"] += retry_count
        self.metrics["retry_wait_seconds"] += retry_wait_seconds
        return AIMessage(content=answer)


def _evaluate_question(
    question_row,
    document_retriever,
    corpus_chunks,
    knowledge_graph,
    chunk_size,
    chunk_overlap,
    llm,
    *,
    api_key=None,
    clock=None,
    sleep_fn=None,
    route_decision=None,
    portal_dependent=False,
):
    clock = clock or time.perf_counter
    sleep_fn = sleep_fn or time.sleep
    route_decision = route_decision or (
        "document",
        {"document": True, "graph": False, "portal": False},
    )
    chosen_route, requested_sources = route_decision
    started = clock()
    retry_metrics = {"retry_count": 0, "retry_wait_seconds": 0.0}
    evaluation_scope = "+".join(
        source
        for source in ("document", "graph")
        if requested_sources[source]
    )
    result = {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "question": question_row["question"],
        "expected_answer": question_row["expected_answer"],
        "source_file": question_row["source_file"],
        "evidence_text": question_row["evidence_text"],
        "answerable": question_row["answerable"],
        "expected_route": question_row["expected_route"],
        "chosen_route": chosen_route,
        "final_route": "",
        "route_correct": "",
        "evaluation_status": (
            "FAILED"
            if question_row.get("input_error")
            else "NOT EVALUATED"
            if portal_dependent
            else "EVALUATED"
        ),
        "evaluation_scope": "N/A" if portal_dependent else evaluation_scope,
        "retrieved_chunks": "[]",
        "graph_evidence": "[]",
        "sources": "[]",
        "answer": "",
        "latency_seconds": "",
        "retry_wait_seconds": 0.0,
        "retry_count": 0,
        "precision_at_4": "",
        "recall_at_4": "",
        "metric_note": "",
        "correctness": "",
        "groundedness": "",
        "error": question_row.get("input_error", ""),
    }

    if not result["error"]:
        result["route_correct"] = (
            result["chosen_route"] == result["expected_route"]
        )

    if portal_dependent and not result["error"]:
        return result

    if result["error"]:
        return result

    if not requested_sources["document"]:
        result["metric_note"] = "document retrieval was not requested for this route"

    def llm_factory():
        return _RetryingLLM(llm, sleep_fn, retry_metrics)

    def capture_evidence(evidence):
        retrieved_documents = evidence["documents"]
        graph_facts = evidence["graph_facts"]
        result["sources"] = json.dumps(evidence["sources"], ensure_ascii=False)
        result["retrieved_chunks"] = json.dumps(
            [
                {
                    "source_file": document.metadata.get(
                        "source_file", "Unknown source"
                    ),
                    "text": document.page_content,
                }
                for document in retrieved_documents
            ],
            ensure_ascii=False,
        )
        result["graph_evidence"] = json.dumps(
            graph_facts,
            ensure_ascii=False,
        )
        if requested_sources["document"]:
            precision, recall, metric_note = _retrieval_metrics(
                result["evidence_text"],
                retrieved_documents,
                corpus_chunks,
            )
            result["precision_at_4"] = precision
            result["recall_at_4"] = recall
            result["metric_note"] = metric_note

    try:
        routed_result = run_routed_query(
            result["question"],
            document_retriever=document_retriever,
            knowledge_graph=knowledge_graph,
            entity_matcher=match_entities,
            graph_traverser=traverse_graph,
            portal_enabled=False,
            portal_retriever_factory=None,
            llm_factory=llm_factory,
            route_decision=route_decision,
            evidence_callback=capture_evidence,
        )
        result["answer"] = routed_result["answer"]
        result["final_route"] = routed_result["route"]
    except Exception as exc:
        result["error"] = "routed query failed: " + _safe_error(exc, api_key)

    result["retry_count"] = retry_metrics["retry_count"]
    result["retry_wait_seconds"] = retry_metrics["retry_wait_seconds"]
    result["latency_seconds"] = max(
        0.0,
        clock() - started - result["retry_wait_seconds"],
    )
    return result


def _build_temporary_index(documents, chunk_size, chunk_overlap, index_dir):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError(
            f"No chunks produced for chunk_size={chunk_size}, "
            f"chunk_overlap={chunk_overlap}."
        )
    vectorstore = FAISS.from_documents(chunks, embedder.get_embeddings())
    vectorstore.save_local(str(index_dir))
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )
    return retriever, chunks


def _percentile_95(values):
    if not values:
        return ""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def _summarize_config(
    chunk_size,
    chunk_overlap,
    rows,
    route_category,
    temporary_graph_triples,
    graph_build_retry_count,
    graph_build_retry_wait_seconds,
):
    category_rows = (
        rows
        if route_category == "overall"
        else [
            row
            for row in rows
            if row["expected_route"] == route_category
        ]
    )
    evaluated_rows = [
        row for row in category_rows
        if row["evaluation_status"] == "EVALUATED"
    ]
    routing_rows = [
        row for row in category_rows
        if row["route_correct"] != ""
    ]
    precision_values = [
        float(row["precision_at_4"])
        for row in evaluated_rows
        if row["precision_at_4"] != ""
    ]
    recall_values = [
        float(row["recall_at_4"])
        for row in evaluated_rows
        if row["recall_at_4"] != ""
    ]
    latencies = [
        float(row["latency_seconds"])
        for row in evaluated_rows
        if row["latency_seconds"] != ""
    ]
    return {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "route_category": route_category,
        "question_count": len(category_rows),
        "evaluated_questions": len(evaluated_rows),
        "not_evaluated_questions": sum(
            row["evaluation_status"] == "NOT EVALUATED"
            for row in category_rows
        ),
        "successful_answers": sum(bool(row["answer"]) for row in evaluated_rows),
        "failed_queries": sum(bool(row["error"]) for row in category_rows),
        "routing_correct": sum(bool(row["route_correct"]) for row in routing_rows),
        "routing_evaluated_questions": len(routing_rows),
        "routing_accuracy": (
            sum(bool(row["route_correct"]) for row in routing_rows)
            / len(routing_rows)
            if routing_rows
            else "N/A"
        ),
        "graph_evidence_count": sum(
            len(json.loads(row["graph_evidence"]))
            for row in category_rows
        ),
        "precision_at_4": (
            statistics.mean(precision_values) if precision_values else "N/A"
        ),
        "recall_at_4": (
            statistics.mean(recall_values) if recall_values else "N/A"
        ),
        "median_latency_seconds": (
            statistics.median(latencies) if latencies else "N/A"
        ),
        "p95_latency_seconds": (
            _percentile_95(latencies) if latencies else "N/A"
        ),
        "rate_limit_retries": sum(
            int(row["retry_count"]) for row in category_rows
        ),
        "answer_retrieval_scope": "document retrieval and graph evidence",
        "temporary_graph_triples": temporary_graph_triples,
        "graph_build_retries": graph_build_retry_count,
        "graph_build_retry_wait_seconds": graph_build_retry_wait_seconds,
        "model_name": MODEL_NAME,
        "model_base_url": GROQ_BASE_URL,
        "retrieval_top_k": TOP_K,
        "temperature": MODEL_TEMPERATURE,
        "max_tokens": MODEL_MAX_TOKENS,
    }


def _write_csv(path, fieldnames, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _create_llm(api_key):
    return create_answer_llm(api_key)


def run_evaluation(
    questions_file=QUESTIONS_FILE,
    documents_dir=EVALUATION_DOCUMENTS_DIR,
    results_dir=RESULTS_DIR,
    *,
    llm=None,
    clock=None,
    sleep_fn=None,
):
    questions = _read_questions(questions_file)
    documents_dir, results_dir = _validate_isolated_paths(
        documents_dir,
        results_dir,
    )
    documents = _load_evaluation_documents(documents_dir)
    api_key = None
    needs_graph = any(not question["input_error"] for question in questions)
    if llm is None and needs_graph:
        load_dotenv(BASE_DIR / ".env")
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is required to build the temporary evaluation graph "
                "and answer questions. Add it to the ignored .env file."
            )
        llm = _create_llm(api_key)

    sleep_fn = sleep_fn or time.sleep
    graph_build_metrics = {"retry_count": 0, "retry_wait_seconds": 0.0}
    if needs_graph:
        knowledge_graph = build_temporary_knowledge_graph(
            documents,
            _RetryingLLM(llm, sleep_fn, graph_build_metrics),
        )
    else:
        knowledge_graph = nx.MultiDiGraph()

    routed_questions = []
    for question in questions:
        route_decision = select_route(
            question["question"],
            knowledge_graph,
            match_entities,
        )
        _, requested_sources = route_decision
        portal_dependent = not PORTAL_FETCHING_ENABLED and (
            requested_sources["portal"]
            or question["expected_route"] == "portal"
        )
        routed_questions.append({
            **question,
            "route_decision": route_decision,
            "portal_dependent": portal_dependent,
        })

    needs_document_index = any(
        not question["portal_dependent"]
        and not question["input_error"]
        and question["route_decision"][1]["document"]
        for question in routed_questions
    )

    results = []
    summaries = []
    graph_evidence_rows = []
    temporary_graph_triples = knowledge_graph.number_of_edges()
    for chunk_size, chunk_overlap in CHUNK_CONFIGS:
        if needs_document_index:
            with tempfile.TemporaryDirectory(
                prefix=f"xavier-eval-{chunk_size}-{chunk_overlap}-"
            ) as temporary_directory:
                index_dir = Path(temporary_directory) / "faiss_index"
                index_dir.mkdir()
                retriever, chunks = _build_temporary_index(
                    documents,
                    chunk_size,
                    chunk_overlap,
                    index_dir,
                )
                config_rows = [
                    _evaluate_question(
                        question,
                        retriever,
                        chunks,
                        knowledge_graph,
                        chunk_size,
                        chunk_overlap,
                        llm,
                        api_key=api_key,
                        clock=clock,
                        sleep_fn=sleep_fn,
                        route_decision=question["route_decision"],
                        portal_dependent=question["portal_dependent"],
                    )
                    for question in routed_questions
                ]
        else:
            config_rows = [
                _evaluate_question(
                    question,
                    None,
                    [],
                    knowledge_graph,
                    chunk_size,
                    chunk_overlap,
                    llm,
                    clock=clock,
                    sleep_fn=sleep_fn,
                    route_decision=question["route_decision"],
                    portal_dependent=question["portal_dependent"],
                )
                for question in routed_questions
            ]
        results.extend(config_rows)
        for row in config_rows:
            for fact in json.loads(row["graph_evidence"]):
                graph_evidence_rows.append({
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    "question": row["question"],
                    "entity": fact["entity"],
                    "relation": fact["relation"],
                    "target": fact["target"],
                    "source_file": fact["source_file"],
                    "chunk_id": fact["chunk_id"],
                    "hops": fact["hops"],
                })
        summaries.extend(
            _summarize_config(
                chunk_size,
                chunk_overlap,
                config_rows,
                route_category,
                temporary_graph_triples,
                graph_build_metrics["retry_count"],
                graph_build_metrics["retry_wait_seconds"],
            )
            for route_category in (*ROUTE_CATEGORIES, "overall")
        )

    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / "evaluation_results.csv"
    summary_path = results_dir / "evaluation_summary.csv"
    graph_evidence_path = results_dir / "graph_evidence.csv"
    _write_csv(results_path, RESULT_FIELDS, results)
    _write_csv(summary_path, SUMMARY_FIELDS, summaries)
    _write_csv(graph_evidence_path, GRAPH_EVIDENCE_FIELDS, graph_evidence_rows)
    return {
        "results": results,
        "summaries": summaries,
        "results_path": results_path,
        "summary_path": summary_path,
        "graph_evidence_path": graph_evidence_path,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate document retrieval with isolated temporary FAISS indexes."
    )
    parser.add_argument("--questions", type=Path, default=QUESTIONS_FILE)
    parser.add_argument("--documents", type=Path, default=EVALUATION_DOCUMENTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    try:
        outcome = run_evaluation(
            args.questions,
            args.documents,
            args.results_dir,
        )
    except Exception as exc:
        load_dotenv(BASE_DIR / ".env")
        print(f"Evaluation failed: {_safe_error(exc, os.getenv('GROQ_API_KEY'))}")
        return 1

    print(f"Detailed results: {outcome['results_path']}")
    print(f"Configuration summary: {outcome['summary_path']}")
    print(f"Matched graph evidence: {outcome['graph_evidence_path']}")
    for summary in outcome["summaries"]:
        print(
            f"chunk_size={summary['chunk_size']} "
            f"chunk_overlap={summary['chunk_overlap']} "
            f"route={summary['route_category']} "
            f"question_count={summary['question_count']} "
            f"failed_queries={summary['failed_queries']} "
            f"routing_accuracy={summary['routing_accuracy']} "
            f"median_latency_seconds={summary['median_latency_seconds']} "
            f"p95_latency_seconds={summary['p95_latency_seconds']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
