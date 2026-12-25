import os
import re

import dotenv
from langchain_classic.chains import RetrievalQA
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from openai import APIError

from chat_core import (
    CUSTOM_PROMPT,
    FALLBACK_ANSWER,
    QA_PROMPT,
    answer_from_evidence as _shared_answer_from_evidence,
    create_answer_llm,
    run_routed_query,
    select_route,
)
from embedder import (
    BASE_DIR,
    get_index_error,
    get_index_report,
    get_portal_retriever,
    get_retriever,
)
from graph_store import (
    get_sync_report,
    load_knowledge_graph,
    match_entities,
    synchronize_knowledge_graph,
    traverse_graph,
)
from portal_fetcher import PORTAL_FETCH_ENABLED

dotenv.load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
UNRELATED_ANSWER = "I'm tuned to answer questions related to the provided documents."

QUERY_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """Rewrite the latest user question as a standalone question using the recent conversation
only to resolve references and omitted context. Do not answer it. Preserve its meaning and
language. Return only the rewritten question.""",
    ),
    ("human", "Recent conversation:\n{history}\n\nLatest question:\n{question}"),
])


def _create_llm():
    return create_answer_llm(GROQ_API_KEY)


def _create_qa_chain(retriever):
    llm = _create_llm()
    if retriever is None or llm is None:
        return None
    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": QA_PROMPT},
        return_source_documents=True,
    )


document_retriever = get_retriever()
qa_chain = _create_qa_chain(document_retriever)
knowledge_graph = load_knowledge_graph()
graph_update_error = None
index_update_error = get_index_error()
last_file_update_report = {}


def safe_error_message(error):
    message = str(error)
    if GROQ_API_KEY:
        message = message.replace(GROQ_API_KEY, "[redacted]")
    return message


def _record_file_updates():
    global index_update_error
    index_report = get_index_report()
    graph_report = get_sync_report()
    graph_triples = {}
    for _, _, _, attributes in knowledge_graph.edges(keys=True, data=True):
        source = attributes.get("source_file")
        if source:
            graph_triples[source] = graph_triples.get(source, 0) + 1

    combined = {}
    for source in sorted(set(index_report) | set(graph_report)):
        indexed = index_report.get(source, {})
        graphed = graph_report.get(source, {})
        errors = []
        if indexed.get("error"):
            errors.append(f"FAISS: {safe_error_message(indexed['error'])}")
        if graphed.get("error"):
            errors.append(
                f"knowledge graph: {safe_error_message(graphed['error'])}"
            )
        is_deleted = (
            indexed.get("action") == "deleted"
            or graphed.get("action") == "deleted"
        )
        result = {
            "chunks": 0 if is_deleted else indexed.get(
                "chunks", graphed.get("chunks", 0)
            ),
            "vectors": 0 if is_deleted else indexed.get("vectors", 0),
            "triples": 0 if is_deleted else graphed.get(
                "triples", graph_triples.get(source, 0)
            ),
            "errors": errors,
            "action": "deleted" if is_deleted else "updated",
        }
        combined[source] = result
        print(
            f"[File sync] file={source} chunks={result['chunks']} "
            f"vectors={result['vectors']} triples={result['triples']} "
            f"errors={'; '.join(errors) if errors else 'none'}"
        )

    last_file_update_report.clear()
    last_file_update_report.update(combined)
    index_errors = [
        f"{source}: {item['errors'][0]}"
        for source, item in combined.items()
        if any(error.startswith("FAISS:") for error in item["errors"])
    ]
    index_update_error = "; ".join(index_errors) or (
        safe_error_message(get_index_error()) if get_index_error() else None
    )
    return combined


def initialize_knowledge_graph():
    """Refresh document and graph evidence when supported files change."""
    global document_retriever, qa_chain, knowledge_graph, graph_update_error
    document_retriever = get_retriever()
    qa_chain = _create_qa_chain(document_retriever)
    try:
        knowledge_graph = synchronize_knowledge_graph(_create_llm())
    except (APIError, OSError, RuntimeError, ValueError) as exc:
        graph_update_error = safe_error_message(exc)
        print(f"[Knowledge graph] Update failed: {graph_update_error}")
        return knowledge_graph
    report = _record_file_updates()
    graph_errors = [
        f"{source}: {item['errors'][-1]}"
        for source, item in report.items()
        if any(error.startswith("knowledge graph:") for error in item["errors"])
    ]
    graph_update_error = "; ".join(graph_errors) or None
    return knowledge_graph


def rebuild_knowledge_base():
    """Rebuild FAISS and refresh document and graph evidence."""
    global document_retriever, qa_chain, knowledge_graph, graph_update_error
    document_retriever = None
    qa_chain = None
    document_retriever = get_retriever(force_rebuild=True)
    qa_chain = _create_qa_chain(document_retriever)
    knowledge_graph = synchronize_knowledge_graph(
        _create_llm(),
        retry_failed=True,
    )
    report = _record_file_updates()
    graph_errors = [
        f"{source}: {item['errors'][-1]}"
        for source, item in report.items()
        if any(error.startswith("knowledge graph:") for error in item["errors"])
    ]
    graph_update_error = "; ".join(graph_errors) or None
    return qa_chain is not None


def _choose_route(query):
    return select_route(query, knowledge_graph, match_entities)


def _answer_from_evidence(query, documents, graph_facts):
    return _shared_answer_from_evidence(
        query,
        documents,
        graph_facts,
        _create_llm,
    )


# Pronouns/ellipsis that signal the query refers to an earlier turn, so it must
# still be rewritten. Interrogatives (what, who, where, ...) are intentionally
# excluded: they open standalone questions rather than referencing prior turns.
_REFERENCE_PRONOUNS = (
    "he", "she", "it", "they",
    "him", "her", "them",
    "his", "its", "their", "theirs",
    "this", "that", "these", "those",
    "himself", "herself", "itself", "themselves",
    "myself", "yourself", "yourselves", "ourselves",
)
_REFERENCE_RE = re.compile(
    r"\b(" + "|".join(_REFERENCE_PRONOUNS) + r")\b", re.IGNORECASE
)
_ELLIPSIS_RE = re.compile(r"\.\.\.|\u2026")


def _is_self_contained(query: str) -> bool:
    """Return True when the query shows no clear reference to prior turns.

    A query is treated as self-contained (and skipped for rewriting) when it
    contains no personal/possessive/demonstrative pronouns and no ellipsis that
    would point at earlier conversation turns.
    """
    return not _REFERENCE_RE.search(query) and not _ELLIPSIS_RE.search(query)


def _rewrite_query(query: str, history) -> str:
    if not history:
        return query
    if _is_self_contained(query):
        return query

    formatted_history = []
    for message in history[-6:]:
        if isinstance(message, HumanMessage):
            role = "User"
        elif isinstance(message, AIMessage):
            role = "Assistant"
        else:
            continue
        formatted_history.append(f"{role}: {message.content}")

    if not formatted_history:
        return query

    llm = _create_llm()
    if llm is None:
        raise RuntimeError("Query rewriting requires a configured Groq API key.")

    rewritten = llm.invoke(
        QUERY_REWRITE_PROMPT.format_messages(
            history="\n".join(formatted_history),
            question=query,
        )
    ).content
    if not isinstance(rewritten, str) or not rewritten.strip():
        raise ValueError("The query rewriter returned an empty standalone question.")
    return rewritten.strip()


def handle_user_query(query: str, history=None) -> dict:
    """Route a query to available evidence and return its answer and sources."""
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add your key to the project .env file."
        )

    print(f"\n[User] {query}")
    standalone_query = _rewrite_query(query, history or [])
    route_decision = _choose_route(standalone_query)
    selected_route, _ = route_decision
    print(f"[Route] {selected_route}")
    result = run_routed_query(
        standalone_query,
        document_retriever=document_retriever,
        knowledge_graph=knowledge_graph,
        entity_matcher=match_entities,
        graph_traverser=traverse_graph,
        portal_enabled=PORTAL_FETCH_ENABLED,
        portal_retriever_factory=get_portal_retriever,
        llm_factory=_create_llm,
        route_decision=route_decision,
        history=history or [],
    )
    print(
        "[Sources] "
        + (", ".join(result["sources"]) if result["sources"] else "No sources retrieved.")
    )
    print(f"[Route result] {result['route']}")
    print(f"[AI] {result['answer']}")
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "route": result["route"],
    }


FOLLOW_UP_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are Xavier, a helpful document-grounded assistant.
Given a user's question, the assistant's answer, and the sources used, generate
2-3 short, relevant follow-up questions the user might ask next to continue the
conversation. Base them on the answer content and the available sources. Do not
repeat the original question. Return only the questions, one per line, without
numbering, bullets, or extra preamble.""",
    ),
    ("human", "Question: {question}\n\nAnswer: {answer}\n\nSources: {sources}"),
])


def suggest_follow_up_questions(question, answer, sources):
    """Generate 2-3 suggested follow-up questions from an answer and its sources.

    Returns a list of short question strings (up to 3). Returns an empty list
    when the LLM is unavailable or generation fails, so the caller can degrade
    gracefully without breaking the chat flow.
    """
    if not GROQ_API_KEY:
        return []
    llm = _create_llm()
    if llm is None:
        return []
    sources_text = ", ".join(sources) if sources else "none"
    try:
        response = llm.invoke(
            FOLLOW_UP_PROMPT.format_messages(
                question=question,
                answer=answer,
                sources=sources_text,
            )
        )
    except Exception:
        return []
    content = getattr(response, "content", "") or ""
    if not isinstance(content, str) or not content.strip():
        return []
    suggestions = []
    for line in content.splitlines():
        line = re.sub(r"^[\d\-\*\.\s]+", "", line).strip()
        if line and line.lower() != question.strip().lower() and len(suggestions) < 3:
            suggestions.append(line)
    return suggestions
