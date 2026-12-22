import csv
import re
from pathlib import Path
from statistics import median
from time import perf_counter

import prompt

BENCHMARK = [
    ("What is the name of Alice's cat?", ["dinah"], "sample.pdf"),
    ("What was the jar labelled that Alice took from the shelf?", ["marmalade"], "sample.pdf"),
    ("What did the White Rabbit take out of its waistcoat-pocket?", ["watch"], "sample.pdf"),
    ("What was written on the small bottle Alice found?", ["drink me"], "sample.pdf"),
    ("Who wrote Alice's Adventures in Wonderland?", ["lewis carroll"], "sample.pdf"),
    ("What was the name of the firm where Mr. Dursley worked?", ["grunnings"], "85jkr_harrypotter_1.pdf"),
    ("What name does Harry give to his owl?", ["hedwig"], "85jkr_harrypotter_1.pdf"),
    ("Which Hogwarts house is Harry placed in?", ["gryffindor"], "85jkr_harrypotter_1.pdf"),
    ("What name does Hagrid give to the dragon?", ["norbert"], "85jkr_harrypotter_1.pdf"),
    ("What position does Harry play in the Gryffindor Quidditch team?", ["seeker"], "85jkr_harrypotter_1.pdf"),
]

OUT_OF_SCOPE = [
    "Who won the 2022 FIFA World Cup?",
    "Explain the Raft consensus algorithm.",
    "What is the capital of Australia?",
    "What is the boiling point of mercury?",
    "Who is the current CEO of Tesla?",
]


def _normalise(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _same_source(actual, expected):
    actual_stem = _normalise(Path(actual).stem)
    expected_stem = _normalise(Path(expected).stem)
    return actual_stem == expected_stem or actual_stem.startswith(expected_stem + " ")


def _is_fallback(answer):
    return _normalise("I don't know based on the provided context.") in _normalise(answer)


def _grounded(answer, documents):
    if _is_fallback(answer):
        return True
    context = _normalise(" ".join(document.page_content for document in documents))
    words = [word for word in _normalise(answer).split() if len(word) > 5]
    return not words or sum(word in context for word in words) / len(words) >= 0.5


def run_benchmark():
    if prompt.qa_chain is None:
        raise RuntimeError(
            "Evaluation requires a Groq API key and at least one indexed document."
        )

    rows = []
    for question, expected_terms, expected_source in BENCHMARK:
        started = perf_counter()
        result = prompt.qa_chain.invoke({"query": question})
        elapsed = perf_counter() - started
        answer = result["result"]
        documents = result.get("source_documents", [])
        sources = [Path(doc.metadata.get("source", "Unknown source")).name for doc in documents]
        relevant = sum(_same_source(source, expected_source) for source in sources)
        normalized_answer = _normalise(answer)
        matched = sum(_normalise(term) in normalized_answer for term in expected_terms)

        rows.append({
            "Question": question,
            "Expected source": expected_source,
            "Correct": bool(expected_terms) and matched / len(expected_terms) >= 0.5,
            "Precision@4": relevant / max(len(sources), 1),
            "Recall@4": int(relevant > 0),
            "Latency (s)": round(elapsed, 3),
            "Grounded": _grounded(answer, documents),
            "Sources": ", ".join(sorted(set(sources))),
            "Answer": answer.replace("\n", " ")[:200],
        })

    fallback_rows = []
    for question in OUT_OF_SCOPE:
        started = perf_counter()
        result = prompt.qa_chain.invoke({"query": question})
        elapsed = perf_counter() - started
        fallback_rows.append({
            "Question": question,
            "Fallback correct": _is_fallback(result["result"]),
            "Latency (s)": round(elapsed, 3),
            "Answer": result["result"].replace("\n", " ")[:200],
        })

    latencies = sorted(row["Latency (s)"] for row in rows + fallback_rows)
    p95_index = max(0, min(len(latencies) - 1, int(len(latencies) * 0.95)))
    count = len(rows)
    summary = {
        "questions": count,
        "out_of_scope_questions": len(fallback_rows),
        "accuracy": sum(row["Correct"] for row in rows) / count,
        "precision_at_4": sum(row["Precision@4"] for row in rows) / count,
        "recall_at_4": sum(row["Recall@4"] for row in rows) / count,
        "median_latency": median(latencies),
        "p95_latency": latencies[p95_index],
        "groundedness": sum(row["Grounded"] for row in rows) / count,
        "fallback_quality": sum(row["Fallback correct"] for row in fallback_rows) / len(fallback_rows),
        "portal_freshness": "N/A - no portal connector configured",
    }

    output_path = Path(__file__).resolve().parent / "evaluation_results.csv"
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    return rows, fallback_rows, summary
