# Xavier AI — Chat with Documents

A Streamlit document Q&A application using Groq, LangChain, Hugging Face sentence embeddings, and a local FAISS index.

## Requirements

- Python 3.10 or later
- A Groq API key
- PDF, DOCX, or Excel documents to index

## Setup on Windows

Open PowerShell in this project folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `GROQ_API_KEY` to your own key. Do not share or commit `.env`.

Add your documents to the matching folders:

- `pdf`
- `docx`
- `excel`

The sidebar has separate PDF, DOCX, and Excel upload controls. Each file is processed independently, so a parsing or extraction error in one file does not prevent other supported files from being indexed.

Start the app:

```powershell
streamlit run app.py
```

The first run downloads the `all-MiniLM-L6-v2` embedding model. This model runs locally after download. The Groq API is used to generate answers.

## Features

- Document-grounded answers with source filenames and page references
- PDF, DOCX, XLSX, and XLS loaders
- Local FAISS vector index
- Local NetworkX knowledge graph with source-file and chunk provenance
- Rule-based routing across document, graph, and optional portal evidence, with source references and an insufficient-evidence fallback
- Chat sessions saved to `chat_history.json`
- Console logging for user questions, responses, and source references
- Optional evaluation benchmark and CSV export

Image uploads are currently not indexed.

The knowledge graph extracts explicit entity relationships from supported document chunks using the configured Groq model. Its JSON store is local and updates when supported source-file contents change. Document chunks are sent to Groq for extraction; if one file fails, its old triples are removed and the error is reported while other files continue to update.

On each app run, source SHA-256 fingerprints are compared with the saved index manifest. Added, changed, and deleted supported files trigger a document-index rebuild and graph synchronization; the rebuilt index excludes stale chunks. Unreadable files are reported and skipped without blocking valid files. Console logs and upload status show each file's chunk, vector, and graph-triple counts and errors.

## Public portal connector

The portal fetcher reads only explicit URLs from `portal_urls.txt`, restricted to `manavrachna.edu.in` and its subdomains. It does not crawl page links or follow redirects. Fetching is opt-in through `PORTAL_FETCH_ENABLED=true` in the local `.env`; keep this disabled until permission to access the site is confirmed. `PORTAL_CONTACT_EMAIL` is required for the crawler User-Agent and should be configured only in the ignored local `.env`.

The connector checks `robots.txt`, applies the configured `.doc`, `.shtml`, and query-string blocks, waits at least three seconds between HTTP requests, and defaults to refreshing once every 24 hours. `PORTAL_REFRESH_INTERVAL_HOURS` can increase the refresh interval but must remain at least 24. HTML and PDF text are supported. Login pages and pages matching student-personal-data patterns are skipped; pages with no extracted text are reported without JavaScript rendering. Changed cached pages rebuild a separate portal FAISS index; they are excluded from the document index and the existing evaluation benchmark. Fetch results, including status and text size, are written to `PORTAL_FETCH.md`. Automated personal-data detection is heuristic and may miss unstructured identifiers.

Routing uses query keywords and exact graph-entity matches, not a learned classifier. Multiple requested sources are combined. Portal routes report unavailable when fetching is disabled or no portal index exists; no general-purpose web search is implemented. Answers show the selected route and retrieved sources, and the assistant is instructed to say when available evidence does not support an answer.

## Evaluation

The sidebar's **Run evaluation** button still invokes the original `evaluation.py` benchmark, which contains fixed questions for the original local PDF corpus. The separate `evaluate.py` workflow is for controlled chunk-configuration comparisons:

1. Put evaluation-only PDF, DOCX, and Excel documents under `evaluation_documents/`.
2. Fill the header-only `questions.csv` template with your own question, expected answer, source file, evidence text, answerable label, and an `expected_route` of `document`, `graph`, `portal`, `combined`, or `unanswerable`.
3. Run `python evaluate.py`.

The evaluator builds an in-memory knowledge graph from the evaluation documents, then rebuilds a temporary FAISS document index for each 500/50, 1000/100, and 1500/200 chunk-size/overlap setting. It does not load or modify the app's active document index or saved graph. Graph extraction uses the graph's fixed 1500/200 chunking and the configured Groq model. Detailed results, including retrieved document chunks, matched graph evidence, answer, route, latency, retries, and errors, go to the ignored `evaluation_runs/` directory. `evaluation_results.csv` records the question-level results; `graph_evidence.csv` separately records each matched triple with source file, chunk ID, and hop count. `evaluation_summary.csv` reports counts, routing accuracy, document precision@4/recall@4, graph evidence counts, median latency, and nearest-rank P95 latency by expected route and chunk configuration, plus an overall row. Empty metric categories show `N/A`. Evaluation documents and results must be in separate directories, isolated from app data and indexes.

Retrieval relevance is a case-insensitive, whitespace-normalized substring match against `evidence_text`, not a chunk ID. Precision@4 divides the relevant retrieved chunks by four; recall@4 divides them by the total evidence-matching chunks in that configuration's evaluation corpus. If evidence text is blank or absent from the corpus, those metrics are left blank with a metric note. Correctness and groundedness are intentionally blank for human review.

The app and evaluator use the same shared routing and evidence-to-answer implementation. Routing accuracy compares the selected route (including exact entity-name matches against the temporary evaluation graph) with `expected_route`; it does not infer the later insufficient-evidence fallback as a route. Evaluation questions are treated as standalone prompts; no prior chat history is supplied. Document precision@4 and recall@4 are computed only from document retrieval. Graph-only rows leave document metrics blank and graph facts are reported separately; combined document+graph questions are evaluated using both evidence sources.

Portal retrieval is disabled in this evaluator. Questions that select portal evidence, or whose expected route is `portal`, are marked `NOT EVALUATED` without an answer or document retrieval. A combined question that selects document+graph evidence is evaluated normally; only a combined question that requires the disabled portal is excluded. No portal requests are made.

The evaluator uses the same Groq model and answer settings as the chatbot (`qwen/qwen3.8-27b`, temperature 0.6, max tokens 2048) and retries rate limits with backoff; the intentional retry wait is recorded separately and excluded from latency. No real evaluation has been run: `questions.csv` remains a header-only template and no evaluation documents have been supplied. Mock-only test results are recorded separately from real evaluation results in `TEST_RESULTS.md`.
