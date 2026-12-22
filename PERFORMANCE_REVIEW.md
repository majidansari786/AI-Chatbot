# Xavier AI — Performance & Optimization Review

**Scope:** Source-level review only. No code was changed. Tests: 46 passed, `py_compile` clean (see `TEST_RESULTS.md`).

## 1. How a request flows (entry points and hot paths)

- `app.py` — Streamlit UI. On every run: `initialize_knowledge_graph()` (`prompt.py:137`), which fingerprints every source file and may rebuild the FAISS index and re-extract the knowledge graph. On every chat turn: query rewrite (optional Groq call), routing, retrieval, answer generation, and **two full chat-history saves** (`app.py:240`, `app.py:271`).
- `prompt.py:224-257` `handle_user_query` — per-turn orchestration: history-based query rewrite (`_rewrite_query`, `prompt.py:192-221`), route selection (`select_route`, `routing.py:18-35`), then `run_routed_query` (`chat_core.py:95-203`).
- `chat_core.py:95-203` `run_routed_query` — retrieves documents, traverses the graph (up to 2 hops), optionally the portal index, then builds one big "stuff" context and calls the Groq LLM once (`answer_from_evidence`, `chat_core.py:67-92`).
- `embedder.py:240-380` `get_retriever` — SHA-256 fingerprints every file, compares to `faiss_index/source_manifest.json`, and rebuilds the index (load → split → embed per source → merge → save) when anything changed or on `force_rebuild=True`.
- `graph_store.py:215-342` `synchronize_knowledge_graph` — per changed source: re-chunk, then **one Groq LLM call per chunk** for triple extraction (`_extract_triples`, `graph_store.py:148-175`).
- `portal_fetcher.py:295-483` `sync_portal` — sequential fetches with a fixed 3s gap between requests, robots.txt per origin, separate `portal_faiss_index`.

Sample corpus today: 4 files, `sample.pdf` alone yields 166 chunks/166 vectors (`faiss_index/source_manifest.json`).

---

## 2. Prioritized suggestions

### P0 — Critical (run on every startup/upload/query; latency + cost)

**P0-1. Per-chunk LLM extraction in knowledge-graph sync — `graph_store.py:297`, invoked from `prompt.py:143` and `prompt.py:165`**
Every changed document chunk is sent individually to the Groq model for JSON triple extraction. `sample.pdf` = 166 chunks ⇒ up to 166 LLM round-trips per graph rebuild. This runs on every app start when files changed (`initialize_knowledge_graph`) and again on every upload (`rebuild_knowledge_base` → `synchronize_knowledge_graph(retry_failed=True)`). It is the slowest and most expensive path in the system, and it blocks the UI.
*Why it helps:* Batching chunks per LLM call, caching extracted triples keyed by chunk content hash, or making extraction optional/background would cut both latency and per-run Groq cost dramatically.

**P0-2. Full index rebuild on every file upload — `embedder.py:240-380` via `app.py:172` (`rebuild_knowledge_base` → `get_retriever(force_rebuild=True)`)**
Each upload re-hashes every file (full SHA-256 read), re-loads, re-splits, re-embeds **all** sources, and rebuilds the whole FAISS index from scratch. With sequential multi-file uploads the cost is O(uploads × total corpus).
*Why it helps:* Incremental per-file indexing (add vectors for the new file only, delete vectors for removed files) avoids re-embedding unchanged documents. The manifest already tracks per-source hashes, so the delta logic exists — it just isn't used incrementally.

**P0-3. FAISS index built once per source, then merged — `embedder.py:326-344`**
`FAISS.from_documents` is invoked separately per source, then `merge_from` combines them. N index constructions + N merges instead of a single batched build over all chunks. Embedding is paid once either way, but index build/merge overhead is repeated per source.
*Why it helps:* One `FAISS.from_documents(all_chunks)` build removes redundant index construction and merge steps.

**P0-4. Graph traversal BFS uses `queue.pop(0)` — `graph_store.py:364`**
`pop(0)` on a Python list is O(n), making the traversal O(n²) overall. This runs on every graph-routed query (`chat_core.py:123`).
*Why it helps:* `collections.deque` with `popleft()` makes BFS O(n+v+e). Trivial, zero-risk change with a measurable difference on larger graphs.

**P0-5. Entity matching scans every graph node with a fresh regex per query — `graph_store.py:345-351`**
`match_entities` iterates all nodes and compiles + runs `re.search(rf"(?<!\w){re.escape(name)}(?!\w)", ...)` per node on every query (`chat_core.py:48-49`, `routing.py:22`). O(nodes) per query, no index.
*Why it helps:* Build a lowercase entity-name → node-id lookup once when the graph loads (or on graph change), then match by tokenizing the query. Cuts per-query matching from linear graph scan to near-constant.

**P0-6. Chat history rewritten in full, twice per turn — `app.py:240` and `app.py:271`**
`save_chats()` serializes the entire `st.session_state.chats` dict to `chat_history.json` after the user message and again after the assistant message. Cost grows with total history (file already 18 KB and unbounded).
*Why it helps:* Save once per turn, or append-only/write only the current chat. Keeps turn latency flat as history grows.

**P0-7. Extra Groq round-trip for query rewrite on every turn with history — `prompt.py:192-221`**
`_rewrite_query` calls the LLM whenever history exists, adding ~1-2 s and per-turn cost even for standalone questions.
*Why it helps:* Skip rewriting when there is no history (already done) and when the query is self-contained (e.g. no pronouns/ellipsis), or make it configurable. Each skipped call saves one Groq round-trip.

### P1 — High (scaling and resource efficiency)

**P1-1. No retrieval score threshold or reranker — `embedder.py:174-177,219-235`; context is all retrieved docs stuffed into one LLM call — `chat_core.py:67-92`, `prompt.py:53-62`**
Raw `k=4` L2 similarity with no threshold, no reranking, and all retrieved chunks (plus graph facts) concatenated into the answer prompt. Irrelevant chunks waste LLM tokens and latency; larger chunk sizes compound this. `evaluate.py` shows the team already measures precision@4/recall@4 — a threshold would directly improve those metrics.
*Why it helps:* A distance/score threshold and/or a lightweight reranker reduce context size, cut LLM latency and cost, and improve answer relevance.

**P1-2. Unpinned dependencies — `requirements.txt:1-20`**
No versions are pinned (`langchain-community` is sunset, deprecation warning at `embedder.py:6`; Click/Typer deprecation warnings in tests). Installed versions drift, which is a reproducibility and performance-risk issue (the Excel indexing failure recorded in `TEST_RESULTS.md:103-122` was caused by a missing dependency at runtime).
*Why it helps:* Pinning versions (with `pip freeze` or a lock file) prevents silent regressions and makes `pip install` deterministic and faster (no resolver churn).

**P1-3. Source fingerprinting re-reads every file on every `get_retriever()` call — `embedder.py:154-165,245-247`**
SHA-256 of full file contents runs on every app start and every upload, even when nothing changed. Cost scales with total corpus size.
*Why it helps:* Cache fingerprints and only re-hash files whose size/mtime changed (or rely on the manifest more aggressively). Quick I/O win on larger corpora.

**P1-4. `evaluate.py` rebuilds a temp FAISS index 3× — `evaluate.py:690-718`, `CHUNK_CONFIGS = ((500,50),(1000,100),(1500,200))`**
All evaluation documents are re-embedded for each of the three chunk configurations, sequentially. The temporary graph is sensibly built once (`evaluate.py:654-659`), but the three index builds repeat embedding.
*Why it helps:* Run the three configs in parallel (they are independent), or cache embeddings keyed by chunk text so only new/different chunks are embedded.

**P1-5. Unbounded "stuff" context has no length cap — `chat_core.py:86-89`**
All retrieved documents + graph facts are joined into one prompt with no token/character truncation. As corpus and chunks grow, context-window overflow and linearly growing LLM latency become risks.
*Why it helps:* Cap total context length (truncate least-relevant chunks first) to bound answer-generation latency.

### P2 — Medium

**P2-1. Redundant edge lookups in graph traversal — `graph_store.py:367-373`**
`graph.get_edge_data` is called twice per neighbor (both directions) inside nested loops.
*Why it helps:* Minor constant-factor reduction in traversal cost; pairs with P0-4/P0-5.

**P2-2. Portal index rebuilt synchronously on first portal query — `embedder.py:224-237`**
First portal request embeds all cached pages inline, adding latency to that query.
*Why it helps:* Build the portal index after a portal sync completes (already triggered in `sync_portal` when changed) so queries never pay the build cost.

**P2-3. `ChatOpenAI` client created per answer call — `chat_core.py:81`, `prompt.py:54`**
`llm_factory()` instantiates a new client for every answer. Client creation is cheap but not pooled; with retries this repeats.
*Why it helps:* Reuse a single client instance (already done for embeddings via `lru_cache` in `embedder.py:28-30`).

**P2-4. Portal fetching strictly sequential with fixed 3s waits — `portal_fetcher.py:28,144-169`**
17 configured URLs → minimum ~51 s of wall-clock waits, one request at a time, even across unrelated origins whose `robots.txt` could be fetched once and reused (`portal_fetcher.py:179-201` already caches per origin).
*Why it helps:* Per-origin request spacing with cross-origin parallelization cuts total sync time while remaining polite per origin.

---

## 3. Quick wins that can be verified without changing code (or with trivial changes)

| # | Suggestion | Location | Verification basis |
|---|------------|----------|-------------------|
| Q1 | Pin dependency versions in `requirements.txt` | `requirements.txt:1-20` | `TEST_RESULTS.md:103-122` documents a runtime failure (`msoffcrypto` missing) that version pinning would prevent; langchain-community sunset warning at `embedder.py:6` |
| Q2 | Replace `queue.pop(0)` with `collections.deque.popleft()` in `traverse_graph` | `graph_store.py:364` | Algorithmic: O(n)→O(1) dequeue; graph size currently small but this is the traversal hot path |
| Q3 | Index entity names for matching instead of per-node regex scan | `graph_store.py:345-351` | Algorithmic: O(nodes)→O(1) lookup per query token; safe because `_entity_id` already normalizes names |
| Q4 | Save chat history once per turn instead of twice | `app.py:240`, `app.py:271` | Two `save_chats()` calls per turn are redundant; each writes full history |
| Q5 | Skip query rewrite for standalone queries / no history | `prompt.py:192-221` | History-empty path already returns early (`prompt.py:193-194`); extending the condition avoids an unnecessary Groq round-trip |
| Q6 | Build one FAISS index from all chunks instead of per-source + merge | `embedder.py:326-344` | `FAISS.from_documents` supports a full document list; removes N-1 merge operations |
| Q7 | Run the three `evaluate.py` chunk configs in parallel | `evaluate.py:690-718` | Configs are independent (separate temp dirs); `run_routed_query` has no shared mutable state between configs |

**Already done well (not issues):**
- Embedding model loaded once via `lru_cache` (`embedder.py:28-30`).
- Per-file upload isolation — one bad file does not block others (`embedder.py:72-79`, `app.py:150-200`).
- SHA-256 manifest avoids unnecessary rebuilds when nothing changed (`embedder.py:252-284`).
- Temporary evaluation index/graph isolated from app data (`evaluate.py:136-163`, `690-718`).
- Rate-limit retry with backoff, wait excluded from latency (`evaluate.py:302-324`, `487-490`).
- Test suite: 46 passed, `py_compile` clean, mocked Graph/portal with no live network calls (`TEST_RESULTS.md`).

---

## 4. Recommended order of work

1. P0-4, P0-5, Q2, Q3 (graph/traversal hot paths — small, safe, high repeat frequency)
2. P0-1 (batch/cache graph extraction — largest latency/cost offender)
3. P0-2 / P0-6 (incremental indexing; single history save — upload/turn latency)
4. P1-1 (threshold/reranker — answer quality + LLM cost)
5. P1-2 (pin dependencies — reproducibility; prevents the Excel-class failure already seen)
6. P1-3, P1-4, P2 items as corpus grows
