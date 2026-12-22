# Upload indexing test results

Date: 2026-12-21 (local time, UTC+05:30)

## Test environment

- Python: 3.13.1
- pytest: 9.2.0
- langchain: 1.4.6
- langchain-community: 0.4.2
- langchain-classic: 1.0.8
- langchain-core: 1.6.10
- langchain-huggingface: 1.2.3
- langchain-text-splitters: 1.1.3
- faiss-cpu: 1.15.1
- sentence-transformers: 6.1.0
- transformers: 5.19.0
- torch: 2.14.1
- huggingface-hub: 1.33.0
- pypdf: 6.10.2
- docx2txt: 0.9
- unstructured: 0.27.27
- openpyxl: 3.1.5
- xlrd: 2.0.2
- msoffcrypto-tool: 6.1.2
- click: 8.5.0
- typer: 0.25.1
- Embedding model: `all-MiniLM-L6-v2` (loaded from the local Hugging Face cache; Hugging Face offline mode enabled in these tests)

The tests generate small, non-confidential PDF, DOCX, and XLSX fixtures under pytest temporary directories. The upload integration tests use the real document loaders, `RecursiveCharacterTextSplitter`, embedding model, and FAISS. They do not invoke an LLM or the portal connector. Other unit tests in the full suite use mocked LLM, portal responses, and targeted fakes for isolated error-handling cases. No live portal requests were made.

## Integration results

| Case | Files | Chunks | Vectors | Retrieved expected text |
|---|---:|---:|---:|---:|
| PDF only | 1 | 1 | 1 | 1/1 |
| DOCX only | 1 | 1 | 1 | 1/1 |
| Excel only | 1 | 1 | 1 | 1/1 |
| Mixed PDF, DOCX, Excel | 3 | 3 | 3 | 3/3 |
| No files | 0 | 0 | 0 | 0/0 (no retriever created) |

Final focused command:

```text
python -m pytest -q -s tests/test_upload_integration.py
```

Final focused output:

```text
case=pdf-only files=1 chunks=1 vectors=1 retrieval_hits=1/1
.case=docx-only files=1 chunks=1 vectors=1 retrieval_hits=1/1
.case=excel-only files=1 chunks=1 vectors=1 retrieval_hits=1/1
.case=mixed-uploads files=3 chunks=3 vectors=3 retrieval_hits=3/3
.case=no-files files=0 chunks=0 vectors=0 retrieval_hits=0/0
.
============================== warnings summary ===============================
embedder.py:6
  C:\Users\HP\OneDrive\Desktop\RP\AI-chatbot\embedder.py:6: DeprecationWarning: `langchain-community` is being sunset and is no longer actively maintained. See https://github.com/langchain-ai/langchain-community/issues/674 for details and migration guidance toward standalone integration packages.
    from langchain_community.document_loaders import (

tests/test_upload_integration.py::test_real_upload_loaders_embed_and_retrieve_each_sample[excel-only]
  C:\Users\HP\AppData\Local\Programs\Python\Python313\Lib\site-packages\typer\__init__.py:24: DeprecationWarning: 'click.utils.get_binary_stream' is deprecated and will be removed in Click 9.0.
    from click.utils import get_binary_stream as get_binary_stream

tests/test_upload_integration.py::test_real_upload_loaders_embed_and_retrieve_each_sample[excel-only]
  C:\Users\HP\AppData\Local\Programs\Python\Python313\Lib\site-packages\typer\__init__.py:25: DeprecationWarning: 'click.utils.get_text_stream' is deprecated and will be removed in Click 9.0.
    from click.utils import get_text_stream as get_text_stream

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
5 passed, 3 warnings in 20.04s
```

Final full-suite command:

```text
python -m pytest -q
```

Final full-suite output:

```text
...............................                                          [100%]
============================== warnings summary ===============================
embedder.py:6
  C:\Users\HP\OneDrive\Desktop\RP\AI-chatbot\embedder.py:6: DeprecationWarning: `langchain-community` is being sunset and is no longer actively maintained. See https://github.com/langchain-ai/langchain-community/issues/674 for details and migration guidance toward standalone integration packages.
    from langchain_community.document_loaders import (

tests/test_upload_integration.py::test_real_upload_loaders_embed_and_retrieve_each_sample[excel-only]
  C:\Users\HP\AppData\Local\Programs\Python\Python313\Lib\site-packages\typer\__init__.py:24: DeprecationWarning: 'click.utils.get_binary_stream' is deprecated and will be removed in Click 9.0.
    from click.utils import get_binary_stream as get_binary_stream

tests/test_upload_integration.py::test_real_upload_loaders_embed_and_retrieve_each_sample[excel-only]
  C:\Users\HP\AppData\Local\Programs\Python\Python313\Lib\site-packages\typer\__init__.py:25: DeprecationWarning: 'click.utils.get_text_stream' is deprecated and will be removed in Click 9.0.
    from click.utils import get_text_stream as get_text_stream

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
31 passed, 3 warnings in 22.43s
```

The LangChain warning names `langchain-community` as being sunset and no longer actively maintained. The two other warnings are Typer imports of Click's `get_binary_stream` and `get_text_stream`, both deprecated for removal in Click 9.0. `python -m py_compile` also succeeded for the application and test modules.

## Failed attempt and resolution

The first focused run was executed before installing a runtime dependency already listed in `requirements.txt`:

```text
python -m pytest -q -s tests/test_upload_integration.py
```

Observed result: **2 failed, 3 passed, 1 warning in 35.71s**. PDF-only and DOCX-only passed; Excel-only returned no retriever, and the mixed case reported zero Excel chunks. The two failed assertions were `assert retriever is not None` in the Excel-only case and `assert report[source_key]["chunks"] > 0` for Excel in the mixed case. A focused diagnostic run identified the cause:

```text
python -m pytest -q -s tests/test_upload_integration.py -k excel-only
```

```text
case=excel-only report={'excel/sample.xlsx': {'chunks': 0, 'vectors': 0, 'error': "ModuleNotFoundError: No module named 'msoffcrypto'", 'action': 'indexed'}}
1 failed, 4 deselected, 1 warning in 4.85s
```

Installed the declared missing dependency with `python -m pip install msoffcrypto-tool` (version 6.1.2). The focused integration run and full suite then passed as recorded above. No test failures were omitted from this report.

## Task 4 evaluator tests (mocked; no real evaluation run)

The evaluator tests use synthetic documents, a mocked retriever, mocked answer generation, and temporary directories. They verify evidence-text matching rather than chunk IDs, all three chunk configurations, output files, blank human-review columns, error continuation, route capture, active-index isolation, separate input/output directories, the header-only CSV template, and rate-limit retry accounting. No Groq calls, portal requests, or user evaluation documents/questions were used.

The first focused run exposed an incorrect expectation in the newly added retry test. Its mock supplied a fixed `Retry-After: 2` response header on every retry, so the implementation correctly waited 2 seconds three times rather than using exponential waits totaling 14 seconds:

```text
python -m pytest -q tests/test_evaluate.py
```

```text
..F..                                                                    [100%]
=================================== FAILURES ===================================
__ test_exhausted_rate_limit_retries_are_reported_and_excluded_from_latency ___
E       assert 6.0 == 14.0
1 failed, 4 passed, 1 warning in 2.94s
```

The test fixture was corrected to omit the server-provided retry header for the exponential-backoff case. A separate case also verifies that metric notes do not count as query failures and invalid input rows do not contribute a latency value. The final focused and full-suite results are:

```text
python -m pytest -q tests/test_evaluate.py
```

```text
.......                                                                  [100%]
=============================== warnings summary ===============================
embedder.py:6
  DeprecationWarning: `langchain-community` is being sunset and is no longer actively maintained.
7 passed, 1 warning in 2.48s
```

```text
python -m pytest -q
```

```text
......................................                                   [100%]
=============================== warnings summary ===============================
embedder.py:6
  DeprecationWarning: `langchain-community` is being sunset and is no longer actively maintained.

tests/test_upload_integration.py::test_real_upload_loaders_embed_and_retrieve_each_sample[excel-only]
  DeprecationWarning: Click get_binary_stream is deprecated and will be removed in Click 9.0.
  DeprecationWarning: Click get_text_stream is deprecated and will be removed in Click 9.0.
38 passed, 3 warnings in 40.57s
```

The final full-suite command also ran:

```text
python -m py_compile app.py embedder.py graph_store.py prompt.py evaluate.py tests\test_evaluate.py tests\test_upload_integration.py
```

It completed successfully with no output. These are unit/integration test results only; the evaluator has not been run against `questions.csv` or any real evaluation documents. Phase 5 validation is recorded below.

## Phase 5 routing evaluation tests (mocked; no real evaluation run)

The Phase 5 tests use mocked routing inputs, retrievers, and answer generation. They verify shared keyword route selection, accuracy against expected routes, per-category question/failure counts, `N/A` for empty categories, portal and combined-row exclusion from answer/retrieval metrics, and that portal-only rows make no model or retriever call. No portal requests, Groq calls, or actual evaluation documents/questions were used.

The first targeted run found a bug in the portal gate: checking for the `"portal"` key rather than its boolean value marked every route as portal-dependent. The resulting focused output was:

```text
python -m pytest -q tests/test_evaluate.py tests/test_routing.py
```

```text
.....F.......                                                            [100%]
FAILED tests/test_evaluate.py::test_mocked_evaluation_writes_all_configs_and_reports_failed_queries
1 failed, 12 passed, 1 warning in 2.89s
```

The gate was corrected to read the selected portal boolean. Final targeted and full-suite results:

```text
python -m pytest -q tests/test_evaluate.py tests/test_routing.py
```

```text
..............                                                           [100%]
=============================== warnings summary ===============================
embedder.py:6
  DeprecationWarning: `langchain-community` is being sunset and is no longer actively maintained.
14 passed, 1 warning in 4.90s
```

```text
python -m pytest -q
```

```text
.............................................                            [100%]
=============================== warnings summary ===============================
embedder.py:6
  DeprecationWarning: `langchain-community` is being sunset and is no longer actively maintained.

tests/test_upload_integration.py::test_real_upload_loaders_embed_and_retrieve_each_sample[excel-only]
  DeprecationWarning: Click get_binary_stream is deprecated and will be removed in Click 9.0.
  DeprecationWarning: Click get_text_stream is deprecated and will be removed in Click 9.0.
45 passed, 3 warnings in 22.42s
```

The final full-suite command also ran:

```text
python -m py_compile app.py embedder.py graph_store.py prompt.py routing.py evaluate.py tests\test_evaluate.py tests\test_routing.py tests\test_upload_integration.py
```

It completed successfully with no output. These results are mocked/unit/integration tests only. No real evaluation was run, and the mock fixtures/results are not benchmark results.

## Shared temporary-graph evaluator validation (mocked; no real evaluation run)

The evaluator refactor now builds a temporary graph from evaluation documents and sends each question through the shared app route/evidence/answer core. The new fixtures cover graph-only and combined document+graph questions, exact entity matching, graph fact provenance in the saved `graph_evidence.csv`, portal-dependent exclusions, and preserving the active graph file. The graph extraction and answer LLM calls are mocked. No real Groq evaluation, portal fetch, or access to `questions.csv` as a benchmark was performed.

### Failed attempts and fixes

The first focused invocation used the `pytest` executable:

```text
pytest tests\test_evaluate.py tests\test_knowledge_graph.py tests\test_router.py -q
```

Collection failed because the project modules were not importable from that launcher invocation:

```text
ModuleNotFoundError: No module named 'embedder'
ModuleNotFoundError: No module named 'graph_store'
2 errors during collection
```

Using `python -m pytest` resolved test-module import. Its first run then exposed that exhausted rate-limit retries were not added to the evaluator's retry metrics:

```text
python -m pytest -q tests\test_evaluate.py tests\test_knowledge_graph.py tests\test_router.py
```

```text
__ test_exhausted_rate_limit_retries_are_reported_and_excluded_from_latency ___
E       assert 0 == 3
1 failed, 21 passed, 1 warning in 3.84s
```

`_RetryingLLM` now records retry count and wait time from `RateLimitRetriesExceeded` before re-raising. The focused rerun passed:

```text
python -m pytest -q tests\test_evaluate.py tests\test_knowledge_graph.py tests\test_router.py
```

```text
......................                                                   [100%]
============================== warnings summary ===============================
embedder.py:6
  DeprecationWarning: `langchain-community` is being sunset and is no longer actively maintained. See https://github.com/langchain-ai/langchain-community/issues/674 for details and migration guidance toward standalone integration packages.
22 passed, 1 warning in 6.39s
```

Final full-suite command and actual result:

```text
python -m pytest -q
```

```text
..............................................                           [100%]
============================== warnings summary ===============================
embedder.py:6
  DeprecationWarning: `langchain-community` is being sunset and is no longer actively maintained. See https://github.com/langchain-ai/langchain-community/issues/674 for details and migration guidance toward standalone integration packages.

tests/test_upload_integration.py::test_real_upload_loaders_embed_and_retrieve_each_sample[excel-only]
  DeprecationWarning: 'click.utils.get_binary_stream' is deprecated and will be removed in Click 9.0.
  DeprecationWarning: 'click.utils.get_text_stream' is deprecated and will be removed in Click 9.0.

46 passed, 3 warnings in 60.69s
```

Compilation command:

```text
python -m py_compile app.py chat_core.py embedder.py evaluate.py graph_store.py prompt.py routing.py tests\test_evaluate.py tests\test_knowledge_graph.py tests\test_router.py
```

It completed successfully with no output. This validates code and mocks only; the real evaluator has not been run.
