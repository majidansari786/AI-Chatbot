import hashlib
import json
from functools import lru_cache
from pathlib import Path

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    UnstructuredExcelLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "pdf"
DOCX_DIR = BASE_DIR / "docx"
EXCEL_DIR = BASE_DIR / "excel"
PORTAL_CACHE_DIR = BASE_DIR / "portal_cache"
PORTAL_FAISS_DIR = BASE_DIR / "portal_faiss_index"
FAISS_DIR = BASE_DIR / "faiss_index"
INDEX_MANIFEST_FILE = FAISS_DIR / "source_manifest.json"
last_index_report = {}
last_index_error = None


@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def _document_paths():
    paths = []
    for folder, patterns in (
        (PDF_DIR, ("*.pdf",)),
        (DOCX_DIR, ("*.docx",)),
        (EXCEL_DIR, ("*.xlsx", "*.xls")),
    ):
        for pattern in patterns:
            paths.extend(path for path in folder.glob(pattern) if path.is_file())
    return sorted(paths)


def _source_name(path):
    return Path(path).resolve().relative_to(BASE_DIR.resolve()).as_posix()


def _load_source_documents(path):
    suffix = path.suffix.casefold()
    if suffix == ".pdf":
        documents = PyPDFLoader(str(path)).load()
    elif suffix == ".docx":
        documents = Docx2txtLoader(str(path)).load()
    elif suffix in {".xlsx", ".xls"}:
        documents = UnstructuredExcelLoader(str(path)).load()
    else:
        raise ValueError(f"Unsupported document type: {path.name}")

    source_name = _source_name(path)
    for document in documents:
        if not isinstance(document.page_content, str) or not document.page_content.strip():
            raise ValueError("The file contains no indexable text.")
        document.metadata = {
            **document.metadata,
            "source": str(path),
            "source_file": source_name,
        }
    return documents


def _load_documents():
    documents = []
    for path in _document_paths():
        try:
            documents.extend(_load_source_documents(path))
        except Exception as exc:
            print(f"[Document loader] file={_source_name(path)} error={exc}")
    return documents


def get_index_report():
    return {name: dict(result) for name, result in last_index_report.items()}


def get_index_error():
    return last_index_error


def _read_index_manifest():
    if not INDEX_MANIFEST_FILE.is_file():
        return None
    try:
        payload = json.loads(INDEX_MANIFEST_FILE.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if (
        not isinstance(payload, dict)
        or not isinstance(payload.get("sources"), list)
        or not all(isinstance(source, str) for source in payload["sources"])
        or not isinstance(payload.get("hashes"), dict)
        or not all(
            isinstance(source, str) and isinstance(digest, str)
            for source, digest in payload["hashes"].items()
        )
        or not isinstance(payload.get("files"), dict)
    ):
        return None
    for source, result in payload["files"].items():
        if (
            not isinstance(source, str)
            or not isinstance(result, dict)
            or not isinstance(result.get("chunks"), int)
            or not isinstance(result.get("vectors"), int)
            or not isinstance(result.get("error", ""), str)
        ):
            return None
    return payload


def _write_index_manifest(sources, hashes, files):
    INDEX_MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = INDEX_MANIFEST_FILE.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(
            {
                "sources": sources,
                "hashes": hashes,
                "files": files,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    temporary_path.replace(INDEX_MANIFEST_FILE)


def _persist_index_manifest(sources, hashes, files):
    global last_index_error
    try:
        _write_index_manifest(sources, hashes, files)
    except OSError as exc:
        last_index_error = f"Could not save the source manifest: {exc}"
        for item in files.values():
            item["error"] = "; ".join(
                value for value in (item["error"], last_index_error) if value
            )
        return False
    last_index_error = None
    return True


def _source_fingerprints(paths):
    hashes = {}
    errors = {}
    for path in paths:
        source_name = _source_name(path)
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            errors[source_name] = f"{type(exc).__name__}: {exc}"
        else:
            hashes[source_name] = digest
    return hashes, errors


def _remove_saved_index():
    for path in (FAISS_DIR / "index.faiss", FAISS_DIR / "index.pkl"):
        if path.is_file():
            path.unlink()


def _retriever(vectorstore):
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )


def _load_portal_documents():
    documents = []
    for path in sorted(PORTAL_CACHE_DIR.glob("*.json")):
        page = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(page.get("url"), str) or not isinstance(page.get("text"), str):
            raise ValueError(f"Invalid cached portal page: {path.name}")
        documents.append(Document(
            page_content=page["text"],
            metadata={
                "source": page["url"],
                "fetched_at": page.get("fetched_at", ""),
                "source_type": "portal",
            },
        ))
    return documents


def rebuild_portal_index():
    documents = _load_portal_documents()
    index_file = PORTAL_FAISS_DIR / "index.faiss"
    metadata_file = PORTAL_FAISS_DIR / "index.pkl"
    if not documents:
        for path in (index_file, metadata_file):
            if path.is_file():
                path.unlink()
        return None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("The cached portal pages did not contain indexable text.")
    vectorstore = FAISS.from_documents(chunks, get_embeddings())
    PORTAL_FAISS_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(PORTAL_FAISS_DIR))
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )


def get_portal_retriever():
    index_file = PORTAL_FAISS_DIR / "index.faiss"
    metadata_file = PORTAL_FAISS_DIR / "index.pkl"
    if index_file.is_file() and metadata_file.is_file():
        vectorstore = FAISS.load_local(
            str(PORTAL_FAISS_DIR),
            get_embeddings(),
            allow_dangerous_deserialization=True,
        )
        return vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4},
        )
    return rebuild_portal_index()


def get_retriever(force_rebuild=False):
    global last_index_report, last_index_error
    last_index_report = {}
    last_index_error = None

    paths = _document_paths()
    sources = sorted(_source_name(path) for path in paths)
    hashes, hash_errors = _source_fingerprints(paths)
    previous = _read_index_manifest()
    index_file = FAISS_DIR / "index.faiss"
    metadata_file = FAISS_DIR / "index.pkl"
    has_index = index_file.is_file() and metadata_file.is_file()
    unchanged = (
        not force_rebuild
        and not hash_errors
        and previous is not None
        and previous.get("sources") == sources
        and previous.get("hashes") == hashes
    )

    if unchanged:
        saved_files = previous.get("files", {})
        last_index_report = {
            source: {
                "chunks": saved_files.get(source, {}).get("chunks", 0),
                "vectors": saved_files.get(source, {}).get("vectors", 0),
                "error": saved_files.get(source, {}).get("error", ""),
                "action": "unchanged",
            }
            for source in sources
        }
        if has_index:
            try:
                vectorstore = FAISS.load_local(
                    str(FAISS_DIR),
                    get_embeddings(),
                    allow_dangerous_deserialization=True,
                )
            except Exception as exc:
                last_index_error = f"Could not load the saved document index: {exc}"
                print(f"[FAISS] {last_index_error}; rebuilding.")
            else:
                return _retriever(vectorstore)
        elif not any(item["vectors"] for item in last_index_report.values()):
            return None

    old_sources = set(previous.get("sources", [])) if previous else set()
    for source in sorted(old_sources - set(sources)):
        last_index_report[source] = {
            "chunks": 0,
            "vectors": 0,
            "error": "",
            "action": "deleted",
        }

    report = {
        source: {
            "chunks": 0,
            "vectors": 0,
            "error": hash_errors.get(source, ""),
            "action": "indexed",
        }
        for source in sources
    }
    chunks_by_source = {}
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
    )
    for path in paths:
        source = _source_name(path)
        if source in hash_errors:
            continue
        try:
            documents = _load_source_documents(path)
            chunks = splitter.split_documents(documents)
            if not chunks:
                raise ValueError("The file contains no indexable text.")
        except Exception as exc:
            report[source]["error"] = f"{type(exc).__name__}: {exc}"
            continue
        report[source]["chunks"] = len(chunks)
        chunks_by_source[source] = chunks

    vectorstore = None
    expected_vectors = 0
    for source, chunks in chunks_by_source.items():
        try:
            source_vectorstore = FAISS.from_documents(chunks, get_embeddings())
            source_vectors = getattr(
                getattr(source_vectorstore, "index", None),
                "ntotal",
                len(chunks),
            )
            if source_vectors != len(chunks):
                raise ValueError(
                    f"FAISS created {source_vectors} vectors for "
                    f"{len(chunks)} chunks."
                )
            if vectorstore is None:
                vectorstore = source_vectorstore
            else:
                vectorstore.merge_from(source_vectorstore)
            report[source]["vectors"] = source_vectors
            expected_vectors += source_vectors
        except Exception as exc:
            report[source]["error"] = f"{type(exc).__name__}: {exc}"

    if vectorstore is None:
        _remove_saved_index()
        last_index_report = {**last_index_report, **report}
        _persist_index_manifest(sources, hashes, report)
        return None

    try:
        vector_count = getattr(
            getattr(vectorstore, "index", None),
            "ntotal",
            expected_vectors,
        )
        if vector_count != expected_vectors:
            raise ValueError(
                f"FAISS retained {vector_count} vectors for "
                f"{expected_vectors} source vectors."
            )
        FAISS_DIR.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(FAISS_DIR))
    except Exception as exc:
        last_index_error = f"Could not build the document index: {exc}"
        for item in report.values():
            if item["chunks"]:
                item["error"] = last_index_error
                item["vectors"] = 0
        last_index_report = {**last_index_report, **report}
        print(f"[FAISS] {last_index_error}")
        return None

    _persist_index_manifest(sources, hashes, report)
    last_index_report = {**last_index_report, **report}
    print(f"[FAISS] Indexed {sum(item['chunks'] for item in report.values())} chunks into {vector_count} vectors.")
    return _retriever(vectorstore)
