from pathlib import Path
from types import SimpleNamespace

from langchain_core.documents import Document

import embedder


class FakeVectorStore:
    def __init__(self, documents):
        self.documents = list(documents)
        self.index = SimpleNamespace(ntotal=len(self.documents))

    def save_local(self, directory):
        index_dir = Path(directory)
        index_dir.mkdir(parents=True, exist_ok=True)
        (index_dir / "index.faiss").write_bytes(b"fake index")
        (index_dir / "index.pkl").write_bytes(b"fake metadata")

    def merge_from(self, other):
        self.documents.extend(other.documents)
        self.index.ntotal += other.index.ntotal

    def as_retriever(self, **kwargs):
        return self


def _configure_index(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdf"
    docx_dir = tmp_path / "docx"
    excel_dir = tmp_path / "excel"
    for folder in (pdf_dir, docx_dir, excel_dir):
        folder.mkdir()
    monkeypatch.setattr(embedder, "BASE_DIR", tmp_path)
    monkeypatch.setattr(embedder, "PDF_DIR", pdf_dir)
    monkeypatch.setattr(embedder, "DOCX_DIR", docx_dir)
    monkeypatch.setattr(embedder, "EXCEL_DIR", excel_dir)
    monkeypatch.setattr(embedder, "FAISS_DIR", tmp_path / "faiss_index")
    monkeypatch.setattr(
        embedder,
        "INDEX_MANIFEST_FILE",
        tmp_path / "faiss_index" / "source_manifest.json",
    )
    monkeypatch.setattr(embedder, "get_embeddings", lambda: object())
    return pdf_dir, docx_dir, excel_dir


def _install_fake_faiss(monkeypatch, fail_for_source=None):
    created = []

    def from_documents(documents, embeddings):
        if fail_for_source and any(
            document.metadata["source_file"] == fail_for_source
            for document in documents
        ):
            raise ValueError(f"embedding failed for {fail_for_source}")
        vectorstore = FakeVectorStore(documents)
        created.append(vectorstore)
        return vectorstore

    monkeypatch.setattr(embedder.FAISS, "from_documents", from_documents)
    return created


def test_bad_pdf_does_not_block_docx_or_excel_indexing(tmp_path, monkeypatch):
    pdf_dir, docx_dir, excel_dir = _configure_index(tmp_path, monkeypatch)
    (pdf_dir / "bad.pdf").write_bytes(b"broken PDF")
    (docx_dir / "good.docx").write_bytes(b"valid DOCX")
    (excel_dir / "good.xlsx").write_bytes(b"valid Excel")

    class BrokenPdfLoader:
        def __init__(self, path):
            self.path = path

        def load(self):
            raise ValueError("invalid PDF")

    class GoodLoader:
        def __init__(self, path):
            self.path = Path(path)

        def load(self):
            content = self.path.read_bytes().decode()
            if content == "broken":
                raise ValueError("unreadable document")
            return [Document(page_content=content)]

    monkeypatch.setattr(embedder, "PyPDFLoader", BrokenPdfLoader)
    monkeypatch.setattr(embedder, "Docx2txtLoader", GoodLoader)
    monkeypatch.setattr(embedder, "UnstructuredExcelLoader", GoodLoader)
    created = _install_fake_faiss(monkeypatch)

    retriever = embedder.get_retriever(force_rebuild=True)
    report = embedder.get_index_report()

    assert retriever is created[0]
    assert report["pdf/bad.pdf"]["chunks"] == 0
    assert "invalid PDF" in report["pdf/bad.pdf"]["error"]
    assert report["docx/good.docx"]["chunks"] == 1
    assert report["docx/good.docx"]["vectors"] == 1
    assert report["excel/good.xlsx"]["chunks"] == 1
    assert report["excel/good.xlsx"]["vectors"] == 1
    assert {doc.metadata["source_file"] for doc in created[0].documents} == {
        "docx/good.docx",
        "excel/good.xlsx",
    }


def test_embedding_failure_in_one_file_does_not_block_another(
    tmp_path, monkeypatch
):
    _, docx_dir, excel_dir = _configure_index(tmp_path, monkeypatch)
    (docx_dir / "bad.docx").write_bytes(b"bad embedding")
    (excel_dir / "good.xlsx").write_bytes(b"valid Excel")

    class Loader:
        def __init__(self, path):
            self.path = Path(path)

        def load(self):
            return [Document(page_content=self.path.read_bytes().decode())]

    monkeypatch.setattr(embedder, "Docx2txtLoader", Loader)
    monkeypatch.setattr(embedder, "UnstructuredExcelLoader", Loader)
    created = _install_fake_faiss(monkeypatch, "docx/bad.docx")

    retriever = embedder.get_retriever(force_rebuild=True)
    report = embedder.get_index_report()

    assert retriever is created[0]
    assert report["docx/bad.docx"]["vectors"] == 0
    assert "embedding failed" in report["docx/bad.docx"]["error"]
    assert report["excel/good.xlsx"]["vectors"] == 1
    assert [doc.metadata["source_file"] for doc in created[0].documents] == [
        "excel/good.xlsx"
    ]


def test_changed_and_deleted_files_rebuild_without_stale_vectors(
    tmp_path, monkeypatch
):
    pdf_dir, docx_dir, _ = _configure_index(tmp_path, monkeypatch)
    pdf_path = pdf_dir / "handbook.pdf"
    docx_path = docx_dir / "guide.docx"
    pdf_path.write_bytes(b"old PDF content")
    docx_path.write_bytes(b"old DOCX content")

    class Loader:
        def __init__(self, path):
            self.path = Path(path)

        def load(self):
            content = self.path.read_bytes().decode()
            if content == "broken":
                raise ValueError("unreadable document")
            return [Document(page_content=content)]

    monkeypatch.setattr(embedder, "PyPDFLoader", Loader)
    monkeypatch.setattr(embedder, "Docx2txtLoader", Loader)
    monkeypatch.setattr(embedder, "UnstructuredExcelLoader", Loader)
    created = _install_fake_faiss(monkeypatch)

    embedder.get_retriever(force_rebuild=True)
    pdf_path.write_bytes(b"new PDF content")
    docx_path.unlink()
    embedder.get_retriever()
    report = embedder.get_index_report()

    assert len(created) == 3
    assert [doc.page_content for doc in created[2].documents] == [
        "new PDF content"
    ]
    assert report["pdf/handbook.pdf"]["vectors"] == 1
    assert report["docx/guide.docx"]["action"] == "deleted"
    assert (embedder.FAISS_DIR / "source_manifest.json").is_file()

    pdf_path.write_bytes(b"broken")
    assert embedder.get_retriever() is None
    failed_report = embedder.get_index_report()

    assert failed_report["pdf/handbook.pdf"]["vectors"] == 0
    assert "unreadable document" in failed_report["pdf/handbook.pdf"]["error"]
    assert not (embedder.FAISS_DIR / "index.faiss").exists()
