from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from xml.sax.saxutils import escape

import openpyxl
import pytest

import embedder


CONTENT = {
    "pdf": "Quartz meadow manual describes calm blue lanterns.",
    "docx": "Copper orchard guide recommends gentle sunrise walks.",
    "excel": "Velvet otter notes list orange kites for autumn.",
}

CASES = [
    ("pdf-only", ["pdf"]),
    ("docx-only", ["docx"]),
    ("excel-only", ["excel"]),
    ("mixed-uploads", ["pdf", "docx", "excel"]),
]


@pytest.fixture
def isolated_document_index(tmp_path, monkeypatch):
    folders = {
        "pdf": tmp_path / "pdf",
        "docx": tmp_path / "docx",
        "excel": tmp_path / "excel",
    }
    for folder in folders.values():
        folder.mkdir()
    index_dir = tmp_path / "faiss_index"
    monkeypatch.setattr(embedder, "BASE_DIR", tmp_path)
    monkeypatch.setattr(embedder, "PDF_DIR", folders["pdf"])
    monkeypatch.setattr(embedder, "DOCX_DIR", folders["docx"])
    monkeypatch.setattr(embedder, "EXCEL_DIR", folders["excel"])
    monkeypatch.setattr(embedder, "FAISS_DIR", index_dir)
    monkeypatch.setattr(
        embedder,
        "INDEX_MANIFEST_FILE",
        index_dir / "source_manifest.json",
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    embedder.get_embeddings.cache_clear()
    yield folders
    embedder.get_embeddings.cache_clear()


def _write_pdf(path, text):
    content = f"BT /F1 14 Tf 50 700 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (
            f"<< /Length {len(content)} >>\nstream\n".encode("ascii")
            + content
            + b"\nendstream"
        ),
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode("ascii"))
        output.extend(body)
        output.extend(b"\nendobj\n")

    xref_offset = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    path.write_bytes(output)


def _write_docx(path, text):
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/'
        'wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>'
        f"{escape(text)}"
        "</w:t></w:r></w:p><w:sectPr/></w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/'
        'content-types"><Default Extension="rels" ContentType="application/'
        'vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" '
        'ContentType="application/xml"/><Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.'
        'wordprocessingml.document.main+xml"/></Types>'
    )
    relationships = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
        'relationships"><Relationship Id="rId1" Type="http://schemas.openxml'
        'formats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/></Relationships>'
    )
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", relationships)
        archive.writestr("word/document.xml", document)


def _write_excel(path, text):
    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    worksheet.title = "Sample"
    worksheet["A1"] = text
    workbook.save(path)


def _write_sample(folder, file_type):
    path = folder / {
        "pdf": "sample.pdf",
        "docx": "sample.docx",
        "excel": "sample.xlsx",
    }[file_type]
    if file_type == "pdf":
        _write_pdf(path, CONTENT[file_type])
    elif file_type == "docx":
        _write_docx(path, CONTENT[file_type])
    else:
        _write_excel(path, CONTENT[file_type])
    return path


@pytest.mark.parametrize(
    ("case_name", "file_types"),
    CASES,
    ids=[case[0] for case in CASES],
)
def test_real_upload_loaders_embed_and_retrieve_each_sample(
    isolated_document_index, case_name, file_types, capsys
):
    paths = {
        file_type: _write_sample(isolated_document_index[file_type], file_type)
        for file_type in file_types
    }

    retriever = embedder.get_retriever(force_rebuild=True)
    report = embedder.get_index_report()
    print(f"case={case_name} report={report}")

    assert retriever is not None
    total_chunks = sum(
        report[f"{file_type}/{path.name}"]["chunks"]
        for file_type, path in paths.items()
    )
    total_vectors = sum(
        report[f"{file_type}/{path.name}"]["vectors"]
        for file_type, path in paths.items()
    )
    retrieval_hits = 0
    for file_type in file_types:
        source_key = f"{file_type}/{paths[file_type].name}"
        assert report[source_key]["chunks"] > 0
        assert report[source_key]["vectors"] == report[source_key]["chunks"]
        results = retriever.invoke(CONTENT[file_type])
        assert any(CONTENT[file_type] in document.page_content for document in results)
        retrieval_hits += 1

    capsys.readouterr()
    print(
        f"case={case_name} files={len(paths)} chunks={total_chunks} "
        f"vectors={total_vectors} retrieval_hits={retrieval_hits}/{len(paths)}"
    )


def test_no_files_produces_no_index_or_retrievable_content(
    isolated_document_index, capsys
):
    retriever = embedder.get_retriever(force_rebuild=True)
    report = embedder.get_index_report()

    assert retriever is None
    assert report == {}
    assert not (embedder.FAISS_DIR / "index.faiss").exists()
    capsys.readouterr()
    print("case=no-files files=0 chunks=0 vectors=0 retrieval_hits=0/0")
