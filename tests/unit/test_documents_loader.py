from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import docx
import pytest
from pypdf import PdfWriter

from packs.documents.loader import (
    DocumentChunk,
    LoadedDocument,
    LoadedPage,
    chunk_document,
    load_documents_from_folder,
)


def _create_docx(path: Path, paragraphs: list[str], table_rows: list[list[str]] | None = None) -> None:
    document = docx.Document()
    for text in paragraphs:
        document.add_paragraph(text)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, cell_val in enumerate(row):
                table.cell(r_idx, c_idx).text = cell_val
    document.save(str(path))


def _create_blank_pdf(path: Path, num_pages: int = 2) -> None:
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=200, height=200)
    with path.open("wb") as fh:
        writer.write(fh)


def test_load_txt_md_csv_documents(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("Project kickoff notes.\nAction items follow.", encoding="utf-8")
    sub = tmp_path / "guides"
    sub.mkdir()
    (sub / "architecture.md").write_text(
        "# Architecture\nService uses Neo4j and Pinecone.\n\n## Ingestion\nLoads files cleanly.",
        encoding="utf-8",
    )
    (sub / "metrics.csv").write_text("service,latency_ms\napi,42\nworker,18\n", encoding="utf-8")

    docs, skipped = load_documents_from_folder(tmp_path)

    assert skipped == 0
    assert [d.rel_path for d in docs] == [
        "guides/architecture.md",
        "guides/metrics.csv",
        "notes.txt",
    ]
    by_path = {d.rel_path: d for d in docs}

    assert by_path["notes.txt"].doc_id == "doc:notes.txt"
    assert by_path["notes.txt"].extension == ".txt"
    assert len(by_path["notes.txt"].pages) == 1
    assert by_path["notes.txt"].pages[0].page_number is None
    assert "Project kickoff notes." in by_path["notes.txt"].text

    assert by_path["guides/architecture.md"].extension == ".md"
    assert "Neo4j and Pinecone" in by_path["guides/architecture.md"].text

    assert by_path["guides/metrics.csv"].extension == ".csv"
    assert "api,42" in by_path["guides/metrics.csv"].text


def test_load_docx_document_paragraphs_and_table(tmp_path: Path) -> None:
    docx_path = tmp_path / "roadmap.docx"
    _create_docx(
        docx_path,
        paragraphs=["Q4 Roadmap", "Deliver dynamic documents ingestion pack."],
        table_rows=[["Milestone", "Owner"], ["Step 3A", "Platform Team"]],
    )

    docs, skipped = load_documents_from_folder(tmp_path)

    assert skipped == 0
    assert len(docs) == 1
    doc = docs[0]
    assert doc.rel_path == "roadmap.docx"
    assert doc.extension == ".docx"
    assert len(doc.pages) == 1
    assert doc.pages[0].page_number is None
    assert "Q4 Roadmap" in doc.text
    assert "Deliver dynamic documents ingestion pack." in doc.text
    assert "Step 3A | Platform Team" in doc.text


def test_load_pdf_page_by_page_with_mocked_reader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "reports" / "annual.pdf"
    pdf_path.parent.mkdir(parents=True)
    _create_blank_pdf(pdf_path, num_pages=3)

    class _FakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    def _fake_pdf_reader(file_path: str) -> SimpleNamespace:
        assert file_path.endswith("annual.pdf")
        return SimpleNamespace(
            pages=[
                _FakePage("Executive summary for FY26."),
                _FakePage("   "),  # blank page should be omitted while preserving page numbers
                _FakePage("Appendix: key financial metrics."),
            ]
        )

    monkeypatch.setattr("packs.documents.loader.PdfReader", _fake_pdf_reader)

    docs, skipped = load_documents_from_folder(tmp_path)

    assert skipped == 0
    assert len(docs) == 1
    doc = docs[0]
    assert doc.rel_path == "reports/annual.pdf"
    assert doc.extension == ".pdf"
    assert [(p.page_number, p.text) for p in doc.pages] == [
        (1, "Executive summary for FY26."),
        (3, "Appendix: key financial metrics."),
    ]


def test_skips_hidden_empty_unsupported_and_unreadable_files(tmp_path: Path) -> None:
    # Valid file
    (tmp_path / "valid.txt").write_text("Valid content.", encoding="utf-8")

    # Hidden file at root
    (tmp_path / ".secret.txt").write_text("Hidden root file", encoding="utf-8")

    # File inside hidden directory
    hidden_dir = tmp_path / ".hidden_dir"
    hidden_dir.mkdir()
    (hidden_dir / "inside.md").write_text("# Hidden dir file", encoding="utf-8")

    # Empty 0-byte file and whitespace-only file
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    (tmp_path / "whitespace.md").write_text("   \n\t  ", encoding="utf-8")

    # Unsupported extension
    (tmp_path / "archive.bin").write_bytes(b"\x00\x01\x02\x03")

    # Unreadable/corrupt PDF
    (tmp_path / "corrupt.pdf").write_bytes(b"not a valid pdf header")

    docs, skipped = load_documents_from_folder(tmp_path)

    assert [d.rel_path for d in docs] == ["valid.txt"]
    assert skipped == 6


def test_chunk_document_deterministic_ids_and_prefixes() -> None:
    pdf_doc = LoadedDocument(
        doc_id="doc:reports/q4.pdf",
        rel_path="reports/q4.pdf",
        file_name="q4.pdf",
        extension=".pdf",
        pages=[
            LoadedPage(page_number=1, text="Revenue grew 25 percent year over year."),
            LoadedPage(page_number=2, text="Operating margin expanded to 18 percent."),
        ],
    )

    chunks_first = chunk_document(pdf_doc, chunk_size=200, chunk_overlap=20)
    chunks_second = chunk_document(pdf_doc, chunk_size=200, chunk_overlap=20)

    assert len(chunks_first) == 2
    assert all(isinstance(c, DocumentChunk) for c in chunks_first)
    assert [c.chunk_id for c in chunks_first] == [c.chunk_id for c in chunks_second]
    assert [c.text for c in chunks_first] == [c.text for c in chunks_second]
    assert chunks_first[0].chunk_id != chunks_first[1].chunk_id
    assert chunks_first[0].text.startswith("[File: reports/q4.pdf | Page: 1]\n")
    assert chunks_first[1].text.startswith("[File: reports/q4.pdf | Page: 2]\n")
    assert chunks_first[0].text.count("[File:") == 1
    assert chunks_first[1].page_number == 2

    txt_doc = LoadedDocument(
        doc_id="doc:notes/plan.txt",
        rel_path="notes/plan.txt",
        file_name="plan.txt",
        extension=".txt",
        pages=[LoadedPage(page_number=None, text="First sentence. " * 20)],
    )
    txt_chunks_a = chunk_document(txt_doc, chunk_size=120, chunk_overlap=20)
    txt_chunks_b = chunk_document(txt_doc, chunk_size=120, chunk_overlap=20)

    assert len(txt_chunks_a) >= 2
    assert [c.chunk_id for c in txt_chunks_a] == [c.chunk_id for c in txt_chunks_b]
    assert len({c.chunk_id for c in txt_chunks_a}) == len(txt_chunks_a)
    for c in txt_chunks_a:
        assert c.text.startswith("[File: notes/plan.txt]\n")
        assert c.text.count("[File:") == 1
        assert c.page_number is None

    md_doc = LoadedDocument(
        doc_id="doc:docs/guide.md",
        rel_path="docs/guide.md",
        file_name="guide.md",
        extension=".md",
        pages=[
            LoadedPage(
                page_number=None,
                text="# Setup\nInstall requirements.\n\n## Usage\nRun the sync command.",
            )
        ],
    )
    md_chunks = chunk_document(md_doc, chunk_size=200, chunk_overlap=20)
    assert len(md_chunks) == 2
    assert md_chunks[0].text.startswith("[File: docs/guide.md | Section: Setup]\n")
    assert md_chunks[1].text.startswith("[File: docs/guide.md | Section: Usage]\n")
    assert all(c.text.count("[File:") == 1 for c in md_chunks)


def test_load_documents_missing_folder_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_documents_from_folder(tmp_path / "does_not_exist")
