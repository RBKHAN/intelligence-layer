from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import docx
from pydantic import BaseModel, Field
from pypdf import PdfReader

from core.ingestion.chunker import StructureAwareRecursiveChunker
from core.observability import traced

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".docx", ".txt", ".md", ".csv"}
)
_TEXT_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md", ".csv"})


class LoadedPage(BaseModel):
    """Single page (or whole-document body when non-paginated) of a loaded document."""

    text: str
    page_number: int | None = None


class LoadedDocument(BaseModel):
    """Normalized document loaded from a local folder."""

    doc_id: str
    rel_path: str
    file_name: str
    extension: str
    pages: list[LoadedPage] = Field(default_factory=list)
    abs_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text.strip())


class DocumentChunk(BaseModel):
    """Deterministic chunk ready for embedding and vector/graph indexing."""

    chunk_id: str
    doc_id: str
    rel_path: str
    text: str
    chunk_index: int
    page_number: int | None = None
    section: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def make_doc_id(rel_path: str) -> str:
    return f"doc:{rel_path}"


def make_chunk_id(
    rel_path: str,
    chunk_index: int,
    page_number: int | None = None,
) -> str:
    """Return a deterministic, ASCII-safe chunk ID stable across repeated runs."""
    path_hash = hashlib.sha256(rel_path.encode("utf-8")).hexdigest()[:16]
    if page_number is not None:
        return f"doc:{path_hash}:p{page_number}:c{chunk_index}"
    return f"doc:{path_hash}:c{chunk_index}"


def _build_chunk_header(
    rel_path: str,
    page_number: int | None,
    section: str | None,
) -> str:
    parts = [f"File: {rel_path}"]
    if page_number is not None:
        parts.append(f"Page: {page_number}")
    if section:
        parts.append(f"Section: {section}")
    return "[" + " | ".join(parts) + "]"


def _read_text_file(path: Path) -> list[LoadedPage]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []
    return [LoadedPage(page_number=None, text=normalized)]


def _read_docx_file(path: Path) -> list[LoadedPage]:
    document = docx.Document(str(path))
    blocks: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            blocks.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))

    joined = "\n\n".join(blocks).strip()
    if not joined:
        return []
    return [LoadedPage(page_number=None, text=joined)]


def _read_pdf_file(path: Path) -> list[LoadedPage]:
    reader = PdfReader(str(path))
    pages: list[LoadedPage] = []
    for page_num, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append(LoadedPage(page_number=page_num, text=extracted))
    return pages


def _extract_pages(path: Path, extension: str) -> list[LoadedPage]:
    if extension in _TEXT_EXTENSIONS:
        return _read_text_file(path)
    if extension == ".docx":
        return _read_docx_file(path)
    if extension == ".pdf":
        return _read_pdf_file(path)
    return []


@traced("documents_load_folder", run_type="chain")
def load_documents_from_folder(
    folder_path: str | Path,
) -> tuple[list[LoadedDocument], int]:
    """Recursively load supported documents from ``folder_path``.

    Returns ``(loaded_docs, skipped_count)``. Hidden files/directories, empty files,
    unsupported extensions, and unreadable files are skipped safely with a warning.
    """
    root = Path(folder_path)
    if not root.exists():
        raise FileNotFoundError(f"Documents folder does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Documents path is not a directory: {root}")

    loaded: list[LoadedDocument] = []
    skipped_count = 0

    candidates = sorted(
        root.rglob("*"),
        key=lambda p: p.relative_to(root).as_posix(),
    )

    for path in candidates:
        if path.is_dir():
            continue

        rel = path.relative_to(root)
        rel_posix = rel.as_posix()

        # Skip hidden files or files inside hidden directories (e.g., .git/, .DS_Store)
        if any(part.startswith(".") for part in rel.parts):
            logger.warning("Skipping hidden file: %s", rel_posix)
            skipped_count += 1
            continue

        extension = path.suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            logger.warning("Skipping unsupported file extension (%s): %s", extension or "none", rel_posix)
            skipped_count += 1
            continue

        try:
            size_bytes = path.stat().st_size
            if size_bytes == 0:
                logger.warning("Skipping empty file: %s", rel_posix)
                skipped_count += 1
                continue

            pages = _extract_pages(path, extension)
        except Exception as exc:
            logger.warning("Skipping unreadable file %s: %s", rel_posix, exc)
            skipped_count += 1
            continue

        if not pages:
            logger.warning("Skipping file with no extractable text: %s", rel_posix)
            skipped_count += 1
            continue

        loaded.append(
            LoadedDocument(
                doc_id=make_doc_id(rel_posix),
                rel_path=rel_posix,
                file_name=path.name,
                extension=extension,
                pages=pages,
                abs_path=str(path.resolve()),
                metadata={
                    "size_bytes": size_bytes,
                    "page_count": len(pages),
                    "source_pack": "documents",
                },
            )
        )

    return loaded, skipped_count


def chunk_document(
    doc: LoadedDocument,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 135,
) -> list[DocumentChunk]:
    """Chunk a ``LoadedDocument`` using ``StructureAwareRecursiveChunker``.

    Prepends ``[File: <rel_path> | Page: <n>]`` for paginated pages (or
    ``[File: <rel_path>]`` for non-paginated documents, preserving Markdown section
    titles when present) and generates deterministic ``chunk_id`` values.
    """
    chunker = StructureAwareRecursiveChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: list[DocumentChunk] = []
    global_idx = 0

    for page in doc.pages:
        if not page.text or not page.text.strip():
            continue

        extra_meta: dict[str, Any] = {
            "doc_id": doc.doc_id,
            "rel_path": doc.rel_path,
            "file_name": doc.file_name,
            "extension": doc.extension,
            "source_pack": "documents",
        }
        if page.page_number is not None:
            extra_meta["page_number"] = page.page_number

        raw_chunks = chunker.chunk_document(
            page.text,
            source=doc.rel_path,
            extra_metadata=extra_meta,
        )

        for raw in raw_chunks:
            # Strip chunker's default [File: ...] first line so we never duplicate headers.
            first_line, sep, remainder = raw.text.partition("\n")
            body = remainder if (sep and first_line.startswith("[File:")) else raw.text
            header = _build_chunk_header(doc.rel_path, page.page_number, raw.section)
            chunk_text = f"{header}\n{body}"

            chunk_meta = dict(raw.metadata)
            if page.page_number is not None:
                chunk_meta["page_number"] = page.page_number

            chunks.append(
                DocumentChunk(
                    chunk_id=make_chunk_id(
                        doc.rel_path,
                        global_idx,
                        page_number=page.page_number,
                    ),
                    doc_id=doc.doc_id,
                    rel_path=doc.rel_path,
                    text=chunk_text,
                    chunk_index=global_idx,
                    page_number=page.page_number,
                    section=raw.section,
                    metadata=chunk_meta,
                )
            )
            global_idx += 1

    return chunks
