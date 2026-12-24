from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

LOCKFILE_NAMES = frozenset(
    {
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "poetry.lock",
        "uv.lock",
        "Cargo.lock",
        "Gemfile.lock",
        "composer.lock",
    }
)

_MD_HEADER_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    text: str
    index: int
    section: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def should_skip_file(path: str) -> bool:
    """Skip lockfiles and noisy generated artifacts before chunking."""
    name = PurePosixPath(path).name
    return name in LOCKFILE_NAMES


class StructureAwareRecursiveChunker:
    """Splits Markdown by headers first, then recursively on structural boundaries with overlap.

    Prepends a compact contextual metadata header to every chunk (zero-LLM contextual retrieval).
    """

    DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ", "")

    def __init__(
        self,
        chunk_size: int = 900,
        chunk_overlap: int = 135,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators

    def chunk_document(
        self,
        text: str,
        *,
        source: str,
        repo: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> list[Chunk]:
        if not text or not text.strip() or should_skip_file(source):
            return []

        is_markdown = source.lower().endswith((".md", ".mdx")) or source.lower().endswith("readme")
        sections = self._split_markdown_sections(text) if is_markdown else [(None, text.strip())]

        results: list[Chunk] = []
        idx = 0
        for section_title, body in sections:
            raw_chunks = self._recursive_split(body, list(self.separators))
            for raw in raw_chunks:
                cleaned = raw.strip()
                if not cleaned:
                    continue
                prefix = self._build_header(repo=repo, source=source, section=section_title)
                meta = {"source": source, **(extra_metadata or {})}
                if repo:
                    meta["repo"] = repo
                if section_title:
                    meta["section"] = section_title
                results.append(
                    Chunk(
                        text=f"{prefix}\n{cleaned}",
                        index=idx,
                        section=section_title,
                        metadata=meta,
                    )
                )
                idx += 1
        return results

    @staticmethod
    def _build_header(*, repo: str | None, source: str, section: str | None) -> str:
        parts = []
        if repo:
            parts.append(f"Repo: {repo}")
        parts.append(f"File: {source}")
        if section:
            parts.append(f"Section: {section}")
        return "[" + " | ".join(parts) + "]"

    @staticmethod
    def _split_markdown_sections(text: str) -> list[tuple[str | None, str]]:
        matches = list(_MD_HEADER_RE.finditer(text))
        if not matches:
            return [(None, text.strip())]

        sections: list[tuple[str | None, str]] = []
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(("Overview", preamble))

        for i, match in enumerate(matches):
            title = match.group(2).strip()
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            if body:
                sections.append((title, body))
        return sections

    @staticmethod
    def _snap_overlap_tail(text: str, overlap: int) -> str:
        """Return up to ``overlap`` trailing chars snapped forward to a word boundary."""
        if overlap <= 0 or not text:
            return ""
        start = max(0, len(text) - overlap)
        if start == 0:
            return text.lstrip()
        raw_tail = text[start:]
        if text[start - 1].isspace() or text[start].isspace():
            return raw_tail.lstrip()
        ws_match = re.search(r"\s+", raw_tail)
        if ws_match is None:
            return ""
        return raw_tail[ws_match.end() :].lstrip()

    def _hard_slice_with_overlap(self, text: str) -> list[str]:
        """Fallback character slicing with word-boundary overlap snapping and guaranteed progress."""
        step = max(1, self.chunk_size - self.chunk_overlap)
        chunks: list[str] = []
        pos = 0
        text_len = len(text)
        while pos < text_len:
            end = min(text_len, pos + self.chunk_size)
            chunks.append(text[pos:end])
            if end >= text_len:
                break
            next_pos = max(pos + 1, end - self.chunk_overlap)
            if (
                next_pos < end
                and next_pos > 0
                and not text[next_pos - 1].isspace()
                and not text[next_pos].isspace()
            ):
                ws_match = re.search(r"\s+", text[next_pos:end])
                if ws_match is not None:
                    snapped = next_pos + ws_match.end()
                    while snapped < end and text[snapped].isspace():
                        snapped += 1
                    if pos < snapped < end:
                        next_pos = snapped
            elif next_pos < end and text[next_pos].isspace():
                snapped = next_pos
                while snapped < end and text[snapped].isspace():
                    snapped += 1
                if pos < snapped < end:
                    next_pos = snapped
            pos = max(pos + 1, next_pos)
        return chunks

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        sep = separators[0]
        rest = separators[1:]

        if sep == "":
            # Final fallback: hard slice with word-boundary-aware overlap
            return self._hard_slice_with_overlap(text)

        pieces = text.split(sep)
        if len(pieces) == 1:
            return self._recursive_split(text, rest)

        merged: list[str] = []
        current = ""
        for piece in pieces:
            candidate = f"{current}{sep}{piece}" if current else piece
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue

            if current:
                merged.append(current)
                overlap_tail = (
                    self._snap_overlap_tail(current, self.chunk_overlap)
                    if self.chunk_overlap > 0
                    else ""
                )
                candidate_with_overlap = f"{overlap_tail}{sep}{piece}" if overlap_tail else piece
                if len(candidate_with_overlap) <= self.chunk_size:
                    current = candidate_with_overlap
                    continue

            if len(piece) > self.chunk_size and rest:
                sub_chunks = self._recursive_split(piece, rest)
                merged.extend(sub_chunks[:-1])
                current = sub_chunks[-1]
            else:
                current = piece

        if current:
            merged.append(current)
        return merged
