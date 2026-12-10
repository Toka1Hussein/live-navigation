from __future__ import annotations

"""Chunking utilities for RAG over fetched pages/PDFs."""

import hashlib
from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class Chunk:
    text: str
    source_url: str
    page: int | None = None
    chunk_id: int = 0
    language: str | None = None
    fetched_at: str | None = None
    content_hash: str | None = field(default=None, compare=False)


def content_hash_of(text: str) -> str:
    """Stable hash of a page's text, used to detect when content changed."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def chunk_text(
    text: str,
    *,
    source_url: str,
    page: int | None = None,
    language: str | None = None,
    chunk_size: int = 700,
    overlap: int = 100,
) -> list[Chunk]:
    text = (text or "").strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [text]

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 2 <= chunk_size:
            current = (current + "\n\n" + para).strip() if current else para
            continue
        if current:
            chunks.append(current)
        if len(para) > chunk_size:
            start = 0
            while start < len(para):
                end = min(start + chunk_size, len(para))
                chunks.append(para[start:end])
                start = end - overlap if end < len(para) else end
        else:
            current = para
    if current:
        chunks.append(current)

    overlapped: list[str] = []
    for i, c in enumerate(chunks):
        if i == 0 or not overlapped:
            overlapped.append(c)
            continue
        tail = overlapped[-1][-overlap:] if overlap > 0 else ""
        overlapped.append((tail + " " + c).strip() if tail else c)

    return [
        Chunk(text=c, source_url=source_url, page=page, chunk_id=i, language=language)
        for i, c in enumerate(overlapped)
    ]


def chunk_pages(
    pages: Iterable[tuple[int, str]],
    *,
    source_url: str,
    language: str | None = None,
    chunk_size: int = 700,
    overlap: int = 100,
) -> list[Chunk]:
    out: list[Chunk] = []
    for page_num, text in pages:
        out.extend(
            chunk_text(
                text,
                source_url=source_url,
                page=page_num,
                language=language,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )
    return out
