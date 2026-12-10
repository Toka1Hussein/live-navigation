from __future__ import annotations

"""Wires the RAG layer (chunking + embeddings + Qdrant) into the navigator.

Every page the navigator fetches is chunked, embedded and upserted into Qdrant
with ``source_url``, ``page``, ``chunk_id`` and ``language`` metadata. Before a
sub-goal is validated on a page, the layer retrieves the top-k chunks most
relevant to that sub-goal from across everything indexed so far (including
earlier pages in the same run) and merges them into the page text handed to the
validator/extractor. That way a fact buried in a PDF fetched two hops ago is
still reachable when the validator runs on a later page.

Re-indexing the same source replaces its old chunks (stable ids keyed on
source + page + chunk index, old points deleted first), so shortened or deleted
page content cannot linger as stale tail chunks.

The pieces are optional: if Qdrant/sentence-transformers are unavailable the
navigator falls back to plain page text with no behaviour change.
"""

import logging
from typing import Any

from agent import config

logger = logging.getLogger(__name__)

_CHUNK_STORE: "ChunkStore | None" = None


def _store() -> "ChunkStore | None":
    """Lazily build a single local Qdrant store for the process."""
    global _CHUNK_STORE
    if _CHUNK_STORE is not None:
        return _CHUNK_STORE
    try:
        from rag.store import ChunkStore
        _CHUNK_STORE = ChunkStore()
    except Exception as exc:  # Qdrant not reachable / deps missing
        logger.warning("RAG store unavailable (%s); running without retrieval", exc)
        _CHUNK_STORE = None
    return _CHUNK_STORE


def index_page(
    *,
    page: dict[str, Any],
    sub_goal: str,
    language: str | None = None,
    chunk_size: int = 700,
    overlap: int = 100,
) -> int:
    """Chunk + embed + upsert one fetched page into Qdrant.

    Returns the number of chunks indexed (0 if indexing is disabled or the page
    has no text). PDFs are chunked per page when the fetcher supplied page
    numbers; otherwise all text is treated as one logical page.

    Re-indexing the same source replaces its previously saved chunks, so a
    refresh never leaves orphaned or stale tail chunks behind.

    Pages with insufficient meaningful content (e.g., WAF blocks, empty SPA shells,
    error pages) are not indexed to avoid polluting the vector store.
    """
    store = _store()
    if store is None:
        return 0

    text = page.get("text") or ""
    if not text.strip():
        return 0

    # Distinguish HTTP success from successful content extraction
    # Don't index pages that failed to render properly or have minimal content
    if not page.get("ok", False):
        logger.debug("Skipping indexing for failed fetch: %s (%s)", page.get("url"), page.get("error"))
        return 0

    # Check for WAF block pages that returned HTTP 200
    from browsing.fetcher import is_access_denied
    raw_html = page.get("raw_html") or ""
    # Extract links to check link count (fetcher already does this for escalation)
    from browsing.extract_links import extract_links
    link_count = len(extract_links(raw_html, page.get("url", ""), language=language)) if raw_html else 0
    if is_access_denied(text, link_count):
        logger.debug("Skipping indexing for WAF block page: %s", page.get("url"))
        return 0

    # Minimum meaningful content threshold: at least 200 chars of non-boilerplate text
    # This prevents indexing of empty SPA shells, error pages, etc.
    MIN_MEANINGFUL_CHARS = 200
    if len(text) < MIN_MEANINGFUL_CHARS:
        logger.debug("Skipping indexing for page with insufficient content (%d chars): %s", len(text), page.get("url"))
        return 0

    source_url = page.get("url", "")
    pdf_pages = page.get("_pdf_pages")  # list[(page_num, text)] set by fetcher

    try:
        from rag.chunker import chunk_pages, chunk_text, content_hash_of
        from rag.embedder import embed_texts
    except Exception as exc:
        logger.warning("RAG chunker/embedder unavailable (%s); skipping indexing", exc)
        return 0

    if pdf_pages:
        chunks = chunk_pages(pdf_pages, source_url=source_url, language=language,
                             chunk_size=chunk_size, overlap=overlap)
    else:
        chunks = chunk_text(text, source_url=source_url, page=1, language=language,
                            chunk_size=chunk_size, overlap=overlap)

    if not chunks:
        return 0

    fetched_at = page.get("fetched_at")
    content_hash = content_hash_of(text)
    for chunk in chunks:
        chunk.fetched_at = fetched_at
        chunk.content_hash = content_hash

    vectors = embed_texts([c.text for c in chunks])

    # Replace any previously saved chunks for this source before upserting, so
    # a refresh removes chunks whose source content has shrunk or disappeared.
    store.delete_for_source(source_url)
    store.upsert(chunks, vectors)
    logger.info("indexed %d chunk(s) from %s", len(chunks), source_url)
    return len(chunks)


def retrieve_for_sub_goal(
    sub_goal: str,
    *,
    limit: int = 5,
    language: str | None = None,
    min_score: float | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top-k chunks relevant to ``sub_goal`` from Qdrant.

    ``min_score`` filters out weak matches (cosine similarity with normalized
    embeddings). ``language`` keeps only chunks whose saved language matches the
    run's language (or chunks with no language recorded).
    """
    store = _store()
    if store is None:
        return []
    if min_score is None:
        min_score = config.RAG_MIN_SCORE if hasattr(config, "RAG_MIN_SCORE") else 0.0
    try:
        from rag.retriever import retrieve
    except Exception as exc:
        logger.warning("RAG retriever unavailable (%s)", exc)
        return []
    try:
        hits = retrieve(sub_goal, store, limit=limit)
    except Exception as exc:
        logger.warning("retrieval failed for sub-goal %r: %s", sub_goal, exc)
        return []

    kept: list[dict[str, Any]] = []
    for hit in hits:
        score = hit.get("score") or 0.0
        if score < min_score:
            continue
        hit_language = hit.get("language")
        if language is not None and hit_language is not None and hit_language != language:
            continue
        kept.append(hit)
    return kept
