"""Tests for the RAG layer: chunking, embedding, Qdrant storage and retrieval.

These tests use a throwaway Qdrant path under ``tmp_path`` so they never touch
the persistent ``./qdrant_data`` used by a running server. Embeddings are
stubbed to deterministic vectors so no model download or network is required.
"""

from __future__ import annotations

import pytest

from rag.chunker import Chunk, chunk_pages, chunk_text, content_hash_of
from rag.store import ChunkStore, COLLECTION, _point_id
from rag import embedder


# --------------------------------------------------------------------------
# Test doubles
# --------------------------------------------------------------------------

class FakeEmbeddings:
    """Deterministic, content-derived 384-dim vectors (no model download)."""

    def __call__(self, texts):
        out = []
        for t in texts:
            h = sum(ord(c) for c in t) % 1000
            vec = [0.0] * 384
            vec[h % 384] = 1.0
            vec[(h + 1) % 384] = 0.5
            out.append(vec)
        return out


@pytest.fixture
def store(tmp_path):
    s = ChunkStore(path=str(tmp_path / "qdrant"))
    yield s
    try:
        s.client.delete_collection(COLLECTION)
    except Exception:
        pass


@pytest.fixture
def rag_store(store, monkeypatch):
    """Point ``agent.rag_integration`` at *store* and stub embeddings."""
    import agent.rag_integration as ri

    ri._CHUNK_STORE = store
    monkeypatch.setattr(ri, "_store", lambda: store)
    fake = FakeEmbeddings()
    monkeypatch.setattr("rag.embedder.embed_texts", fake)
    monkeypatch.setattr("rag.embedder.embed_query", lambda text: fake([text])[0])
    return fake


# --------------------------------------------------------------------------
# Chunker
# --------------------------------------------------------------------------

class TestChunker:
    def test_splits_long_text_into_overlapping_chunks(self):
        text = "word " * 300
        chunks = chunk_text(text, source_url="https://example.com/p", page=1,
                            chunk_size=40, overlap=10)
        assert len(chunks) > 1
        assert all(c.source_url == "https://example.com/p" for c in chunks)
        assert all(c.page == 1 for c in chunks)
        assert chunks[0].chunk_id == 0

    def test_chunk_pages_keeps_per_page_numbers(self):
        pages = [(1, "alpha " * 60), (2, "beta " * 60)]
        chunks = chunk_pages(pages, source_url="https://example.com/pdf")
        by_page = {}
        for c in chunks:
            by_page.setdefault(c.page, []).append(c)
        assert 1 in by_page and 2 in by_page
        assert all(c.source_url == "https://example.com/pdf" for c in chunks)

    def test_content_hash_is_stable(self):
        assert content_hash_of("hello") == content_hash_of("hello")
        assert content_hash_of("hello") != content_hash_of("world")


# --------------------------------------------------------------------------
# Store: stable ids and refresh/replace
# --------------------------------------------------------------------------

class TestStoreIds:
    def test_point_id_is_deterministic(self):
        assert _point_id("https://x.com/p", 1, 0) == _point_id("https://x.com/p", 1, 0)

    def test_different_chunks_get_different_ids(self):
        ids = {_point_id("https://x.com/p", 1, i) for i in range(5)}
        assert len(ids) == 5

    def test_different_pages_get_different_ids(self):
        assert _point_id("https://x.com/p", 1, 0) != _point_id("https://x.com/p", 2, 0)

    def test_different_sources_get_different_ids(self):
        assert _point_id("https://a.com/p", 1, 0) != _point_id("https://b.com/p", 1, 0)


class TestStoreRefresh:
    def test_two_sources_keep_all_chunks(self, store):
        chunks_a = [Chunk(text=f"a {i}", source_url="https://a.com/p", page=1, chunk_id=i)
                    for i in range(2)]
        chunks_b = [Chunk(text=f"b {i}", source_url="https://b.com/p", page=1, chunk_id=i)
                    for i in range(2)]
        store.upsert(chunks_a, [[0.0] * 384] * 2)
        store.upsert(chunks_b, [[0.0] * 384] * 2)

        hits = store.search([0.0] * 384, limit=10)
        sources = {h["source_url"] for h in hits}
        assert sources == {"https://a.com/p", "https://b.com/p"}

    def test_reindexing_same_source_replaces_without_orphans(self, store):
        v1 = [Chunk(text=f"chunk {i}", source_url="https://x.com/p", page=1, chunk_id=i)
              for i in range(3)]
        store.upsert(v1, [[0.0] * 384] * 3)

        v2 = [Chunk(text=f"chunk {i} revised", source_url="https://x.com/p", page=1, chunk_id=i)
              for i in range(2)]
        # index_page deletes the source's old chunks before upserting the new
        # version, so shortened content leaves no orphaned tail chunks.
        store.delete_for_source("https://x.com/p")
        store.upsert(v2, [[0.0] * 384] * 2)

        hits = store.search([0.0] * 384, limit=10)
        x_chunks = [h for h in hits if h["source_url"] == "https://x.com/p"]
        assert len(x_chunks) == 2  # orphaned third chunk was replaced
        assert {h["text"] for h in x_chunks} == {"chunk 0 revised", "chunk 1 revised"}

    def test_delete_for_source_removes_only_that_source(self, store):
        store.upsert([Chunk(text="alpha", source_url="https://a.com/p", page=1, chunk_id=0)],
                     [[0.0] * 384])
        store.upsert([Chunk(text="beta", source_url="https://b.com/p", page=1, chunk_id=0)],
                     [[0.0] * 384])

        deleted = store.delete_for_source("https://a.com/p")
        assert deleted >= 1

        hits = store.search([0.0] * 384, limit=10)
        assert {h["source_url"] for h in hits} == {"https://b.com/p"}


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------

class TestRetrieval:
    def test_retrieve_returns_stored_hits(self, store):
        store.upsert(
            [Chunk(text="english fees text", source_url="https://x.com/en", page=1,
                   chunk_id=0, language="en")],
            [[0.0] * 384],
        )
        store.upsert(
            [Chunk(text="نص عربي عن الرسوم", source_url="https://x.com/ar", page=1,
                   chunk_id=0, language="ar")],
            [[0.0] * 384],
        )

        from rag.retriever import retrieve
        hits = retrieve("fees", store, limit=10)
        assert len(hits) == 2


# --------------------------------------------------------------------------
# index_page + retrieve_for_sub_goal end to end (stubbed embeddings)
# --------------------------------------------------------------------------

class TestIndexAndRetrieve:
    def test_index_page_stores_chunks_and_retrieves_them(self, store, rag_store):
        import agent.rag_integration as ri

        page = {
            "url": "https://www.banquemisr.com/fees",
            "text": "The annual fee is 300 EGP. " * 40,
            "fetched_at": "2026-01-01T00:00:00Z",
        }
        n = ri.index_page(page=page, sub_goal="fees", language="en")
        assert n > 0

        hits = ri.retrieve_for_sub_goal("annual fee", limit=10, language="en", min_score=0.0)
        assert len(hits) == n
        assert all(h["source_url"] == "https://www.banquemisr.com/fees" for h in hits)
        assert all(h["page"] == 1 for h in hits)
        assert hits[0]["text"].strip()

    def test_index_page_handles_pdf_pages(self, store, rag_store):
        import agent.rag_integration as ri

        page = {
            "url": "https://www.banquemisr.com/fee-schedule.pdf",
            "text": "page one text. " * 10 + "\n\n" + "page two text. " * 10,
            "_pdf_pages": [(1, "page one text. " * 10), (2, "page two text. " * 10)],
            "fetched_at": "2026-01-01T00:00:00Z",
        }
        n = ri.index_page(page=page, sub_goal="fees", language="en")
        assert n > 0

        hits = ri.retrieve_for_sub_goal("anything", limit=50, language="en", min_score=0.0)
        pages = {h["page"] for h in hits}
        assert 1 in pages and 2 in pages
