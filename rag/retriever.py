from __future__ import annotations

"""Retrieve relevant chunks for a query."""

from rag.store import ChunkStore


def retrieve(query: str, store: ChunkStore, limit: int = 5):
    from rag.embedder import embed_query
    qv = embed_query(query)
    return store.search(qv, limit=limit)
