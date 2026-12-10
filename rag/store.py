from __future__ import annotations

"""Qdrant vector store for chunks.

Each chunk gets a stable, deterministic point id derived from its canonical
source URL, PDF page number (where available) and chunk index. Re-indexing the
same source therefore overwrites its own chunks instead of colliding with (or
orphaning) chunks from another page, and old chunks for a source are deleted
before a refresh so shortened or deleted content cannot linger as stale tails.

The store is optional: rag_integration degrades to plain page text when Qdrant
or its dependencies are unavailable.
"""

import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

COLLECTION = "bm_chunks"
VECTOR_SIZE = 384  # multilingual-e5-small
# Fixed namespace so chunk ids are deterministic across runs and processes.
_NAMESPACE = uuid.UUID("c4a1f7e0-9b3d-4e2f-8a1c-6d5b4f3e2d1c")


def _point_id(source_url: str, page: int | None, chunk_index: int) -> str:
    """Stable id for one chunk: same source/page/chunk always maps to the same id."""
    name = f"{source_url}|{page}|{chunk_index}"
    return str(uuid.uuid5(_NAMESPACE, name))


class ChunkStore:
    def __init__(self, url: str | None = None, path: str = "./qdrant_data"):
        if url:
            self.client = QdrantClient(url=url)
        else:
            self.client = QdrantClient(path=path)
        self._ensure_collection()

    def _ensure_collection(self):
        names = [c.name for c in self.client.get_collections().collections]
        if COLLECTION not in names:
            self.client.create_collection(
                collection_name=COLLECTION,
                vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            )

    def delete_for_source(self, source_url: str) -> int:
        """Remove every stored chunk for *source_url*, so a refresh replaces it.

        Returns the number of points that matched *source_url* before deletion
        (best effort). Qdrant clients differ on whether ``delete`` reports
        ``deleted_count``, so we count the matching points first.
        """
        filter_ = Filter(
            must=[FieldCondition(key="source_url", match=MatchValue(value=source_url))]
        )
        matched = 0
        try:
            count = self.client.count(collection_name=COLLECTION, count_filter=filter_)
            matched = int(getattr(count, "count", 0) or 0)
        except Exception:
            pass
        try:
            self.client.delete(collection_name=COLLECTION, points_selector=filter_)
        except Exception:
            pass
        return matched

    def upsert(self, chunks, vectors):
        points = [
            PointStruct(
                id=_point_id(c.source_url, c.page, c.chunk_id),
                vector=v,
                payload={
                    "text": c.text,
                    "source_url": c.source_url,
                    "page": c.page,
                    "chunk_id": c.chunk_id,
                    "language": c.language,
                    "fetched_at": getattr(c, "fetched_at", None),
                    "content_hash": getattr(c, "content_hash", None),
                },
            )
            for c, v in zip(chunks, vectors)
        ]
        self.client.upsert(collection_name=COLLECTION, points=points)

    def search(self, query_vector, limit: int = 5):
        try:
            # qdrant-client >= 1.8
            res = self.client.query_points(
                collection_name=COLLECTION, query=query_vector, limit=limit
            )
            hits = res.points
        except AttributeError:
            # older qdrant-client
            hits = self.client.search(collection_name=COLLECTION, query_vector=query_vector, limit=limit)
        return [
            {
                "text": h.payload.get("text"),
                "source_url": h.payload.get("source_url"),
                "page": h.payload.get("page"),
                "score": h.score,
            }
            for h in hits
        ]
