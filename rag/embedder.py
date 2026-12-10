from __future__ import annotations

"""Free multilingual embedding model wrapper."""

from functools import lru_cache

_MODEL_NAME = "intfloat/multilingual-e5-small"


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(_MODEL_NAME)


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = _model()
    # E5 models expect "passage: " / "query: " prefixes.
    prefixed = [f"passage: {t}" for t in texts]
    vecs = model.encode(prefixed, normalize_embeddings=True, show_progress_bar=False)
    return [v.tolist() for v in vecs]


def embed_query(text: str) -> list[float]:
    model = _model()
    vec = model.encode([f"query: {text}"], normalize_embeddings=True, show_progress_bar=False)[0]
    return vec.tolist()
