"""Embedding backends. Voyage AI when VOYAGE_API_KEY is set, hashing fallback otherwise."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Protocol

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

try:
    import voyageai  # type: ignore
except Exception:  # pragma: no cover
    voyageai = None  # type: ignore[assignment]


class EmbeddingBackend(Protocol):
    n_features: int

    def embed(self, text: str) -> List[float]: ...
    def embed_many(self, texts: Iterable[str]) -> List[List[float]]: ...


@dataclass
class HashingEmbedder:
    """Deterministic local embedder. Good enough for demo retrieval."""

    n_features: int = 1024

    def __post_init__(self) -> None:
        self._vec = HashingVectorizer(
            n_features=self.n_features,
            alternate_sign=False,
            stop_words="english",
            norm="l2",
        )

    def embed(self, text: str) -> List[float]:
        m = self._vec.transform([text or ""]).toarray()[0]
        return m.astype(np.float32).tolist()

    def embed_many(self, texts: Iterable[str]) -> List[List[float]]:
        cleaned = [t or "" for t in texts]
        if not cleaned:
            return []
        m = self._vec.transform(cleaned).toarray().astype(np.float32)
        return m.tolist()


@dataclass
class VoyageEmbedder:
    api_key: str
    model: str = "voyage-3"
    n_features: int = 1024

    def __post_init__(self) -> None:
        if voyageai is None:
            raise RuntimeError("voyageai not installed")
        self._client = voyageai.Client(api_key=self.api_key)

    def embed(self, text: str) -> List[float]:
        response = self._client.embed(texts=[text or " "], model=self.model)
        return [float(v) for v in _vectors(response)[0]]

    def embed_many(self, texts: Iterable[str]) -> List[List[float]]:
        batch = [t or " " for t in texts]
        if not batch:
            return []
        response = self._client.embed(texts=batch, model=self.model)
        return [[float(v) for v in row] for row in _vectors(response)]


def _vectors(response: object) -> List[List[float]]:
    if hasattr(response, "embeddings"):
        return list(getattr(response, "embeddings"))
    if hasattr(response, "data"):
        return [item.embedding for item in getattr(response, "data")]
    if isinstance(response, dict) and "embeddings" in response:
        return response["embeddings"]
    raise RuntimeError("unable to parse Voyage response")


def build_embedder(*, voyage_api_key: str | None, voyage_model: str, dim: int) -> EmbeddingBackend:
    if voyage_api_key and voyageai is not None:
        return VoyageEmbedder(api_key=voyage_api_key, model=voyage_model, n_features=dim)
    return HashingEmbedder(n_features=dim)
