from __future__ import annotations

from .chunking import Chunk
from .embeddings import Embedder


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class InMemoryVectorStore:
    """Cosine-similarity store (vectors are pre-normalised).

    Replace with Chroma/pgvector behind the same two methods.
    """

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.vectors: list[list[float]] = []

    def add(self, chunks: list[Chunk]) -> None:
        self.chunks.extend(chunks)
        self.vectors.extend(self.embedder.embed([c.text for c in chunks]))

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        q = self.embedder.embed([query])[0]
        scored = [(c, _dot(q, v)) for c, v in zip(self.chunks, self.vectors)]
        return sorted(scored, key=lambda x: x[1], reverse=True)[:k]
