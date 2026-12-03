from __future__ import annotations

from pathlib import Path

from .bm25 import BM25
from .chunking import Chunk, chunk_text
from .embeddings import Embedder, HashingEmbedder
from .store import InMemoryVectorStore


def rrf(rankings: list[list[Chunk]], k: int = 60) -> list[tuple[Chunk, float]]:
    """Reciprocal Rank Fusion across several ranked lists."""
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, c in enumerate(ranking):
            by_id[c.chunk_id] = c
            scores[c.chunk_id] = scores.get(c.chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(((by_id[i], s) for i, s in scores.items()), key=lambda x: x[1], reverse=True)


class HybridRetriever:
    """Dense + BM25 retrieval fused with RRF. `mode` lets the eval harness
    compare 'dense', 'bm25' and 'hybrid' on the same data."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None):
        self.chunks = chunks
        self.store = InMemoryVectorStore(embedder or HashingEmbedder())
        self.store.add(chunks)
        self.bm25 = BM25(chunks)

    def retrieve(self, query: str, k: int = 5, mode: str = "hybrid") -> list[tuple[Chunk, float]]:
        pool = max(k * 4, 20)
        if mode == "dense":
            return self.store.search(query, k)
        if mode == "bm25":
            return self.bm25.search(query, k)
        if mode == "hybrid":
            d = [c for c, _ in self.store.search(query, pool)]
            s = [c for c, _ in self.bm25.search(query, pool)]
            return rrf([d, s])[:k]
        raise ValueError(f"unknown mode: {mode}")


def load_corpus(docs_dir: str | Path, size: int = 80, overlap: int = 20) -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in sorted(Path(docs_dir).glob("*.md")):
        chunks.extend(chunk_text(p.stem, p.read_text(encoding="utf-8"), size, overlap))
    return chunks
