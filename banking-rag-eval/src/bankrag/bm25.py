from __future__ import annotations

import math
from collections import Counter

from .chunking import Chunk
from .embeddings import tokenize


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        q = tokenize(query)
        scores = []
        for c, d, ln in zip(self.chunks, self.docs, self.lens):
            s = 0.0
            for t in q:
                if t in d:
                    tf = d[t]
                    denom = tf + self.k1 * (1 - self.b + self.b * ln / (self.avg or 1))
                    s += self.idf.get(t, 0.0) * tf * (self.k1 + 1) / denom
            scores.append((c, s))
        return sorted(scores, key=lambda x: x[1], reverse=True)[:k]
