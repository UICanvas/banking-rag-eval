from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .retriever import HybridRetriever


@dataclass
class Metrics:
    hit_at_1: float
    hit_at_3: float
    mrr: float
    n: int


def load_golden(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def evaluate(retriever: HybridRetriever, golden: list[dict], mode: str, k: int = 5) -> Metrics:
    h1 = h3 = rr = 0.0
    for item in golden:
        ranked = [c.doc_id for c, _ in retriever.retrieve(item["question"], k, mode)]
        target = item["doc_id"]
        if target in ranked[:1]:
            h1 += 1
        if target in ranked[:3]:
            h3 += 1
        if target in ranked:
            rr += 1.0 / (ranked.index(target) + 1)
    n = len(golden) or 1
    return Metrics(h1 / n, h3 / n, rr / n, len(golden))
