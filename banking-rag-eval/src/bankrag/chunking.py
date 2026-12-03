from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    text: str


def chunk_text(doc_id: str, text: str, size: int = 80, overlap: int = 20) -> list[Chunk]:
    """Sliding word-window chunking. `size` and `overlap` are in words.

    Paragraph boundaries are respected first; long paragraphs are windowed.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[Chunk] = []
    n = 0
    for para in (p.strip() for p in text.split("\n\n")):
        words = para.split()
        if not words:
            continue
        step = size - overlap
        for start in range(0, len(words), step):
            window = words[start : start + size]
            chunks.append(Chunk(doc_id, f"{doc_id}#{n}", " ".join(window)))
            n += 1
            if start + size >= len(words):
                break
    return chunks
