from __future__ import annotations

import os

from .chunking import Chunk

PROMPT = (
    "You are a banking assistant. Answer ONLY from the context. "
    "If the answer is not in the context, say you don't know. "
    "Cite sources as [doc_id].\n\nContext:\n{context}\n\nQuestion: {question}"
)


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    ctx = "\n\n".join(f"[{c.doc_id}] {c.text}" for c in chunks)
    return PROMPT.format(context=ctx, question=question)


def answer(question: str, chunks: list[Chunk]) -> str:
    """Uses an OpenAI-compatible LLM if configured, else returns the top
    passage extractively (keeps the pipeline runnable offline)."""
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI  # optional dep

        client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None)
        resp = client.chat.completions.create(
            model=os.getenv("BANKRAG_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": build_prompt(question, chunks)}],
            temperature=0,
        )
        return resp.choices[0].message.content or ""
    top = chunks[0]
    return f"{top.text} [{top.doc_id}]"
