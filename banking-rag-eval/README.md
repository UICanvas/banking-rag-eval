# bankrag — Banking RAG pipeline with an evaluation harness

A small, testable Retrieval-Augmented Generation pipeline for banking-style
policy documents. The focus is **measuring retrieval quality**, not just
wiring an LLM to a vector store.

> All documents in `data/docs` are **synthetic**. No employer or client data is used.

## What it does

```
docs ─► chunking ─► dense embeddings ─┐
                └──► BM25 index ──────┼─► RRF fusion ─► (rerank) ─► LLM answer + citations
query ────────────────────────────────┘
                         └──► evaluation harness (hit@k, MRR) compares dense / bm25 / hybrid
```

- **Chunking** with configurable size/overlap
- **Hybrid retrieval**: dense + BM25 fused with Reciprocal Rank Fusion
- **Pluggable parts**: embedder (hashing default, sentence-transformers optional), vector store, LLM (any OpenAI-compatible endpoint)
- **Evaluation**: golden question set, hit@1, hit@3, MRR per retrieval mode; CI fails if quality drops
- **Runs offline by default** (no API keys, no model downloads) so tests and CI are fast and deterministic

## Quick start

```bash
pip install -e ".[dev]"
bankrag eval                                   # compare retrieval modes
bankrag ask "Is there a fee for repaying my loan early?"
bankrag serve                                  # open http://127.0.0.1:8000
pytest -q
```

Optional upgrades:

```bash
pip install -e ".[embeddings]"   # real semantic embeddings
pip install -e ".[llm]"          # set OPENAI_API_KEY (and OPENAI_BASE_URL for compatible endpoints)
docker build -t bankrag . && docker run bankrag
```

## Current results (8-question golden set, 3 synthetic docs)

| mode   | hit@1 | hit@3 | MRR  |
|--------|-------|-------|------|
| dense  | 1.00  | 1.00  | 1.00 |
| bm25   | 1.00  | 1.00  | 1.00 |
| hybrid | 1.00  | 1.00  | 1.00 |

**Honest caveat:** the corpus and question set are tiny, so every mode saturates.
These numbers show the harness works, not that retrieval is solved. Milestone 1
below makes the benchmark hard enough to separate the modes.

## Roadmap

- [ ] **M1 – Harder benchmark**: 30+ public docs (e.g. ECB / RBI / FCA publications), 100+ questions incl. paraphrases and unanswerable ones
- [ ] **M2 – Real embeddings**: add sentence-transformers and compare to the hashing baseline
- [ ] **M3 – Vector DB**: Chroma or pgvector backend behind `InMemoryVectorStore`'s interface
- [ ] **M4 – Reranking**: cross-encoder reranker; report latency vs quality
- [ ] **M5 – Answer evaluation**: faithfulness / citation accuracy / abstention rate
- [ ] **M6 – Chunking experiments**: size/overlap sweep with a results chart
- [ ] **M7 – Serve it**: FastAPI (or NestJS) endpoint + minimal UI

## Layout

```
src/bankrag/   chunking, embeddings, bm25, store, retriever, generate, evaluate, cli
data/docs/     synthetic policy documents
eval/          golden question set
tests/         unit + quality-gate tests
```
