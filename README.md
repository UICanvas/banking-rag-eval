Banking-domain RAG pipeline with hybrid retrieval and an evaluation harness. The goal is not just to connect an LLM to a vector store, but to measure whether retrieval is actually working and to catch regressions in CI.

All documents in data/docs are synthetic. No employer, client or customer data is used.

Why this project

Most RAG demos stop at "it answers my question". In regulated domains like banking, a wrong or uncited answer is a real risk, so the questions that matter are:

Is the right passage being retrieved? (hit@k, MRR)
Does hybrid retrieval beat dense-only or keyword-only on my data?
Will a change to chunking or embeddings silently make things worse?

This repo answers those with a small, reproducible benchmark.

Architecture
                 ┌────────────► dense embeddings ──┐
docs ─► chunking ┤                                  ├─► RRF fusion ─► top-k ─► LLM answer + [doc_id] citations
                 └────────────► BM25 index ─────────┘
                                                     
golden questions ─► evaluation harness ─► hit@1 / hit@3 / MRR for dense | bm25 | hybrid
Component	Module	Notes
Chunking	chunking.py	Word-window with overlap; respects paragraph boundaries
Embeddings	embeddings.py	Dependency-free hashing embedder by default; sentence-transformers optional
Keyword search	bm25.py	Pure-Python BM25
Vector store	store.py	In-memory cosine; swap for Chroma/pgvector
Retrieval	retriever.py	Dense + BM25 fused with Reciprocal Rank Fusion
Generation	generate.py	Any OpenAI-compatible LLM; extractive fallback when offline
Evaluation	evaluate.py	hit@1, hit@3, MRR over a golden set

git clone https://github.com/YOUR_USERNAME/banking-rag-eval.git
cd banking-rag-eval
pip install -e ".[dev]"

bankrag eval                                          # compare retrieval modes
bankrag ask "Is there a fee for repaying my loan early?"
pytest -q

docker build -t banking-rag-eval .
docker run banking-rag-eval

{"question": "How many free withdrawals do I get each month?", "doc_id": "savings_account"}

bankrag eval runs every question through each retrieval mode and reports:

hit@k: the correct document appears in the top k results
MRR: mean reciprocal rank of the correct document

CI runs bankrag eval --min-hit-at-3 0.8 and fails the build if hybrid retrieval drops below the threshold.

Current results (8 questions, 3 synthetic documents)
mode	hit@1	hit@3	MRR
dense	1.00	1.00	1.00
bm25	1.00	1.00	1.00
hybrid	1.00	1.00	1.00

Limitations: the corpus and question set are intentionally tiny, so all modes saturate. These numbers demonstrate that the harness works, not that retrieval is solved. Milestone 1 builds a benchmark hard enough to separate the modes.

Design decisions
Hybrid over dense-only. Banking text is full of exact terms (product names, fee amounts, policy codes) where keyword matching helps, and paraphrased questions where embeddings help. RRF combines both without tuning score scales.
Offline-first defaults. A deterministic embedder keeps tests and CI fast and reproducible. Real embeddings are an opt-in extra.
Evaluate retrieval separately from generation. Retrieval errors are the most common root cause of bad RAG answers, and they can be measured cheaply without an LLM.
Abstention in the prompt. The generation prompt instructs the model to say it doesn't know when the context lacks the answer, and to cite [doc_id].
Roadmap
[ ] M1: Harder benchmark: 30+ public documents, 100+ questions including paraphrases and unanswerable ones
[ ] M2: Real embeddings: compare sentence-transformers against the hashing baseline
[ ] M3: Vector DB: Chroma or pgvector backend
[ ] M4: Reranking: cross-encoder reranker, with a latency vs quality trade-off report
[ ] M5: Answer evaluation: faithfulness, citation accuracy and abstention rate
[ ] M6: Chunking experiments: size/overlap sweep with a results chart
[ ] M7: Serving: FastAPI endpoint and a minimal UI
Project structure
src/bankrag/   chunking, embeddings, bm25, store, retriever, generate, evaluate, cli
data/docs/     synthetic policy documents
eval/          golden question set
tests/         unit tests and a retrieval quality gate
.github/       CI workflow (lint, tests, eval gate)
Author

Saumyasree Banerjee: Applied AI Engineer / Application Architect, working on GenAI, RAG and AI developer tooling in financial services.

LinkedIn · GitHub

License

MIT
