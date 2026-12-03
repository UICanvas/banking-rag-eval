from __future__ import annotations

import argparse
import sys

from .evaluate import evaluate, load_golden
from .generate import answer
from .retriever import HybridRetriever, load_corpus


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bankrag")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ask", help="ask a question over the corpus")
    a.add_argument("question")
    a.add_argument("--docs", default="data/docs")
    a.add_argument("-k", type=int, default=3)

    e = sub.add_parser("eval", help="compare retrieval modes on a golden set")
    e.add_argument("--docs", default="data/docs")
    e.add_argument("--golden", default="eval/golden.jsonl")
    e.add_argument("--min-hit-at-3", type=float, default=None, help="fail if hybrid hit@3 is below this")

    s = sub.add_parser("serve", help="serve the local question-answering UI")
    s.add_argument("--docs", default="data/docs")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    args = ap.parse_args(argv)
    retriever = HybridRetriever(load_corpus(args.docs))

    if args.cmd == "serve":
        from .server import create_server

        server = create_server(retriever, args.host, args.port)
        print(f"Serving Bank RAG at http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    if args.cmd == "ask":
        hits = [c for c, _ in retriever.retrieve(args.question, args.k)]
        print(answer(args.question, hits))
        return 0

    golden = load_golden(args.golden)
    print(f"{'mode':<8} {'hit@1':>6} {'hit@3':>6} {'MRR':>6}   (n={len(golden)})")
    results = {}
    for mode in ("dense", "bm25", "hybrid"):
        m = evaluate(retriever, golden, mode)
        results[mode] = m
        print(f"{mode:<8} {m.hit_at_1:>6.2f} {m.hit_at_3:>6.2f} {m.mrr:>6.2f}")
    if args.min_hit_at_3 is not None and results["hybrid"].hit_at_3 < args.min_hit_at_3:
        print(f"FAIL: hybrid hit@3 below {args.min_hit_at_3}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
