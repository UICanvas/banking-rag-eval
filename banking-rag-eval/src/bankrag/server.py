from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .generate import answer
from .retriever import HybridRetriever

MAX_BODY_SIZE = 16_384
MAX_QUESTION_LENGTH = 2_000

PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Bank RAG</title>
  <style>
    body { font: 16px system-ui, sans-serif; max-width: 760px; margin: 3rem auto; padding: 0 1rem; color: #172033; }
    h1 { margin-bottom: .4rem; }
    p { color: #526078; }
    form { display: flex; gap: .6rem; margin: 1.5rem 0; }
    input { flex: 1; min-width: 0; padding: .8rem; border: 1px solid #aeb8c8; border-radius: 6px; }
    button { padding: .8rem 1rem; border: 0; border-radius: 6px; background: #155eef; color: white; cursor: pointer; }
    button:disabled { opacity: .6; cursor: wait; }
    #answer { white-space: pre-wrap; line-height: 1.6; }
    #error { color: #b42318; }
  </style>
</head>
<body>
  <h1>Bank RAG</h1>
  <p>Ask a question about the local banking policy documents.</p>
  <form id="question-form">
    <input id="question" name="question" maxlength="2000" placeholder="Ask a banking question…" required>
    <button id="submit" type="submit">Ask</button>
  </form>
  <p id="error" role="alert"></p>
  <section aria-live="polite">
    <h2>Answer</h2>
    <p id="answer"></p>
    <h3 id="sources-heading" hidden>Sources</h3>
    <ul id="sources"></ul>
  </section>
  <script>
    const form = document.querySelector("#question-form");
    const button = document.querySelector("#submit");
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      button.disabled = true;
      document.querySelector("#error").textContent = "";
      document.querySelector("#answer").textContent = "";
      document.querySelector("#sources").replaceChildren();
      try {
        const response = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: document.querySelector("#question").value })
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Request failed.");
        document.querySelector("#answer").textContent = result.answer;
        const list = document.querySelector("#sources");
        for (const source of result.sources) {
          const item = document.createElement("li");
          item.textContent = `${source.doc_id} (${source.chunk_id}): ${source.text}`;
          list.append(item);
        }
        document.querySelector("#sources-heading").hidden = result.sources.length === 0;
      } catch (error) {
        document.querySelector("#error").textContent = error.message;
      } finally {
        button.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


class BankRagHTTPServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], retriever: HybridRetriever):
        self.retriever = retriever
        super().__init__(address, BankRagRequestHandler)


class BankRagRequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/":
            self._send_json(404, {"error": "Not found."})
            return
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/api/ask":
            self._send_json(404, {"error": "Not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self._send_json(415, {"error": "Content-Type must be application/json."})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json(400, {"error": "A valid Content-Length is required."})
            return
        if length < 0 or length > MAX_BODY_SIZE:
            self._send_json(413, {"error": "Request body is too large."})
            return
        try:
            payload = json.loads(self.rfile.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Request body must be valid JSON."})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"error": "Request body must be a JSON object."})
            return
        question = payload.get("question")
        if not isinstance(question, str) or not question.strip():
            self._send_json(400, {"error": "A non-empty question is required."})
            return
        question = question.strip()
        if len(question) > MAX_QUESTION_LENGTH:
            self._send_json(400, {"error": "Question must be 2000 characters or fewer."})
            return

        hits = [chunk for chunk, _ in self.server.retriever.retrieve(question, k=3)]
        self._send_json(
            200,
            {
                "answer": answer(question, hits),
                "sources": [
                    {"doc_id": chunk.doc_id, "chunk_id": chunk.chunk_id, "text": chunk.text}
                    for chunk in hits
                ],
            },
        )


def create_server(retriever: HybridRetriever, host: str, port: int) -> BankRagHTTPServer:
    return BankRagHTTPServer((host, port), retriever)
