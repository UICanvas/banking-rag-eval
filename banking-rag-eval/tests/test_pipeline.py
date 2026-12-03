import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from bankrag.chunking import chunk_text
from bankrag.evaluate import evaluate, load_golden
from bankrag.retriever import HybridRetriever, load_corpus, rrf
from bankrag.server import create_server


def test_chunk_overlap_and_ids():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = chunk_text("d", text, size=40, overlap=10)
    assert chunks[0].chunk_id == "d#0"
    assert len(chunks) >= 3
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]


def test_chunk_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("d", "a b c", size=5, overlap=5)


def test_rrf_prefers_items_ranked_high_in_both():
    from bankrag.chunking import Chunk

    a, b, c = (Chunk("d", f"d#{i}", str(i)) for i in range(3))
    fused = rrf([[a, b, c], [a, c, b]])
    assert fused[0][0] == a


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever(load_corpus("data/docs"))


@pytest.fixture
def local_server(retriever):
    server = create_server(retriever, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    thread.join()
    server.server_close()


def test_hybrid_meets_quality_bar(retriever):
    m = evaluate(retriever, load_golden("eval/golden.jsonl"), "hybrid")
    assert m.hit_at_3 >= 0.8


def test_local_server_serves_page_and_answers_question(local_server):
    with urlopen(local_server) as response:
        assert response.status == 200
        assert b"<title>Bank RAG</title>" in response.read()

    request = Request(
        f"{local_server}/api/ask",
        data=json.dumps({"question": "Is there a fee for repaying my loan early?"}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request) as response:
        result = json.loads(response.read())
    assert result["answer"]
    assert result["sources"]


def test_local_server_rejects_empty_question(local_server):
    request = Request(
        f"{local_server}/api/ask",
        data=json.dumps({"question": "  "}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 400
    assert json.loads(error.value.read())["error"] == "A non-empty question is required."


def test_unknown_mode_raises(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("x", mode="nope")
