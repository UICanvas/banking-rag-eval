import pytest

from bankrag.chunking import chunk_text
from bankrag.evaluate import evaluate, load_golden
from bankrag.retriever import HybridRetriever, load_corpus, rrf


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


def test_hybrid_meets_quality_bar(retriever):
    m = evaluate(retriever, load_golden("eval/golden.jsonl"), "hybrid")
    assert m.hit_at_3 >= 0.8


def test_unknown_mode_raises(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("x", mode="nope")
