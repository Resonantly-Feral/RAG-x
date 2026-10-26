from types import SimpleNamespace

import numpy as np
import pytest

from ragx import Index, chunk_markdown, load_corpus
from ragx.evaluate import evaluate, load_examples
from ragx.generate import answer, build_content
from ragx.retrievers import BM25, reciprocal_rank_fusion, stem, tokenize

DOC = """# Guide

Intro paragraph.

## Cats

Cats sleep a lot.

## Dogs

### Walks

Dogs need walks twice a day.
"""


def test_chunks_follow_heading_path():
    chunks = chunk_markdown(DOC, "guide.md")
    assert [c.title for c in chunks] == ["Guide", "Guide > Cats", "Guide > Dogs > Walks"]
    assert chunks[2].text == "Dogs need walks twice a day."
    assert [c.id for c in chunks] == ["guide.md#0", "guide.md#1", "guide.md#2"]


def test_long_sections_are_packed_with_overlap():
    paras = [f"Paragraph {i} " + "x" * 50 for i in range(6)]
    chunks = chunk_markdown("# T\n\n" + "\n\n".join(paras), "t.md", max_chars=130)
    assert len(chunks) > 1
    for prev, nxt in zip(chunks, chunks[1:]):
        assert prev.text.split("\n\n")[-1] == nxt.text.split("\n\n")[0]


def test_tokenize_drops_stopwords_and_stems():
    assert tokenize("What happens when the buoys stopped reporting?") == ["happen", "buoy", "stopp", "report"]
    assert stem("2024") == "2024" and stem("is") == "is"


def test_bm25_prefers_rarer_matching_terms():
    bm25 = BM25().fit(["the cat sat", "the dog sat", "a dog and a dog"])
    scores = bm25.scores("dog")
    assert scores[0] == 0
    assert scores[2] > scores[1] > 0


def test_rrf_rewards_agreement():
    a = np.array([3.0, 2.0, 1.0])
    b = np.array([1.0, 3.0, 2.0])
    fused = reciprocal_rank_fusion([a, b])
    assert int(np.argmax(fused)) == 1  # ranked 2nd and 1st beats 1st and 3rd


@pytest.fixture(scope="module")
def index():
    return Index(load_corpus("data/corpus"))


@pytest.mark.parametrize("mode", ["bm25", "lsa", "hybrid"])
def test_search_finds_exact_fact(index, mode):
    top = index.search("Which database stores sensor readings?", k=3, mode=mode)
    assert any("TimescaleDB" in h.chunk.text for h in top)


def test_index_round_trips(index, tmp_path):
    path = tmp_path / "idx.json"
    index.save(path)
    loaded = Index.load(path)
    q = "parental leave"
    assert [h.chunk.id for h in loaded.search(q)] == [h.chunk.id for h in index.search(q)]


def test_eval_set_scores_well(index):
    # Regression guard: if a change to chunking or retrieval hurts quality, this fails.
    metrics = evaluate(index, load_examples("data/eval.jsonl"), mode="hybrid")
    assert metrics["recall@5"] >= 0.95
    assert metrics["mrr"] >= 0.85


def test_build_content_sends_search_results_with_citations(index):
    hits = index.search("parental leave", k=2)
    content = build_content("How long?", hits)
    assert [b["type"] for b in content] == ["search_result", "search_result", "text"]
    assert content[0]["source"] == hits[0].chunk.id
    assert content[0]["citations"] == {"enabled": True}


class FakeClient:
    """Stands in for anthropic.Anthropic so tests run offline and free."""

    def __init__(self, response):
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self._response = response

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


def _text(text, citations=None):
    return SimpleNamespace(type="text", text=text, citations=citations)


def test_answer_collects_citations(index):
    cite = SimpleNamespace(type="search_result_location", source="handbook.md#5",
                           title="Parental leave", cited_text="20 weeks")
    response = SimpleNamespace(
        stop_reason="end_turn",
        content=[SimpleNamespace(type="thinking"), _text("You get "), _text("20 weeks.", [cite])],
    )
    client = FakeClient(response)
    result = answer("How long is parental leave?", index.search("parental leave"), client=client)

    assert result.text == "You get 20 weeks."
    assert [c.source for c in result.citations] == ["handbook.md#5"]
    assert client.calls[0]["fallbacks"] == "default"


def test_answer_reports_refusal(index):
    client = FakeClient(SimpleNamespace(stop_reason="refusal", content=[]))
    assert answer("q", index.search("q"), client=client).refused
