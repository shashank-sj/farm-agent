import json
from pathlib import Path

import pytest

from farm_agent.retrieval.hybrid import RetrievedChunk
from farm_agent.retrieval.index import Chunk
from farm_agent.tools import rag_tool
from farm_agent.tools.rag_tool import NOTHING_RELEVANT, FarmRAGTool

CALIBRATION = Path(__file__).parent.parent / "results" / "retrieval" / "relevance_cutoff.json"


class FakeRetriever:
    """Returns fixed scores, best first, like HybridRetriever.retrieve()."""

    def __init__(self, scores, reranker=True):
        self.scores = scores
        self.reranker = object() if reranker else None

    def retrieve(self, query, top_n=4):
        return [RetrievedChunk(Chunk(i, f"passage {i} about {query}", "guide.txt"), s)
                for i, s in enumerate(self.scores[:top_n])]


def make_tool(tmp_path, scores, reranker=True):
    tool = FarmRAGTool(index_path=str(tmp_path), min_rerank_score=0.0, min_dense_score=0.5)
    tool._retriever = FakeRetriever(scores, reranker)
    return tool


def test_passages_below_the_cutoff_are_not_shown(tmp_path):
    text, sources = make_tool(tmp_path, [6.1, 2.0, -0.5, -7.0]).search("aphids on mustard")
    assert [s.n for s in sources] == [1, 2]
    assert "[1]" in text and "[2]" in text and "[3]" not in text


def test_nothing_relevant_tells_the_model_so(tmp_path):
    text, sources = make_tool(tmp_path, [-3.0, -6.0, -9.0, -10.0]).search("who won the IPL final")
    assert sources == [] and text == NOTHING_RELEVANT


def test_without_a_reranker_the_cosine_cutoff_applies(tmp_path):
    tool = make_tool(tmp_path, [0.81, 0.62, 0.48, 0.30], reranker=False)
    assert [h.score for h in tool.relevant_hits("q")] == [0.81, 0.62]


def test_cutoffs_can_be_set_in_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_MIN_RERANK_SCORE", "-2.5")
    monkeypatch.setenv("RAG_MIN_DENSE_SCORE", "")          # empty → calibrated default
    tool = FarmRAGTool(index_path=str(tmp_path))
    assert tool.min_rerank_score == -2.5 and tool.min_dense_score == rag_tool.MIN_DENSE_SCORE


@pytest.mark.skipif(not CALIBRATION.exists(), reason="no recorded calibration")
def test_cutoffs_match_the_recorded_calibration():
    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    assert rag_tool.MIN_RERANK_SCORE == calibration["rerank"]["cutoff"]
    assert rag_tool.MIN_DENSE_SCORE == calibration["dense"]["cutoff"]
