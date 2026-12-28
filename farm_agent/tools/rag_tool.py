"""FarmRAGTool — hybrid search (BM25 + FAISS + cross-encoder) over the farm knowledge base.

Passages scoring below a relevance cut-off are not shown to the LLM. Without one,
a question the knowledge base doesn't cover still gets its 4 "best" passages,
labelled as knowledge-base facts with numbers to cite, and the model tends to
answer from them. With it, the model is told plainly that nothing relevant was
found, and can use web search or say so.
"""

import logging
import os
import threading
from typing import Optional, Type

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from farm_agent.agri_qa import DATASET_ID as QA_DATASET_ID
from farm_agent.retrieval.embedder import DEFAULT_EMBED_MODEL
from farm_agent.retrieval.reranker import DEFAULT_RERANK_MODEL
from farm_agent.tools.sources import Source

logger = logging.getLogger("farm-tools")

DEFAULT_INDEX_PATH = "data/rag_index"

# Relevance cut-offs, from scripts/calibrate_relevance.py (results/retrieval/relevance_cutoff.md):
# the score that keeps 99% of the correct answers served in the top 4 on the 1,922-question
# benchmark. Each depends on its model — re-run the calibration when changing one; a test
# checks these match the recorded calibration.
MIN_RERANK_SCORE = -7.25   # cross-encoder score (normal serving)
MIN_DENSE_SCORE = 0.63    # cosine similarity (dense-only fallback, when the re-ranker can't load)

NOTHING_RELEVANT = (
    "Nothing in the knowledge base is relevant enough to this query. Don't present general knowledge "
    "as coming from the knowledge base. For current prices, laws or schemes, try farm_web_search; "
    "otherwise tell the farmer the knowledge base doesn't cover this and suggest their local KVK."
)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name) or ""       # empty value in .env → default
    return float(value) if value.strip() else default


class RAGInput(BaseModel):
    query: str = Field(description="Farming question to search the knowledge base for")


class FarmRAGTool:
    """Retrieval over the farm knowledge base built by scripts/build_rag_index.py."""

    def __init__(
        self,
        index_path: str = DEFAULT_INDEX_PATH,
        top_n: int = 4,
        use_reranker: bool = True,
        embed_model: str = DEFAULT_EMBED_MODEL,
        rerank_model: str = DEFAULT_RERANK_MODEL,
        min_rerank_score: Optional[float] = None,
        min_dense_score: Optional[float] = None,
    ):
        self.index_path = index_path
        self.top_n = top_n
        self.use_reranker = use_reranker and os.getenv("RAG_DISABLE_RERANKER", "") != "1"
        self.embed_model = embed_model
        self.rerank_model = rerank_model
        self.min_rerank_score = (min_rerank_score if min_rerank_score is not None
                                 else _env_float("RAG_MIN_RERANK_SCORE", MIN_RERANK_SCORE))
        self.min_dense_score = (min_dense_score if min_dense_score is not None
                                else _env_float("RAG_MIN_DENSE_SCORE", MIN_DENSE_SCORE))
        self._retriever = None
        self.unavailable_reason = ""
        self._load_lock = threading.Lock()   # warm-up thread vs first request

    def get_retriever(self):
        """Lazy-load (app.py warms it up in the background) so start-up isn't blocked on model downloads."""
        with self._load_lock:
            return self._get_retriever_unlocked()

    def _get_retriever_unlocked(self):
        if self._retriever is None and not self.unavailable_reason:
            try:
                from farm_agent.retrieval.embedder import SentenceTransformerEmbedder
                from farm_agent.retrieval.hybrid import HybridRetriever
                from farm_agent.retrieval.index import KnowledgeIndex

                if not KnowledgeIndex.exists(self.index_path):
                    self.unavailable_reason = f"no index at {self.index_path} (run scripts/build_rag_index.py)"
                    logger.warning(f"RAG unavailable: {self.unavailable_reason}")
                    return None
                index = KnowledgeIndex.load(self.index_path, expected_embedding_model=self.embed_model)
                embedder = SentenceTransformerEmbedder(self.embed_model)
                reranker = None
                if self.use_reranker:
                    from farm_agent.retrieval.reranker import CrossEncoderReranker
                    reranker = CrossEncoderReranker(self.rerank_model)
                self._retriever = HybridRetriever(index, embedder, reranker)
                logger.info(f"RAG index loaded ✓ ({len(index.chunks)} chunks, reranker={'on' if reranker else 'off'})")
            except Exception as e:
                self.unavailable_reason = f"init error: {e}"
                logger.error(f"RAG init error: {e}")
        return self._retriever

    def warm_up(self) -> bool:
        """Load the index and models now instead of on the first question."""
        return self.get_retriever() is not None

    def is_available(self) -> bool:
        return self.get_retriever() is not None

    def run(self, query: str) -> str:
        return self.search(query)[0]

    def relevant_hits(self, query: str) -> list:
        """The top passages for `query` that clear the relevance cut-off (best first).
        Raises if the knowledge base isn't loaded; search() handles that case."""
        retriever = self.get_retriever()
        if retriever is None:
            raise RuntimeError(f"knowledge base unavailable: {self.unavailable_reason}")
        hits = retriever.retrieve(query, top_n=self.top_n)
        # Without a re-ranker the retriever serves dense results, scored by cosine similarity.
        cutoff = self.min_rerank_score if retriever.reranker is not None else self.min_dense_score
        kept = [h for h in hits if h.score >= cutoff]
        if len(kept) < len(hits):
            logger.info("farm_rag: %d of %d passages below the relevance cut-off %.2f",
                        len(hits) - len(kept), len(hits), cutoff)
        return kept

    def search(self, query: str, start: int = 1) -> tuple[str, list[Source]]:
        """Passages numbered from `start` (the agent continues the numbering across
        tool calls, so every [n] in one answer is unique), plus what each number
        points to."""
        retriever = self.get_retriever()
        if retriever is None:
            return "Knowledge base not available right now. Answer only if another tool can help; otherwise say so.", []
        try:
            hits = self.relevant_hits(query)
        except Exception as e:
            logger.error("RAG search error: %s", e)
            return "Knowledge base search failed for this query.", []
        if not hits:
            return NOTHING_RELEVANT, []
        return format_hits(hits, start), [source_for_chunk(n, hit.chunk) for n, hit in enumerate(hits, start)]

    def as_tool(self) -> BaseTool:
        rag_instance = self

        class _RAGTool(BaseTool):
            name: str = "farm_rag"
            description: str = (
                "Search the farm knowledge base for detailed information about: "
                "crop cultivation, soil health, fertilizers, irrigation, pest and disease "
                "management, organic farming, and government farming schemes. "
                "Use this for any farming how-to questions."
            )
            args_schema: Type[BaseModel] = RAGInput

            def _run(self, query: str) -> str:
                return rag_instance.run(query)

        return _RAGTool()


def format_hits(hits, start: int = 1) -> str:
    """Numbered passages so the LLM can cite them as [1], [2]…"""
    blocks = ["From the knowledge base (cite passages by their number, e.g. [1]):"]
    for n, hit in enumerate(hits, start):
        blocks.append(f"[{n}] (source: {hit.chunk.source})\n{hit.chunk.text.strip()}")
    return "\n\n".join(blocks)


def source_for_chunk(n: int, chunk) -> Source:
    """How a knowledge-base passage is shown in the answer's Sources list."""
    meta = chunk.metadata or {}
    text = chunk.text.strip()
    if meta.get("kind") == "qa":
        first_line = text.splitlines()[0] if text else ""
        question = first_line.removeprefix("Q:").strip()
        if len(question) > 90:
            question = question[:87].rstrip() + "…"
        if chunk.source == QA_DATASET_ID:
            return Source(n, "KisanVaani agriculture Q&A", f"https://huggingface.co/datasets/{QA_DATASET_ID}",
                          f"“{question}”" if question else None, text)
        return Source(n, f"Q&A ({chunk.source})", None, f"“{question}”" if question else None, text)
    page = meta.get("page")
    return Source(n, chunk.source, None, f"p. {page}" if page else None, text)
