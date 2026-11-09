"""Service layer shared by the API and the command line."""
import os
import time
from dataclasses import dataclass

from regrag import config
from regrag.generation.backends import LLM, make_backend
from regrag.generation.rag import Answer, answer_question
from regrag.retrieval.embedders import Embedder, SentenceEmbedder
from regrag.retrieval.index import load_index
from regrag.retrieval.rerank import CrossEncoderReranker, Reranker
from regrag.retrieval.retriever import Retriever


@dataclass
class RagService:
    retriever: Retriever
    llm: LLM
    default_config: str = "C"
    min_score: float | None = None

    def ask(self, question: str, k: int = 5, rag_config: str | None = None) -> dict:
        used = rag_config or self.default_config
        start = time.time()
        hits = self.retriever.search(question, k=k, config=used)
        threshold = self.min_score if used == "C" else None
        answer: Answer = answer_question(question, hits, self.llm, min_score=threshold)
        return {
            "answer": answer.text,
            "refused": answer.refused,
            "citations": answer.cited_refs,
            "config": used,
            "passages": [
                {"ref": h.chunk["ref"], "chunk_id": h.chunk["chunk_id"], "score": h.score,
                 "text": h.chunk["text"]}
                for h in hits],
            "latency_s": round(time.time() - start, 3)}


def build_service(
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        llm: LLM | None = None) -> RagService:
    embedder = embedder or SentenceEmbedder(config.EMBED_MODEL)
    default = config.DEFAULT_CONFIG
    if reranker is None and default in ("C", "D"):
        reranker = CrossEncoderReranker(config.RERANK_MODEL)
    index = load_index(config.DEFAULT_CHUNKING)
    retriever = Retriever(index, embedder, reranker)
    raw = os.environ.get("REGRAG_MIN_SCORE")
    return RagService(retriever, llm or make_backend(), default, float(raw) if raw else None)
