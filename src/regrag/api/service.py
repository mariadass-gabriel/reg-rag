"""Service layer shared by the API and the command line."""
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass

from langchain_core.runnables import RunnableLambda

from regrag import config, obs
from regrag.generation.backends import LLM, make_backend, stream_text
from regrag.generation.rag import (
    REFUSAL,
    SYSTEM,
    Answer,
    answer_question,
    build_prompt,
    to_answer)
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

    def _retrieve(self, question: str, k: int, used: str, trace_config: dict | None) -> list:
        search = RunnableLambda(
            lambda q: self.retriever.search(q, k=k, config=used), name="retrieve")
        return search.invoke(question, config=trace_config)

    def ask_stream(
            self,
            question: str,
            k: int = 5,
            rag_config: str | None = None,
            trace_config: dict | None = None) -> Iterator[tuple[str, dict]]:
        used = rag_config or self.default_config
        start = time.time()
        hits = self._retrieve(question, k, used, trace_config)
        yield "step", {"action": "retrieve", "refs": [h.chunk["ref"] for h in hits]}
        threshold = self.min_score if used == "C" else None
        if not hits or (threshold is not None and hits[0].score < threshold):
            text = REFUSAL
            yield "token", {"text": text}
        else:
            parts = []
            # read by the backend on its first step, which runs before the first yield
            obs.CURRENT.set(trace_config)
            for part in stream_text(self.llm, SYSTEM, build_prompt(question, hits), 400):
                obs.CURRENT.set(None)
                parts.append(part)
                yield "token", {"text": part}
            text = "".join(parts).strip()
        answer = to_answer(text, hits)
        yield "done", {
            "answer": answer.text, "refused": answer.refused, "citations": answer.cited_refs,
            "config": used, "latency_s": round(time.time() - start, 3)}

    def ask(self, question: str, k: int = 5, rag_config: str | None = None) -> dict:
        used = rag_config or self.default_config
        start = time.time()
        hits = self._retrieve(question, k, used, obs.current())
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
    retriever = Retriever(index, embedder, reranker, rerank_depth=config.RERANK_DEPTH)
    raw = os.environ.get("REGRAG_MIN_SCORE")
    return RagService(retriever, llm or make_backend(), default, float(raw) if raw else None)
