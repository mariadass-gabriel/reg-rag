"""Retrieval configurations: A dense, B hybrid (RRF), C hybrid + reranker, D rewritten query."""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from regrag.retrieval.embedders import Embedder
from regrag.retrieval.index import ChunkIndex
from regrag.retrieval.rerank import Reranker

RRF_K = 60


@dataclass
class Hit:
    chunk: dict
    score: float
    rank: int


def rrf(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal rank fusion over several ranked lists of chunk indices."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for position, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + position + 1)
    return fused


def top_indices(scores: np.ndarray, n: int) -> list[int]:
    n = min(n, len(scores))
    part = np.argpartition(-scores, n - 1)[:n]
    return [int(i) for i in part[np.argsort(-scores[part])]]


class Retriever:
    def __init__(
            self,
            index: ChunkIndex,
            embedder: Embedder,
            reranker: Reranker | None = None,
            rewriter: Callable[[str], str] | None = None,
            pool: int = 50,
            rerank_depth: int = 20) -> None:
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.rewriter = rewriter
        self.pool = pool
        self.rerank_depth = rerank_depth
        self._qcache: dict[str, np.ndarray] = {}

    def _qvec(self, text: str) -> np.ndarray:
        if text not in self._qcache:
            self._qcache[text] = self.embedder.encode_queries([text])[0]
        return self._qcache[text]

    def _dense(self, query: str, n: int) -> tuple[list[int], list[float]]:
        scores = self.index.dense_scores(self._qvec(query))
        order = top_indices(scores, n)
        return order, [float(scores[i]) for i in order]

    def _hybrid(self, query: str) -> tuple[list[int], list[float]]:
        dense, _ = self._dense(query, self.pool)
        lexical = top_indices(self.index.bm25_scores(query), self.pool)
        fused = rrf([dense, lexical])
        order = sorted(fused, key=lambda i: -fused[i])
        return order, [fused[i] for i in order]

    def search(self, query: str, k: int = 5, config: str = "C") -> list[Hit]:
        """A: dense, B: hybrid, C: hybrid + reranker, D: C with a rewritten query."""
        if config == "A":
            return self._hits(*self._dense(query, k))
        retrieval_query = query
        if config == "D":
            if self.rewriter is None:
                raise ValueError("config D needs a rewriter")
            retrieval_query = f"{query} {self.rewriter(query)}"
        order, scores = self._hybrid(retrieval_query)
        if config == "B":
            return self._hits(order[:k], scores[:k])
        if self.reranker is None:
            raise ValueError(f"config {config} needs a reranker")
        pool = order[:self.rerank_depth]
        rerank_scores = self.reranker.score(query, [self.index.chunks[i]["text"] for i in pool])
        ranked = sorted(zip(pool, rerank_scores), key=lambda x: -x[1])[:k]
        if len(ranked) < k:
            # shallow rerank depth: complete with the next fused candidates
            rest = zip(order[len(pool):k], scores[len(pool):k])
            ranked += list(rest)
        return self._hits([i for i, _ in ranked], [s for _, s in ranked])

    def _hits(self, order: list[int], scores: list[float]) -> list[Hit]:
        return [
            Hit(self.index.chunks[i], s, r + 1)
            for r, (i, s) in enumerate(zip(order, scores))]
