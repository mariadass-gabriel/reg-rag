"""Retrieval non-regression on a fixed subset of 30 evaluation questions, without any LLM.

Thresholds come from the values measured on these 30 questions on 2026-12-17, not from the
published full-set figures, which are quoted for reference only (results/retrieval_main.md):

  config  measured recall@5 / MRR   published on 249 questions
  B       1.000 / 0.928             0.968 / 0.843
  C       1.000 / 0.967             0.988 / 0.917

Margins: one question out of 30 is 0.033 of recall@5, so 0.96 tolerates one lost question and
fails on two. The MRR margin of 0.03 is about one question falling from rank 1 to out of the
top ten. It is there because recall@5 is saturated on this subset.

The CI test uses query vectors frozen by scripts/make_regression_vectors.py (47 kB): it checks
the index, BM25, the fusion and the chunks, but neither the embedding model nor the reranker.
Those are checked by the local test: REGRAG_LOCAL_TESTS=1, with both models in the cache.
"""
import os

import numpy as np
import pytest

from regrag import config
from regrag.evaluation.retrieval_eval import per_question
from regrag.ingestion.chunking import load_jsonl
from regrag.retrieval.index import load_index
from regrag.retrieval.retriever import Retriever

FIXTURE = config.ROOT / "tests" / "data" / "regression_queries.npz"
FLOORS = {"B": {"recall@5": 0.96, "mrr": 0.89}, "C": {"recall@5": 0.96, "mrr": 0.93}}


class FrozenEmbedder:
    def __init__(self, vectors: dict[str, np.ndarray]) -> None:
        self.vectors = vectors

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.vectors[t] for t in texts])

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError("the index is loaded from data/index")


def subset() -> tuple[list[dict], np.ndarray]:
    saved = np.load(FIXTURE)
    assert str(saved["model"]) == config.EMBED_MODEL, "regenerate the frozen query vectors"
    rows = {r["id"]: r for r in load_jsonl(config.EVAL_DIR / "eval.jsonl")}
    return [rows[i] for i in saved["ids"].tolist()], saved["vectors"].astype(np.float32)


def check(retriever: Retriever, rows: list[dict], name: str) -> None:
    scores = per_question(retriever, rows, name)
    for metric, floor in FLOORS[name].items():
        value = sum(s[metric] for s in scores) / len(scores)
        assert value >= floor, f"config {name}: {metric} {value:.3f} is below {floor}"


def test_hybrid_retrieval_does_not_regress():
    rows, vectors = subset()
    assert len(rows) == 30
    embedder = FrozenEmbedder({r["question"]: v for r, v in zip(rows, vectors)})
    check(Retriever(load_index(config.DEFAULT_CHUNKING), embedder), rows, "B")


@pytest.mark.skipif(
    os.environ.get("REGRAG_LOCAL_TESTS") != "1",
    reason="needs the embedding and reranking models: local runs only")
def test_embedder_and_reranker_do_not_regress():
    from regrag.retrieval.embedders import SentenceEmbedder
    from regrag.retrieval.rerank import CrossEncoderReranker
    rows, frozen = subset()
    embedder = SentenceEmbedder(config.EMBED_MODEL)
    fresh = embedder.encode_queries([r["question"] for r in rows])
    assert (fresh * frozen).sum(axis=1).min() > 0.999, "the embedder no longer matches"
    retriever = Retriever(
        load_index(config.DEFAULT_CHUNKING), embedder,
        CrossEncoderReranker(config.RERANK_MODEL))
    check(retriever, rows, "C")
