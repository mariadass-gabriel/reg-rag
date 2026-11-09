import math

import pytest

from regrag.evaluation.metrics import (
    bootstrap_ci, ndcg_at_k, paired_diff_ci, reciprocal_rank, recall_at_k, verdict)
from regrag.retrieval.retriever import rrf, top_indices
from regrag.retrieval.text import tokenize


def test_tokenize_folds_accents_and_stopwords():
    assert tokenize("Les entit\u00e9s financi\u00e8res") == tokenize("entites financieres")
    assert "les" not in tokenize("les incidents")


def test_rrf_prefers_consensus():
    fused = rrf([[1, 2, 3], [3, 1, 4]])
    assert max(fused, key=fused.get) == 1


def test_top_indices_sorted():
    import numpy as np
    assert top_indices(np.array([0.1, 0.9, 0.5]), 2) == [1, 2]


@pytest.mark.parametrize("config", ["A", "B", "C"])
def test_configs_find_incident_article(retriever, config):
    hits = retriever.search("declarer incidents majeurs TIC autorite competente", 3, config)
    assert hits[0].chunk["unit_id"] == "dora:art_19"
    assert [h.rank for h in hits] == [1, 2, 3]


def test_config_d_requires_rewriter(retriever):
    with pytest.raises(ValueError):
        retriever.search("incidents", 3, "D")


def test_config_d_uses_rewriter(retriever):
    retriever.rewriter = lambda q: "homologation commission decision"
    hits = retriever.search("question vague", 2, "D")
    assert hits[0].chunk["unit_id"] == "anssi:p_10"


def test_metrics():
    rels = [0, 1, 0, 1]
    assert recall_at_k(rels, 1) == 0.0 and recall_at_k(rels, 2) == 1.0
    assert reciprocal_rank(rels, 10) == 0.5
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(rels, 4, 2) == pytest.approx(expected)


def test_bootstrap_and_paired():
    low, high = bootstrap_ci([1.0] * 20 + [0.0] * 20)
    assert low < 0.5 < high
    mean, lo, hi = paired_diff_ci([1.0] * 30, [0.0] * 30)
    assert mean == 1.0 and verdict(mean, lo, hi) == "better"
    assert verdict(0.0, -0.1, 0.1) == "not significant"
