"""Retrieval metrics on binary, unit-level relevance."""
import math


def relevance(hits: list[dict], gold_units: set[str]) -> list[int]:
    return [1 if h["unit_id"] in gold_units else 0 for h in hits]


def recall_at_k(rels: list[int], k: int) -> float:
    """1.0 when at least one gold unit appears in the top k (single-gold questions)."""
    return 1.0 if any(rels[:k]) else 0.0


def reciprocal_rank(rels: list[int], k: int) -> float:
    for position, rel in enumerate(rels[:k], start=1):
        if rel:
            return 1.0 / position
    return 0.0


def ndcg_at_k(rels: list[int], k: int, n_relevant: int) -> float:
    dcg = sum(rel / math.log2(pos + 1) for pos, rel in enumerate(rels[:k], start=1))
    ideal = sum(1 / math.log2(pos + 1) for pos in range(1, min(k, max(n_relevant, 1)) + 1))
    return dcg / ideal if ideal else 0.0


def retrieval_scores(
        rels: list[int], n_relevant: int, ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict[str, float]:
    scores = {f"recall@{k}": recall_at_k(rels, k) for k in ks}
    top = max(ks)
    scores["mrr"] = reciprocal_rank(rels, top)
    scores["ndcg@5"] = ndcg_at_k(rels, 5, n_relevant)
    return scores


def mean_scores(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}


def bootstrap_ci(
        values: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean."""
    import random
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def paired_diff_ci(
        a: list[float], b: list[float], n_boot: int = 2000, seed: int = 42
) -> tuple[float, float, float]:
    """Mean of (a - b) with a 95% paired bootstrap interval."""
    import random
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    return sum(diffs) / n, means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def verdict(mean: float, low: float, high: float) -> str:
    if low > 0:
        return "better"
    if high < 0:
        return "worse"
    return "not significant"
