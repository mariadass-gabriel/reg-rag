"""Cross-encoder reranking."""
from typing import Protocol


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, batch_size: int = 8) -> None:
        from sentence_transformers import CrossEncoder
        from regrag.retrieval.embedders import pick_device
        self.model = CrossEncoder(model_name, device=pick_device(), max_length=512)
        self.batch_size = batch_size

    def score(self, query: str, passages: list[str]) -> list[float]:
        pairs = [(query, p) for p in passages]
        scores = self.model.predict(
            pairs, batch_size=self.batch_size, show_progress_bar=False)
        return [float(s) for s in scores]


class OverlapReranker:
    """Token-overlap scorer used in tests."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        from regrag.retrieval.text import tokenize
        q = set(tokenize(query))
        return [len(q & set(tokenize(p))) / max(len(q), 1) for p in passages]
