"""Chunk index: dense matrix + BM25, with persistence."""
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from regrag.config import INDEX_DIR, PROCESSED
from regrag.ingestion.chunking import chunk_path, load_jsonl
from regrag.retrieval.embedders import Embedder
from regrag.retrieval.text import tokenize


class ChunkIndex:
    def __init__(self, chunks: list[dict], embeddings: np.ndarray) -> None:
        self.chunks = chunks
        self.embeddings = embeddings.astype(np.float32)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def dense_scores(self, query_vec: np.ndarray) -> np.ndarray:
        return self.embeddings @ query_vec

    def bm25_scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)

    def unit_chunks(self, unit_id: str) -> list[dict]:
        return [c for c in self.chunks if c["unit_id"] == unit_id]


def embedding_path(config: str, base: Path = INDEX_DIR) -> Path:
    return base / f"embeddings_{config}.npy"


def build_embeddings(config: str, embedder: Embedder, base: Path = INDEX_DIR) -> Path:
    chunks = load_jsonl(chunk_path(config))
    vectors = embedder.encode_passages([c["text"] for c in chunks])
    path = embedding_path(config, base)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors.astype(np.float16))
    return path


def load_index(
        config: str, processed: Path = PROCESSED, base: Path = INDEX_DIR) -> ChunkIndex:
    chunks = load_jsonl(chunk_path(config, processed))
    vectors = np.load(embedding_path(config, base))
    return ChunkIndex(chunks, vectors)
