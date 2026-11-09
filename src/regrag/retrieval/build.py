"""CLI: embed all chunk configurations. Usage: python -m regrag.retrieval.build."""
import time

from regrag.config import EMBED_MODEL
from regrag.ingestion.chunking import CHUNKINGS
from regrag.retrieval.embedders import SentenceEmbedder
from regrag.retrieval.index import build_embeddings


def main() -> None:
    embedder = SentenceEmbedder(EMBED_MODEL)
    for config in CHUNKINGS:
        start = time.time()
        path = build_embeddings(config, embedder)
        print(f"{config}: {path.name} in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
