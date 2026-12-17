"""Freeze the query vectors of a fixed subset of the evaluation set for the regression test.

  python scripts/make_regression_vectors.py      (needs the embedding model in the cache)

Run it again only after a deliberate change of embedding model or evaluation set, then revisit
the thresholds in tests/test_regression.py.
"""
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from regrag import config  # noqa: E402
from regrag.ingestion.chunking import load_jsonl  # noqa: E402
from regrag.retrieval.embedders import SentenceEmbedder  # noqa: E402

SUBSET = 30
OUT = ROOT / "tests" / "data" / "regression_queries.npz"


def main() -> None:
    rows = load_jsonl(config.EVAL_DIR / "eval.jsonl")
    chosen = random.Random(config.SEED).sample(rows, SUBSET)
    vectors = SentenceEmbedder(config.EMBED_MODEL).encode_queries([r["question"] for r in chosen])
    OUT.parent.mkdir(exist_ok=True)
    np.savez(
        OUT, ids=np.array([r["id"] for r in chosen]), vectors=vectors.astype(np.float16),
        model=np.array(config.EMBED_MODEL))
    print(f"{OUT.name}: {OUT.stat().st_size} bytes, {vectors.shape}")


if __name__ == "__main__":
    main()
