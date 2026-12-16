"""Quality of config C for several rerank depths, on all eval questions.

Writes results/rerank_depth.json only; the published result files are not touched.
"""
import json

from regrag.config import EMBED_MODEL, RERANK_MODEL, RESULTS
from regrag.evaluation.metrics import paired_diff_ci, verdict
from regrag.evaluation.retrieval_eval import load_eval, per_question, summarize
from regrag.retrieval.embedders import SentenceEmbedder
from regrag.retrieval.index import load_index
from regrag.retrieval.rerank import CrossEncoderReranker
from regrag.retrieval.retriever import Retriever

DEPTHS = [20, 10, 5]


def main() -> None:
    rows = load_eval()
    index = load_index("article300")
    embedder, reranker = SentenceEmbedder(EMBED_MODEL), CrossEncoderReranker(RERANK_MODEL)
    out, base = [], []
    for depth in DEPTHS:
        retriever = Retriever(index, embedder, reranker, rerank_depth=depth)
        scores = per_question(retriever, rows, "C")
        base = base or scores
        summary = summarize(scores)
        entry = {"depth": depth, "n": len(rows)}
        for metric in ("recall@5", "mrr"):
            entry[metric] = round(summary[metric], 3)
            diff, low, high = paired_diff_ci(
                [r[metric] for r in scores], [r[metric] for r in base])
            entry[f"{metric}_vs_20"] = {
                "diff": round(diff, 3), "lo": round(low, 3), "hi": round(high, 3),
                "verdict": verdict(diff, low, high)}
        out.append(entry)
        print(json.dumps(entry), flush=True)
    (RESULTS / "rerank_depth.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
