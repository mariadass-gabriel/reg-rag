"""Retrieval evaluation: A/B/C(/D) comparison and sensitivity studies. Writes results/."""
import json
import sys
import time
from pathlib import Path

import pandas as pd

from regrag.config import EMBED_MODEL, EVAL_DIR, INDEX_DIR, RERANK_MODEL, RESULTS
from regrag.evaluation.metrics import (
    bootstrap_ci, paired_diff_ci, relevance, retrieval_scores, verdict)
from regrag.ingestion.chunking import CHUNKINGS, load_jsonl
from regrag.retrieval.embedders import SentenceEmbedder
from regrag.retrieval.index import load_index
from regrag.retrieval.rerank import CrossEncoderReranker
from regrag.retrieval.retriever import Retriever

METRICS = ["recall@1", "recall@3", "recall@5", "recall@10", "mrr", "ndcg@5"]


def load_eval(path: Path = EVAL_DIR / "eval.jsonl") -> list[dict]:
    return load_jsonl(path)


def per_question(retriever: Retriever, rows: list[dict], config: str, k: int = 10) -> list[dict]:
    out = []
    for row in rows:
        hits = retriever.search(row["question"], k=k, config=config)
        chunks = [h.chunk for h in hits]
        gold = {row["gold_unit"]}
        n_rel = len(retriever.index.unit_chunks(row["gold_unit"]))
        scores = retrieval_scores(relevance(chunks, gold), n_rel)
        scores["id"] = row["id"]
        scores["doc"] = row["gold_unit"].split(":")[0]
        out.append(scores)
    return out


def summarize(per_q: list[dict]) -> dict[str, float]:
    summary = {}
    for metric in METRICS:
        values = [r[metric] for r in per_q]
        low, high = bootstrap_ci(values)
        summary[metric] = sum(values) / len(values)
        summary[f"{metric}_lo"] = low
        summary[f"{metric}_hi"] = high
    return summary


def fmt(summary: dict, metric: str) -> str:
    return f"{summary[metric]:.3f} [{summary[f'{metric}_lo']:.3f}, {summary[f'{metric}_hi']:.3f}]"


def run(configs: list[str], rewriter=None) -> None:
    rows = load_eval()
    embedder = SentenceEmbedder(EMBED_MODEL)
    reranker = CrossEncoderReranker(RERANK_MODEL)
    RESULTS.mkdir(exist_ok=True)
    start = time.time()
    main_pq: dict[str, list[dict]] = {}
    index = load_index("article300")
    retriever = Retriever(index, embedder, reranker, rewriter)
    for config in configs:
        main_pq[config] = per_question(retriever, rows, config)
        print(f"main {config} done {time.time() - start:.0f}s", flush=True)
    table = pd.DataFrame([{"config": c, **summarize(pq)} for c, pq in main_pq.items()])
    table.to_csv(RESULTS / "retrieval_main.csv", index=False)
    md = ["| Config | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
    for _, r in table.iterrows():
        cells = " | ".join(fmt(r, m) for m in METRICS)
        md.append(f"| {r.config} | {cells} |")
    pairs = []
    names = list(main_pq)
    for i, a in enumerate(names):
        for b in names[:i]:
            for metric in ("recall@5", "mrr"):
                m, lo, hi = paired_diff_ci(
                    [r[metric] for r in main_pq[a]], [r[metric] for r in main_pq[b]])
                pairs.append({
                    "a": a, "b": b, "metric": metric, "diff": m, "lo": lo, "hi": hi,
                    "verdict": verdict(m, lo, hi)})
    pd.DataFrame(pairs).to_csv(RESULTS / "retrieval_paired.csv", index=False)
    (RESULTS / "retrieval_main.md").write_text("\n".join(md) + "\n")
    (RESULTS / "retrieval_per_question.json").write_text(json.dumps(main_pq))
    by_doc = pd.DataFrame([r for pq in [main_pq[c] for c in names] for r in pq])
    by_doc["config"] = [c for c in names for _ in main_pq[c]]
    by_doc.groupby(["config", "doc"])[METRICS].mean().round(3).to_csv(
        RESULTS / "retrieval_by_doc.csv")
    sens = []
    for chunking in CHUNKINGS:
        idx = load_index(chunking)
        ret = Retriever(idx, embedder, reranker, rewriter)
        for config in [c for c in names if c != "D"]:
            s = summarize(per_question(ret, rows, config))
            sens.append({"chunking": chunking, "n_chunks": len(idx.chunks), "config": config, **s})
        print(f"sensitivity {chunking} done {time.time() - start:.0f}s", flush=True)
    pd.DataFrame(sens).to_csv(RESULTS / "sensitivity_chunking.csv", index=False)
    depth = []
    for rd in (5, 10, 20, 40):
        ret = Retriever(index, embedder, reranker, rewriter, rerank_depth=rd)
        s = summarize(per_question(ret, rows, "C"))
        depth.append({"rerank_depth": rd, **s})
    pd.DataFrame(depth).to_csv(RESULTS / "sensitivity_rerank_depth.csv", index=False)
    print(f"index={INDEX_DIR.name} total {time.time() - start:.0f}s")


if __name__ == "__main__":
    run(sys.argv[1].split(",") if len(sys.argv) > 1 else ["A", "B", "C"])
