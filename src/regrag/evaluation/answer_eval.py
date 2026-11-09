"""Answer-level evaluation: generation, LLM judging, citation metrics, refusal behavior."""
import gc
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd

from regrag import config
from regrag.evaluation.judge import citation_metrics, judge_correctness, judge_faithfulness
from regrag.evaluation.metrics import bootstrap_ci, paired_diff_ci, verdict
from regrag.evaluation.retrieval_eval import load_eval
from regrag.generation.backends import MLXBackend
from regrag.generation.rag import answer_question
from regrag.ingestion.chunking import load_jsonl
from regrag.retrieval.embedders import SentenceEmbedder
from regrag.retrieval.index import load_index
from regrag.retrieval.rerank import CrossEncoderReranker
from regrag.retrieval.retriever import Retriever

N_ANSWER_EVAL = 80
TOP_K = 5
METRICS = ["faithfulness", "correctness", "has_citation", "gold_cited", "cite_precision"]


def answers_path(name: str) -> Path:
    return config.RESULTS / f"answers_{name}.jsonl"


def judgments_path(name: str) -> Path:
    return config.RESULTS / f"judgments_{name}.jsonl"


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def done_ids(path: Path) -> set[str]:
    return {r["id"] for r in load_jsonl(path)} if path.exists() else set()


def subset(rows: list[dict]) -> list[dict]:
    rng = random.Random(config.SEED)
    return sorted(rng.sample(rows, min(N_ANSWER_EVAL, len(rows))), key=lambda r: r["id"])


def make_retriever(rewriter=None) -> Retriever:
    return Retriever(
        load_index(config.DEFAULT_CHUNKING), SentenceEmbedder(config.EMBED_MODEL),
        CrossEncoderReranker(config.RERANK_MODEL), rewriter)


def generate_stage(names: list[str], retriever: Retriever, min_score: float | None) -> None:
    rows = subset(load_eval())
    llm = MLXBackend(config.GEN_MODEL)
    config.RESULTS.mkdir(exist_ok=True)
    for name in names:
        path = answers_path(name)
        skip = done_ids(path)
        start = time.time()
        for n, row in enumerate(rows, start=1):
            if row["id"] in skip:
                continue
            hits = retriever.search(row["question"], k=TOP_K, config=name)
            threshold = min_score if name in ("C", "D") else None
            ans = answer_question(row["question"], hits, llm, min_score=threshold)
            append_jsonl(path, {
                "id": row["id"], "config": name, "answer": ans.text, "refused": ans.refused,
                "hits": [h.chunk for h in hits], "scores": [h.score for h in hits]})
            if n % 10 == 0:
                print(f"gen {name} {n}/{len(rows)} {time.time() - start:.0f}s", flush=True)
    del llm
    gc.collect()


def judge_stage(names: list[str]) -> None:
    gold = {r["id"]: r for r in load_eval()}
    judge = MLXBackend(config.JUDGE_MODEL)
    for name in names:
        out = judgments_path(name)
        skip = done_ids(out)
        start = time.time()
        for n, ans in enumerate(load_jsonl(answers_path(name)), start=1):
            if ans["id"] in skip:
                continue
            row = gold[ans["id"]]
            blocks = [f"[{i}] " + h["text"] for i, h in enumerate(ans["hits"], 1)]
            context = "\n\n".join(blocks)
            cites = citation_metrics(ans["answer"], ans["hits"], row["gold_unit"])
            if ans["refused"]:
                faith, corr = None, 0.0
            else:
                faith = judge_faithfulness(judge, context, ans["answer"])
                corr = judge_correctness(judge, row["question"], row["answer"], ans["answer"])
            gold_in_ctx = any(h["unit_id"] == row["gold_unit"] for h in ans["hits"])
            append_jsonl(out, {
                "id": ans["id"], "faithfulness": faith, "correctness": corr,
                "refused": ans["refused"], "gold_in_context": gold_in_ctx, **cites})
            if n % 10 == 0:
                print(f"judge {name} {n} {time.time() - start:.0f}s", flush=True)
    del judge
    gc.collect()


def report(names: list[str]) -> None:
    table = []
    per_name = {}
    for name in names:
        rows = load_jsonl(judgments_path(name))
        per_name[name] = {r["id"]: r for r in rows}
        entry = {"config": name, "n": len(rows)}
        entry["refusal_rate"] = sum(r["refused"] for r in rows) / len(rows)
        entry["gold_in_context"] = sum(r["gold_in_context"] for r in rows) / len(rows)
        for metric in METRICS:
            values = [r[metric] for r in rows if r.get(metric) is not None]
            low, high = bootstrap_ci(values)
            entry[metric] = sum(values) / len(values)
            entry[f"{metric}_lo"], entry[f"{metric}_hi"] = low, high
        table.append(entry)
    pd.DataFrame(table).to_csv(config.RESULTS / "answers_main.csv", index=False)
    pairs = []
    for i, a in enumerate(names):
        for b in names[:i]:
            for metric in ("faithfulness", "correctness", "gold_cited"):
                common = [
                    k for k in per_name[a]
                    if k in per_name[b] and per_name[a][k].get(metric) is not None
                    and per_name[b][k].get(metric) is not None]
                if len(common) < 10:
                    continue
                m, lo, hi = paired_diff_ci(
                    [per_name[a][k][metric] for k in common],
                    [per_name[b][k][metric] for k in common])
                pairs.append({"a": a, "b": b, "metric": metric, "diff": m, "lo": lo, "hi": hi,
                              "verdict": verdict(m, lo, hi)})
    pd.DataFrame(pairs).to_csv(config.RESULTS / "answers_paired.csv", index=False)
    print(pd.DataFrame(table).round(3).to_string())


def refusal_test(retriever: Retriever, min_score: float | None) -> None:
    """Out-of-scope questions: the system should refuse. Reported with and without the threshold."""
    path = config.EVAL_DIR / "out_of_scope.jsonl"
    questions = [r["question"] for r in load_jsonl(path)]
    llm = MLXBackend(config.GEN_MODEL)
    rows = []
    for name in ("B", "C"):
        for question in questions:
            hits = retriever.search(question, k=TOP_K, config=name)
            for threshold in (None, min_score) if name == "C" else (None,):
                ans = answer_question(question, hits, llm, min_score=threshold)
                rows.append({
                    "config": name, "threshold": threshold is not None,
                    "refused": ans.refused, "question": question})
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["config", "threshold"])["refused"].agg(["mean", "count"])
    summary.to_csv(config.RESULTS / "refusal_out_of_scope.csv")
    print(summary)


def calibrate_threshold(retriever: Retriever, quantile: float = 0.02) -> float:
    """Reranker score below which we refuse: low quantile of in-scope top-1 scores."""
    cached = config.RESULTS / "refusal_threshold.json"
    if cached.exists():
        return json.loads(cached.read_text())["threshold"]
    scores = sorted(
        retriever.search(r["question"], k=1, config="C")[0].score for r in load_eval())
    value = scores[int(quantile * len(scores))]
    cached.write_text(
        json.dumps({"quantile": quantile, "threshold": value, "n": len(scores)}))
    return value


def main(argv: list[str]) -> None:
    stage = argv[0] if argv else "all"
    names = argv[1].split(",") if len(argv) > 1 else ["A", "B", "C"]
    retriever = make_retriever()
    threshold = calibrate_threshold(retriever)
    print(f"refusal threshold: {threshold:.4f}")
    if stage in ("gen", "all"):
        generate_stage(names, retriever, threshold)
    if stage in ("judge", "all"):
        judge_stage(names)
    if stage in ("refusal", "all"):
        refusal_test(retriever, threshold)
    if stage in ("report", "all", "judge"):
        report(names)


if __name__ == "__main__":
    main(sys.argv[1:])
