"""Synthetic training pairs for the rewriter, built only from units outside the eval split."""
import json
import random
import time

from regrag import config
from regrag.evaluation.splits import load_split
from regrag.generation.backends import MLXBackend
from regrag.generation.jsonutil import extract_json
from regrag.ingestion.chunking import chunk_path, load_jsonl
from regrag.lora.rewriter import SYSTEM as REWRITER_SYSTEM

N_CHUNKS = 100
N_VALID = 20
LORA_DIR = config.DATA / "lora"
TEACHER_PROMPT = """Voici un extrait d'un texte reglementaire:

{passage}

Ecris 2 paires. Pour chacune: "question" = une question courte, informelle, comme la poserait \
un non-juriste, sans vocabulaire juridique ni numero d'article; "query" = une requete de \
recherche formelle de 15 a 25 mots reprenant le vocabulaire exact de l'extrait. \
Reponds uniquement en JSON: [{{"question": "...", "query": "..."}}, \
{{"question": "...", "query": "..."}}]"""


def to_example(question: str, query: str) -> dict:
    return {"messages": [
        {"role": "system", "content": REWRITER_SYSTEM},
        {"role": "user", "content": question},
        {"role": "assistant", "content": query}]}


def check_no_leak(train_rows: list[dict], eval_units: set[str], eval_questions: set[str]) -> dict:
    units = {r["unit_id"] for r in train_rows}
    questions = {r["question"].strip().lower() for r in train_rows}
    report = {
        "train_units": len(units), "unit_overlap": len(units & eval_units),
        "question_overlap": len(questions & eval_questions)}
    if report["unit_overlap"] or report["question_overlap"]:
        raise RuntimeError(f"train/eval leak: {report}")
    return report


def main() -> None:
    split = load_split()
    chunks = [c for c in load_jsonl(chunk_path(config.DEFAULT_CHUNKING))
              if c["unit_id"] in set(split["train"]) and len(c["text"].split()) >= 40]
    rng = random.Random(config.SEED)
    rng.shuffle(chunks)
    chunks = chunks[:N_CHUNKS]
    teacher = MLXBackend(config.GEN_MODEL)
    rows = []
    start = time.time()
    for n, chunk in enumerate(chunks, start=1):
        raw = teacher.generate("Tu aides a construire des donnees d'entrainement.",
                               TEACHER_PROMPT.format(passage=chunk["text"]), max_tokens=300)
        data = extract_json(raw)
        for item in data if isinstance(data, list) else []:
            if isinstance(item, dict) and item.get("question") and item.get("query"):
                rows.append({"question": str(item["question"]), "query": str(item["query"]),
                             "unit_id": chunk["unit_id"], "chunk_id": chunk["chunk_id"]})
        if n % 20 == 0:
            print(f"teacher {n}/{len(chunks)} pairs={len(rows)} {time.time() - start:.0f}s",
                  flush=True)
    eval_rows = load_jsonl(config.EVAL_DIR / "eval.jsonl")
    report = check_no_leak(
        rows, set(split["eval"]), {r["question"].strip().lower() for r in eval_rows})
    LORA_DIR.mkdir(parents=True, exist_ok=True)
    rng.shuffle(rows)
    valid, train = rows[:N_VALID], rows[N_VALID:]
    for name, part in (("train", train), ("valid", valid)):
        with (LORA_DIR / f"{name}.jsonl").open("w", encoding="utf8") as handle:
            for r in part:
                handle.write(json.dumps(to_example(r["question"], r["query"]),
                                        ensure_ascii=False) + "\n")
    with (LORA_DIR / "pairs_with_sources.jsonl").open("w", encoding="utf8") as handle:
        for r in rows:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    report.update({"n_train": len(train), "n_valid": len(valid)})
    (LORA_DIR / "leak_report.json").write_text(json.dumps(report, indent=1))
    print(report)


if __name__ == "__main__":
    main()
