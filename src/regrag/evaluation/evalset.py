"""Build the French evaluation set with a local LLM, then filter it with automatic checks."""
import json
import random
import re
import time

from regrag.config import EVAL_DIR, QUESTION_MODEL, SEED
from regrag.evaluation.splits import load_split
from regrag.generation.backends import LLM, MLXBackend
from regrag.generation.jsonutil import extract_json
from regrag.ingestion.chunking import chunk_path, load_jsonl
from regrag.retrieval.text import tokenize

SYSTEM = (
    "Tu aides a construire un jeu d'evaluation pour un systeme de questions-reponses "
    "sur la reglementation europeenne et francaise de cybersecurite.")
PROMPT = """Voici un extrait d'un texte reglementaire:

{passage}

Ecris 2 questions differentes, en francais, qu'un responsable conformite pourrait poser et \
dont la reponse se trouve uniquement dans cet extrait. Contraintes:
- chaque question doit etre comprehensible seule, sans mentionner "l'extrait", "le texte \
ci-dessus" ni un numero d'article;
- precise le sujet (DORA, NIS2 ou homologation) quand c'est utile;
- la reponse doit etre courte (1 a 3 phrases) et fidele a l'extrait.
Reponds uniquement avec du JSON: [{{"question": "...", "answer": "..."}}, \
{{"question": "...", "answer": "..."}}]"""
BANNED = re.compile(r"\b(extrait|ci-dessus|article\s+\d+|art\.\s*\d+)\b", re.I)


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(len(a | b), 1)


def validate(rows: list[dict], chunks_by_id: dict[str, dict]) -> tuple[list[dict], dict]:
    """Automatic checks: format, banned phrases, answer support, duplicates, gold presence."""
    kept: list[dict] = []
    stats = {"input": len(rows), "format": 0, "banned": 0, "unsupported": 0, "duplicate": 0,
             "missing_gold": 0}
    seen: list[set[str]] = []
    for row in rows:
        q, a = row["question"].strip(), row["answer"].strip()
        if not (25 <= len(q) <= 300) or not q.endswith("?") or len(a) < 10:
            stats["format"] += 1
            continue
        if BANNED.search(q):
            stats["banned"] += 1
            continue
        chunk = chunks_by_id.get(row["gold_chunk"])
        if chunk is None or chunk["unit_id"] != row["gold_unit"]:
            stats["missing_gold"] += 1
            continue
        answer_tokens = set(tokenize(a))
        passage_tokens = set(tokenize(chunk["text"]))
        if not answer_tokens or len(answer_tokens & passage_tokens) / len(answer_tokens) < 0.6:
            stats["unsupported"] += 1
            continue
        q_tokens = set(tokenize(q))
        if any(jaccard(q_tokens, s) > 0.7 for s in seen):
            stats["duplicate"] += 1
            continue
        seen.append(q_tokens)
        kept.append(row)
    stats["kept"] = len(kept)
    return kept, stats


def generate_candidates(llm: LLM, chunks: list[dict], log_every: int = 10) -> list[dict]:
    rows = []
    start = time.time()
    for n, chunk in enumerate(chunks, start=1):
        raw = llm.generate(SYSTEM, PROMPT.format(passage=chunk["text"]), max_tokens=350)
        data = extract_json(raw)
        if isinstance(data, dict):
            data = [data]
        for item in data if isinstance(data, list) else []:
            if isinstance(item, dict) and "question" in item and "answer" in item:
                rows.append({
                    "question": str(item["question"]), "answer": str(item["answer"]),
                    "gold_unit": chunk["unit_id"], "gold_chunk": chunk["chunk_id"],
                    "gold_ref": chunk["ref"], "gold_passage": chunk["text"]})
        if n % log_every == 0:
            print(f"chunk {n}/{len(chunks)} candidates={len(rows)} {time.time() - start:.0f}s",
                  flush=True)
    return rows


def main(review_size: int = 40) -> None:
    split = load_split()
    chunks = load_jsonl(chunk_path("article300"))
    pool = [c for c in chunks if c["unit_id"] in set(split["eval"])]
    pool = [c for c in pool if len(c["text"].split()) >= 40]
    print(f"eval chunks: {len(pool)}")
    llm = MLXBackend(QUESTION_MODEL)
    rows = generate_candidates(llm, pool)
    kept, stats = validate(rows, {c["chunk_id"]: c for c in chunks})
    rng = random.Random(SEED)
    rng.shuffle(kept)
    for i, row in enumerate(kept):
        row["id"] = f"q{i:03d}"
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with (EVAL_DIR / "eval.jsonl").open("w", encoding="utf8") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (EVAL_DIR / "to_review.jsonl").open("w", encoding="utf8") as handle:
        for row in kept[:review_size]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (EVAL_DIR / "validation_stats.json").write_text(json.dumps(stats, indent=1))
    print(stats)


if __name__ == "__main__":
    main()
