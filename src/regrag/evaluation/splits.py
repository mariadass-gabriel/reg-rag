"""Deterministic unit-level split: LoRA training pool vs evaluation pool (no overlap)."""
import json
import random

from regrag.config import EVAL_DIR, PROCESSED, SEED
from regrag.ingestion.chunking import load_jsonl

EVAL_FRACTION = 0.4


def make_split(seed: int = SEED) -> dict[str, list[str]]:
    units = [u["unit_id"] for u in load_jsonl(PROCESSED / "units.jsonl")]
    rng = random.Random(seed)
    shuffled = sorted(units)
    rng.shuffle(shuffled)
    cut = int(len(shuffled) * EVAL_FRACTION)
    return {"eval": sorted(shuffled[:cut]), "train": sorted(shuffled[cut:])}


def load_split() -> dict[str, list[str]]:
    path = EVAL_DIR / "split.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(make_split(), indent=1))
    return json.loads(path.read_text())
