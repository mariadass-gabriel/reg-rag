"""Split units into retrievable chunks. Each chunk keeps its source unit for citations."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from regrag.config import DOCS, PROCESSED
from regrag.ingestion.parse import Unit

CHUNKINGS = {
    "article300": {"mode": "unit", "size": 300, "overlap": 0},
    "fixed120": {"mode": "window", "size": 120, "overlap": 30},
    "fixed200": {"mode": "window", "size": 200, "overlap": 50}}


@dataclass
class Chunk:
    chunk_id: str
    doc: str
    unit_id: str
    ref: str
    title: str
    section: str
    part: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def unit_ref(unit: Unit) -> str:
    """Human readable citation label, e.g. 'DORA art. 19' or 'ANSSI p. 21'."""
    name = DOCS[unit.doc]["title"]
    if unit.kind == "article":
        return f"{name} art. {unit.number}"
    if unit.kind == "annex":
        return f"{name} annexe {unit.number}"
    return f"{name} p. {unit.number}"


def unit_header(unit: Unit) -> str:
    ref = unit_ref(unit)
    return f"[{ref}] {unit.title}".strip()


def split_lines(lines: list[str], size: int) -> list[str]:
    """Greedy grouping of lines into parts of at most `size` words."""
    parts = []
    current: list[str] = []
    count = 0
    for line in lines:
        words = line.split()
        if len(words) > size:
            if current:
                parts.append("\n".join(current))
                current, count = [], 0
            for start in range(0, len(words), size):
                parts.append(" ".join(words[start:start + size]))
            continue
        if count + len(words) > size and current:
            parts.append("\n".join(current))
            current, count = [], 0
        current.append(line)
        count += len(words)
    if current:
        parts.append("\n".join(current))
    return parts


def split_window(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    parts = []
    for start in range(0, len(words), step):
        parts.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return parts


def chunk_units(units: list[Unit], config: str) -> list[Chunk]:
    spec = CHUNKINGS[config]
    chunks = []
    for unit in units:
        if spec["mode"] == "unit":
            parts = split_lines(unit.lines, spec["size"])
        else:
            parts = split_window(unit.text(), spec["size"], spec["overlap"])
        for index, body in enumerate(parts):
            text = f"{unit_header(unit)}\n{body}"
            chunks.append(Chunk(
                f"{unit.unit_id}#{index}", unit.doc, unit.unit_id, unit_ref(unit),
                unit.title, unit.section, index, text))
    return chunks


def save_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def chunk_path(config: str, base: Path = PROCESSED) -> Path:
    return base / f"chunks_{config}.jsonl"
