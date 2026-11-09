"""CLI: fetch, parse and chunk the corpus. Usage: python -m regrag.ingestion.pipeline."""
from regrag.config import PROCESSED
from regrag.ingestion.chunking import CHUNKINGS, chunk_path, chunk_units, save_jsonl
from regrag.ingestion.fetch import fetch_all
from regrag.ingestion.parse import parse_all


def main() -> None:
    fetch_all()
    units = parse_all()
    save_jsonl([unit.to_dict() for unit in units], PROCESSED / "units.jsonl")
    print(f"units: {len(units)}")
    for config in CHUNKINGS:
        chunks = chunk_units(units, config)
        save_jsonl([chunk.to_dict() for chunk in chunks], chunk_path(config))
        print(f"{config}: {len(chunks)} chunks")


if __name__ == "__main__":
    main()
