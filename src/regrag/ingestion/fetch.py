"""Download the official sources into data/raw."""
import sys
from pathlib import Path

import httpx

from regrag.config import RAW

CELLAR = "https://publications.europa.eu/resource/celex"
SOURCES = {
    "dora.xhtml": (f"{CELLAR}/32022R2554", "application/xhtml+xml"),
    "nis2.xhtml": (f"{CELLAR}/32022L2555", "application/xhtml+xml"),
    "anssi_homologation_2025.pdf": (
        "https://messervices.cyber.gouv.fr/documents-guides/"
        "guide-homologation-securite-web-04-2025.pdf",
        "application/pdf")}


def fetch_all(out_dir: Path = RAW, force: bool = False) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, (url, accept) in SOURCES.items():
        path = out_dir / name
        if force or not path.exists() or path.stat().st_size < 10_000:
            headers = {"Accept": accept, "Accept-Language": "fra"}
            resp = httpx.get(url, headers=headers, follow_redirects=True, timeout=120)
            resp.raise_for_status()
            path.write_bytes(resp.content)
            print(f"downloaded {name}: {len(resp.content)} bytes")
        paths.append(path)
    return paths


if __name__ == "__main__":
    fetch_all(force="--force" in sys.argv)
