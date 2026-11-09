from bs4 import BeautifulSoup

from regrag.ingestion.chunking import CHUNKINGS, chunk_units, split_lines, split_window, unit_ref
from regrag.ingestion.parse import Unit, block_lines, parse_eu

XHTML = """<html><body>
<div id="cpt_I"><p class="oj-ti-section-1">CHAPITRE I</p>
<div class="eli-title"><p class="oj-ti-section-2">Dispositions</p></div>
<div class="eli-subdivision" id="art_1"><p class="oj-ti-art">Article premier</p>
<div class="eli-title"><p class="oj-sti-art">Objet</p></div>
<div id="001"><p class="oj-normal">1. Premier alinea.</p>
<table><tbody><tr><td><p>a)</p></td><td><p>point a</p></td></tr></tbody></table></div>
</div></div></body></html>"""


def test_parse_eu(tmp_path):
    path = tmp_path / "x.xhtml"
    path.write_text(XHTML, encoding="utf8")
    units = parse_eu(path, "dora")
    assert len(units) == 1
    unit = units[0]
    assert unit.unit_id == "dora:art_1"
    assert unit.title == "Objet"
    assert unit.section == "CHAPITRE I Dispositions"
    assert unit.lines == ["1. Premier alinea.", "a) point a"]


def test_block_lines_skips_titles():
    soup = BeautifulSoup(XHTML, "lxml")
    lines = block_lines(soup.find("div", id="art_1"))
    assert "Objet" not in lines and "Article premier" not in lines


def test_split_lines_respects_size():
    lines = ["mot " * 50] * 5
    parts = split_lines([x.strip() for x in lines], 120)
    assert all(len(p.split()) <= 120 for p in parts)
    assert sum(len(p.split()) for p in parts) == 250


def test_split_window_overlap():
    text = " ".join(str(i) for i in range(100))
    parts = split_window(text, 40, 10)
    assert parts[0].split()[-10:] == parts[1].split()[:10]
    assert parts[-1].split()[-1] == "99"


def test_chunk_units_keeps_unit_and_ref():
    unit = Unit("dora:art_5", "dora", "article", "5", "Titre", "", ["mot " * 400])
    for config in CHUNKINGS:
        chunks = chunk_units([unit], config)
        assert chunks and all(c.unit_id == "dora:art_5" for c in chunks)
        assert all(c.text.startswith("[DORA art. 5]") for c in chunks)
    assert unit_ref(unit) == "DORA art. 5"
