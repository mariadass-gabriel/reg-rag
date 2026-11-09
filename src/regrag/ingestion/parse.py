"""Parse EUR-Lex XHTML and the ANSSI PDF into structured units (articles, annexes, pages)."""
import re
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning
from pypdf import PdfReader

from regrag.config import DOCS, RAW

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

SPACES = re.compile(r"\s+")
SKIP_CLASSES = {"oj-ti-art", "oj-sti-art", "eli-title"}
FOOTNOTE = re.compile(r"^\(\s*\d+\s*\)")


@dataclass
class Unit:
    """Smallest citable element: an article, an annex or a PDF page."""
    unit_id: str
    doc: str
    kind: str
    number: str
    title: str
    section: str
    lines: list[str] = field(default_factory=list)

    def text(self) -> str:
        return "\n".join(self.lines)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["text"] = self.text()
        return data


def clean(text: str) -> str:
    return SPACES.sub(" ", text).strip()


def node_text(node: Tag | None) -> str:
    return node.get_text(" ") if node is not None else ""


def table_lines(table: Tag, depth: int = 0) -> list[str]:
    """Flatten a (possibly nested) list-like table into 'label text' lines."""
    lines = []
    for row in table.find_all("tr", recursive=False) or table.find_all("tr"):
        if row.find_parent("table") is not table:
            continue
        cells = row.find_all("td", recursive=False)
        parts = []
        nested = []
        for cell in cells:
            sub = cell.find_all("table", recursive=False)
            for t in sub:
                nested.extend(table_lines(t, depth + 1))
            own = [clean(p.get_text(" ")) for p in cell.find_all("p", recursive=False)]
            parts.append(" ".join(x for x in own if x))
        head = clean(" ".join(x for x in parts if x))
        if head:
            lines.append("  " * depth + head)
        lines.extend(nested)
    return lines


def block_lines(node: Tag) -> list[str]:
    lines = []
    for child in node.children:
        if not isinstance(child, Tag):
            continue
        if SKIP_CLASSES & set(child.get("class") or []):
            continue
        if child.name == "p":
            text = clean(child.get_text(" "))
            if text and not FOOTNOTE.match(text):
                lines.append(text)
        elif child.name == "table":
            lines.extend(table_lines(child))
        elif child.name == "div":
            lines.extend(block_lines(child))
    return lines


def parse_eu(path: Path, doc: str) -> list[Unit]:
    soup = BeautifulSoup(path.read_text(encoding="utf8"), "lxml")
    units = []
    for div in soup.find_all("div", id=re.compile(r"^art_\d+$")):
        if div.find_parent("div", id=re.compile(r"^cit_")):
            continue
        number = div["id"].split("_")[1]
        subtitle = div.find("p", class_="oj-sti-art")
        title = clean(subtitle.get_text(" ")) if subtitle else ""
        chapter = div.find_parent("div", id=re.compile(r"^cpt_[IVX]+$"))
        section = ""
        if chapter is not None:
            label = chapter.find("p", class_="oj-ti-section-1")
            name = chapter.find("div", class_="eli-title")
            section = clean(node_text(label) + " " + node_text(name))
        body = block_lines(div)
        units.append(Unit(f"{doc}:art_{number}", doc, "article", number, title, section, body))
    for div in soup.find_all("div", id=re.compile(r"^anx_[IVX]+$")):
        number = div["id"].split("_")[1]
        lines = []
        for p in div.find_all("p", recursive=False):
            text = clean(p.get_text(" "))
            if text and not FOOTNOTE.match(text):
                lines.append(text)
        for table in div.find_all("table", recursive=False):
            for row in table.find_all("tr"):
                cells = [clean(c.get_text(" ")) for c in row.find_all("td") if not c.find("td")]
                lines.append(" | ".join(c for c in cells if c))
        title = lines[1] if len(lines) > 1 else ""
        units.append(Unit(f"{doc}:anx_{number}", doc, "annex", number, title, "", lines[2:]))
    return units


def parse_pdf(path: Path, doc: str) -> list[Unit]:
    reader = PdfReader(str(path))
    units = []
    for index, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        raw = re.sub(r"-\n(?=[a-z])", "", raw)
        lines = [clean(x) for x in raw.split("\n")]
        lines = [x for x in lines if len(x) > 1]
        if len(" ".join(lines)) < 200:
            continue
        units.append(Unit(f"{doc}:p_{index}", doc, "page", str(index), "", "", lines))
    return units


def parse_all(raw_dir: Path = RAW) -> list[Unit]:
    units = []
    for doc, meta in DOCS.items():
        path = raw_dir / meta["file"]
        parser = parse_eu if meta["kind"] == "eu" else parse_pdf
        units.extend(parser(path, doc))
    return units
