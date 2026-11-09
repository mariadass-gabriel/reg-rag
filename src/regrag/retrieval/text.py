"""French-aware tokenization for lexical search."""
import re
import unicodedata

STOPWORDS = set(
    "le la les un une des de du d l au aux et ou en a est sont ete etre dans par pour sur "
    "avec que qui quoi dont ce cette ces se sa son ses leur leurs il elle ils elles ne pas "
    "plus ainsi aux lors tout toute tous comme sans sous entre selon doit doivent peut "
    "peuvent y c j n s t qu present visee vise".split())

TOKEN = re.compile(r"[a-z0-9]+")
SUFFIXES = ("ements", "ement", "ations", "ation", "ites", "ite", "eurs", "eur", "ees", "es",
            "ee", "s", "x")


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def stem(token: str) -> str:
    for suffix in SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[:-len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    tokens = TOKEN.findall(fold(text.replace("\u2019", " ").replace("'", " ")))
    return [stem(t) for t in tokens if t not in STOPWORDS]
