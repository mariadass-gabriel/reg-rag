"""Agent tools: search_regulation, get_article, compare_texts."""
from regrag.retrieval.retriever import Retriever

MAX_CHARS = 1500
DOC_NAMES = {"dora", "nis2", "anssi"}


class Tools:
    def __init__(self, retriever: Retriever, config: str = "C") -> None:
        self.retriever = retriever
        self.config = config
        self.seen_units: list[str] = []

    def _fmt(self, chunk: dict) -> str:
        if chunk["unit_id"] not in self.seen_units:
            self.seen_units.append(chunk["unit_id"])
        return chunk["text"][:MAX_CHARS]

    def search_regulation(self, query: str, doc: str | None = None, k: int = 3) -> str:
        hits = self.retriever.search(query, k=k * 3, config=self.config)
        if doc:
            hits = [h for h in hits if h.chunk["doc"] == doc.lower()]
        if not hits:
            return "Aucun resultat."
        return "\n\n".join(self._fmt(h.chunk) for h in hits[:k])

    def get_article(self, doc: str, number: str) -> str:
        prefix = "p" if doc.lower() == "anssi" else "art"
        unit_id = f"{doc.lower()}:{prefix}_{str(number).strip()}"
        chunks = self.retriever.index.unit_chunks(unit_id)
        if not chunks:
            return f"Introuvable: {doc} {number}."
        return "\n".join(self._fmt(c) for c in chunks)[:MAX_CHARS * 2]

    def compare_texts(self, topic: str, doc_a: str = "dora", doc_b: str = "nis2") -> str:
        parts = []
        for doc in (doc_a, doc_b):
            parts.append(f"## {doc.upper()}\n" + self.search_regulation(topic, doc=doc, k=2))
        return "\n\n".join(parts)

    def call(self, name: str, args: dict) -> str:
        if name == "search_regulation":
            return self.search_regulation(str(args.get("query", "")), args.get("doc"))
        if name == "get_article":
            return self.get_article(str(args.get("doc", "")), str(args.get("number", "")))
        if name == "compare_texts":
            return self.compare_texts(
                str(args.get("topic", "")), str(args.get("doc_a", "dora")),
                str(args.get("doc_b", "nis2")))
        return f"Outil inconnu: {name}"
