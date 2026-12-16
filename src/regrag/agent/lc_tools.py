"""The agent tools exposed as LangChain tools, bound to one Tools instance."""
from langchain_core.tools import BaseTool, StructuredTool

from regrag.agent.tools import Tools


def langchain_tools(tools: Tools) -> dict[str, BaseTool]:
    def search_regulation(query: str = "", doc: str | None = None) -> str:
        """Search DORA, NIS2 and the ANSSI guide; optionally restrict to dora, nis2 or anssi."""
        return tools.search_regulation(query, doc)

    def get_article(doc: str = "", number: str = "") -> str:
        """Return the text of one article (dora, nis2) or page (anssi) by number."""
        return tools.get_article(doc, number)

    def compare_texts(topic: str = "", doc_a: str = "dora", doc_b: str = "nis2") -> str:
        """Retrieve passages on the same topic from two texts."""
        return tools.compare_texts(topic, doc_a, doc_b)

    functions = (search_regulation, get_article, compare_texts)
    return {f.__name__: StructuredTool.from_function(f) for f in functions}


def normalize_args(name: str, args: dict) -> dict:
    """Coerce model-written arguments the same way as Tools.call does."""
    if name == "search_regulation":
        doc = args.get("doc")
        return {"query": str(args.get("query", "")), "doc": str(doc) if doc else None}
    if name == "get_article":
        return {"doc": str(args.get("doc", "")), "number": str(args.get("number", ""))}
    if name == "compare_texts":
        return {"topic": str(args.get("topic", "")), "doc_a": str(args.get("doc_a", "dora")),
                "doc_b": str(args.get("doc_b", "nis2"))}
    return {}
