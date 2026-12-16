"""Answer generation with article citations and refusal on insufficient context."""
import re
from dataclasses import dataclass, field

from regrag.generation.backends import LLM
from regrag.retrieval.retriever import Hit

REFUSAL = "Je ne peux pas repondre a partir des textes fournis."
SYSTEM = (
    "Tu es un assistant de conformite reglementaire (DORA, NIS2, guide d'homologation ANSSI). "
    "Reponds en francais, uniquement a partir des extraits numerotes fournis. "
    "Cite chaque affirmation avec le numero de l'extrait entre crochets, par exemple [1]. "
    "Si les extraits ne contiennent pas la reponse, reponds exactement: "
    f"{REFUSAL}")
CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Answer:
    text: str
    refused: bool
    cited_chunks: list[dict] = field(default_factory=list)
    cited_refs: list[str] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [f"[{i}] " + h.chunk["text"] for i, h in enumerate(hits, start=1)]
    return "Extraits:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nReponse:"


def parse_citations(text: str, hits: list[Hit]) -> list[dict]:
    """Map [n] markers in the answer back to retrieved chunks (unknown numbers dropped)."""
    seen: list[int] = []
    for match in CITATION.finditer(text):
        n = int(match.group(1))
        if 1 <= n <= len(hits) and n not in seen:
            seen.append(n)
    return [hits[n - 1].chunk for n in seen]


def answer_question(
        question: str,
        hits: list[Hit],
        llm: LLM,
        min_score: float | None = None,
        max_tokens: int = 400) -> Answer:
    """Generate a cited answer. Refuse when there is no context or the top score is too low."""
    if not hits or (min_score is not None and hits[0].score < min_score):
        return Answer(REFUSAL, True, hits=hits)
    text = llm.generate(SYSTEM, build_prompt(question, hits), max_tokens=max_tokens)
    return to_answer(text, hits)


def to_answer(text: str, hits: list[Hit]) -> Answer:
    refused = REFUSAL.lower()[:30] in text.lower()
    cited = [] if refused else parse_citations(text, hits)
    refs = sorted({c["ref"] for c in cited})
    return Answer(text, refused, cited, refs, hits)
