"""LLM judge (faithfulness, correctness) and automatic citation metrics.

Known biases: the judge is a small quantized model, so scores are noisy; it may favor fluent
or long answers, and it never sees the full regulation, only the retrieved context.
"""
import re

from regrag.generation.backends import LLM
from regrag.generation.jsonutil import extract_json

SYSTEM = "Tu es un evaluateur strict et impartial de reponses de systemes de questions-reponses."
FAITHFUL_PROMPT = """Contexte:
{context}

Reponse a evaluer:
{answer}

Decoupe la reponse en affirmations factuelles (ignore les marqueurs de citation [n]). \
Pour chaque affirmation, indique si elle est entierement soutenue par le contexte ci-dessus. \
Reponds uniquement en JSON: {{"claims": [{{"claim": "...", "supported": true}}]}}"""
CORRECT_PROMPT = """Question: {question}

Reponse de reference: {reference}

Reponse a evaluer: {answer}

Compare la reponse a evaluer avec la reponse de reference. Note:
2 = correcte et complete sur l'essentiel, 1 = partiellement correcte ou incomplete, \
0 = fausse, hors sujet ou refus de repondre.
Reponds uniquement en JSON: {{"score": 0}}"""
MARKER = re.compile(r"\[(\d+)\]")


def judge_faithfulness(llm: LLM, context: str, answer: str) -> float | None:
    data = extract_json(llm.generate(SYSTEM, FAITHFUL_PROMPT.format(
        context=context, answer=answer), max_tokens=500))
    claims = data.get("claims") if isinstance(data, dict) else None
    if not isinstance(claims, list) or not claims:
        return None
    flags = [bool(c.get("supported")) for c in claims if isinstance(c, dict)]
    return sum(flags) / len(flags) if flags else None


def judge_correctness(llm: LLM, question: str, reference: str, answer: str) -> float | None:
    data = extract_json(llm.generate(SYSTEM, CORRECT_PROMPT.format(
        question=question, reference=reference, answer=answer), max_tokens=60))
    score = data.get("score") if isinstance(data, dict) else None
    if isinstance(score, (int, float)) and 0 <= score <= 2:
        return float(score) / 2
    return None


def citation_metrics(answer_text: str, hits: list[dict], gold_unit: str) -> dict[str, float]:
    """Automatic citation checks: validity of markers and match with the gold unit."""
    numbers = [int(m) for m in MARKER.findall(answer_text)]
    valid = [n for n in numbers if 1 <= n <= len(hits)]
    cited_units = [hits[n - 1]["unit_id"] for n in dict.fromkeys(valid)]
    return {
        "has_citation": 1.0 if valid else 0.0,
        "valid_markers": len(valid) / len(numbers) if numbers else 0.0,
        "gold_cited": 1.0 if gold_unit in cited_units else 0.0,
        "cite_precision": (
            sum(u == gold_unit for u in cited_units) / len(cited_units) if cited_units else 0.0)}
