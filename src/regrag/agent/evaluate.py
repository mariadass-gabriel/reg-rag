"""Minimal comparison on multi-step questions: agent vs single-shot RAG (evidence coverage)."""
import json
import re

import pandas as pd

from regrag import config
from regrag.agent.loop import Agent
from regrag.agent.tools import Tools
from regrag.evaluation.answer_eval import TOP_K, make_retriever
from regrag.evaluation.metrics import paired_diff_ci, verdict
from regrag.generation.backends import MLXBackend
from regrag.generation.rag import answer_question
from regrag.ingestion.chunking import load_jsonl

REF = re.compile(r"\[(DORA|NIS2|ANSSI) (art\.|p\.|annexe) ?([0-9IVX]+)\]")


def cited_units(text: str) -> set[str]:
    units = set()
    for doc, kind, number in REF.findall(text):
        prefix = {"art.": "art", "p.": "p", "annexe": "anx"}[kind]
        units.add(f"{doc.lower()}:{prefix}_{number}")
    return units


def coverage(found: set[str], gold: set[str]) -> float:
    return len(found & gold) / len(gold)


def main() -> None:
    scenarios = load_jsonl(config.EVAL_DIR / "agent_scenarios.jsonl")
    retriever = make_retriever()
    llm = MLXBackend(config.GEN_MODEL)
    rows = []
    for sc in scenarios:
        gold = set(sc["gold_units"])
        hits = retriever.search(sc["question"], k=TOP_K, config="C")
        rag = answer_question(sc["question"], hits, llm)
        rag_units = {h.chunk["unit_id"] for h in hits}
        agent = Agent(llm, Tools(retriever, "C"))
        res = agent.run(sc["question"], max_steps=5)
        seen = set(res["seen_units"])
        rows.append({
            "question": sc["question"],
            "rag_context_coverage": coverage(rag_units, gold),
            "agent_context_coverage": coverage(seen, gold),
            "rag_cited_gold": coverage({c["unit_id"] for c in rag.cited_chunks}, gold),
            "agent_cited_gold": coverage(cited_units(res["answer"]), gold),
            "agent_tool_calls": res["n_tool_calls"],
            "rag_answer": rag.text, "agent_answer": res["answer"]})
        tools_used = res["n_tool_calls"]
        print(f"scenario {len(rows)}/{len(scenarios)} tools={tools_used}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_json(config.RESULTS / "agent_vs_rag.json", orient="records", force_ascii=False,
                  indent=1)
    cols = ["rag_context_coverage", "agent_context_coverage", "agent_tool_calls"]
    summary = frame[cols].mean().round(3)
    diff, low, high = paired_diff_ci(
        frame["agent_context_coverage"].tolist(), frame["rag_context_coverage"].tolist())
    out = {**summary.to_dict(), "n": len(frame), "paired_diff": diff, "lo": low, "hi": high,
           "verdict": verdict(diff, low, high)}
    (config.RESULTS / "agent_vs_rag_summary.json").write_text(json.dumps(out, indent=1))
    print(summary)


if __name__ == "__main__":
    main()
