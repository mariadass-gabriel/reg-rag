"""Hand-written agent vs LangGraph agent on the same scenarios, retriever and LLM server.

Writes new result files; the published agent_vs_rag files are left untouched.
"""
import json
import time

import pandas as pd

from regrag import config
from regrag.agent.evaluate import cited_units, coverage
from regrag.agent.graph import SYNTHESIS_MAX_TOKENS, GraphAgent
from regrag.agent.loop import Agent
from regrag.agent.model import make_chat_model
from regrag.agent.tools import Tools
from regrag.evaluation.answer_eval import make_retriever
from regrag.evaluation.metrics import paired_diff_ci, verdict
from regrag.generation.backends import OpenAIBackend
from regrag.ingestion.chunking import load_jsonl

METRICS = ["context_coverage", "cited_gold", "tool_calls", "seconds"]


def run_one(agent, question: str, gold: set[str]) -> dict:
    start = time.time()
    result = agent.run(question, max_steps=5)
    return {
        "context_coverage": coverage(set(result["seen_units"]), gold),
        "cited_gold": coverage(cited_units(result["answer"]), gold),
        "tool_calls": result["n_tool_calls"],
        "seconds": round(time.time() - start, 2),
        "seen_units": result["seen_units"],
        "steps": [s.get("action", s.get("error")) for s in result["steps"]],
        "answer": result["answer"]}


def main() -> None:
    scenarios = load_jsonl(config.EVAL_DIR / "agent_scenarios.jsonl")
    retriever = make_retriever()
    legacy_llm = OpenAIBackend(config.LLM_BASE_URL, config.LLM_API_KEY, config.LLM_MODEL_NAME)
    chat_model = make_chat_model()
    writer = make_chat_model(SYNTHESIS_MAX_TOKENS)
    rows = []
    for number, sc in enumerate(scenarios, start=1):
        gold = set(sc["gold_units"])
        legacy = Agent(legacy_llm, Tools(retriever, "C"), trace_file=None)
        graph = GraphAgent(chat_model, Tools(retriever, "C"), None, writer)
        row = {"question": sc["question"], "gold_units": sc["gold_units"],
               "legacy": run_one(legacy, sc["question"], gold),
               "langgraph": run_one(graph, sc["question"], gold)}
        rows.append(row)
        before, after = row["legacy"]["context_coverage"], row["langgraph"]["context_coverage"]
        print(f"scenario {number}/{len(scenarios)} coverage legacy={before} langgraph={after}",
              flush=True)
    summary = {
        "model": config.LLM_MODEL_NAME, "n": len(rows),
        "identical_seen_units": sum(
            r["legacy"]["seen_units"] == r["langgraph"]["seen_units"] for r in rows)}
    for name in ("legacy", "langgraph"):
        frame = pd.DataFrame([r[name] for r in rows])
        summary[name] = frame[METRICS].mean().round(3).to_dict()
    for metric in ("context_coverage", "cited_gold"):
        diff, low, high = paired_diff_ci(
            [r["langgraph"][metric] for r in rows], [r["legacy"][metric] for r in rows])
        summary[f"{metric}_diff"] = {
            "diff": diff, "lo": low, "hi": high, "verdict": verdict(diff, low, high)}
    (config.RESULTS / "agent_langgraph_comparison.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1))
    (config.RESULTS / "agent_langgraph_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
