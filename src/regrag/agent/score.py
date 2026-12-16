"""Score one version of the agent on the scenarios, or compare two scored versions.

  python -m regrag.agent.score run        (label: REGRAG_VERSION, agent: REGRAG_AGENT)
  python -m regrag.agent.score compare legacy langgraph
"""
import json
import os
import sys

from regrag import config, obs
from regrag.agent.evaluate import coverage
from regrag.agent.loop import make_agent
from regrag.api.service import RagService
from regrag.evaluation.answer_eval import make_retriever
from regrag.evaluation.metrics import paired_diff_ci, verdict
from regrag.generation.backends import make_backend
from regrag.ingestion.chunking import load_jsonl

OUT_DIR = config.RESULTS / "versions"
FIELDS = ["evidence_coverage", "seconds", "input_tokens", "output_tokens", "cost"]


def run_version(label: str) -> dict:
    agent = make_agent(RagService(make_retriever(), make_backend("openai"), "C"))
    client = obs.langfuse_client()
    rows = []
    for number, sc in enumerate(load_jsonl(config.EVAL_DIR / "agent_scenarios.jsonl"), start=1):
        with obs.traced("eval", sc["question"]) as trace:
            result = agent.run(sc["question"], max_steps=5)
        record = trace.record
        score = coverage(set(result["seen_units"]), set(sc["gold_units"]))
        if client is not None and record["trace_id"]:
            client.create_score(
                trace_id=record["trace_id"], name="evidence_coverage", value=score)
        rows.append({"scenario": number, "evidence_coverage": score} | {
            key: record[key] for key in FIELDS[1:]} | {"trace_id": record["trace_id"]})
    if client is not None:
        client.flush()
    out = {"version": label, "agent": config.AGENT_IMPL, "model": config.LLM_MODEL_NAME,
           "rows": rows}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{label}.json").write_text(json.dumps(out, indent=1))
    return out


def compare(before: dict, after: dict) -> list[str]:
    names = " | ".join([before["version"], after["version"]])
    lines = [f"| Metric | {names} |", "|---|---|---|"]
    for key in FIELDS:
        a, b = ([r[key] for r in v["rows"]] for v in (before, after))
        lines.append(f"| {key} | {sum(a) / len(a):.4g} | {sum(b) / len(b):.4g} |")
    diff, low, high = paired_diff_ci(
        [r["evidence_coverage"] for r in after["rows"]],
        [r["evidence_coverage"] for r in before["rows"]])
    lines.append(f"Coverage difference {diff:+.3f} [{low:.3f}, {high:.3f}]: "
                 f"{verdict(diff, low, high)}")
    return lines


def main() -> None:
    if sys.argv[1] == "run":
        run_version(os.environ.get("REGRAG_VERSION", "dev"))
        return
    before, after = (json.loads((OUT_DIR / f"{n}.json").read_text()) for n in sys.argv[2:4])
    print("\n".join(compare(before, after)))


if __name__ == "__main__":
    main()
