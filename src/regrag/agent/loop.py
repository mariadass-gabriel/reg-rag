"""Bounded tool-using agent loop with JSON tool calls and logged traces."""
import json
import time
from pathlib import Path

from regrag import config
from regrag.agent.tools import Tools
from regrag.generation.backends import LLM
from regrag.generation.jsonutil import extract_json

SYSTEM = """Tu es un agent de conformite (DORA, NIS2, guide d'homologation ANSSI). Tu disposes \
d'outils. A chaque tour, reponds uniquement avec un objet JSON:
- {"action": "search_regulation", "args": {"query": "...", "doc": "dora|nis2|anssi (optionnel)"}}
- {"action": "get_article", "args": {"doc": "dora|nis2|anssi", "number": "19"}}
- {"action": "compare_texts", "args": {"topic": "..."}}
- {"action": "final", "answer": "reponse en francais citant les sources, ex: [DORA art. 19]"}
Utilise les outils pour reunir les preuves de chaque partie de la question, puis conclus. \
Si les sources ne permettent pas de repondre, dis-le dans la reponse finale."""
TRACE_FILE = config.ROOT / "logs" / "agent_traces.jsonl"


class Agent:
    def __init__(self, llm: LLM, tools: Tools, trace_file: Path | None = TRACE_FILE) -> None:
        self.llm = llm
        self.tools = tools
        self.trace_file = trace_file

    def run(self, question: str, max_steps: int = 5) -> dict:
        scratch = f"Question: {question}\n"
        steps = []
        answer = None
        for step in range(1, max_steps + 1):
            raw = self.llm.generate(SYSTEM, scratch + "\nProchaine action JSON:", max_tokens=400)
            data = extract_json(raw)
            if not isinstance(data, dict) or "action" not in data:
                steps.append({"step": step, "error": "invalid_json", "raw": raw[:200]})
                scratch += "\n(Reponse invalide: utilise le format JSON demande.)\n"
                continue
            if data["action"] == "final":
                answer = str(data.get("answer", ""))
                steps.append({"step": step, "action": "final"})
                break
            args = data.get("args") if isinstance(data.get("args"), dict) else {}
            observation = self.tools.call(str(data["action"]), args)
            steps.append({"step": step, "action": data["action"], "args": args,
                          "observation_chars": len(observation)})
            scratch += f"\nAction: {json.dumps(data, ensure_ascii=False)}\n"
            scratch += f"Observation:\n{observation}\n"
        if answer is None:
            answer = self.llm.generate(
                SYSTEM, scratch + "\nLimite d'etapes atteinte. Donne maintenant la reponse "
                'finale en JSON {"action": "final", "answer": "..."}', max_tokens=400)
            parsed = extract_json(answer)
            if isinstance(parsed, dict) and "answer" in parsed:
                answer = str(parsed["answer"])
            steps.append({"step": max_steps + 1, "action": "forced_final"})
        result = {
            "question": question, "answer": answer, "steps": steps,
            "n_tool_calls": sum(1 for s in steps if s.get("action") not in (None, "final",
                                                                          "forced_final")),
            "seen_units": list(self.tools.seen_units), "ts": time.time()}
        self._log(result)
        return result

    def _log(self, result: dict) -> None:
        if self.trace_file is None:
            return
        self.trace_file.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_file.open("a", encoding="utf8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")


class ServiceAgent:
    """Per-request agent bound to the shared service (fresh tool state for each call)."""

    def __init__(self, service) -> None:
        self.service = service

    def run(self, question: str, max_steps: int = 5) -> dict:
        tools = Tools(self.service.retriever, self.service.default_config)
        return Agent(self.service.llm, tools).run(question, max_steps)


def make_agent(service) -> ServiceAgent:
    return ServiceAgent(service)
