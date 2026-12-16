"""LangGraph version of the agent: plan, tool and synthesis nodes over a typed state."""
import json
import operator
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from regrag import obs
from regrag.agent.lc_tools import langchain_tools, normalize_args
from regrag.agent.loop import SYSTEM, TRACE_FILE, write_trace
from regrag.agent.tools import Tools
from regrag.generation.jsonutil import extract_json

MAX_STEPS = 5
SYNTHESIS_MAX_TOKENS = 1000
SYNTHESIS_SYSTEM = """Tu es un agent de conformite (DORA, NIS2, guide d'homologation ANSSI). \
Reponds en francais a la question a partir des seules observations fournies. Cite chaque source \
exactement au format [REGLEMENT art. N], une source par paire de crochets, par exemple : \
"L'incident majeur est declare a l'autorite competente [DORA art. 19]. Une alerte precoce est \
due sous 24 heures [NIS2 art. 23]." Pour le guide ANSSI, ecris [ANSSI p. N]. Reponds en texte, \
sans JSON. Si les sources ne permettent pas de repondre, dis-le. Reste sous 200 mots."""


class AgentState(TypedDict):
    question: str
    max_steps: int
    step: int
    scratch: str
    action: dict | None
    steps: Annotated[list[dict], operator.add]
    answer: str


def _ask(model: BaseChatModel, system: str, user: str) -> str:
    reply = model.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    return str(reply.content).strip()


def build_graph(
        model: BaseChatModel,
        tools: Tools,
        synthesis_model: BaseChatModel | None = None) -> CompiledStateGraph:
    registry = langchain_tools(tools)
    writer = synthesis_model or model

    def plan(state: AgentState) -> dict:
        step = state["step"] + 1
        raw = _ask(model, SYSTEM, state["scratch"] + "\nProchaine action JSON:")
        data = extract_json(raw)
        if not isinstance(data, dict) or "action" not in data:
            return {"step": step, "action": None,
                    "steps": [{"step": step, "error": "invalid_json", "raw": raw[:200]}],
                    "scratch": state["scratch"]
                    + "\n(Reponse invalide: utilise le format JSON demande.)\n"}
        update = {"step": step, "action": data}
        if data["action"] == "final":
            update["steps"] = [{"step": step, "action": "final"}]
        return update

    def call_tool(state: AgentState) -> dict:
        data = state["action"]
        name = str(data["action"])
        args = data.get("args") if isinstance(data.get("args"), dict) else {}
        if name in registry:
            observation = registry[name].invoke(normalize_args(name, args))
        else:
            observation = f"Outil inconnu: {name}"
        scratch = state["scratch"]
        scratch += f"\nAction: {json.dumps(data, ensure_ascii=False)}\n"
        scratch += f"Observation:\n{observation}\n"
        entry = {"step": state["step"], "action": data["action"], "args": args,
                 "observation_chars": len(observation)}
        return {"scratch": scratch, "steps": [entry]}

    def synthesize(state: AgentState) -> dict:
        answer = _ask(
            writer, SYNTHESIS_SYSTEM, state["scratch"] + "\nReponse finale en francais:")
        return {"answer": answer,
                "steps": [{"step": state["step"] + 1, "action": "synthesize"}]}

    def after_plan(state: AgentState) -> str:
        action = state["action"]
        if action is None:
            return "plan" if state["step"] < state["max_steps"] else "synthesize"
        return "synthesize" if action["action"] == "final" else "tool"

    def after_tool(state: AgentState) -> str:
        return "plan" if state["step"] < state["max_steps"] else "synthesize"

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan)
    graph.add_node("tool", call_tool)
    graph.add_node("synthesize", synthesize)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", after_plan, ["plan", "tool", "synthesize"])
    graph.add_conditional_edges("tool", after_tool, ["plan", "synthesize"])
    graph.add_edge("synthesize", END)
    return graph.compile()


class GraphAgent:
    """Same interface and result shape as the hand-written Agent."""

    def __init__(
            self,
            model: BaseChatModel,
            tools: Tools,
            trace_file: Path | None = TRACE_FILE,
            synthesis_model: BaseChatModel | None = None) -> None:
        self.tools = tools
        self.trace_file = trace_file
        self.graph = build_graph(model, tools, synthesis_model)

    def _start(self, question: str, max_steps: int) -> tuple[dict, dict]:
        limit = min(max_steps, MAX_STEPS)
        state = {"question": question, "max_steps": limit, "step": 0, "action": None,
                 "scratch": f"Question: {question}\n", "steps": [], "answer": ""}
        return state, {"recursion_limit": 2 * limit + 5} | (obs.current() or {})

    def _finish(self, question: str, steps: list[dict], answer: str) -> dict:
        result = {
            "question": question, "answer": answer, "steps": steps,
            "n_tool_calls": sum(1 for s in steps if "args" in s),
            "seen_units": list(self.tools.seen_units), "ts": time.time()}
        write_trace(self.trace_file, result)
        return result

    def run(self, question: str, max_steps: int = MAX_STEPS) -> dict:
        state = self.graph.invoke(*self._start(question, max_steps))
        return self._finish(question, state["steps"], state["answer"])

    def stream(
            self,
            question: str,
            max_steps: int = MAX_STEPS,
            trace_config: dict | None = None) -> Iterator[tuple[str, dict]]:
        """Yield ("step", entry) and ("token", text) events, then ("done", result)."""
        state, settings = self._start(question, max_steps)
        settings |= trace_config or {}
        steps, answer = [], ""
        for mode, payload in self.graph.stream(
                state, settings, stream_mode=["updates", "messages"]):
            if mode == "messages":
                chunk, meta = payload
                if meta["langgraph_node"] == "synthesize" and chunk.content:
                    yield "token", {"text": str(chunk.content)}
                continue
            for update in payload.values():
                answer = update.get("answer", answer)
                for entry in update.get("steps", []):
                    steps.append(entry)
                    yield "step", entry
        yield "done", self._finish(question, steps, answer)
