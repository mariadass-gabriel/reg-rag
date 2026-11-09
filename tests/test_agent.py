import json

from fastapi.testclient import TestClient

from regrag.agent.loop import Agent, make_agent
from regrag.agent.tools import Tools
from regrag.api.app import create_app
from regrag.api.service import RagService


class ScriptedLLM:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)

    def generate(self, system: str, user: str, max_tokens: int = 400) -> str:
        return self.replies.pop(0) if self.replies else "pas de json"


def call(action: str, **args) -> str:
    return json.dumps({"action": action, "args": args})


FINAL = json.dumps({"action": "final", "answer": "Synthese [DORA art. 19] [NIS2 art. 23]"})


def test_tools(retriever):
    tools = Tools(retriever, "B")
    assert "DORA art. 19" in tools.get_article("dora", "19")
    assert tools.get_article("dora", "999").startswith("Introuvable")
    assert "NIS2" in tools.compare_texts("notification incidents")
    assert tools.call("nope", {}).startswith("Outil inconnu")
    assert "dora:art_19" in tools.seen_units


def test_agent_multi_step(retriever):
    llm = ScriptedLLM([
        call("search_regulation", query="incidents", doc="dora"),
        call("get_article", doc="nis2", number="23"), FINAL])
    agent = Agent(llm, Tools(retriever, "B"), trace_file=None)
    result = agent.run("Compare les notifications", max_steps=5)
    assert result["n_tool_calls"] == 2 and "NIS2 art. 23" in result["answer"]
    assert {"dora:art_19", "nis2:art_23"} <= set(result["seen_units"])


def test_agent_step_limit_forces_final(retriever):
    llm = ScriptedLLM([call("search_regulation", query="x")] * 2 + [FINAL])
    agent = Agent(llm, Tools(retriever, "B"), trace_file=None)
    result = agent.run("question sans fin", max_steps=2)
    assert result["steps"][-1]["action"] == "forced_final"
    assert len([s for s in result["steps"] if s.get("action") == "search_regulation"]) == 2


def test_agent_recovers_from_invalid_json(retriever):
    agent = Agent(ScriptedLLM(["oops", FINAL]), Tools(retriever, "B"), trace_file=None)
    result = agent.run("question", max_steps=3)
    assert result["steps"][0]["error"] == "invalid_json" and "Synthese" in result["answer"]


def test_agent_trace_logged(retriever, tmp_path):
    trace = tmp_path / "t.jsonl"
    Agent(ScriptedLLM([FINAL]), Tools(retriever, "B"), trace_file=trace).run("q?", 2)
    assert json.loads(trace.read_text().splitlines()[0])["question"] == "q?"


def test_agent_endpoint(retriever):
    service = RagService(retriever, ScriptedLLM([FINAL]), default_config="B")
    client = TestClient(create_app(service, make_agent))
    body = client.post("/agent", json={"question": "une question", "max_steps": 2}).json()
    assert "Synthese" in body["answer"]
