import json

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from regrag import config
from regrag.agent import model as model_module
from regrag.agent.graph import GraphAgent
from regrag.agent.lc_tools import langchain_tools, normalize_args
from regrag.agent.loop import make_agent
from regrag.agent.tools import Tools
from regrag.api.app import create_app
from regrag.api.service import RagService


def call(action: str, **args) -> str:
    return json.dumps({"action": action, "args": args})


FINAL = json.dumps({"action": "final", "answer": "ignore"})
ANSWER = "Synthese [DORA art. 19] [NIS2 art. 23]"


def make(retriever, replies: list[str]) -> GraphAgent:
    return GraphAgent(FakeListChatModel(responses=replies), Tools(retriever, "B"), None)


def test_langchain_tools_match_legacy_call(retriever):
    legacy, wrapped = Tools(retriever, "B"), langchain_tools(Tools(retriever, "B"))
    for name, args in [("get_article", {"doc": "dora", "number": 19}),
                       ("search_regulation", {"query": "incidents"}),
                       ("compare_texts", {"topic": "incidents"})]:
        assert wrapped[name].invoke(normalize_args(name, args)) == legacy.call(name, args)


def test_graph_multi_step(retriever):
    agent = make(retriever, [
        call("search_regulation", query="incidents", doc="dora"),
        call("get_article", doc="nis2", number="23"), FINAL, ANSWER])
    result = agent.run("Compare les notifications")
    assert result["n_tool_calls"] == 2 and result["answer"] == ANSWER
    assert {"dora:art_19", "nis2:art_23"} <= set(result["seen_units"])


def test_graph_step_limit_is_capped_at_five(retriever):
    replies = [call("search_regulation", query="x")] * 5 + [ANSWER]
    result = make(retriever, replies).run("question sans fin", max_steps=10)
    assert result["n_tool_calls"] == 5 and result["answer"] == ANSWER
    assert result["steps"][-1]["action"] == "synthesize"


def test_graph_recovers_from_invalid_json(retriever):
    result = make(retriever, ["oops", FINAL, ANSWER]).run("question", max_steps=3)
    assert result["steps"][0]["error"] == "invalid_json" and result["answer"] == ANSWER


def test_graph_unknown_tool(retriever):
    result = make(retriever, [call("nope"), FINAL, ANSWER]).run("question")
    assert result["n_tool_calls"] == 1 and result["seen_units"] == []


def test_agent_endpoint_langgraph(retriever, monkeypatch, tmp_path):
    fake = FakeListChatModel(responses=[FINAL, ANSWER])
    monkeypatch.setattr(config, "AGENT_IMPL", "langgraph")
    monkeypatch.setattr(model_module, "make_chat_model", lambda *args: fake)
    service = RagService(retriever, None, default_config="B")
    client = TestClient(create_app(service, make_agent))
    body = client.post("/agent", json={"question": "une question"}).json()
    assert body["answer"] == ANSWER
