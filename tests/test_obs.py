import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from langfuse._client.resource_manager import LangfuseResourceManager
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    FakeMessagesListChatModel)
from langchain_core.messages import AIMessage
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from regrag import config, obs
from regrag.agent import loop
from regrag.agent import model as model_module
from regrag.agent.loop import make_agent
from regrag.agent.score import compare
from regrag.api.app import create_app
from regrag.api.service import RagService
from regrag.generation import langchain_backend
from regrag.retrieval.embedders import HashEmbedder
from regrag.retrieval.index import ChunkIndex
from regrag.retrieval.rerank import OverlapReranker
from regrag.retrieval.retriever import Retriever

MARKER = "MOTIF-CONFIDENTIEL-42"
REPLIES = [json.dumps({"action": "get_article", "args": {"doc": "dora", "number": "19"}}),
           json.dumps({"action": "final", "answer": "x"}), f"Delai [DORA art. 19]. {MARKER}"]


class FakeLLM:
    def generate(self, system: str, user: str, max_tokens: int = 400) -> str:
        return "Reponse [1]."


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(obs, "METRICS", obs.Metrics())
    monkeypatch.setattr(obs, "_LANGFUSE", {})
    LangfuseResourceManager.reset()


def client_for(retriever, monkeypatch, agent_impl: str = "langgraph") -> TestClient:
    monkeypatch.setattr(config, "AGENT_IMPL", agent_impl)
    monkeypatch.setattr(
        model_module, "make_chat_model", lambda *args: FakeListChatModel(responses=REPLIES))
    service = RagService(retriever, FakeLLM(), default_config="B")
    return TestClient(create_app(service, make_agent))


def test_metrics_and_spans(retriever, monkeypatch):
    client = client_for(retriever, monkeypatch)
    client.post("/ask", json={"question": "incidents majeurs"})
    client.post("/agent", json={"question": "incidents majeurs"})
    summary = client.get("/metrics").json()
    assert summary["requests"] == 2 and summary["errors"] == 0
    assert summary["latency_p95_s"] >= summary["latency_p50_s"] > 0
    names = [s["name"] for r in obs.METRICS.records for s in r["spans"]]
    assert {"retrieve", "plan", "tool", "synthesize", "get_article", "llm"} <= set(names)


def test_cost_uses_prices(monkeypatch):
    monkeypatch.setenv("REGRAG_PRICE_INPUT_PER_M", "2")
    monkeypatch.setenv("REGRAG_PRICE_OUTPUT_PER_M", "10")
    assert obs.cost_of(1_000_000, 500_000) == 7.0


@pytest.mark.parametrize("content, leaked", [("0", False), ("1", True)])
def test_langfuse_redacts_text(retriever, monkeypatch, content, leaked):
    exporter = InMemorySpanExporter()
    monkeypatch.setenv("REGRAG_TRACING", "langfuse")
    monkeypatch.setenv("REGRAG_TRACE_CONTENT", content)
    client_id = obs.langfuse_client(
        public_key="pk-test", secret_key="sk-test", host="http://localhost:9",
        span_exporter=exporter)
    client = client_for(retriever, monkeypatch)
    for path in ("/ask", "/agent"):
        client.post(path, json={"question": f"incidents {MARKER}"})
    client.post("/ask/stream", json={"question": f"incidents {MARKER}", "mode": "agent"})
    client_id.flush()
    sent = [(s.name, dict(s.attributes or {}), [e.attributes for e in s.events])
            for s in exporter.get_finished_spans()]
    assert any(name == "get_article" for name, *_ in sent)
    assert (MARKER in repr(sent)) is leaked


@pytest.mark.parametrize("priced", [False, True])
def test_langfuse_receives_cost(monkeypatch, priced):
    exporter = InMemorySpanExporter()
    monkeypatch.setenv("REGRAG_TRACING", "langfuse")
    monkeypatch.setenv("REGRAG_PRICE_INPUT_PER_M", "2" if priced else "0")
    monkeypatch.setenv("REGRAG_PRICE_OUTPUT_PER_M", "10" if priced else "0")
    langfuse = obs.langfuse_client(
        public_key="pk-test", secret_key="sk-test", host="http://localhost:9",
        span_exporter=exporter)
    usage = {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500}
    model = FakeMessagesListChatModel(responses=[AIMessage("ok", usage_metadata=usage)])
    model.invoke("question", config={"callbacks": [obs.langfuse_handler()]})
    langfuse.flush()
    sent = [s.attributes.get("langfuse.observation.cost_details")
            for s in exporter.get_finished_spans()]
    if priced:
        assert json.loads(sent[0]) == {"input": 0.002, "output": 0.005, "total": 0.007}
    else:
        assert sent == [None]


def test_compare_versions():
    def version(name: str, value: float) -> dict:
        row = {"evidence_coverage": value, "seconds": 1.0, "input_tokens": 1,
               "output_tokens": 1, "cost": 0.0}
        return {"version": name, "rows": [row, row]}

    lines = compare(version("a", 0.5), version("b", 1.0))
    assert "| evidence_coverage | 0.5 | 1 |" in lines and "+0.500" in lines[-1]


def test_langfuse_error_messages_are_redacted(retriever, monkeypatch):
    exporter = InMemorySpanExporter()
    monkeypatch.setenv("REGRAG_TRACING", "langfuse")
    langfuse = obs.langfuse_client(
        public_key="pk-test", secret_key="sk-test", host="http://localhost:9",
        span_exporter=exporter)

    class EchoingModel(FakeListChatModel):
        def _call(self, *args, **kwargs):
            raise ValueError(f"bad request: {MARKER}")

    monkeypatch.setattr(config, "AGENT_IMPL", "langgraph")
    monkeypatch.setattr(
        model_module, "make_chat_model", lambda *args: EchoingModel(responses=["x"]))
    service = RagService(retriever, FakeLLM(), default_config="B")
    client = TestClient(create_app(service, make_agent), raise_server_exceptions=False)
    assert client.post("/agent", json={"question": "une question"}).status_code == 500
    langfuse.flush()
    spans = exporter.get_finished_spans()
    sent = [(dict(s.attributes or {}), s.status.description, [dict(e.attributes) for e in s.events])
            for s in spans]
    assert spans and MARKER not in repr(sent)


@pytest.mark.parametrize("opted_in", [False, True])
def test_no_text_in_any_trace_without_opt_in(
        chunks, monkeypatch, capsys, caplog, tmp_path, opted_in):
    question, document, answer = "MOTIF-QUESTION", "MOTIF-DOCUMENT", "MOTIF-REPONSE"
    marked = [c | {"text": c["text"] + " " + document} for c in chunks]
    embedder = HashEmbedder()
    vectors = embedder.encode_passages([c["text"] for c in marked])
    retriever = Retriever(ChunkIndex(marked, np.asarray(vectors)), embedder, OverlapReranker())
    tool = json.dumps({"action": "get_article", "args": {"doc": "dora", "number": "19"}})
    final = json.dumps({"action": "final", "answer": answer})
    exporter = InMemorySpanExporter()
    trace_file = tmp_path / "agent.jsonl"
    monkeypatch.setattr(loop, "TRACE_FILE", trace_file)
    monkeypatch.setenv("REGRAG_TRACING", "langfuse")
    monkeypatch.setenv("REGRAG_TRACE_CONTENT", "1" if opted_in else "0")
    langfuse = obs.langfuse_client(
        public_key="pk-test", secret_key="sk-test", host="http://localhost:9",
        span_exporter=exporter)

    def fake_model(*args):
        return FakeListChatModel(responses=[tool, final, f"{answer} [DORA art. 19]"])

    monkeypatch.setattr(model_module, "make_chat_model", fake_model)
    monkeypatch.setattr(
        langchain_backend, "make_chat_model",
        lambda: FakeListChatModel(responses=[f"{answer} [1]."]))
    service = RagService(retriever, langchain_backend.LangChainBackend(), default_config="B")
    client = TestClient(create_app(service, make_agent))
    body = {"question": f"incidents {question}"}
    replies = []
    for impl in ("langgraph", "legacy"):
        monkeypatch.setattr(config, "AGENT_IMPL", impl)
        service.llm = (
            langchain_backend.LangChainBackend() if impl == "langgraph" else FakeLLM())
        replies.append(client.post("/agent", json=body))
        replies.append(client.post("/ask/stream", json=body | {"mode": "agent"}))
    service.llm = langchain_backend.LangChainBackend()
    replies.append(client.post("/ask", json=body))
    replies.append(client.post("/ask/stream", json=body))
    assert all(r.status_code == 200 and "event: error" not in r.text for r in replies)
    langfuse.flush()
    traces = repr([
        (s.name, dict(s.attributes or {}), s.status.description,
         [dict(e.attributes) for e in s.events]) for s in exporter.get_finished_spans()])
    traces += capsys.readouterr().out + caplog.text + client.get("/metrics").text
    traces += trace_file.read_text() if trace_file.exists() else ""
    for marker in (question, document, answer):
        assert (marker in traces) is opted_in, marker
