import json

import httpx
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from regrag import config
from regrag.agent import model as model_module
from regrag.agent.loop import make_agent
from regrag.api.app import create_app
from regrag.api.service import RagService
from regrag.generation.backends import OpenAIBackend


class WordsLLM:
    def stream(self, system: str, user: str, max_tokens: int = 400):
        yield from ["Reponse ", "citee ", "[1]."]


class BrokenLLM:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def generate(self, system: str, user: str, max_tokens: int = 400) -> str:
        raise self.error


def client_for(retriever, llm) -> TestClient:
    service = RagService(retriever, llm, default_config="B")
    return TestClient(create_app(service, make_agent), raise_server_exceptions=False)


def events_of(response) -> list[tuple[str, dict]]:
    found = []
    for block in response.text.strip().split("\n\n"):
        event, data = block.split("\n", 1)
        found.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return found


def post(client: TestClient, **body) -> httpx.Response:
    return client.post("/ask/stream", json={"question": "incidents majeurs TIC"} | body)


def test_stream_rag(retriever):
    response = post(client_for(retriever, WordsLLM()), k=2)
    assert response.headers["content-type"].startswith("text/event-stream")
    found = events_of(response)
    assert [e for e, _ in found] == ["step", "token", "token", "token", "done"]
    assert found[-1][1]["answer"] == "Reponse citee [1]." and found[-1][1]["citations"]


def test_stream_graph_agent(retriever, monkeypatch, tmp_path):
    replies = [json.dumps({"action": "get_article", "args": {"doc": "dora", "number": "19"}}),
               json.dumps({"action": "final", "answer": "x"}), "Delai [DORA art. 19]."]
    fake = FakeListChatModel(responses=replies)
    monkeypatch.setattr(config, "AGENT_IMPL", "langgraph")
    monkeypatch.setattr(model_module, "make_chat_model", lambda *args: fake)
    found = events_of(post(client_for(retriever, None), mode="agent"))
    tokens = [data["text"] for event, data in found if event == "token"]
    assert len(tokens) > 1 and "".join(tokens) == "Delai [DORA art. 19]."
    actions = [data["action"] for event, data in found if event == "step"]
    assert actions == ["get_article", "final", "synthesize"]
    assert found[-1][0] == "done" and found[-1][1]["seen_units"] == ["dora:art_19"]


def test_stream_error_event(retriever):
    response = post(client_for(retriever, BrokenLLM(httpx.ConnectError("secret-host"))))
    event, data = events_of(response)[-1]
    assert event == "error" and data["status"] == 502 and "secret-host" not in response.text


def test_upstream_errors_become_status_codes(retriever):
    for error, status in [(httpx.ReadTimeout("t"), 504), (httpx.ConnectError("c"), 502)]:
        client = client_for(retriever, BrokenLLM(error))
        assert client.post("/ask", json={"question": "une question"}).status_code == status


def test_stream_input_error(retriever):
    client = client_for(retriever, WordsLLM())
    assert post(client, mode="other").status_code == 422
    assert client.post("/ask/stream", json={"question": "a"}).status_code == 422


def test_openai_backend_stream(monkeypatch):
    lines = ['data: {"choices": [{"delta": {"content": "Bon"}}]}', "",
             'data: {"choices": [{"delta": {"content": "jour"}}]}', "data: [DONE]"]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="\n".join(lines))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "stream", client.stream)
    backend = OpenAIBackend("http://llm/v1", "", "m")
    assert list(backend.stream("s", "u")) == ["Bon", "jour"]
