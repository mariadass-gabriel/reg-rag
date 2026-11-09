from fastapi.testclient import TestClient

from regrag.api.app import create_app
from regrag.api.service import RagService
from regrag.generation.rag import REFUSAL, answer_question, parse_citations
from regrag.generation.jsonutil import extract_json


class FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, system: str, user: str, max_tokens: int = 400) -> str:
        self.prompts.append(user)
        return self.reply


def test_answer_with_citations(retriever):
    hits = retriever.search("incidents majeurs TIC", 3, "B")
    answer = answer_question("q", hits, FakeLLM("Declaration obligatoire [1]. Voir aussi [9]."))
    assert not answer.refused
    assert answer.cited_refs == [hits[0].chunk["ref"]]


def test_refusal_on_low_score(retriever):
    hits = retriever.search("incidents majeurs TIC", 3, "C")
    llm = FakeLLM("x")
    answer = answer_question("q", hits, llm, min_score=10.0)
    assert answer.refused and answer.text == REFUSAL and not llm.prompts


def test_refusal_text_detected(retriever):
    hits = retriever.search("incidents", 2, "B")
    answer = answer_question("q", hits, FakeLLM(REFUSAL))
    assert answer.refused and answer.cited_chunks == []


def test_parse_citations_ignores_out_of_range(retriever):
    hits = retriever.search("incidents", 2, "B")
    assert parse_citations("[0] [3] [2]", hits) == [hits[1].chunk]


def test_extract_json():
    assert extract_json('blah {"a": 1} tail') == {"a": 1}
    assert extract_json("[1, 2]") == [1, 2]
    assert extract_json("no json") is None


def make_client(retriever, agent_factory=None):
    service = RagService(retriever, FakeLLM("Reponse [1]."), default_config="C")
    return TestClient(create_app(service, agent_factory))


def test_health(retriever):
    assert make_client(retriever).get("/health").json()["status"] == "ok"


def test_ask(retriever):
    resp = make_client(retriever).post(
        "/ask", json={"question": "notification des incidents majeurs", "k": 3})
    body = resp.json()
    assert resp.status_code == 200
    assert body["citations"] and len(body["passages"]) == 3 and body["config"] == "C"


def test_ask_validation(retriever):
    client = make_client(retriever)
    assert client.post("/ask", json={"question": "a"}).status_code == 422
    assert client.post("/ask", json={"question": "valide?", "config": "Z"}).status_code == 422


def test_agent_not_configured(retriever):
    resp = make_client(retriever).post("/agent", json={"question": "une question"})
    assert resp.status_code == 501
