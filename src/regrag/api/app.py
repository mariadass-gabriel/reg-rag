"""FastAPI application: /health, /ask (RAG) and /agent."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from regrag import __version__
from regrag.api.service import RagService, build_service


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)
    config: str | None = Field(default=None, pattern="^[ABC]$")


class Passage(BaseModel):
    ref: str
    chunk_id: str
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[str]
    config: str
    passages: list[Passage]
    latency_s: float


class AgentRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    max_steps: int = Field(default=6, ge=1, le=10)


def create_app(
        service: RagService | None = None,
        agent_factory=None,
        eager: bool = False) -> FastAPI:
    app = FastAPI(title="reg-rag", version=__version__)
    state: dict = {"service": service, "agent": None}

    def get_service() -> RagService:
        if state["service"] is None:
            state["service"] = build_service()
        return state["service"]

    if eager:
        get_service()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> dict:
        return get_service().ask(req.question, req.k, req.config)

    @app.post("/agent")
    def agent(req: AgentRequest) -> dict:
        if agent_factory is None:
            raise HTTPException(status_code=501, detail="agent not configured")
        if state["agent"] is None:
            state["agent"] = agent_factory(get_service())
        return state["agent"].run(req.question, max_steps=req.max_steps)

    return app


def default_app() -> FastAPI:
    """ASGI entry point used by uvicorn: `regrag.api.app:default_app --factory`."""
    try:
        from regrag.agent.loop import make_agent
    except ImportError:
        make_agent = None
    return create_app(agent_factory=make_agent, eager=True)
