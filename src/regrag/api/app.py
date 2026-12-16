"""FastAPI application: /health, /ask, /ask/stream (SSE) and /agent."""
import logging

import httpx
import openai
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from regrag import __version__, obs
from regrag.api.schemas import (
    AgentRequest,
    AskRequest,
    AskResponse,
    HealthResponse,
    StreamRequest)
from regrag.api.service import RagService, build_service
from regrag.api.stream import error_of, events

LOG = logging.getLogger("regrag.api")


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

    def get_agent():
        if agent_factory is None:
            raise HTTPException(status_code=501, detail="agent not configured")
        if state["agent"] is None:
            state["agent"] = agent_factory(get_service())
        return state["agent"]

    @app.exception_handler(httpx.HTTPError)
    @app.exception_handler(openai.APIError)
    @app.exception_handler(TimeoutError)
    def failure(request: Request, exc: Exception) -> JSONResponse:
        status, message = error_of(exc)
        LOG.warning("%s failed: %s", request.url.path, type(exc).__name__)
        return JSONResponse({"detail": message}, status_code=status)

    if eager:
        get_service()

    @app.get("/health", response_model=HealthResponse)
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> dict:
        service = get_service()
        with obs.traced("/ask", req.question):
            return service.ask(req.question, req.k, req.config)

    @app.post("/ask/stream")
    def ask_stream(req: StreamRequest) -> StreamingResponse:
        agent = get_agent() if req.mode == "agent" else None
        return StreamingResponse(
            events(get_service(), agent, req), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/agent")
    def agent(req: AgentRequest) -> dict:
        runner = get_agent()
        with obs.traced("/agent", req.question):
            return runner.run(req.question, max_steps=req.max_steps)

    @app.get("/metrics")
    def metrics() -> dict:
        return obs.METRICS.summary()

    return app


def default_app() -> FastAPI:
    """ASGI entry point used by uvicorn: `regrag.api.app:default_app --factory`."""
    try:
        from regrag.agent.loop import make_agent
    except ImportError:
        make_agent = None
    return create_app(agent_factory=make_agent, eager=True)
