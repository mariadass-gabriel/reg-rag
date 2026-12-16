"""Server-sent events for /ask/stream: agent or retrieval steps, answer tokens, then done."""
import json
import logging
import time
from collections.abc import Iterator

from regrag import config, obs
from regrag.api.schemas import StreamRequest
from regrag.api.service import RagService

LOG = logging.getLogger("regrag.api")


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def error_of(exc: Exception) -> tuple[int, str]:
    """Map an exception to an HTTP status and a message that leaks no internal detail."""
    names = {cls.__name__ for cls in type(exc).__mro__}
    if names & {"TimeoutException", "APITimeoutError", "TimeoutError"}:
        return 504, "the language model did not answer in time"
    if names & {"HTTPError", "APIError"}:
        return 502, "the language model server failed"
    return 500, "internal error"


def events(service: RagService, agent, req: StreamRequest) -> Iterator[str]:
    deadline = time.monotonic() + config.REQUEST_TIMEOUT
    trace = obs.RequestTrace(f"/ask/stream:{req.mode}", req.question)
    error = None
    try:
        if req.mode == "agent":
            source = agent.stream(req.question, trace_config=trace.config())
        else:
            source = service.ask_stream(req.question, req.k, req.config, trace.config())
        for event, data in source:
            yield sse(event, data)
            if time.monotonic() > deadline and event != "done":
                raise TimeoutError
    except Exception as exc:
        status, message = error_of(exc)
        error = type(exc).__name__
        LOG.warning("stream failed: %s", error)
        yield sse("error", {"status": status, "message": message})
    finally:
        trace.finish(error)
