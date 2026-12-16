"""Request tracing: steps, durations, tokens and cost, kept locally and optionally in Langfuse.

Everything goes through LangChain callbacks. Langfuse is off unless REGRAG_TRACING=langfuse.
Question and answer text leaves the process only if REGRAG_TRACE_CONTENT=1.
"""
import json
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from langchain_core.callbacks import BaseCallbackHandler, CallbackManager

CURRENT: ContextVar[dict | None] = ContextVar("regrag_trace_config", default=None)
_LANGFUSE: dict = {}


def current() -> dict | None:
    """LangChain config of the request being traced, if any."""
    return CURRENT.get()


def redact(data: object) -> object:
    if os.environ.get("REGRAG_TRACE_CONTENT") == "1":
        return data
    if isinstance(data, str):
        return f"<redacted {len(data)} chars>"
    if isinstance(data, dict):
        return {key: redact(value) for key, value in data.items()}
    if isinstance(data, list | tuple):
        return [redact(value) for value in data]
    if data is None or isinstance(data, bool | int | float):
        return data
    return f"<redacted {type(data).__name__}>"


def langfuse_client(**options):
    """Return the shared Langfuse client, or None when tracing is off."""
    if os.environ.get("REGRAG_TRACING") != "langfuse":
        return None
    if "client" not in _LANGFUSE:
        from langfuse import Langfuse
        _LANGFUSE["client"] = Langfuse(mask=lambda *, data, **_: redact(data), **options)
    return _LANGFUSE["client"]


def safe_error(error: BaseException) -> BaseException:
    """Error messages can echo the request and are not covered by the Langfuse mask."""
    if os.environ.get("REGRAG_TRACE_CONTENT") == "1":
        return error
    return RuntimeError(type(error).__name__)


def langfuse_handler():
    from langfuse.langchain import CallbackHandler

    class SafeHandler(CallbackHandler):
        def on_chain_error(self, error, **kwargs):
            return super().on_chain_error(safe_error(error), **kwargs)

        def on_tool_error(self, error, **kwargs):
            return super().on_tool_error(safe_error(error), **kwargs)

        def on_llm_error(self, error, **kwargs):
            return super().on_llm_error(safe_error(error), **kwargs)

        def on_retriever_error(self, error, **kwargs):
            return super().on_retriever_error(safe_error(error), **kwargs)

        def on_llm_end(self, response, *, run_id, **kwargs):
            # Langfuse has no price for a self-served model, so send our own estimate.
            # _runs is private to the SDK: test_langfuse_receives_cost guards upgrades.
            generation = self._runs.get(run_id)
            cost = cost_details(response)
            if generation is not None and cost is not None:
                generation.update(cost_details=cost)
            return super().on_llm_end(response, run_id=run_id, **kwargs)

    return SafeHandler()


def usage_of(response) -> dict:
    message = getattr(response.generations[0][0], "message", None)
    return getattr(message, "usage_metadata", None) or {}


def cost_details(response) -> dict | None:
    """Cost of one LLM call, or None when no price is configured."""
    usage = usage_of(response)
    tokens_in, tokens_out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    total = cost_of(tokens_in, tokens_out)
    if not total:
        return None
    return {"input": cost_of(tokens_in, 0), "output": cost_of(0, tokens_out), "total": total}


def cost_of(input_tokens: int, output_tokens: int) -> float:
    price_in = float(os.environ.get("REGRAG_PRICE_INPUT_PER_M", "0"))
    price_out = float(os.environ.get("REGRAG_PRICE_OUTPUT_PER_M", "0"))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


class SpanRecorder(BaseCallbackHandler):
    """Collect one span per chain node, tool call and LLM call; no text is kept."""

    run_inline = True

    def __init__(self) -> None:
        self.spans: list[dict] = []
        self._open: dict = {}

    def _start(self, run_id, kind: str, name: str) -> None:
        self._open[run_id] = (kind, name, time.perf_counter())

    def _end(self, run_id, **extra) -> None:
        if run_id in self._open:
            kind, name, start = self._open.pop(run_id)
            seconds = round(time.perf_counter() - start, 4)
            self.spans.append({"kind": kind, "name": name, "seconds": seconds} | extra)

    def on_chain_start(self, serialized, inputs, *, run_id, tags=None, **kwargs) -> None:
        name = kwargs.get("name") or "chain"
        if "langsmith:hidden" not in (tags or []) and not name.startswith("after_"):
            self._start(run_id, "step", name)

    def on_chain_end(self, outputs, *, run_id, **kwargs) -> None:
        self._end(run_id)

    def on_chain_error(self, error, *, run_id, **kwargs) -> None:
        self._end(run_id, error=type(error).__name__)

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs) -> None:
        self._start(run_id, "tool", kwargs.get("name") or serialized.get("name", "tool"))

    def on_tool_end(self, output, *, run_id, **kwargs) -> None:
        self._end(run_id)

    def on_tool_error(self, error, *, run_id, **kwargs) -> None:
        self._end(run_id, error=type(error).__name__)

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs) -> None:
        self._start(run_id, "llm", "llm")

    def on_llm_end(self, response, *, run_id, **kwargs) -> None:
        usage = usage_of(response)
        self._end(
            run_id, input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0))

    def on_llm_error(self, error, *, run_id, **kwargs) -> None:
        self._end(run_id, error=type(error).__name__)


class Metrics:
    """Last requests of this process only: they are lost on restart."""

    def __init__(self, size: int = 1000) -> None:
        self.records: deque = deque(maxlen=size)
        self.lock = threading.Lock()

    def add(self, record: dict) -> None:
        with self.lock:
            self.records.append(record)

    def summary(self) -> dict:
        with self.lock:
            records = list(self.records)
        out = {"requests": len(records), "errors": sum(1 for r in records if r["error"])}
        if not records:
            return out
        seconds = sorted(r["seconds"] for r in records)
        for name, q in (("latency_p50_s", 0.50), ("latency_p95_s", 0.95)):
            out[name] = seconds[max(0, int(q * len(seconds) + 0.999999) - 1)]
        for key in ("cost", "input_tokens", "output_tokens"):
            out[f"mean_{key}"] = sum(r[key] for r in records) / len(records)
        return out


METRICS = Metrics()


class RequestTrace:
    def __init__(self, endpoint: str, question: str) -> None:
        self.endpoint = endpoint
        self.recorder = SpanRecorder()
        self.langfuse = None
        handlers: list[BaseCallbackHandler] = [self.recorder]
        if langfuse_client() is not None:
            self.langfuse = langfuse_handler()
            handlers.append(self.langfuse)
        self.start = time.perf_counter()
        manager = CallbackManager.configure(inheritable_callbacks=handlers)
        self.run = manager.on_chain_start(
            None, {"question": question}, name=f"request:{endpoint}")
        self.record: dict | None = None

    def config(self) -> dict:
        return {"callbacks": self.run.get_child()}

    @contextmanager
    def active(self) -> Iterator[None]:
        token = CURRENT.set(self.config())
        try:
            yield
        finally:
            CURRENT.reset(token)

    def finish(self, error: str | None = None) -> dict:
        if self.record is not None:
            return self.record
        self.run.on_chain_end({"error": error})
        llm = [s for s in self.recorder.spans if s["kind"] == "llm"]
        tokens_in = sum(s.get("input_tokens", 0) for s in llm)
        tokens_out = sum(s.get("output_tokens", 0) for s in llm)
        self.record = {
            "id": uuid.uuid4().hex, "endpoint": self.endpoint, "error": error,
            "version": os.environ.get("REGRAG_VERSION", "dev"),
            "seconds": round(time.perf_counter() - self.start, 4),
            "input_tokens": tokens_in, "output_tokens": tokens_out,
            "cost": cost_of(tokens_in, tokens_out),
            "trace_id": self.langfuse.last_trace_id if self.langfuse else None,
            "spans": self.recorder.spans}
        METRICS.add(self.record)
        print(json.dumps(self.record), flush=True)
        return self.record


@contextmanager
def traced(endpoint: str, question: str) -> Iterator[RequestTrace]:
    trace = RequestTrace(endpoint, question)
    error = None
    try:
        with trace.active():
            yield trace
    except Exception as exc:
        error = type(exc).__name__
        raise
    finally:
        trace.finish(error)
