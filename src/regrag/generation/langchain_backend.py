"""OpenAI-compatible backend through LangChain, so that calls are traced by callbacks."""
from collections.abc import Iterator

from langchain_core.messages import HumanMessage, SystemMessage

from regrag import obs
from regrag.agent.model import make_chat_model


class LangChainBackend:
    def __init__(self) -> None:
        self.model = make_chat_model()

    def _call(self, system: str, user: str, max_tokens: int):
        messages = [SystemMessage(content=system), HumanMessage(content=user)]
        return self.model.bind(extra_body={"max_tokens": max_tokens}), messages

    def generate(self, system: str, user: str, max_tokens: int = 400) -> str:
        model, messages = self._call(system, user, max_tokens)
        return str(model.invoke(messages, config=obs.current()).content).strip()

    def stream(self, system: str, user: str, max_tokens: int = 400) -> Iterator[str]:
        model, messages = self._call(system, user, max_tokens)
        for chunk in model.stream(messages, config=obs.current()):
            if chunk.content:
                yield str(chunk.content)
