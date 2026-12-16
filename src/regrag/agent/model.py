"""LangChain chat model for any OpenAI-compatible server, configured by environment."""
from langchain_openai import ChatOpenAI

from regrag import config


def make_chat_model(
        max_tokens: int = 400,
        timeout: float = config.LLM_TIMEOUT) -> ChatOpenAI:
    """Build the model from REGRAG_LLM_BASE_URL, _MODEL_NAME and _API_KEY."""
    return ChatOpenAI(
        base_url=config.LLM_BASE_URL,
        api_key=config.LLM_API_KEY or "not-needed",
        model=config.LLM_MODEL_NAME,
        temperature=0.0,
        timeout=timeout,
        max_retries=0,
        stream_usage=True,
        extra_body={"max_tokens": max_tokens})
