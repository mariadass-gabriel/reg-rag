"""Interchangeable LLM backends selected through environment variables."""
from typing import Protocol

from regrag import config


class LLM(Protocol):
    def generate(self, system: str, user: str, max_tokens: int = 400) -> str: ...


class MLXBackend:
    """Local Apple-GPU generation with mlx-lm (development)."""

    def __init__(self, model_name: str, adapter_path: str | None = None) -> None:
        from mlx_lm import load
        self.model, self.tokenizer = load(model_name, adapter_path=adapter_path)

    def generate(self, system: str, user: str, max_tokens: int = 400) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False)
        except Exception:
            merged = [{"role": "user", "content": f"{system}\n\n{user}"}]
            prompt = self.tokenizer.apply_chat_template(
                merged, add_generation_prompt=True, tokenize=False)
        return generate(
            self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens,
            sampler=make_sampler(temp=0.0)).strip()


class OpenAIBackend:
    """Any OpenAI-compatible chat endpoint (API provider, llama.cpp server, Ollama)."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def generate(self, system: str, user: str, max_tokens: int = 400) -> str:
        import httpx
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": 0.0}
        resp = httpx.post(
            f"{self.base_url}/chat/completions", json=payload, headers=headers,
            timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


class ExtractiveBackend:
    """No-LLM fallback: returns the best passage with its citation."""

    def generate(self, system: str, user: str, max_tokens: int = 400) -> str:
        marker = "[1]"
        start = user.find(marker)
        if start < 0:
            return "Contexte insuffisant pour repondre."
        passage = user[start:].split("\n\n")[0]
        return f"Extrait le plus pertinent: {passage[:600]}"


def make_backend(name: str | None = None) -> LLM:
    name = name or config.LLM_BACKEND
    if name == "mlx":
        return MLXBackend(config.GEN_MODEL)
    if name == "openai":
        return OpenAIBackend(config.LLM_BASE_URL, config.LLM_API_KEY, config.LLM_MODEL_NAME)
    if name == "extractive":
        return ExtractiveBackend()
    raise ValueError(f"unknown backend: {name}")
