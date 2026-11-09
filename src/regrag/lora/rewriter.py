"""Query rewriter: a small LLM (optionally with a LoRA adapter) that expands a user question."""
from regrag import config

SYSTEM = (
    "Reecris la question de l'utilisateur en une requete de recherche formelle pour retrouver "
    "le passage pertinent dans DORA, NIS2 ou le guide d'homologation ANSSI: utilise le "
    "vocabulaire reglementaire exact, sans phrase de politesse.")


class Rewriter:
    def __init__(self, model_name: str = config.REWRITER_BASE, adapter: str | None = None) -> None:
        from regrag.generation.backends import MLXBackend
        self.llm = MLXBackend(model_name, adapter_path=adapter)
        self.cache: dict[str, str] = {}

    def __call__(self, question: str) -> str:
        if question not in self.cache:
            self.cache[question] = self.llm.generate(SYSTEM, question, max_tokens=80)
        return self.cache[question]
