from __future__ import annotations

from langchain_ollama import OllamaLLM

from config import Settings


def build_llm(settings: Settings) -> OllamaLLM:
    return OllamaLLM(model=settings.model_name, temperature=settings.temperature)

