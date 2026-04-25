from __future__ import annotations

from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
    from langchain_ollama import OllamaLLM

from agentic_config import AgenticSettings


class AgenticRAG:
    def __init__(self, retriever, llm, settings: AgenticSettings):
        self.retriever = retriever
        self.llm = llm
        self.settings = settings

    # -----------------------------
    # query rewrite (optional)
    # -----------------------------
    def rewrite_query(self, question: str) -> str:
        if not self.settings.enable_query_rewrite:
            return question

        prompt = f"""
Rewrite this question into a better search query.

Question:
{question}

Return ONLY the rewritten query.
"""
        return self.llm.invoke(prompt).strip()

    # -----------------------------
    # evaluate context
    # -----------------------------
    def is_context_good(self, question: str, context: str) -> bool:
        prompt = f"""
You are a strict evaluator.

Return YES only if context is sufficient. Otherwise NO.

Context:
{context}

Question:
{question}
"""
        result = self.llm.invoke(prompt).strip().lower()
        return "yes" in result

    # -----------------------------
    # format docs
    # -----------------------------
    def format_docs(self, docs: List) -> str:
        return "\n\n".join(getattr(d, "page_content", str(d)) for d in docs)

    # -----------------------------
    # answer
    # -----------------------------
    def answer(self, question: str, context: str) -> str:
        prompt = f"""
Answer ONLY using the context below.

If insufficient, say "I don't know".

Context:
{context}

Question:
{question}
"""
        return self.llm.invoke(prompt).strip()

    # -----------------------------
    # main loop
    # -----------------------------
    def run(self, question: str) -> str:
        query = question

        for _ in range(self.settings.max_iterations):

            docs = self.retriever.get_relevant_documents(query)
            context = self.format_docs(docs)

            if self.settings.enable_self_evaluation:
                if self.is_context_good(question, context):
                    return self.answer(question, context)

            query = self.rewrite_query(question)

        docs = self.retriever.get_relevant_documents(query)
        context = self.format_docs(docs)
        return self.answer(question, context)
