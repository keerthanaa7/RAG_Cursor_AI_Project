from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough, RunnableSequence
from langchain_ollama import OllamaLLM


def build_qa_chain(retriever: BaseRetriever, *, llm: OllamaLLM) -> RunnableSequence:
    prompt = ChatPromptTemplate.from_template(
        """
Answer ONLY from the context below.
If you don't know, say you don't know.

Context:
{context}

Question:
{input}
""".strip()
    )

    return (
        {"context": retriever, "input": RunnablePassthrough()}
        | prompt
        | llm
    )

