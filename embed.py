from __future__ import annotations

import os
from typing import List

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma


from config import Settings


def build_embeddings(settings: Settings) -> OllamaEmbeddings:
    return OllamaEmbeddings(model=settings.embedding_model)


def build_or_load_vectorstore(
    settings: Settings,
    *,
    chunks: List[Document],
    embeddings: OllamaEmbeddings,
) -> Chroma:
    if os.path.exists(settings.db_dir):
        return Chroma(
            persist_directory=settings.db_dir,
            embedding_function=embeddings,
        )

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=settings.db_dir,
    )

