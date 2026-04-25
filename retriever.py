from __future__ import annotations

from langchain_core.retrievers import BaseRetriever
from langchain_community.vectorstores import Chroma



def build_retriever(vectorstore: Chroma, *, k: int) -> BaseRetriever:
    return vectorstore.as_retriever(search_kwargs={"k": k})

