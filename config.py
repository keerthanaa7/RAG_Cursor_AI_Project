from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    file_path: str = "data.txt"
    model_name: str = "llama3"
    embedding_model: str = "nomic-embed-text"
    db_dir: str = "./chroma_db"

    chunk_size: int = 500
    chunk_overlap: int = 50

    k: int = 2
    temperature: float = 0.0

