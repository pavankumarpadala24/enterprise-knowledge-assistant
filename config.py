import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = os.environ.get("GROQ_API_KEY", "")
    llm_model: str = os.environ.get("LLM_MODEL", "openai/gpt-oss-120b")
    embedding_model: str = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    reranker_model: str = os.environ.get("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    documents_dir: str = os.environ.get("DOCUMENTS_DIR", "data/documents")
    index_dir: str = os.environ.get("INDEX_DIR", "data/index")
    chunk_size: int = 800
    chunk_overlap: int = 120
    dense_candidates: int = 30
    sparse_candidates: int = 30
    fused_candidates: int = 20
    rerank_top_k: int = 5
    max_rewrite_attempts: int = 2
    history_turns: int = 6


settings = Settings()
