from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CIE_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    max_upload_mb: int = 20
    max_pages: int = 500

    chunk_max_chars: int = 1200
    chunk_min_chars: int = 200
    chunk_overlap_sentences: int = 1

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    use_dense: bool = True
    use_reranker: bool = True
    candidate_k: int = 30
    rerank_k: int = 20
    top_k: int = 6

    # "auto" picks the first provider with an API key, else "extractive".
    llm_provider: str = "auto"
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_timeout_s: float = 45.0
    llm_max_retries: int = 2
    llm_max_output_tokens: int = 700
    llm_reasoning_effort: str | None = "low"
    report_max_output_tokens: int = 3000
    report_hits_per_term: int = 3
    report_max_source_chars: int = 18000  # ~4.5k tokens: one report fits an 8k tokens/min free tier

    # Public-demo protection: max /ask + /report + upload requests per client IP per minute (0 = off).
    rate_limit_per_min: int = 0
    trust_proxy: bool = False
    # Ingest samples/ at startup so a fresh deployment has contracts to try.
    preload_samples: bool = False
    samples_only: bool = False

    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    groq_api_key: str | None = None
    gemini_api_key: str | None = None

    # Below this rerank score the question is treated as not covered by the contract.
    abstain_rerank_score: float = -9.0
    # Without an LLM to say "not found", the retrieval score is the only refusal signal.
    extractive_abstain_rerank_score: float = -5.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
