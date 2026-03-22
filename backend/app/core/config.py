from functools import lru_cache
import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # ── Google AI ──────────────────────────────────────────────────────────────
    google_api_key: str = ""
    google_chat_model: str = "models/gemini-2.5-flash"
    google_chat_fallback_models: str = (
        "models/gemini-2.0-flash,models/gemini-pro-latest"
    )
    google_embedding_model: str = "models/gemini-embedding-001"
    google_embedding_fallback_models: str = (
        "models/gemini-embedding-2-preview,models/embedding-001,models/text-embedding-004"
    )

    # ── Pinecone ───────────────────────────────────────────────────────────────
    pinecone_api_key: str = ""
    pinecone_index_name: str = "devlens-codebase"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_recreate_index_on_dimension_mismatch: bool = True

    # ── App ────────────────────────────────────────────────────────────────────
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    # ── RAG Tuning ─────────────────────────────────────────────────────────────
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k_results: int = 4
    embedding_dimension: int = 3072   # gemini-embedding-001 output dimension

    # ── Embedding Rate Limiting (free tier: 100 req/min) ─────────────────────
    embedding_batch_size: int = 10           # Documents per batch to reduce quota spikes
    embedding_max_requests_per_minute: int = 60  # Stay well under 100 free tier limit
    embedding_retry_max_attempts: int = 3   # Max retries for rate limit errors
    embedding_initial_retry_delay_sec: float = 2.0  # Initial backoff for 429 errors

    # ── Filesystem ────────────────────────────────────────────────────────────
    repo_clone_dir: str = "/tmp/devlens_repos"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    def setup_env_vars(self) -> None:
        """Set environment variables for external libraries."""
        if self.google_api_key:
            os.environ["GOOGLE_API_KEY"] = self.google_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
   
    settings = Settings()
    settings.setup_env_vars()
    return settings