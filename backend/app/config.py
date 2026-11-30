"""Application settings, loaded from environment variables / the .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # ---- LLM -------------------------------------------------------------
    # "openai"    -> any OpenAI-compatible API (OpenAI, Groq, Ollama, OpenRouter, Gemini, ...)
    # "anthropic" -> Claude via the official Anthropic SDK
    llm_provider: str = "openai"
    llm_api_key: str = ""
    llm_base_url: str = ""  # e.g. https://api.groq.com/openai/v1 or http://localhost:11434/v1
    llm_model: str = ""
    # Optional cheaper/faster model just for entity extraction (falls back to llm_model)
    extraction_model: str = ""

    # ---- Embeddings (local, free, no API key) -----------------------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384  # must match the model (bge-small = 384); fixes the vector(N) column size

    # ---- Storage: PostgreSQL + pgvector ------------------------------------
    # Docker sets this to the `db` service; for local development the container is exposed on port 5434.
    database_url: str = "postgresql://graphrag:graphrag@localhost:5434/graphrag"

    # ---- Ingestion ---------------------------------------------------------
    chunk_size: int = 1200  # characters
    chunk_overlap: int = 200
    extraction_workers: int = 4  # parallel LLM calls while extracting a document
    max_upload_mb: int = 10  # bigger files are rejected (a huge file = thousands of LLM calls)
    entity_types: list[str] = [
        "PERSON",
        "ORGANIZATION",
        "LOCATION",
        "EVENT",
        "CONCEPT",
        "PRODUCT",
    ]

    # ---- Retrieval ---------------------------------------------------------
    top_k_chunks: int = 6
    top_k_entities: int = 8
    max_context_relationships: int = 40
    entity_similarity_threshold: float = 0.55
    # The entity search box only suggests semantic (non-name) matches above this; with bge-small,
    # unrelated text still scores ~0.55, real matches ~0.65+.
    entity_search_min_similarity: float = 0.6

    # ---- API ---------------------------------------------------------------
    # Set as JSON in the environment, e.g. CORS_ORIGINS=["https://my-app.vercel.app"]
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    # Optional regex for origins that change per deploy, e.g. Vercel previews:
    # CORS_ORIGIN_REGEX=https://graphrag-[a-z0-9-]+\.vercel\.app
    cors_origin_regex: str = ""

    # ---- Hosting / security --------------------------------------------------
    # When set, every API call (except /api/health) must send this value in the X-Access-Key
    # header - the web app asks for it once. Leave empty only for local use: anyone who can reach
    # an open backend can upload, delete and spend your LLM credits.
    app_access_key: str = ""
    # Per-client limits on the endpoints that cost LLM calls (0 = no limit).
    rate_limit_queries_per_minute: int = 20
    rate_limit_uploads_per_minute: int = 10

    @model_validator(mode="after")
    def _check_chunking(self):
        if self.chunk_size < 100:
            raise ValueError("CHUNK_SIZE must be at least 100 characters")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")
        return self

    @property
    def llm_configured(self) -> bool:
        if not self.llm_model:
            return False
        if self.llm_provider == "anthropic":
            return bool(self.llm_api_key)
        # Local servers such as Ollama don't need a key, only a base URL.
        return bool(self.llm_api_key or self.llm_base_url)


@lru_cache
def get_settings() -> Settings:
    return Settings()
