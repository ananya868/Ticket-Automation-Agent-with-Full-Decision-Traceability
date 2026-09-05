"""Runtime configuration, loaded from .env.

Every external dependency and every cost lever is configured here rather than
hardcoded, so the evaluation harness can run the same pipeline under different
model tiers (premium-everywhere baseline vs routed) without code changes.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM ---
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_base_url: str | None = Field(default=None, alias="OPENAI_BASE_URL")
    model_cheap: str = Field(default="gpt-4o-mini", alias="MODEL_CHEAP")
    model_premium: str = Field(default="gpt-4o", alias="MODEL_PREMIUM")
    embedding_model: str = Field(default="text-embedding-3-small", alias="EMBEDDING_MODEL")
    embedding_dim: int = Field(default=1536, alias="EMBEDDING_DIM")

    # --- Storage and retrieval ---
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_api_key: str | None = Field(default=None, alias="QDRANT_API_KEY")
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    trace_db_url: str = Field(
        default="postgresql+psycopg://postgres:localdev@localhost:5433/traceability",
        alias="TRACE_DB_URL",
    )

    # --- Observability ---
    langfuse_host: str = Field(default="http://localhost:3000", alias="LANGFUSE_HOST")
    langfuse_public_key: str = Field(default="", alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", alias="LANGFUSE_SECRET_KEY")

    # --- Cost controls ---
    per_ticket_cost_ceiling_usd: float = Field(default=0.05, alias="PER_TICKET_COST_CEILING_USD")

    @property
    def langfuse_enabled(self) -> bool:
        """Langfuse is optional. The pipeline must run without it."""
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
