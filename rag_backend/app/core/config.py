from functools import lru_cache
import os
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings; process variables override the local environment file."""

    app_name: str = "Company Knowledge API"
    app_version: str = "0.2.0"
    app_env: Literal["development", "test", "staging", "production"] = "development"
    groq_dev_api_key: str = Field(
        default="", repr=False,
        validation_alias=AliasChoices("groq_dev_api_key", "groq_api_key"),
    )
    groq_model: str = ""
    tavily_api_key: str = Field(default="", repr=False)
    pinecone_api_key: str = Field(default="", repr=False)
    pinecone_index_name: str = ""
    pinecone_namespace: str = ""
    embedding_provider: Literal["huggingface", "openai"] = "huggingface"
    embedding_dimensions: int | None = Field(default=None, gt=0)
    huggingface_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    hf_token: str = Field(default="", repr=False)
    openai_embedding_model: str = "text-embedding-3-small"
    openai_api_key: str = Field(default="", repr=False)
    rag_service_secret: str = Field(default="", repr=False)
    admin_api_key: str = Field(default="", repr=False)

    top_k: int = Field(default=5, ge=1, le=20)
    max_retries: int = Field(default=3, ge=0, le=5)
    provider_timeout_seconds: float = Field(default=30, gt=0, le=120)
    chat_timeout_seconds: float = Field(default=120, gt=0, le=240)
    stream_heartbeat_seconds: float = Field(default=10, gt=0, le=30)
    allow_web_search: bool = True
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1)
    max_document_characters: int = Field(default=1_000_000, ge=1)

    audit_database_url: str = Field(default="", repr=False)
    audit_db_path: str = str(BASE_DIR / "data" / "audit_logs.db")
    audit_store_questions: bool = False
    upload_dir: str = str(BASE_DIR / "data" / "uploads")
    sample_kb_dir: str = str(BASE_DIR / "data")

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"), env_file_encoding="utf-8", extra="ignore",
    )

    @model_validator(mode="after")
    def environment_defaults(self):
        if not self.pinecone_namespace.strip():
            self.pinecone_namespace = f"company-knowledge-{self.app_env}"
        if self.app_env in {"production", "staging"}:
            if not self.audit_database_url.startswith(("postgresql://", "postgres://", "postgresql+psycopg://")):
                raise ValueError("Hosted environments require a PostgreSQL AUDIT_DATABASE_URL")
            if not self.rag_service_secret or not self.admin_api_key:
                raise ValueError("Hosted environments require service and admin credentials")
        return self


@lru_cache()
def get_settings() -> Settings:
    # Offline tests must never load a developer's local credentials or data paths.
    if os.environ.get("APP_ENV", "").lower() == "test":
        return Settings(_env_file=None)
    return Settings()
