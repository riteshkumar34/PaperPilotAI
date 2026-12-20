"""Application configuration loaded exclusively from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent


class Settings(BaseSettings):
    """Typed environment settings for PaperPilot AI."""

    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT / ".env"), str(BACKEND_ROOT / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    llm_provider: Literal["gemini", "openai", "groq"] = Field(
        default="gemini",
        alias="LLM_PROVIDER",
    )
    llm_model: str = Field(
        default="gemini-2.5-flash",
        alias="LLM_MODEL",
    )
    embedding_model: str = Field(
        default="",
        alias="EMBEDDING_MODEL",
    )
    llm_api_key: str = Field(
        default="",
        alias="LLM_API_KEY",
    )
    embedding_api_key: str = Field(
        default="",
        alias="EMBEDDING_API_KEY",
    )

    backend_host: str = Field(default="127.0.0.1", alias="BACKEND_HOST")
    backend_port: int = Field(default=8000, alias="BACKEND_PORT")
    cors_origins: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000",
        alias="CORS_ORIGINS",
    )

    data_dir: str = Field(default="data", alias="DATA_DIR")

    # Retrieval & chunking parameters
    chunk_size_chars: int = Field(default=1400, alias="CHUNK_SIZE_CHARS")
    chunk_overlap_chars: int = Field(default=220, alias="CHUNK_OVERLAP_CHARS")
    retrieval_top_k: int = Field(default=10, alias="RETRIEVAL_TOP_K")
    max_critic_retries: int = Field(default=2, alias="MAX_CRITIC_RETRIES")

    @property
    def resolved_data_dir(self) -> Path:
        raw = Path(self.data_dir)
        return raw if raw.is_absolute() else (BACKEND_ROOT / raw).resolve()

    @property
    def uploads_dir(self) -> Path:
        path = self.resolved_data_dir / "uploads"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def store_dir(self) -> Path:
        path = self.resolved_data_dir / "store"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def effective_embedding_api_key(self) -> str:
        return (self.embedding_api_key or self.llm_api_key).strip()

    @property
    def has_api_key(self) -> bool:
        return bool(self.llm_api_key.strip())

    @property
    def effective_embedding_model(self) -> str:
        """Return the configured embedding model or empty string when unsupported."""
        explicit = self.embedding_model.strip()
        if explicit:
            return explicit
        if self.llm_provider == "gemini":
            return "text-embedding-004"
        if self.llm_provider == "openai":
            return "text-embedding-3-small"
        # Groq does not expose a native embeddings endpoint.
        return ""

    @property
    def embeddings_enabled(self) -> bool:
        return (
            self.llm_provider in ("gemini", "openai")
            and bool(self.effective_embedding_model)
            and bool(self.effective_embedding_api_key)
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reload_settings() -> Settings:
    get_settings.cache_clear()
    return get_settings()
