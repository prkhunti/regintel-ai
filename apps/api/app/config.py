from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from packages.llm import (
    ModelCatalog,
    ModelSpec,
    ProviderSettings,
    parse_model_specs,
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ───────────────────────────────────────────────────────────────────
    app_env: str = "development"
    log_level: str = "INFO"
    secret_key: str = "changeme"

    # ── Database ─────────────────────────────────────────────────────────────
    database_url: str = "postgresql+asyncpg://regintel:regintel@localhost:5432/regintel"

    # ── Redis / Celery ────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # ── LLM ──────────────────────────────────────────────────────────────────
    llm_provider: str = "mock"
    llm_model: str = "mock"
    llm_allowed_models: str = (
        "ollama::qwen2.5:1.5b-instruct,openai::gpt-4o-mini,anthropic::claude-sonnet-4-6,mock::mock"
    )
    llm_request_timeout_s: float = 120.0
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    ollama_base_url: str = "http://ollama:11434"
    openai_compatible_base_url: str = ""
    openai_compatible_api_key: str = ""

    # ── Embeddings ────────────────────────────────────────────────────────────
    embedding_provider: str = "hashing"
    embedding_model: str = "feature-hashing-v1"
    embedding_dim: int = 1536
    embedding_batch_size: int = 100

    # ── Ingestion ─────────────────────────────────────────────────────────────
    upload_dir: str = "/tmp/regintel/uploads"
    max_file_size_mb: int = 50
    allowed_extensions: list[str] = [".pdf"]

    # ── Chunking ──────────────────────────────────────────────────────────────
    chunk_target_tokens: int = 512
    chunk_overlap_tokens: int = 64
    ocr_text_threshold: int = 50  # chars per page below which OCR is triggered

    @property
    def upload_path(self) -> Path:
        p = Path(self.upload_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def model_catalog(self) -> ModelCatalog:
        provider = self.llm_provider.lower()
        model = self.llm_model
        if provider in {"random", "mock"}:
            provider = "mock"
            model = "mock"
        return ModelCatalog(
            parse_model_specs(self.llm_allowed_models),
            default=ModelSpec(provider=provider, model=model),
        )

    @property
    def provider_settings(self) -> ProviderSettings:
        return ProviderSettings(
            openai_api_key=self.openai_api_key or None,
            anthropic_api_key=self.anthropic_api_key or None,
            ollama_base_url=self.ollama_base_url,
            compatible_base_url=self.openai_compatible_base_url or None,
            compatible_api_key=self.openai_compatible_api_key or None,
            request_timeout_s=self.llm_request_timeout_s,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
