from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Настройки из переменных окружения и .env (см. .env.example)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"

    database_url: str = "postgresql+asyncpg://dekanat:dekanat@localhost:5434/dekanat"
    redis_url: str = "redis://localhost:6379/0"

    # LLM: любой OpenAI-совместимый сервер (Ollama в dev, vLLM в prod)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen3:4b-instruct-2507-q4_K_M"
    llm_api_key: SecretStr = SecretStr("ollama")
    llm_timeout_s: float = 60.0

    # RAG
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    confidence_threshold: float = Field(0.65, ge=0.0, le=1.0)

    rate_limit_per_minute: int = 20

    # Диалог
    dialog_ttl_s: int = 1800  # неактивный диалог забывается через 30 мин
    intent_llm_enabled: bool = True  # LLM для классификации, если правила не сработали
    schedule_cache_ttl_s: int = Field(900, le=900)  # ≤ 15 мин (Ф-03)
    worker_interval_s: float = 60.0  # повтор заявок к 1С и проверка статусов справок

    # Привязка аккаунта (Ф-01): dev — заглушка входа на мок-профилях, oidc — SSO вуза
    sso_backend: Literal["dev", "oidc"] = "dev"
    link_ttl_s: int = Field(600, le=600)  # одноразовая ссылка ≤ 10 мин
    lk_base_url: str = "https://lk.example.edu"  # личный кабинет: ссылки на готовые справки

    erp_backend: Literal["mock", "real"] = "mock"
    schedule_backend: Literal["mock", "real"] = "mock"
    helpdesk_backend: Literal["mock", "real"] = "mock"

    telegram_bot_token: SecretStr | None = None
    telegram_webhook_secret: SecretStr | None = None
    public_base_url: str = "http://localhost:8000"

    @property
    def telegram_enabled(self) -> bool:
        return bool(self.telegram_bot_token and self.telegram_bot_token.get_secret_value())


@lru_cache
def get_settings() -> Settings:
    return Settings()
