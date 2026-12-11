from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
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
    # false — база знаний всегда отказывает (вопросы уходят оператору), модели не грузятся
    rag_enabled: bool = True
    # Оценка реранкера ниже — релевантных фрагментов нет, отказ
    rag_min_score: float = Field(0.3, ge=0.0, le=1.0)
    rag_top_k: int = Field(4, ge=1, le=10)  # фрагментов в контексте LLM
    rag_chunk_chars: int = Field(1500, ge=300, le=4000)
    # Глоссарий разговорных слов → термины регламентов (app/rag/glossary.txt или свой файл)
    rag_glossary_enabled: bool = True
    rag_glossary_path: str = ""
    # Поиск и реранкер согласны (один и тот же лучший фрагмент, косинус ≥ RAG_AGREE_COS) —
    # уверенность поднимается: s + (1 − s) · RAG_AGREE_BOOST. 0 — выключено
    rag_agree_cos: float = Field(0.63, ge=0.0, le=1.0)
    rag_agree_boost: float = Field(0.5, ge=0.0, le=1.0)
    # Загрузить модели при старте (иначе — при первом вопросе, это 20–60 с)
    rag_preload: bool = False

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

    # Оператор (Ф-07, Ф-08): пока диалог у оператора, состояние живёт дольше обычного
    handoff_ttl_s: int = 7 * 24 * 3600
    staff_session_ttl_s: int = 8 * 3600  # сессия сотрудника в панели

    # Веб-виджет: разрешённые Origin через запятую; пусто — любые (только dev)
    widget_allowed_origins: str = ""

    # База знаний и FAQ (Ф-09)
    faq_min_score: float = Field(0.6, ge=0.0, le=1.0)  # порог совпадения вопроса с FAQ
    kb_storage_dir: str = "data/kb"
    kb_max_upload_mb: int = 20

    # Журналы и аналитика (Ф-10)
    log_retention_days: int = 365  # 12 месяцев (ТЗ п. 4.8.1)
    resolution_window_h: int = 24  # окно повтора интента для признака «решён»
    maintenance_interval_s: float = 3600.0  # расчёт «решён» и очистка старых журналов
    # Соль для псевдонимов в обезличенной выгрузке; в prod обязательна своя
    analytics_salt: SecretStr = SecretStr("dev-only-salt")

    erp_backend: Literal["mock", "real"] = "mock"
    schedule_backend: Literal["mock", "real", "osu"] = "mock"
    helpdesk_backend: Literal["mock", "real"] = "mock"

    telegram_bot_token: SecretStr | None = None
    telegram_webhook_secret: SecretStr | None = None
    vk_group_id: int = Field(default=0, ge=0)
    vk_diagnostics_enabled: bool = True
    vk_group_token: SecretStr | None = None
    public_base_url: str = "http://localhost:8000"

    @model_validator(mode="after")
    def _prod_secrets(self) -> "Settings":
        if self.app_env == "prod" and self.analytics_salt.get_secret_value() == "dev-only-salt":
            raise ValueError("ANALYTICS_SALT must be set in prod")
        if bool(self.vk_group_id) != self.vk_enabled:
            raise ValueError("VK_GROUP_ID и VK_GROUP_TOKEN нужно указать вместе")
        return self

    @property
    def widget_origins(self) -> set[str]:
        return {o.strip() for o in self.widget_allowed_origins.split(",") if o.strip()}

    @property
    def telegram_enabled(self) -> bool:
        return bool(self.telegram_bot_token and self.telegram_bot_token.get_secret_value())

    @property
    def vk_enabled(self) -> bool:
        return bool(self.vk_group_token and self.vk_group_token.get_secret_value())


@lru_cache
def get_settings() -> Settings:
    return Settings()
