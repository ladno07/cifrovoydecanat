"""Сборка оркестратора и сервисов из настроек."""

from dataclasses import dataclass

from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.dialog.intents import IntentClassifier
from app.dialog.orchestrator import Orchestrator
from app.dialog.repo import AccountRepo, DbAccountRepo, DbJournal, Journal
from app.dialog.services import (
    CachedScheduleProvider,
    ChannelNotifier,
    EmptyKnowledgeBase,
    ErpRequestQueue,
    KnowledgeBase,
    LinkTokens,
    OrderWatch,
    Services,
)
from app.dialog.state import RateLimiter, StateStore
from app.integrations.base import ErpClient, HelpdeskClient, ScheduleProvider
from app.integrations.factory import get_erp, get_helpdesk, get_schedule
from app.llm.client import get_llm


@dataclass
class Container:
    services: Services
    orchestrator: Orchestrator


def build_container(
    settings: Settings,
    redis: Redis,
    *,
    sessionmaker: async_sessionmaker[AsyncSession] | None = None,
    accounts: AccountRepo | None = None,
    journal: Journal | None = None,
    erp: ErpClient | None = None,
    schedule: ScheduleProvider | None = None,
    helpdesk: HelpdeskClient | None = None,
    kb: KnowledgeBase | None = None,
    use_llm: bool | None = None,
) -> Container:
    """Явные аргументы подменяют реализации по умолчанию (тесты, демо)."""
    if accounts is None or journal is None:
        assert sessionmaker is not None, "нужен sessionmaker или in-memory репозитории"
    services = Services(
        erp=erp or get_erp(),
        schedule=CachedScheduleProvider(
            schedule or get_schedule(), redis, settings.schedule_cache_ttl_s
        ),
        helpdesk=helpdesk or get_helpdesk(),
        accounts=accounts or DbAccountRepo(sessionmaker),  # type: ignore[arg-type]
        journal=journal or DbJournal(sessionmaker),  # type: ignore[arg-type]
        kb=kb or EmptyKnowledgeBase(),
        erp_queue=ErpRequestQueue(redis),
        orders=OrderWatch(redis),
        links=LinkTokens(redis, settings.link_ttl_s),
        notifier=ChannelNotifier(),
        public_base_url=settings.public_base_url.rstrip("/"),
        lk_base_url=settings.lk_base_url.rstrip("/"),
        confidence_threshold=settings.confidence_threshold,
    )
    llm_on = settings.intent_llm_enabled if use_llm is None else use_llm
    orchestrator = Orchestrator(
        services,
        StateStore(redis, settings.dialog_ttl_s),
        RateLimiter(redis, settings.rate_limit_per_minute),
        IntentClassifier(get_llm() if llm_on else None),
    )
    return Container(services, orchestrator)
