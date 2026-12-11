import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from redis.asyncio import Redis

from app import __version__
from app.api import admin, auth, health, operator, staff, telegram, widget
from app.channels.vk import VkBot
from app.channels.widget.sender import WidgetSender
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db.models import Channel
from app.db.session import get_engine, get_sessionmaker
from app.dialog.container import build_container
from app.dialog.workers import run_maintenance, run_periodic
from app.rag.factory import Rag

log = logging.getLogger(__name__)


async def _start_rag(rag: Rag, preload: bool) -> None:
    """Догрузить модели и проиндексировать документы, оставшиеся в pending."""
    try:
        if preload:
            await asyncio.to_thread(rag.warm_up)
            log.info("rag models loaded")
        n = await rag.indexer.index_pending()
        if n:
            log.info("indexed %d pending kb documents", n)
    except Exception:
        log.exception("rag startup failed")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    redis = Redis.from_url(settings.redis_url)
    container = build_container(settings, redis, sessionmaker=get_sessionmaker())
    app.state.container = container
    container.services.notifier.register(
        Channel.WIDGET, WidgetSender(redis, container.services.events)
    )

    if settings.telegram_enabled:
        from app.channels.telegram.bot import (
            TelegramSender,
            build_bot,
            build_dispatcher,
            setup_bot,
        )

        bot = build_bot(settings.telegram_bot_token.get_secret_value())  # type: ignore[union-attr]
        app.state.tg_bot = bot
        app.state.tg_dispatcher = build_dispatcher(container.orchestrator)
        container.services.notifier.register(Channel.TELEGRAM, TelegramSender(bot))
        secret = settings.telegram_webhook_secret
        try:
            await setup_bot(
                bot,
                f"{settings.public_base_url.rstrip('/')}/telegram/webhook",
                secret.get_secret_value() if secret else None,
            )
        except Exception:
            log.exception("telegram setup failed")
        log.info("telegram bot enabled")

    workers = [
        asyncio.create_task(run_periodic(container.services, settings.worker_interval_s)),
        asyncio.create_task(
            run_maintenance(
                get_sessionmaker(),
                settings.maintenance_interval_s,
                settings.log_retention_days,
                settings.resolution_window_h,
            )
        ),
    ]
    vk_client = None
    if settings.vk_enabled and settings.vk_group_token is not None:
        vk_client = httpx.AsyncClient(timeout=15)
        vk = VkBot(
            vk_client,
            settings.vk_group_token.get_secret_value(),
            settings.vk_group_id,
            redis,
            container.orchestrator,
            diagnostics_enabled=settings.vk_diagnostics_enabled,
        )
        container.services.notifier.register(Channel.VK, vk)
        workers.append(asyncio.create_task(vk.poll()))
    if container.rag is not None:
        workers.append(asyncio.create_task(_start_rag(container.rag, settings.rag_preload)))
    try:
        yield
    finally:
        for worker in workers:
            worker.cancel()
        for worker in workers:
            with contextlib.suppress(asyncio.CancelledError):
                await worker
        if vk_client is not None:
            await vk_client.aclose()
        if settings.telegram_enabled:
            await app.state.tg_bot.session.close()
        await redis.aclose()
        await get_engine().dispose()


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level, json_logs=settings.app_env == "prod")
    app = FastAPI(title="Цифровой деканат", version=__version__, lifespan=lifespan)
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(staff.router)
    app.include_router(operator.router)
    app.include_router(admin.router)
    app.include_router(widget.router)
    if settings.telegram_enabled:
        app.include_router(telegram.router)
    return app


app = create_app()
