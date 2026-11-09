import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from redis.asyncio import Redis

from app import __version__
from app.api import auth, health, telegram
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db.models import Channel
from app.db.session import get_engine, get_sessionmaker
from app.dialog.container import build_container
from app.dialog.workers import run_periodic

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    redis = Redis.from_url(settings.redis_url)
    container = build_container(settings, redis, sessionmaker=get_sessionmaker())
    app.state.container = container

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

    worker = asyncio.create_task(run_periodic(container.services, settings.worker_interval_s))
    yield
    worker.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await worker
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
    if settings.telegram_enabled:
        app.include_router(telegram.router)
    return app


app = create_app()
