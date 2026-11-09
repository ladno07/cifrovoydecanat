import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import __version__
from app.api import health, telegram
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db.session import get_engine

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    if settings.telegram_enabled:
        from app.channels.telegram.bot import build_bot, build_dispatcher

        app.state.tg_bot = build_bot(settings.telegram_bot_token.get_secret_value())
        app.state.tg_dispatcher = build_dispatcher()
        log.info("telegram bot enabled")
    yield
    if settings.telegram_enabled:
        await app.state.tg_bot.session.close()
    await get_engine().dispose()


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level, json_logs=settings.app_env == "prod")
    app = FastAPI(title="Цифровой деканат", version=__version__, lifespan=lifespan)
    app.include_router(health.router)
    if settings.telegram_enabled:
        app.include_router(telegram.router)
    return app


app = create_app()
