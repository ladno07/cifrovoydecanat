from aiogram.types import Update
from fastapi import APIRouter, Header, HTTPException, Request

from app.core.config import get_settings

router = APIRouter(prefix="/telegram", tags=["telegram"])


@router.post("/webhook")
async def webhook(
    request: Request,
    x_telegram_bot_api_secret_token: str | None = Header(default=None),
) -> dict[str, bool]:
    secret = get_settings().telegram_webhook_secret
    if secret is None or x_telegram_bot_api_secret_token != secret.get_secret_value():
        raise HTTPException(status_code=403)
    bot, dp = request.app.state.tg_bot, request.app.state.tg_dispatcher
    update = Update.model_validate(await request.json(), context={"bot": bot})
    await dp.feed_update(bot, update)
    return {"ok": True}
