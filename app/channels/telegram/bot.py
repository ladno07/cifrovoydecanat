"""Telegram-бот на aiogram 3, режим webhook."""

from aiogram import Bot, Dispatcher, Router
from aiogram.filters import CommandStart
from aiogram.types import Message

router = Router(name="telegram")

GREETING = (
    "Здравствуйте! Я ассистент деканата. Помогу заказать справку, найти расписание "
    "и ответить на вопросы по учебным регламентам.\n\n"
    "Отвечает программа на основе искусственного интеллекта. "
    "Вы всегда можете попросить связаться с сотрудником."
)


@router.message(CommandStart())
async def on_start(message: Message) -> None:
    await message.answer(GREETING)


def build_dispatcher() -> Dispatcher:
    dp = Dispatcher()
    dp.include_router(router)
    return dp


def build_bot(token: str) -> Bot:
    return Bot(token=token)
