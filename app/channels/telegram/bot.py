"""Telegram-бот на aiogram 3, режим webhook. Вся логика — в оркестраторе."""

import logging

from aiogram import Bot, Dispatcher, F, Router
from aiogram.types import (
    BotCommand,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from app.db.models import Channel
from app.dialog.messages import Incoming, Outgoing
from app.dialog.orchestrator import Orchestrator
from app.dialog.services import Recipient

log = logging.getLogger(__name__)
router = Router(name="telegram")

COMMANDS = [
    BotCommand(command="menu", description="Главное меню"),
    BotCommand(command="certificate", description="Заказать справку"),
    BotCommand(command="schedule", description="Расписание"),
    BotCommand(command="operator", description="Связаться с сотрудником"),
    BotCommand(command="login", description="Войти через учётную запись вуза"),
    BotCommand(command="unlink", description="Отвязать учётную запись"),
    BotCommand(command="cancel", description="Отменить текущее действие"),
]
TEXT_ONLY = "Пока я понимаю только текст и кнопки. Напишите вопрос словами."


def render(out: Outgoing) -> tuple[str, InlineKeyboardMarkup | None]:
    """Outgoing → текст и inline-клавиатура. URL-кнопки Telegram принимает только https."""
    text = out.text
    rows = [
        [InlineKeyboardButton(text=b.text, callback_data=b.data) for b in row]
        for row in out.buttons
    ]
    for link in out.links:
        if link.url.startswith("https://"):
            rows.append([InlineKeyboardButton(text=link.title, url=link.url)])
        else:
            text += f"\n\n{link.title}: {link.url}"
    return text, InlineKeyboardMarkup(inline_keyboard=rows) if rows else None


async def _send_all(bot: Bot, chat_id: int | str, replies: list[Outgoing]) -> None:
    for out in replies:
        text, markup = render(out)
        await bot.send_message(chat_id, text, reply_markup=markup)


@router.message(F.text)
async def on_text(message: Message, orchestrator: Orchestrator) -> None:
    if message.from_user is None:
        return
    replies = await orchestrator.handle(
        Incoming(Channel.TELEGRAM, str(message.from_user.id), text=message.text or "")
    )
    await _send_all(message.bot, message.chat.id, replies)  # type: ignore[arg-type]


@router.message()
async def on_other(message: Message) -> None:
    await message.answer(TEXT_ONLY)


@router.callback_query()
async def on_button(query: CallbackQuery, orchestrator: Orchestrator) -> None:
    await query.answer()
    if not query.data or query.message is None:
        return
    # Убираем кнопки у старого сообщения, чтобы их не нажимали повторно
    try:
        await query.message.edit_reply_markup(reply_markup=None)  # type: ignore[union-attr]
    except Exception:
        log.debug("cannot remove keyboard", exc_info=True)
    replies = await orchestrator.handle(
        Incoming(Channel.TELEGRAM, str(query.from_user.id), button=query.data)
    )
    await _send_all(query.bot, query.message.chat.id, replies)  # type: ignore[arg-type]


class TelegramSender:
    """Отправка вне ответа на входящее: уведомления, ответы оператора."""

    def __init__(self, bot: Bot) -> None:
        self._bot = bot

    async def send(self, recipient: Recipient, message: Outgoing) -> None:
        # В личном чате chat_id совпадает с id пользователя
        await _send_all(self._bot, int(recipient.user_id), [message])


def build_dispatcher(orchestrator: Orchestrator) -> Dispatcher:
    dp = Dispatcher()
    dp["orchestrator"] = orchestrator
    dp.include_router(router)
    return dp


def build_bot(token: str) -> Bot:
    return Bot(token=token)


async def setup_bot(bot: Bot, webhook_url: str, secret: str | None) -> None:
    """Меню команд и webhook. Telegram принимает webhook только по https."""
    await bot.set_my_commands(COMMANDS)
    if webhook_url.startswith("https://"):
        await bot.set_webhook(
            webhook_url,
            secret_token=secret,
            allowed_updates=["message", "callback_query"],
            drop_pending_updates=False,
        )
        log.info("telegram webhook set")
    else:
        log.warning("PUBLIC_BASE_URL is not https, telegram webhook not set")
