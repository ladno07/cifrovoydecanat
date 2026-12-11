"""Terminal entry points for the local VK diagnostics."""

import argparse
import asyncio
import sys
import uuid
from datetime import UTC, datetime

from redis.asyncio import Redis
from sqlalchemy import select

from app.channels.vk_diagnostics import decode, message_key, recent_key, stream_key, watch_key
from app.core.config import get_settings
from app.db.models import Channel, ChannelAccount
from app.db.session import get_sessionmaker

STAGE_LABELS = {
    "received": "Запрос получен",
    "routing": "Определение сценария",
    "embedding": "Подготовка запроса к поиску",
    "search": "Поиск по документам",
    "reranking": "Оценка найденных фрагментов",
    "generating": "Генерация ответа LLM",
    "rag_result": "Результат поиска и генерации",
    "faq": "Найден готовый ответ в FAQ",
    "operator": "Диалог у оператора",
    "rate_limited": "Слишком много запросов",
    "sending": "Готовый ответ перед отправкой",
    "sent": "Ответ отправлен в ВК",
    "delivery_error": "Ошибка отправки в ВК",
    "error": "Ошибка обработки",
    "done": "Обработка завершена",
}


async def list_users(args: argparse.Namespace) -> int:
    async with get_sessionmaker()() as session:
        rows = await session.execute(
            select(ChannelAccount.external_user_id, ChannelAccount.created_at)
            .where(ChannelAccount.channel == Channel.VK)
            .order_by(ChannelAccount.created_at.desc(), ChannelAccount.id)
            .offset(args.offset)
            .limit(args.limit)
        )
        print("user_id\tпервое обращение (UTC)")
        for user_id, created in rows:
            print(f"{user_id}\t{created.astimezone(UTC).isoformat(timespec='seconds')}")
    return 0


async def list_messages(args: argparse.Namespace) -> int:
    settings = get_settings()
    async with Redis.from_url(settings.redis_url, decode_responses=True) as redis:
        recent = await redis.zrevrange(
            recent_key(settings.vk_group_id, str(args.user_id)), 0, args.limit - 1, withscores=True
        )
    print("message_id\tполучено (UTC)")
    for message_id, score in recent:
        print(f"{message_id}\t{datetime.fromtimestamp(score, UTC).isoformat(timespec='seconds')}")
    return 0


def terminal_text(value: str) -> str:
    return "".join(char for char in value if char.isprintable() or char in "\n\t")


async def show_message(args: argparse.Namespace) -> int:
    settings = get_settings()
    key = message_key(settings.vk_group_id, str(args.user_id), args.message_id)
    async with Redis.from_url(settings.redis_url, decode_responses=True) as redis:
        record = await redis.hgetall(key)
    if not record:
        print("Запись не найдена в журнале диагностики.", file=sys.stderr)
        return 1
    status = {
        "processing": "обрабатывается",
        "prepared": "ответ готовится к отправке",
        "sent": "отправлено в ВК",
        "no_reply": "завершено без ответа бота",
        "retry": "ошибка, ожидается повтор",
        "delivery_error": "ошибка отправки",
    }.get(record.get("status", ""), "состояние неизвестно")
    print(f"ВК user_id={args.user_id} message_id={args.message_id}")
    print(f"\nСообщение пользователя\n{terminal_text(record.get('incoming') or '—')}")
    print(f"\nОтвет бота\n{terminal_text(record.get('answer') or '—')}")
    print(f"\nСтатус — {status}")
    if error := record.get("error"):
        print(f"Ошибка — {terminal_text(error)}")
    return 0


async def watch(args: argparse.Namespace) -> int:
    settings = get_settings()
    if not settings.vk_group_id:
        print("Укажите VK_GROUP_ID и ключ сообщества в настройках бота.", file=sys.stderr)
        return 1
    trace_id = uuid.uuid4().hex
    key = watch_key(settings.vk_group_id, str(args.user_id), str(args.message_id or "next"))
    stream = stream_key(trace_id)
    async with Redis.from_url(settings.redis_url, decode_responses=True) as redis:
        if (
            args.message_id
            and await redis.get(f"vk:reply:{settings.vk_group_id}:{args.user_id}:{args.message_id}")
            == "[]"
        ):
            print("Запрос уже обработан. Запустите наблюдение за следующим сообщением.")
            return 1
        if not await redis.set(key, trace_id, ex=args.timeout, nx=True):
            print("Такой запрос уже ожидает наблюдателя.", file=sys.stderr)
            return 1
        selected = args.message_id or "следующее"
        print(
            f"Ожидаю сообщение {selected} от ВК ID {args.user_id}. Ctrl+C завершает просмотр.",
            flush=True,
        )
        try:
            async with asyncio.timeout(args.timeout):
                last = "0-0"
                drafting = False
                while True:
                    for _, events in await redis.xread({stream: last}, block=1000):
                        for event_id, event in events:
                            last = event_id
                            stage = decode(event["stage"])
                            detail = terminal_text(decode(event["detail"]))
                            if stage == "delta":
                                if not drafting:
                                    print("[фрагменты ответа]", flush=True)
                                print(detail, end="", flush=True)
                                drafting = True
                                continue
                            if drafting:
                                print(flush=True)
                                drafting = False
                            print(
                                f"[{STAGE_LABELS.get(stage, stage)}] {detail}".rstrip(), flush=True
                            )
                            if stage in {"done", "error"}:
                                return int(stage == "error")
        except TimeoutError:
            print("\nВремя наблюдения истекло.", file=sys.stderr)
            return 1
        finally:
            await redis.eval(
                "if redis.call('GET',KEYS[1]) == ARGV[1] then return redis.call('DEL',KEYS[1]) end",
                1,
                key,
                trace_id,
            )


def register_vk_commands(cmds) -> None:
    async def run(args: argparse.Namespace) -> int:
        if not get_settings().vk_diagnostics_enabled:
            print("Диагностика отключена через VK_DIAGNOSTICS_ENABLED.", file=sys.stderr)
            return 1
        return await args.vk_command(args)

    def nonnegative(value: str) -> int:
        number = int(value)
        if number < 0:
            raise argparse.ArgumentTypeError("ожидается неотрицательное число")
        return number

    def positive(value: str) -> int:
        number = nonnegative(value)
        if not number:
            raise argparse.ArgumentTypeError("ожидается положительное число")
        return number

    users = cmds.add_parser("vk-users", help="показать пользователей бота ВК")
    users.add_argument("--limit", type=positive, default=50)
    users.add_argument("--offset", type=nonnegative, default=0)
    users.set_defaults(func=run, vk_command=list_users)
    messages = cmds.add_parser(
        "vk-messages", help="показать последние ID сообщений пользователя ВК"
    )
    messages.add_argument("user_id", type=positive)
    messages.add_argument("--limit", type=positive, default=20)
    messages.set_defaults(func=run, vk_command=list_messages)
    show = cmds.add_parser("vk-show", help="показать сохранённое сообщение и ответ бота")
    show.add_argument("user_id", type=positive)
    show.add_argument("message_id", type=positive)
    show.set_defaults(func=run, vk_command=show_message)
    live = cmds.add_parser("vk-watch", help="показать обработку запроса ВК в реальном времени")
    live.add_argument("user_id", type=positive)
    live.add_argument(
        "message_id", nargs="?", type=positive, help="по умолчанию следующее сообщение"
    )
    live.add_argument("--timeout", type=positive, default=300, metavar="SECONDS")
    live.set_defaults(func=run, vk_command=watch)
