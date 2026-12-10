"""Сервисы, которыми пользуются оркестратор и сценарии.

Всё, что зависит от внешних систем, — через протоколы из app/integrations/base.py.
"""

import json
import logging
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, time
from typing import Protocol

from redis.asyncio import Redis

from app.db.models import Channel
from app.dialog.events import EventBus
from app.dialog.faq import FaqProvider
from app.dialog.messages import Outgoing
from app.dialog.repo import AccountRepo, Journal
from app.integrations.base import (
    CertificateKind,
    CertificateOrder,
    CertificateStatus,
    ErpClient,
    HelpdeskClient,
    Lesson,
    LessonKind,
    ScheduleProvider,
)

log = logging.getLogger(__name__)


# ---------- Расписание с кэшем (Ф-03) ----------


class CachedScheduleProvider:
    """Кэш расписания группы в Redis; TTL ≤ 15 мин (ТЗ п. 4.1.1, Ф-03)."""

    def __init__(self, inner: ScheduleProvider, redis: Redis, ttl_s: int) -> None:
        self._inner = inner
        self._redis = redis
        self._ttl_s = min(ttl_s, 900)
        self._prefix = f"sched:{type(inner).__name__}"

    async def get_group_schedule(
        self, group_code: str, date_from: date, date_to: date
    ) -> list[Lesson]:
        key = f"{self._prefix}:{group_code}:{date_from.isoformat()}:{date_to.isoformat()}"
        cached = await self._redis.get(key)
        if cached:
            return [_lesson_from_json(x) for x in json.loads(cached)]
        lessons = await self._inner.get_group_schedule(group_code, date_from, date_to)
        payload = json.dumps([_lesson_to_json(x) for x in lessons], ensure_ascii=False)
        await self._redis.set(key, payload, ex=self._ttl_s)
        return lessons


def _lesson_to_json(les: Lesson) -> dict:
    return {
        "day": les.day.isoformat(),
        "start": les.start.isoformat(),
        "end": les.end.isoformat(),
        "subject": les.subject,
        "kind": les.kind.value,
        "room": les.room,
        "teacher": les.teacher,
        "group_code": les.group_code,
        "source_url": les.source_url,
    }


def _lesson_from_json(d: dict) -> Lesson:
    return Lesson(
        day=date.fromisoformat(d["day"]),
        start=time.fromisoformat(d["start"]),
        end=time.fromisoformat(d["end"]),
        subject=d["subject"],
        kind=LessonKind(d["kind"]),
        room=d["room"],
        teacher=d["teacher"],
        group_code=d["group_code"],
        source_url=d.get("source_url"),
    )


# ---------- Заявки к 1С: очередь при недоступности и отслеживание статусов (Ф-02) ----------


@dataclass(frozen=True, slots=True)
class Recipient:
    channel: Channel
    user_id: str


@dataclass(frozen=True, slots=True)
class PendingCertificate:
    recipient: Recipient
    account_id: str
    student_external_id: str
    kind: CertificateKind
    copies: int


class ErpRequestQueue:
    """Отложенные заявки, если 1С недоступна (ТЗ п. 4.2.2). Повтор — в фоновом воркере."""

    KEY = "erp:pending"

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def push(self, item: PendingCertificate) -> None:
        await self._redis.rpush(self.KEY, _dump_pending(item))

    async def pop(self) -> PendingCertificate | None:
        raw = await self._redis.lpop(self.KEY)
        if raw is None:
            return None
        d = json.loads(raw)
        return PendingCertificate(
            recipient=Recipient(Channel(d["channel"]), d["user_id"]),
            account_id=d["account_id"],
            student_external_id=d["student"],
            kind=CertificateKind(d["kind"]),
            copies=int(d["copies"]),
        )

    async def push_front(self, item: PendingCertificate) -> None:
        """Вернуть заявку в начало очереди (1С всё ещё недоступна)."""
        await self._redis.lpush(self.KEY, _dump_pending(item))

    async def size(self) -> int:
        return int(await self._redis.llen(self.KEY))


def _dump_pending(item: PendingCertificate) -> str:
    return json.dumps(
        {
            "channel": item.recipient.channel.value,
            "user_id": item.recipient.user_id,
            "account_id": item.account_id,
            "student": item.student_external_id,
            "kind": item.kind.value,
            "copies": item.copies,
        }
    )


class OrderWatch:
    """Заказанные справки: кому сообщить о смене статуса."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def add(self, account_id: str, recipient: Recipient, order: CertificateOrder) -> None:
        await self._redis.hset(
            "orders:watch",
            order.id,
            json.dumps(
                {
                    "account_id": account_id,
                    "channel": recipient.channel.value,
                    "user_id": recipient.user_id,
                    "status": order.status.value,
                }
            ),
        )
        await self._redis.rpush(f"orders:account:{account_id}", order.id)

    async def account_orders(self, account_id: str) -> list[str]:
        ids = await self._redis.lrange(f"orders:account:{account_id}", -5, -1)
        return [i.decode() if isinstance(i, bytes) else i for i in ids]

    async def watched(self) -> dict[str, tuple[Recipient, CertificateStatus]]:
        raw = await self._redis.hgetall("orders:watch")
        out = {}
        for k, v in raw.items():
            d = json.loads(v)
            key = k.decode() if isinstance(k, bytes) else k
            out[key] = (
                Recipient(Channel(d["channel"]), d["user_id"]),
                CertificateStatus(d["status"]),
            )
        return out

    async def update_status(self, order_id: str, status: CertificateStatus) -> None:
        raw = await self._redis.hget("orders:watch", order_id)
        if raw is None:
            return
        if status is CertificateStatus.ISSUED:
            await self._redis.hdel("orders:watch", order_id)
            return
        d = json.loads(raw)
        d["status"] = status.value
        await self._redis.hset("orders:watch", order_id, json.dumps(d))


# ---------- Одноразовые ссылки привязки (Ф-01) ----------


@dataclass(frozen=True, slots=True)
class LinkRequest:
    account_id: str
    recipient: Recipient


class LinkTokens:
    """Одноразовый токен привязки канала к учётной записи вуза, TTL ≤ 10 мин."""

    def __init__(self, redis: Redis, ttl_s: int) -> None:
        self._redis = redis
        self.ttl_s = min(ttl_s, 600)

    async def issue(self, account_id: str, recipient: Recipient) -> str:
        token = secrets.token_urlsafe(24)
        payload = json.dumps(
            {
                "account_id": account_id,
                "channel": recipient.channel.value,
                "user_id": recipient.user_id,
            }
        )
        await self._redis.set(f"link:{token}", payload, ex=self.ttl_s)
        return token

    async def peek(self, token: str) -> LinkRequest | None:
        return _parse_link(await self._redis.get(f"link:{token}"))

    async def consume(self, token: str) -> LinkRequest | None:
        """Атомарно забирает токен: второй вызов вернёт None."""
        return _parse_link(await self._redis.getdel(f"link:{token}"))


def _parse_link(raw: bytes | str | None) -> LinkRequest | None:
    if raw is None:
        return None
    d = json.loads(raw)
    return LinkRequest(d["account_id"], Recipient(Channel(d["channel"]), d["user_id"]))


# ---------- База знаний (Ф-04, Ф-09) ----------


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    confidence: float
    # [{"document": ..., "edition": ..., "section": ...}]
    sources: list[dict]


class KnowledgeBaseUnavailableError(Exception):
    """LLM или индекс недоступны: работают сценарии, FAQ и оператор (ТЗ п. 4.2.3)."""


# Часть ответа для стриминга в канал (виджет); итоговый текст всё равно придёт в Answer
DeltaSink = Callable[[str], Awaitable[None]]


class KnowledgeBase(Protocol):
    async def answer(self, question: str, on_delta: DeltaSink | None = None) -> Answer | None:
        """None — в базе нет ответа (отказ). Answer с пустым текстом и низкой уверенностью —
        ответ не генерировался, нужен оператор."""
        ...


class EmptyKnowledgeBase:
    """Заглушка, пока нет RAG-конвейера: всегда отказ, вопрос уходит оператору."""

    async def answer(self, question: str, on_delta: DeltaSink | None = None) -> Answer | None:
        return None


# ---------- Отправка сообщений вне ответа на входящее ----------


class Notifier(Protocol):
    async def send(self, recipient: Recipient, message: Outgoing) -> None: ...


class ChannelNotifier:
    """Отправка в канал по типу; каналы регистрируются при старте приложения."""

    def __init__(self) -> None:
        self._channels: dict[Channel, Notifier] = {}

    def register(self, channel: Channel, sender: Notifier) -> None:
        self._channels[channel] = sender

    async def send(self, recipient: Recipient, message: Outgoing) -> None:
        sender = self._channels.get(recipient.channel)
        if sender is None:
            log.warning("no sender for channel %s", recipient.channel)
            return
        await sender.send(recipient, message)


@dataclass
class Services:
    erp: ErpClient
    schedule: ScheduleProvider
    helpdesk: HelpdeskClient
    accounts: AccountRepo
    journal: Journal
    kb: KnowledgeBase
    erp_queue: ErpRequestQueue
    orders: OrderWatch
    links: LinkTokens
    notifier: ChannelNotifier
    events: EventBus
    faq: FaqProvider
    public_base_url: str
    lk_base_url: str
    confidence_threshold: float
