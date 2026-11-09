"""Веб-виджет: формат сообщений и доставка вне ответа на входящее.

Сообщения вне ответа (оператор, статус справки) кладутся во «входящие» пользователя
в Redis и будят его WebSocket через pub/sub. Если виджет закрыт — сообщения дождутся
следующего подключения (храним `INBOX_TTL_S`).
"""

import hashlib
import json
from typing import Any

from redis.asyncio import Redis

from app.dialog.events import EventBus, widget_topic
from app.dialog.messages import Outgoing
from app.dialog.services import Recipient

INBOX_TTL_S = 7 * 24 * 3600
INBOX_MAX = 100


def widget_user_id(token: str) -> str:
    """Идентификатор пользователя виджета — хэш токена: сам токен на сервере не храним."""
    return hashlib.sha256(token.encode()).hexdigest()[:32]


def to_json(out: Outgoing) -> dict[str, Any]:
    return {
        "type": "message",
        "text": out.text,
        "buttons": [[{"text": b.text, "data": b.data} for b in row] for row in out.buttons],
        "links": [{"title": link.title, "url": link.url} for link in out.links],
    }


class WidgetInbox:
    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    @staticmethod
    def _key(user_id: str) -> str:
        return f"widget:inbox:{user_id}"

    async def push(self, user_id: str, payload: dict[str, Any]) -> None:
        key = self._key(user_id)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.rpush(key, json.dumps(payload, ensure_ascii=False))
            pipe.ltrim(key, -INBOX_MAX, -1)
            pipe.expire(key, INBOX_TTL_S)
            await pipe.execute()

    async def drain(self, user_id: str) -> list[dict[str, Any]]:
        key = self._key(user_id)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.lrange(key, 0, -1)
            pipe.delete(key)
            raw, _ = await pipe.execute()
        return [json.loads(x) for x in raw]


class WidgetSender:
    def __init__(self, redis: Redis, events: EventBus) -> None:
        self._inbox = WidgetInbox(redis)
        self._events = events

    async def send(self, recipient: Recipient, message: Outgoing) -> None:
        await self._inbox.push(recipient.user_id, to_json(message))
        await self._events.publish(widget_topic(recipient.user_id), {"type": "wake"})
