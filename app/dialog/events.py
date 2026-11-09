"""События через Redis pub/sub: обновления очереди оператора и доставка в веб-виджет.

Работает при нескольких процессах приложения: публикует любой, получают все подписчики.
"""

import json
from collections.abc import AsyncIterator
from typing import Any

from redis.asyncio import Redis
from redis.asyncio.client import PubSub

OPERATOR_TOPIC = "operator"


def widget_topic(user_id: str) -> str:
    return f"widget:{user_id}"


class Subscription:
    """Подписка активна сразу после `EventBus.subscribe`, до начала чтения."""

    def __init__(self, pubsub: PubSub) -> None:
        self._pubsub = pubsub

    async def __aiter__(self) -> AsyncIterator[dict[str, Any]]:
        while True:
            msg = await self._pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if msg is not None and msg["type"] == "message":
                yield json.loads(msg["data"])

    async def close(self) -> None:
        await self._pubsub.unsubscribe()
        await self._pubsub.aclose()


class EventBus:
    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def publish(self, topic: str, payload: dict[str, Any]) -> None:
        await self._redis.publish(f"events:{topic}", json.dumps(payload, ensure_ascii=False))

    async def subscribe(self, topic: str) -> Subscription:
        pubsub = self._redis.pubsub()
        await pubsub.subscribe(f"events:{topic}")
        return Subscription(pubsub)
