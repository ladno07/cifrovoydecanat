"""Состояние диалога (контекст + шаг FSM) в Redis с TTL неактивности."""

from pydantic import BaseModel, Field
from redis.asyncio import Redis

from app.db.models import Channel


class DialogState(BaseModel):
    dialog_id: str | None = None  # id записи в БД, создаётся при первом сообщении
    scenario: str | None = None  # активный сценарий FSM
    step: str | None = None
    data: dict[str, str | int] = Field(default_factory=dict)
    history: list[str] = Field(default_factory=list)  # стек шагов для «назад»
    failures: int = 0  # отказов подряд (Ф-07: 2 → оператор)
    handed_off: bool = False  # диалог у оператора — бот молчит
    last_intent: str | None = None
    last_schedule_period: str | None = None
    closed: bool = False  # диалог завершён (после CSAT), состояние удаляется


class StateStore:
    def __init__(self, redis: Redis, ttl_s: int, handoff_ttl_s: int | None = None) -> None:
        self._redis = redis
        self._ttl_s = ttl_s
        # Пока диалог у оператора, ответ может прийти через часы — состояние не теряем
        self._handoff_ttl_s = max(handoff_ttl_s or ttl_s, ttl_s)

    @staticmethod
    def _key(channel: Channel, user_id: str) -> str:
        return f"dialog:{channel.value}:{user_id}"

    async def load(self, channel: Channel, user_id: str) -> DialogState | None:
        """None — диалога нет или он истёк по неактивности."""
        raw = await self._redis.get(self._key(channel, user_id))
        return DialogState.model_validate_json(raw) if raw else None

    async def save(self, channel: Channel, user_id: str, state: DialogState) -> None:
        ttl = self._handoff_ttl_s if state.handed_off else self._ttl_s
        await self._redis.set(self._key(channel, user_id), state.model_dump_json(), ex=ttl)

    async def drop(self, channel: Channel, user_id: str) -> None:
        await self._redis.delete(self._key(channel, user_id))


class RateLimiter:
    """Скользящее окно 60 с на пользователя (ТЗ п. 4.8.2)."""

    def __init__(self, redis: Redis, per_minute: int) -> None:
        self._redis = redis
        self._limit = per_minute

    async def allow(self, channel: Channel, user_id: str, now_ms: int) -> bool:
        key = f"rl:{channel.value}:{user_id}"
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.zremrangebyscore(key, 0, now_ms - 60_000)
            pipe.zcard(key)
            _, count = await pipe.execute()
        if count >= self._limit:
            return False
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.zadd(key, {str(now_ms) + ":" + str(count): now_ms})
            pipe.expire(key, 61)
            await pipe.execute()
        return True
