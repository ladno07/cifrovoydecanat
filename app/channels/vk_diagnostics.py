"""Local, opt-in observation of individual VK messages through Redis."""

import logging
import time
from collections.abc import Awaitable, Callable

from redis.asyncio import Redis
from redis.exceptions import RedisError

log = logging.getLogger(__name__)
RECENT_TTL = 24 * 60 * 60
TRACE_TTL = 10 * 60


def recent_key(group: int, peer: str) -> str:
    return f"vk:diagnostics:{group}:{peer}:recent"


def message_key(group: int, peer: str, message: int) -> str:
    return f"vk:diagnostics:{group}:{peer}:message:{message}"


async def store_message(redis: Redis, key: str | None, **fields: str) -> None:
    if key is None:
        return
    try:
        async with redis.pipeline(transaction=True) as batch:
            batch.hset(key, mapping=fields)
            batch.expire(key, RECENT_TTL)
            await batch.execute()
    except RedisError:
        log.debug("VK: не удалось сохранить сообщение диагностики", exc_info=True)


def watch_key(group: int, peer: str, message: str) -> str:
    return f"vk:diagnostics:{group}:{peer}:watch:{message}"


def stream_key(trace_id: str) -> str:
    return f"vk:diagnostics:trace:{trace_id}"


def decode(value: bytes | str) -> str:
    return value.decode() if isinstance(value, bytes) else value


async def observe(
    redis: Redis, group: int, peer: str, message: int
) -> Callable[[str, str], Awaitable[None]] | None:
    try:
        recent = recent_key(group, peer)
        async with redis.pipeline(transaction=True) as batch:
            batch.zadd(recent, {str(message): time.time()}, nx=True)
            batch.zremrangebyrank(recent, 0, -51)
            batch.expire(recent, RECENT_TTL)
            fresh, _, _ = await batch.execute()
        trace = await redis.getdel(watch_key(group, peer, str(message)))
        if trace is None and fresh:
            trace = await redis.getdel(watch_key(group, peer, "next"))
    except RedisError:
        log.debug("VK: диагностика недоступна", exc_info=True)
        return None
    last_lookup = time.monotonic()
    request_label = f"VK user_id={peer} message_id={message}"

    async def write(key: str, stage: str, detail: str) -> None:
        async with redis.pipeline(transaction=True) as batch:
            batch.xadd(key, {"stage": stage, "detail": detail}, maxlen=4096, approximate=True)
            batch.expire(key, TRACE_TTL)
            await batch.execute()

    async def publish(stage: str, detail: str = "") -> None:
        nonlocal trace, last_lookup
        try:
            if trace is None:
                now = time.monotonic()
                if stage == "delta" and now - last_lookup < 0.5:
                    return
                last_lookup = now
                trace = await redis.getdel(watch_key(group, peer, str(message)))
                if trace is None:
                    return
                await write(stream_key(decode(trace)), "received", request_label)
            await write(stream_key(decode(trace)), stage, detail)
        except RedisError:
            log.debug("VK: не удалось записать этап диагностики", exc_info=True)

    if trace is not None:
        await publish("received", request_label)
    return publish
