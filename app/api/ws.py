"""Общие функции WebSocket: аутентификация первым сообщением и пересылка событий."""

import asyncio
import contextlib
from collections.abc import AsyncIterable, Awaitable, Callable
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

AUTH_TIMEOUT_S = 10


async def receive_auth_token(ws: WebSocket) -> str | None:
    """Токен передаётся первым сообщением {"type": "auth", "token": ...}, а не в URL,
    чтобы не попадать в access-логи и историю браузера."""
    try:
        msg = await asyncio.wait_for(ws.receive_json(), AUTH_TIMEOUT_S)
    except (TimeoutError, WebSocketDisconnect, ValueError, KeyError):
        return None
    if not isinstance(msg, dict) or msg.get("type") != "auth":
        return None
    token = msg.get("token")
    return token if isinstance(token, str) and 0 < len(token) <= 256 else None


async def run_duplex(
    ws: WebSocket,
    events: AsyncIterable[dict[str, Any]],
    on_message: Callable[[dict[str, Any]], Awaitable[None]],
) -> None:
    """Пересылает события клиенту и обрабатывает входящие, пока клиент не отключится."""

    async def forward() -> None:
        async for event in events:
            await ws.send_json(event)

    async def receive() -> None:
        while True:
            try:
                msg = await ws.receive_json()
            except ValueError:
                await ws.send_json({"type": "error", "detail": "Ожидается JSON"})
                continue
            if isinstance(msg, dict):
                await on_message(msg)

    tasks = [asyncio.create_task(forward()), asyncio.create_task(receive())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            exc = t.exception()
            if exc is not None and not isinstance(exc, WebSocketDisconnect):
                raise exc
    finally:
        for t in tasks:
            t.cancel()
        for t in tasks:
            with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect, Exception):
                await t
