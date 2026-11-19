"""API веб-виджета: сессия и WebSocket.

Протокол WebSocket (JSON):
  клиент → {"type": "auth", "token": "..."}     первым сообщением; токен — POST /widget/session
  сервер → {"type": "ready"}
  клиент → {"type": "message", "text": "..."} | {"type": "button", "data": "intent:schedule"}
           | {"type": "ping"}
  сервер → {"type": "typing"}                          запрос принят, ответ готовится
           {"type": "delta", "text": "..."}            часть ответа базы знаний (стриминг);
                                                        следующий "message" заменяет черновик
           {"type": "message", "text", "buttons": [[{"text","data"}]], "links": [{"title","url"}]}
           {"type": "pong"} | {"type": "error", "detail"}
Сообщения оператора и уведомления приходят тем же {"type": "message"}, в том числе
накопленные, пока виджет был закрыт.
"""

from typing import Any

from fastapi import APIRouter, WebSocket, status
from pydantic import BaseModel

from app.api.deps import ws_container
from app.api.ws import receive_auth_token, run_duplex
from app.channels.widget.sender import WidgetInbox, to_json, widget_user_id
from app.core.security import new_token
from app.db.models import Channel
from app.dialog.container import Container
from app.dialog.events import widget_topic
from app.dialog.messages import Incoming

router = APIRouter(prefix="/widget", tags=["widget"])

MAX_TEXT_LEN = 2000


class SessionOut(BaseModel):
    token: str


@router.post("/session")
async def new_session() -> SessionOut:
    """Анонимная сессия виджета. Клиент хранит токен (localStorage) и шлёт его в WebSocket.
    Персональные операции всё равно требуют входа через SSO."""
    return SessionOut(token=new_token())


@router.websocket("/ws")
async def chat(ws: WebSocket) -> None:
    c: Container = ws_container(ws)
    allowed = c.settings.widget_origins
    if allowed and ws.headers.get("origin") not in allowed:
        await ws.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    await ws.accept()
    token = await receive_auth_token(ws)
    if token is None:
        await ws.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    user_id = widget_user_id(token)
    inbox = WidgetInbox(c.redis)

    async def flush_inbox() -> None:
        for payload in await inbox.drain(user_id):
            await ws.send_json(payload)

    async def on_message(msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind == "ping":
            await ws.send_json({"type": "pong"})
            return
        text, button = "", None
        if kind == "message" and isinstance(msg.get("text"), str):
            text = msg["text"].strip()[:MAX_TEXT_LEN]
            if not text:
                return
        elif kind == "button" and isinstance(msg.get("data"), str):
            button = msg["data"][:128]
        else:
            await ws.send_json({"type": "error", "detail": "Неизвестный тип сообщения"})
            return
        await ws.send_json({"type": "typing"})

        async def on_delta(part: str) -> None:
            await ws.send_json({"type": "delta", "text": part})

        replies = await c.orchestrator.handle(
            Incoming(Channel.WIDGET, user_id, text=text, button=button), on_delta=on_delta
        )
        for out in replies:
            await ws.send_json(to_json(out))

    async def inbox_events():
        async for _ in sub:  # «разбудили» — забираем накопленное
            for payload in await inbox.drain(user_id):
                yield payload

    sub = await c.services.events.subscribe(widget_topic(user_id))
    try:
        await ws.send_json({"type": "ready"})
        await flush_inbox()
        await run_duplex(ws, inbox_events(), on_message)
    finally:
        await sub.close()
