"""API панели оператора (Ф-08): очередь, взять в работу, ответить, закрыть, события."""

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, status
from pydantic import BaseModel, Field

from app.api.deps import ContainerDep, StaffDep, staff_auth, ws_container
from app.api.ws import receive_auth_token, run_duplex
from app.db.models import HandoffStatus
from app.dialog.container import Container
from app.dialog.events import OPERATOR_TOPIC
from app.operator.desk import (
    MAX_REPLY_LEN,
    DeskError,
    HandoffDetailOut,
    HandoffOut,
    OperatorDesk,
)

router = APIRouter(prefix="/operator", tags=["operator"])


def get_desk(c: ContainerDep) -> OperatorDesk:
    if c.sessionmaker is None:
        raise HTTPException(503, "База данных не подключена")
    return OperatorDesk(c.sessionmaker, c.orchestrator)


DeskDep = Annotated[OperatorDesk, Depends(get_desk)]


class ReplyIn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_REPLY_LEN)


def _err(e: DeskError) -> HTTPException:
    return HTTPException(e.status, e.detail)


@router.get("/handoffs")
async def queue(
    desk: DeskDep,
    _: StaffDep,
    status_: Annotated[list[HandoffStatus] | None, Query(alias="status")] = None,
) -> list[HandoffOut]:
    """Очередь: по умолчанию ожидающие и в работе, старые сверху."""
    return await desk.queue(status_ or [HandoffStatus.QUEUED, HandoffStatus.IN_PROGRESS])


@router.get("/handoffs/counts")
async def counts(desk: DeskDep, _: StaffDep) -> dict[str, int]:
    return await desk.counts()


@router.get("/handoffs/{handoff_id}")
async def detail(handoff_id: uuid.UUID, desk: DeskDep, _: StaffDep) -> HandoffDetailOut:
    """Обращение с историей диалога и данными студента (если привязан через SSO)."""
    try:
        return await desk.detail(handoff_id)
    except DeskError as e:
        raise _err(e) from None


@router.post("/handoffs/{handoff_id}/take")
async def take(handoff_id: uuid.UUID, desk: DeskDep, staff: StaffDep) -> HandoffOut:
    try:
        return await desk.take(handoff_id, staff)
    except DeskError as e:
        raise _err(e) from None


@router.post("/handoffs/{handoff_id}/reply", status_code=204)
async def reply(handoff_id: uuid.UUID, body: ReplyIn, desk: DeskDep, staff: StaffDep) -> None:
    """Ответ уходит пользователю в исходный канал и пишется в журнал."""
    try:
        await desk.reply(handoff_id, staff, body.text)
    except DeskError as e:
        raise _err(e) from None


@router.post("/handoffs/{handoff_id}/close")
async def close(handoff_id: uuid.UUID, desk: DeskDep, staff: StaffDep) -> HandoffOut:
    """Закрыть: бот снова отвечает пользователю и просит оценку."""
    try:
        return await desk.close(handoff_id, staff)
    except DeskError as e:
        raise _err(e) from None


@router.websocket("/ws")
async def events(ws: WebSocket) -> None:
    """События очереди в реальном времени.

    Клиент первым сообщением шлёт {"type": "auth", "token": "<токен /staff/login>"}.
    Сервер присылает: handoff.created, handoff.updated, message.
    """
    c: Container = ws_container(ws)
    await ws.accept()
    token = await receive_auth_token(ws)
    sess = await staff_auth(c).session(token) if token and c.sessionmaker else None
    if sess is None:
        await ws.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    async def on_message(msg: dict[str, Any]) -> None:
        if msg.get("type") == "ping":
            await ws.send_json({"type": "pong"})

    sub = await c.services.events.subscribe(OPERATOR_TOPIC)
    try:
        await ws.send_json({"type": "ready", "login": sess.login})
        await run_duplex(ws, sub, on_message)
    finally:
        await sub.close()
