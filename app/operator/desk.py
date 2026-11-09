"""Очередь обращений для панели оператора (Ф-08).

Обращение = передача диалога оператору (таблица handoffs). Оператор берёт его в работу,
отвечает — ответ уходит в исходный канал (Telegram / виджет), закрывает — бот снова
отвечает пользователю и просит оценку (Ф-06).
"""

import uuid
from datetime import UTC, datetime

from pydantic import BaseModel
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import (
    Channel,
    ChannelAccount,
    Dialog,
    DialogStatus,
    Handoff,
    HandoffReason,
    HandoffStatus,
    Message,
    MessageRole,
    Student,
)
from app.dialog.events import OPERATOR_TOPIC
from app.dialog.messages import Outgoing
from app.dialog.orchestrator import Orchestrator
from app.dialog.services import Recipient
from app.operator.staff import StaffSession

OPERATOR_PREFIX = "Сотрудник деканата:"
MAX_REPLY_LEN = 4000


class DeskError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


class StudentOut(BaseModel):
    external_id: str
    full_name: str
    group_code: str | None


class HandoffOut(BaseModel):
    id: uuid.UUID
    dialog_id: uuid.UUID
    reason: HandoffReason
    status: HandoffStatus
    operator: str | None
    channel: Channel
    ticket: str | None
    created_at: datetime
    taken_at: datetime | None
    closed_at: datetime | None
    last_message: str | None = None


class MessageOut(BaseModel):
    role: MessageRole
    text: str
    created_at: datetime


class HandoffDetailOut(HandoffOut):
    student: StudentOut | None
    messages: list[MessageOut]


class OperatorDesk:
    def __init__(
        self, sessionmaker: async_sessionmaker[AsyncSession], orchestrator: Orchestrator
    ) -> None:
        self._sm = sessionmaker
        self._orc = orchestrator
        self._sv = orchestrator.sv

    async def queue(self, statuses: list[HandoffStatus], limit: int = 200) -> list[HandoffOut]:
        last_msg = (
            select(Message.text)
            .where(Message.dialog_id == Handoff.dialog_id, Message.role == MessageRole.USER)
            .order_by(Message.created_at.desc())
            .limit(1)
            .correlate(Handoff)
            .scalar_subquery()
        )
        q = (
            select(Handoff, ChannelAccount.channel, last_msg)
            .join(Dialog, Dialog.id == Handoff.dialog_id)
            .join(ChannelAccount, ChannelAccount.id == Dialog.account_id)
            .where(Handoff.status.in_(statuses))
            .order_by(Handoff.created_at)
            .limit(limit)
        )
        async with self._sm() as s:
            rows = (await s.execute(q)).all()
        return [_out(h, ch, (text or "")[:200] or None) for h, ch, text in rows]

    async def detail(self, handoff_id: uuid.UUID) -> HandoffDetailOut:
        async with self._sm() as s:
            h, acc = await self._load(s, handoff_id)
            student = await s.get(Student, acc.student_id) if acc.student_id else None
            msgs = (
                await s.scalars(
                    select(Message)
                    .where(Message.dialog_id == h.dialog_id)
                    .order_by(Message.created_at)
                )
            ).all()
        return HandoffDetailOut(
            **_out(h, acc.channel).model_dump(),
            student=StudentOut(
                external_id=student.external_id,
                full_name=student.full_name,
                group_code=student.group_code,
            )
            if student
            else None,
            messages=[MessageOut(role=m.role, text=m.text, created_at=m.created_at) for m in msgs],
        )

    async def take(self, handoff_id: uuid.UUID, staff: StaffSession) -> HandoffOut:
        async with self._sm() as s:
            # Атомарно: два оператора не возьмут одно обращение
            res = await s.execute(
                update(Handoff)
                .where(Handoff.id == handoff_id, Handoff.status == HandoffStatus.QUEUED)
                .values(
                    status=HandoffStatus.IN_PROGRESS,
                    operator_id=staff.login,
                    taken_at=datetime.now(UTC),
                )
            )
            await s.commit()
            h, acc = await self._load(s, handoff_id)
            if res.rowcount == 0 and not (  # type: ignore[attr-defined]
                h.status is HandoffStatus.IN_PROGRESS and h.operator_id == staff.login
            ):
                raise DeskError(409, "Обращение уже взято в работу или закрыто")
        await self._event(h)
        return _out(h, acc.channel)

    async def reply(self, handoff_id: uuid.UUID, staff: StaffSession, text: str) -> None:
        text = text.strip()
        if not text:
            raise DeskError(422, "Пустой ответ")
        if len(text) > MAX_REPLY_LEN:
            raise DeskError(422, f"Ответ длиннее {MAX_REPLY_LEN} символов")
        async with self._sm() as s:
            h, acc = await self._load(s, handoff_id)
        self._check_owner(h, staff)
        await self._sv.notifier.send(
            Recipient(acc.channel, acc.external_user_id), Outgoing(f"{OPERATOR_PREFIX} {text}")
        )
        await self._sv.journal.log(str(h.dialog_id), MessageRole.OPERATOR, text)
        await self._sv.events.publish(
            OPERATOR_TOPIC,
            {
                "type": "message",
                "dialog_id": str(h.dialog_id),
                "role": MessageRole.OPERATOR.value,
                "text": text,
            },
        )

    async def close(self, handoff_id: uuid.UUID, staff: StaffSession) -> HandoffOut:
        async with self._sm() as s:
            h, acc = await self._load(s, handoff_id)
            if h.status is HandoffStatus.CLOSED:
                raise DeskError(409, "Обращение уже закрыто")
            if h.status is HandoffStatus.IN_PROGRESS:
                self._check_owner(h, staff)
            h.status = HandoffStatus.CLOSED
            h.closed_at = datetime.now(UTC)
            h.operator_id = h.operator_id or staff.login
            await s.execute(
                update(Dialog)
                .where(Dialog.id == h.dialog_id, Dialog.status == DialogStatus.HANDED_OFF)
                .values(status=DialogStatus.OPEN)
            )
            await s.commit()
        # Бот снова отвечает и просит оценку
        await self._orc.release(Recipient(acc.channel, acc.external_user_id), str(h.dialog_id))
        await self._event(h)
        return _out(h, acc.channel)

    async def counts(self) -> dict[str, int]:
        async with self._sm() as s:
            rows = await s.execute(
                select(Handoff.status, func.count())
                .where(Handoff.status != HandoffStatus.CLOSED)
                .group_by(Handoff.status)
            )
        return {status.value: n for status, n in rows}

    # ---------- служебное ----------

    @staticmethod
    async def _load(s: AsyncSession, handoff_id: uuid.UUID) -> tuple[Handoff, ChannelAccount]:
        row = (
            await s.execute(
                select(Handoff, ChannelAccount)
                .join(Dialog, Dialog.id == Handoff.dialog_id)
                .join(ChannelAccount, ChannelAccount.id == Dialog.account_id)
                .where(Handoff.id == handoff_id)
            )
        ).first()
        if row is None:
            raise DeskError(404, "Обращение не найдено")
        return row[0], row[1]

    @staticmethod
    def _check_owner(h: Handoff, staff: StaffSession) -> None:
        if h.status is not HandoffStatus.IN_PROGRESS:
            raise DeskError(409, "Сначала возьмите обращение в работу")
        if h.operator_id != staff.login and not staff.is_admin:
            raise DeskError(403, "Обращение ведёт другой оператор")

    async def _event(self, h: Handoff) -> None:
        await self._sv.events.publish(
            OPERATOR_TOPIC,
            {
                "type": "handoff.updated",
                "handoff_id": str(h.id),
                "dialog_id": str(h.dialog_id),
                "status": h.status.value,
                "operator": h.operator_id,
            },
        )


def _out(h: Handoff, channel: Channel, last_message: str | None = None) -> HandoffOut:
    return HandoffOut(
        id=h.id,
        dialog_id=h.dialog_id,
        reason=h.reason,
        status=h.status,
        operator=h.operator_id,
        channel=channel,
        ticket=h.external_ticket_id,
        created_at=h.created_at,
        taken_at=h.taken_at,
        closed_at=h.closed_at,
        last_message=last_message,
    )
