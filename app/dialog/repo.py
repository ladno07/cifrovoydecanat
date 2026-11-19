"""Хранилище аккаунтов и журнал диалогов.

Протоколы + реализация на PostgreSQL и in-memory (для тестов и запуска без БД).
"""

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import (
    Channel,
    ChannelAccount,
    Dialog,
    DialogStatus,
    Feedback,
    Handoff,
    HandoffReason,
    Message,
    MessageRole,
    Student,
)
from app.integrations.base import StudentProfile


@dataclass(frozen=True, slots=True)
class AccountInfo:
    account_id: str
    student_external_id: str | None  # None — аккаунт не привязан через SSO
    group_code: str | None
    pdn_consent: bool

    @property
    def authenticated(self) -> bool:
        return self.student_external_id is not None


@dataclass(frozen=True, slots=True)
class LoggedMessage:
    role: MessageRole
    text: str


class AccountRepo(Protocol):
    async def get_or_create(self, channel: Channel, user_id: str) -> AccountInfo: ...

    async def set_consent(self, account_id: str) -> None: ...

    async def link(self, account_id: str, profile: StudentProfile) -> None: ...

    async def unlink(self, account_id: str) -> None: ...


class Journal(Protocol):
    async def open_dialog(self, account_id: str) -> str: ...

    async def log(
        self,
        dialog_id: str,
        role: MessageRole,
        text: str,
        *,
        intent: str | None = None,
        confidence: float | None = None,
        latency_ms: int | None = None,
        sources: list[dict] | None = None,
    ) -> None: ...

    async def transcript(self, dialog_id: str) -> list[LoggedMessage]: ...

    async def handoff(self, dialog_id: str, reason: HandoffReason, ticket_id: str) -> str:
        """Возвращает id передачи (обращения в панели оператора)."""
        ...

    async def close_dialog(self, dialog_id: str) -> None: ...

    async def feedback(self, dialog_id: str, score: int, comment: str | None = None) -> None: ...


# ---------- in-memory ----------


@dataclass
class _MemAccount:
    channel: Channel
    user_id: str
    student: StudentProfile | None = None
    consent_at: datetime | None = None


@dataclass
class _MemDialog:
    account_id: str
    status: DialogStatus = DialogStatus.OPEN
    messages: list[dict] = field(default_factory=list)
    handoffs: list[tuple[HandoffReason, str]] = field(default_factory=list)
    score: int | None = None
    comment: str | None = None


class MemoryAccountRepo:
    def __init__(self) -> None:
        self.accounts: dict[str, _MemAccount] = {}

    async def get_or_create(self, channel: Channel, user_id: str) -> AccountInfo:
        for acc_id, acc in self.accounts.items():
            if acc.channel is channel and acc.user_id == user_id:
                return self._info(acc_id)
        acc_id = str(uuid.uuid4())
        self.accounts[acc_id] = _MemAccount(channel, user_id)
        return self._info(acc_id)

    def _info(self, acc_id: str) -> AccountInfo:
        acc = self.accounts[acc_id]
        return AccountInfo(
            account_id=acc_id,
            student_external_id=acc.student.external_id if acc.student else None,
            group_code=acc.student.group_code if acc.student else None,
            pdn_consent=acc.consent_at is not None,
        )

    async def set_consent(self, account_id: str) -> None:
        self.accounts[account_id].consent_at = datetime.now(UTC)

    async def link(self, account_id: str, profile: StudentProfile) -> None:
        self.accounts[account_id].student = profile

    async def unlink(self, account_id: str) -> None:
        self.accounts[account_id].student = None


class MemoryJournal:
    def __init__(self) -> None:
        self.dialogs: dict[str, _MemDialog] = {}

    async def open_dialog(self, account_id: str) -> str:
        dialog_id = str(uuid.uuid4())
        self.dialogs[dialog_id] = _MemDialog(account_id)
        return dialog_id

    async def log(self, dialog_id: str, role: MessageRole, text: str, **meta) -> None:
        self.dialogs[dialog_id].messages.append({"role": role, "text": text, **meta})

    async def transcript(self, dialog_id: str) -> list[LoggedMessage]:
        return [LoggedMessage(m["role"], m["text"]) for m in self.dialogs[dialog_id].messages]

    async def handoff(self, dialog_id: str, reason: HandoffReason, ticket_id: str) -> str:
        d = self.dialogs[dialog_id]
        d.status = DialogStatus.HANDED_OFF
        d.handoffs.append((reason, ticket_id))
        return f"{dialog_id}:{len(d.handoffs)}"

    async def close_dialog(self, dialog_id: str) -> None:
        self.dialogs[dialog_id].status = DialogStatus.CLOSED

    async def feedback(self, dialog_id: str, score: int, comment: str | None = None) -> None:
        d = self.dialogs[dialog_id]
        d.score = score
        if comment is not None:
            d.comment = comment


# ---------- PostgreSQL ----------


class DbAccountRepo:
    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        self._sm = sessionmaker

    async def get_or_create(self, channel: Channel, user_id: str) -> AccountInfo:
        async with self._sm() as s:
            acc = await s.scalar(
                select(ChannelAccount).where(
                    ChannelAccount.channel == channel, ChannelAccount.external_user_id == user_id
                )
            )
            if acc is None:
                acc = ChannelAccount(channel=channel, external_user_id=user_id)
                s.add(acc)
                await s.commit()
            student = await s.get(Student, acc.student_id) if acc.student_id else None
            return AccountInfo(
                account_id=str(acc.id),
                student_external_id=student.external_id if student else None,
                group_code=student.group_code if student else None,
                pdn_consent=acc.pdn_consent_at is not None,
            )

    async def set_consent(self, account_id: str) -> None:
        async with self._sm() as s:
            await s.execute(
                update(ChannelAccount)
                .where(ChannelAccount.id == uuid.UUID(account_id))
                .values(pdn_consent_at=datetime.now(UTC))
            )
            await s.commit()

    async def link(self, account_id: str, profile: StudentProfile) -> None:
        async with self._sm() as s:
            student = await s.scalar(
                select(Student).where(Student.external_id == profile.external_id)
            )
            if student is None:
                student = Student(external_id=profile.external_id)
                s.add(student)
            student.full_name = profile.full_name
            student.group_code = profile.group_code
            await s.flush()
            await s.execute(
                update(ChannelAccount)
                .where(ChannelAccount.id == uuid.UUID(account_id))
                .values(student_id=student.id, linked_at=datetime.now(UTC))
            )
            await s.commit()

    async def unlink(self, account_id: str) -> None:
        async with self._sm() as s:
            await s.execute(
                update(ChannelAccount)
                .where(ChannelAccount.id == uuid.UUID(account_id))
                .values(student_id=None, linked_at=None)
            )
            await s.commit()


class DbJournal:
    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        self._sm = sessionmaker

    async def open_dialog(self, account_id: str) -> str:
        async with self._sm() as s:
            dialog = Dialog(account_id=uuid.UUID(account_id))
            s.add(dialog)
            await s.commit()
            return str(dialog.id)

    async def log(
        self,
        dialog_id: str,
        role: MessageRole,
        text: str,
        *,
        intent: str | None = None,
        confidence: float | None = None,
        latency_ms: int | None = None,
        sources: list[dict] | None = None,
    ) -> None:
        async with self._sm() as s:
            s.add(
                Message(
                    dialog_id=uuid.UUID(dialog_id),
                    role=role,
                    text=text,
                    intent=intent,
                    confidence=confidence,
                    latency_ms=latency_ms,
                    sources=sources,
                )
            )
            await s.commit()

    async def transcript(self, dialog_id: str) -> list[LoggedMessage]:
        async with self._sm() as s:
            rows = await s.execute(
                select(Message.role, Message.text)
                .where(Message.dialog_id == uuid.UUID(dialog_id))
                .order_by(Message.created_at)
            )
            return [LoggedMessage(role, text) for role, text in rows]

    async def handoff(self, dialog_id: str, reason: HandoffReason, ticket_id: str) -> str:
        async with self._sm() as s:
            did = uuid.UUID(dialog_id)
            handoff = Handoff(dialog_id=did, reason=reason, external_ticket_id=ticket_id)
            s.add(handoff)
            await s.execute(
                update(Dialog).where(Dialog.id == did).values(status=DialogStatus.HANDED_OFF)
            )
            await s.commit()
            return str(handoff.id)

    async def close_dialog(self, dialog_id: str) -> None:
        async with self._sm() as s:
            await s.execute(
                update(Dialog)
                .where(Dialog.id == uuid.UUID(dialog_id))
                .values(status=DialogStatus.CLOSED, closed_at=datetime.now(UTC))
            )
            await s.commit()

    async def feedback(self, dialog_id: str, score: int, comment: str | None = None) -> None:
        async with self._sm() as s:
            did = uuid.UUID(dialog_id)
            fb = await s.scalar(select(Feedback).where(Feedback.dialog_id == did))
            if fb is None:
                s.add(Feedback(dialog_id=did, score=score, comment=comment))
            else:
                fb.score = score
                if comment is not None:
                    fb.comment = comment
            await s.commit()
