"""Признак «решён» и хранение журналов (Ф-06, Ф-10; ТЗ п. 4.8.1, 8.3).

Диалог решён, если:
  • не было передачи оператору;
  • тот же интент не повторился у этого пользователя в течение 24 ч после диалога;
  • нет оценки 1–2.
Оценка делается, когда с последней активности прошло окно (24 ч), — тогда повтор уже известен.
Диалоги без запроса (только приветствие, меню) получают resolved = NULL и в Resolution Rate
не входят.
"""

import uuid
from datetime import datetime, timedelta

from sqlalchemy import delete, exists, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Dialog, Feedback, Handoff, Message, MessageRole

# Служебные интенты и сценарии — не «запрос» пользователя
SERVICE_INTENTS = frozenset(
    {"greeting", "menu", "cancel", "thanks", "login", "unlink", "operator", "consent", "csat"}
)
LOW_SCORE = 2


def last_activity_subquery():
    return (
        select(Message.dialog_id, func.max(Message.created_at).label("last_at"))
        .group_by(Message.dialog_id)
        .subquery()
    )


async def evaluate_resolution(
    sm: async_sessionmaker[AsyncSession], now: datetime, window_h: int = 24, batch: int = 500
) -> int:
    """Оценить все диалоги, по которым окно повтора уже закрылось. Возвращает их число."""
    window = timedelta(hours=window_h)
    la = last_activity_subquery()
    last_at = func.coalesce(la.c.last_at, Dialog.started_at)
    total = 0
    while True:
        async with sm() as s:
            rows = (
                await s.execute(
                    select(Dialog.id, Dialog.account_id, last_at)
                    .outerjoin(la, la.c.dialog_id == Dialog.id)
                    .where(Dialog.evaluated_at.is_(None), last_at < now - window)
                    .order_by(Dialog.started_at)
                    .limit(batch)
                )
            ).all()
            if not rows:
                return total
            for dialog_id, account_id, last in rows:
                resolved = await _resolved(s, dialog_id, account_id, last, window)
                await s.execute(
                    update(Dialog)
                    .where(Dialog.id == dialog_id)
                    .values(resolved=resolved, evaluated_at=now)
                )
            await s.commit()
            total += len(rows)


async def _resolved(
    s: AsyncSession,
    dialog_id: uuid.UUID,
    account_id: uuid.UUID,
    last: datetime,
    window: timedelta,
) -> bool | None:
    intents = (
        set(
            (
                await s.scalars(
                    select(Message.intent)
                    .distinct()
                    .where(
                        Message.dialog_id == dialog_id,
                        Message.role == MessageRole.BOT,
                        Message.intent.is_not(None),
                    )
                )
            ).all()
        )
        - SERVICE_INTENTS
    )
    handed = await s.scalar(select(exists().where(Handoff.dialog_id == dialog_id)))
    low = await s.scalar(
        select(exists().where(Feedback.dialog_id == dialog_id, Feedback.score <= LOW_SCORE))
    )
    if handed or low:
        return False
    if not intents:
        return None  # не было запроса
    repeated = await s.scalar(
        select(
            exists().where(
                Message.dialog_id == Dialog.id,
                Dialog.account_id == account_id,
                Dialog.id != dialog_id,
                Message.role == MessageRole.BOT,
                Message.intent.in_(intents),
                Message.created_at > last,
                Message.created_at <= last + window,
            )
        )
    )
    return not repeated


async def purge_old_dialogs(
    sm: async_sessionmaker[AsyncSession], now: datetime, retention_days: int
) -> int:
    """Удалить диалоги старше срока хранения вместе с сообщениями, оценками и передачами."""
    async with sm() as s:
        res = await s.execute(
            delete(Dialog).where(Dialog.started_at < now - timedelta(days=retention_days))
        )
        await s.commit()
        return res.rowcount or 0  # type: ignore[attr-defined]
