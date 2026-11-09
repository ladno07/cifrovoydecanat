"""Метрики для дашборда и обезличенная выгрузка (Ф-10; ТЗ п. 4.1.3, 8.3)."""

import csv
import io
from collections.abc import AsyncIterator
from datetime import datetime

from pydantic import BaseModel
from sqlalchemy import Float, and_, case, cast, distinct, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.analytics.resolution import SERVICE_INTENTS, last_activity_subquery
from app.core.security import pseudonym
from app.db.models import (
    ChannelAccount,
    Dialog,
    Feedback,
    Handoff,
    Message,
    MessageRole,
)

QUESTION_INTENTS = ("question",)


class Latency(BaseModel):
    count: int
    p50_ms: float | None
    p95_ms: float | None


class Metrics(BaseModel):
    date_from: datetime
    date_to: datetime
    dialogs: int
    dialogs_by_channel: dict[str, int]
    evaluated: int  # диалоги с запросом, по которым посчитан признак «решён»
    resolved: int
    resolution_rate: float | None  # цель ≥ 0,75
    csat_count: int
    csat_avg: float | None  # цель ≥ 4,2
    csat_distribution: dict[int, int]
    latency_scenario: Latency  # цель p95 ≤ 2 с
    latency_question: Latency  # RAG / FAQ, цель p95 ≤ 10 с
    handoffs: int
    handoffs_by_reason: dict[str, int]
    top_intents: list[tuple[str, int]]


async def compute_metrics(
    sm: async_sessionmaker[AsyncSession], date_from: datetime, date_to: datetime
) -> Metrics:
    in_range = and_(Dialog.started_at >= date_from, Dialog.started_at < date_to)
    async with sm() as s:
        by_channel = dict(
            (
                await s.execute(
                    select(ChannelAccount.channel, func.count(Dialog.id))
                    .join(Dialog, Dialog.account_id == ChannelAccount.id)
                    .where(in_range)
                    .group_by(ChannelAccount.channel)
                )
            ).all()
        )
        evaluated, resolved = (
            await s.execute(
                select(
                    func.count(Dialog.id),
                    func.count(case((Dialog.resolved.is_(True), 1))),
                ).where(in_range, Dialog.resolved.is_not(None))
            )
        ).one()
        dist = dict(
            (
                await s.execute(
                    select(Feedback.score, func.count())
                    .join(Dialog, Dialog.id == Feedback.dialog_id)
                    .where(in_range)
                    .group_by(Feedback.score)
                )
            ).all()
        )
        lat_scenario = await _latency(s, date_from, date_to, question=False)
        lat_question = await _latency(s, date_from, date_to, question=True)
        handoffs = dict(
            (
                await s.execute(
                    # По диалогам периода — как и остальные показатели
                    select(Handoff.reason, func.count())
                    .join(Dialog, Dialog.id == Handoff.dialog_id)
                    .where(in_range)
                    .group_by(Handoff.reason)
                )
            ).all()
        )
        top = (
            await s.execute(
                select(Message.intent, func.count(distinct(Message.dialog_id)).label("n"))
                .where(
                    Message.role == MessageRole.BOT,
                    Message.intent.is_not(None),
                    Message.intent.not_in(SERVICE_INTENTS),
                    Message.created_at >= date_from,
                    Message.created_at < date_to,
                )
                .group_by(Message.intent)
                .order_by(func.count(distinct(Message.dialog_id)).desc())
                .limit(10)
            )
        ).all()

    csat_count = sum(dist.values())
    return Metrics(
        date_from=date_from,
        date_to=date_to,
        dialogs=sum(by_channel.values()),
        dialogs_by_channel={str(k): v for k, v in by_channel.items()},
        evaluated=evaluated,
        resolved=resolved,
        resolution_rate=round(resolved / evaluated, 4) if evaluated else None,
        csat_count=csat_count,
        csat_avg=round(sum(k * v for k, v in dist.items()) / csat_count, 2) if csat_count else None,
        csat_distribution={n: dist.get(n, 0) for n in range(1, 6)},
        latency_scenario=lat_scenario,
        latency_question=lat_question,
        handoffs=sum(handoffs.values()),
        handoffs_by_reason={str(k): v for k, v in handoffs.items()},
        top_intents=[(i, n) for i, n in top],
    )


async def _latency(
    s: AsyncSession, date_from: datetime, date_to: datetime, *, question: bool
) -> Latency:
    kind = Message.intent.in_(QUESTION_INTENTS)
    count, p50, p95 = (
        await s.execute(
            select(
                func.count(Message.id),
                func.percentile_cont(0.5).within_group(cast(Message.latency_ms, Float)),
                func.percentile_cont(0.95).within_group(cast(Message.latency_ms, Float)),
            ).where(
                Message.latency_ms.is_not(None),
                Message.created_at >= date_from,
                Message.created_at < date_to,
                kind if question else ~kind | Message.intent.is_(None),
            )
        )
    ).one()
    return Latency(
        count=count,
        p50_ms=round(p50, 1) if p50 is not None else None,
        p95_ms=round(p95, 1) if p95 is not None else None,
    )


# ---------- обезличенная выгрузка ----------

CSV_COLUMNS = [
    "dialog",
    "user",
    "channel",
    "started_at",
    "last_activity_at",
    "status",
    "intents",
    "handoff_reason",
    "resolved",
    "csat",
    "bot_messages",
    "latency_p95_ms",
]


async def export_dialogs_csv(
    sm: async_sessionmaker[AsyncSession],
    date_from: datetime,
    date_to: datetime,
    salt: str,
    batch: int = 1000,
) -> AsyncIterator[str]:
    """CSV по диалогам без ПДн: ни текстов сообщений, ни комментариев к оценкам, ни id
    из БД — только псевдонимы (HMAC с солью), чтобы нельзя было сопоставить с журналом."""
    la = last_activity_subquery()
    stats = (
        select(
            Message.dialog_id,
            func.count(case((Message.role == MessageRole.BOT, 1))).label("bot_messages"),
            func.percentile_cont(0.95).within_group(cast(Message.latency_ms, Float)).label("p95"),
            func.string_agg(distinct(Message.intent), "|").label("intents"),
        )
        .group_by(Message.dialog_id)
        .subquery()
    )
    first_handoff = (
        select(Handoff.reason)
        .where(Handoff.dialog_id == Dialog.id)
        .order_by(Handoff.created_at)
        .limit(1)
        .correlate(Dialog)
        .scalar_subquery()
    )
    q = (
        select(
            Dialog.id,
            Dialog.account_id,
            ChannelAccount.channel,
            Dialog.started_at,
            la.c.last_at,
            Dialog.status,
            stats.c.intents,
            first_handoff,
            Dialog.resolved,
            Feedback.score,
            stats.c.bot_messages,
            stats.c.p95,
        )
        .join(ChannelAccount, ChannelAccount.id == Dialog.account_id)
        .outerjoin(la, la.c.dialog_id == Dialog.id)
        .outerjoin(stats, stats.c.dialog_id == Dialog.id)
        .outerjoin(Feedback, Feedback.dialog_id == Dialog.id)
        .where(Dialog.started_at >= date_from, Dialog.started_at < date_to)
        .order_by(Dialog.started_at)
    )
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(CSV_COLUMNS)
    yield _take(buf)
    async with sm() as s:
        result = await s.stream(q.execution_options(yield_per=batch))
        async for row in result:
            (did, acc, channel, started, last, status, intents, reason, res, score, n, p95) = row
            writer.writerow(
                [
                    pseudonym(str(did), salt),
                    pseudonym(str(acc), salt),
                    channel.value,
                    _iso(started),
                    _iso(last),
                    status.value,
                    intents or "",
                    reason.value if reason else "",
                    "" if res is None else int(res),
                    score or "",
                    n or 0,
                    round(p95) if p95 is not None else "",
                ]
            )
            yield _take(buf)


def _take(buf: io.StringIO) -> str:
    value = buf.getvalue()
    buf.seek(0)
    buf.truncate()
    return value


def _iso(dt: datetime | None) -> str:
    return dt.isoformat(timespec="seconds") if dt else ""
