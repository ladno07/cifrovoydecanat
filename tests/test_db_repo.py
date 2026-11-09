"""Репозитории на PostgreSQL. Нужны db и redis: docker compose up -d db redis."""

import uuid

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.db.models import Channel, HandoffReason, MessageRole
from app.dialog.repo import DbAccountRepo, DbJournal
from app.integrations.mock import MockErpClient

pytestmark = pytest.mark.integration


@pytest.fixture
async def sm():
    engine = create_async_engine(get_settings().database_url)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


async def test_account_link_consent_unlink(sm) -> None:
    repo = DbAccountRepo(sm)
    user = f"test-{uuid.uuid4().hex[:8]}"
    acc = await repo.get_or_create(Channel.TELEGRAM, user)
    assert not acc.authenticated and not acc.pdn_consent
    assert (await repo.get_or_create(Channel.TELEGRAM, user)).account_id == acc.account_id

    profile = await MockErpClient().get_student("S000002")
    await repo.link(acc.account_id, profile)
    await repo.set_consent(acc.account_id)
    acc = await repo.get_or_create(Channel.TELEGRAM, user)
    assert acc.student_external_id == "S000002"
    assert acc.group_code == profile.group_code
    assert acc.pdn_consent

    await repo.unlink(acc.account_id)
    assert not (await repo.get_or_create(Channel.TELEGRAM, user)).authenticated


async def test_journal(sm) -> None:
    acc = await DbAccountRepo(sm).get_or_create(Channel.WIDGET, f"test-{uuid.uuid4().hex[:8]}")
    j = DbJournal(sm)
    dialog_id = await j.open_dialog(acc.account_id)
    await j.log(dialog_id, MessageRole.USER, "вопрос")
    await j.log(
        dialog_id,
        MessageRole.BOT,
        "ответ",
        intent="question",
        confidence=0.9,
        latency_ms=120,
        sources=[{"document": "Положение", "section": "1.1"}],
    )
    assert [m.text for m in await j.transcript(dialog_id)] == ["вопрос", "ответ"]
    await j.handoff(dialog_id, HandoffReason.USER_REQUEST, "HD-1")
    await j.feedback(dialog_id, 2)
    await j.feedback(dialog_id, 2, "медленно")
    await j.close_dialog(dialog_id)
