"""FAQ, веб-виджет, состояние при передаче оператору и чистка логов — без БД."""

import logging

import pytest
from fakeredis import FakeAsyncRedis
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import widget
from app.channels.widget.sender import WidgetSender, widget_user_id
from app.core.config import Settings
from app.core.logging import RedactingFilter, redact
from app.core.security import hash_password, verify_password
from app.db.models import Channel
from app.dialog.container import build_container
from app.dialog.faq import FaqItem, MemoryFaq, best_match
from app.dialog.messages import Incoming, Outgoing
from app.dialog.repo import MemoryAccountRepo, MemoryJournal
from app.dialog.services import KnowledgeBaseUnavailableError, Recipient

FAQ = [
    FaqItem.make(
        "f1",
        "Как получить студенческий билет?",
        "Студенческий билет выдаёт деканат, каб. 101.",
        ["где взять студенческий билет", "потерял студенческий"],
    ),
    FaqItem.make("f2", "Когда начинается сессия?", "Зимняя сессия — с 10 января."),
]


class DownKb:
    async def answer(self, question: str, on_delta=None):
        raise KnowledgeBaseUnavailableError


def make_container(**kw):
    return build_container(
        Settings(_env_file=None),
        FakeAsyncRedis(),
        accounts=MemoryAccountRepo(),
        journal=MemoryJournal(),
        use_llm=False,
        **kw,
    )


# ---------- FAQ ----------


def test_faq_match() -> None:
    assert best_match(FAQ, "Где взять студенческий билет?", 0.6).item.id == "f1"
    assert best_match(FAQ, "когда начинается зимняя сессия", 0.6).item.id == "f2"
    assert best_match(FAQ, "как перевестись на другой факультет", 0.6) is None


async def test_faq_answers_even_when_llm_down() -> None:
    c = make_container(kb=DownKb(), faq=MemoryFaq(FAQ, 0.6))
    replies = await c.orchestrator.handle(
        Incoming(Channel.TELEGRAM, "1", text="потерял студенческий, что делать")
    )
    assert replies[0].text.startswith("Студенческий билет выдаёт")
    (dialog,) = c.services.journal.dialogs.values()  # type: ignore[attr-defined]
    (msg,) = [m for m in dialog.messages if m["role"] == "bot"]
    assert msg["sources"][0]["faq_id"] == "f1"

    # не из FAQ — RAG недоступна, бот честно говорит об этом
    replies = await c.orchestrator.handle(
        Incoming(Channel.TELEGRAM, "1", text="как перевестись на бюджет")
    )
    assert "временно недоступен" in replies[0].text


# ---------- передача оператору ----------


async def test_handoff_state_outlives_dialog_ttl_and_release_without_state() -> None:
    settings = Settings(_env_file=None, dialog_ttl_s=60, handoff_ttl_s=3600)
    redis = FakeAsyncRedis()
    journal = MemoryJournal()
    c = build_container(
        settings, redis, accounts=MemoryAccountRepo(), journal=journal, use_llm=False
    )
    sent: list[Outgoing] = []

    class Sink:
        async def send(self, recipient: Recipient, message: Outgoing) -> None:
            sent.append(message)

    c.services.notifier.register(Channel.TELEGRAM, Sink())
    await c.orchestrator.handle(Incoming(Channel.TELEGRAM, "7", text="позовите оператора"))
    assert 60 < await redis.ttl("dialog:telegram:7") <= 3600

    (dialog_id,) = journal.dialogs
    await redis.delete("dialog:telegram:7")  # состояние всё-таки истекло
    await c.orchestrator.release(Recipient(Channel.TELEGRAM, "7"), dialog_id)
    assert "Оцените" in sent[-1].text
    replies = await c.orchestrator.handle(Incoming(Channel.TELEGRAM, "7", button="step:score:5"))
    assert replies[0].text.startswith("Спасибо за оценку")
    assert journal.dialogs[dialog_id].score == 5


# ---------- веб-виджет ----------


@pytest.fixture
def widget_client():
    c = make_container()
    c.services.notifier.register(Channel.WIDGET, WidgetSender(c.redis, c.services.events))
    app = FastAPI()
    app.include_router(widget.router)
    app.state.container = c
    return TestClient(app), c


def test_widget_chat_and_operator_message(widget_client) -> None:
    client, c = widget_client
    with client:
        token = client.post("/widget/session").json()["token"]
        user_id = widget_user_id(token)
        # сообщение, отправленное, пока виджет закрыт, дождётся подключения
        client.portal.call(
            c.services.notifier.send, Recipient(Channel.WIDGET, user_id), Outgoing("офлайн")
        )
        with client.websocket_connect("/widget/ws") as ws:
            ws.send_json({"type": "auth", "token": token})
            assert ws.receive_json() == {"type": "ready"}
            assert ws.receive_json()["text"] == "офлайн"

            ws.send_json({"type": "message", "text": "/start"})
            assert ws.receive_json() == {"type": "typing"}
            assert "ассистент деканата" in ws.receive_json()["text"]
            menu = ws.receive_json()
            assert {"text": "Расписание", "data": "intent:schedule"} in menu["buttons"][1]

            ws.send_json({"type": "button", "data": "intent:certificate"})
            assert ws.receive_json() == {"type": "typing"}
            login = ws.receive_json()
            assert "/auth/link/" in login["links"][0]["url"]

            # ответ оператора приходит в открытый виджет
            client.portal.call(
                c.services.notifier.send,
                Recipient(Channel.WIDGET, user_id),
                Outgoing("Сотрудник деканата: здравствуйте"),
            )
            assert ws.receive_json()["text"] == "Сотрудник деканата: здравствуйте"

            ws.send_json({"type": "nonsense"})
            assert ws.receive_json()["type"] == "error"


def test_widget_requires_auth(widget_client) -> None:
    client, _ = widget_client
    with client, client.websocket_connect("/widget/ws") as ws:
        ws.send_json({"type": "message", "text": "привет"})
        with pytest.raises(Exception):  # noqa: B017 — сервер закрывает соединение
            ws.receive_json()


# ---------- безопасность ----------


def test_password_hash() -> None:
    h = hash_password("correct horse battery")
    assert verify_password("correct horse battery", h)
    assert not verify_password("wrong", h)
    assert not verify_password("x", "garbage")


def test_log_redaction(caplog) -> None:
    assert "<bot-token>" in redact(
        "POST https://api.telegram.org/bot123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsawq/getMe"
    )
    assert (
        redact('"GET /auth/link/AbC_12-x HTTP/1.1" 200') == '"GET /auth/link/<token> HTTP/1.1" 200'
    )
    assert "hunter2" not in redact("login failed password=hunter2")
    assert "eyJ" not in redact("Authorization: Bearer eyJhbGciOi.payload.sig")

    logger = logging.getLogger("test.redact")
    logger.addFilter(RedactingFilter())
    with caplog.at_level(logging.INFO, logger="test.redact"):
        logger.info("link %s", "/auth/link/secret-token-value")
    assert "secret-token-value" not in caplog.text


async def test_no_pii_or_tokens_in_logs(caplog) -> None:
    """Полный сценарий справки: в логах нет ФИО студента и токена ссылки привязки."""
    accounts = MemoryAccountRepo()
    c = build_container(
        Settings(_env_file=None),
        FakeAsyncRedis(),
        accounts=accounts,
        journal=MemoryJournal(),
        use_llm=False,
    )
    profile = await c.services.erp.get_student("S000003")
    assert profile is not None
    with caplog.at_level(logging.DEBUG):
        replies = await c.orchestrator.handle(
            Incoming(Channel.TELEGRAM, "9", button="intent:certificate")
        )
        token = replies[0].links[0].url.rsplit("/", 1)[1]
        acc = await accounts.get_or_create(Channel.TELEGRAM, "9")
        await accounts.link(acc.account_id, profile)
        for step in ["intent:certificate", "step:consent:yes", "step:kind:study",
                     "step:copies:1", "step:confirm:yes"]:  # fmt: skip
            await c.orchestrator.handle(Incoming(Channel.TELEGRAM, "9", button=step))
    assert profile.full_name not in caplog.text
    assert token not in caplog.text
