"""Панель оператора, админка, метрики и признак «решён» на PostgreSQL.

Нужна БД: docker compose up -d db && uv run alembic upgrade head. Redis — fakeredis.
"""

import csv
import io
import random
import uuid
from datetime import UTC, date, datetime, timedelta

import pytest
from fakeredis import FakeAsyncRedis
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.analytics.resolution import evaluate_resolution, purge_old_dialogs
from app.api import admin, operator, staff
from app.core.config import Settings, get_settings
from app.db.models import Channel, Dialog, Feedback, KbDocument, Message, MessageRole, StaffRole
from app.dialog.container import build_container
from app.dialog.messages import Incoming, Outgoing
from app.dialog.repo import DbJournal
from app.dialog.services import Recipient
from app.operator.staff import create_staff

pytestmark = pytest.mark.integration

PASSWORD = "test-password-123"


class Sink:
    def __init__(self) -> None:
        self.items: list[tuple[Recipient, Outgoing]] = []

    async def send(self, recipient: Recipient, message: Outgoing) -> None:
        self.items.append((recipient, message))


@pytest.fixture
def env(tmp_path):
    engine = create_async_engine(get_settings().database_url, poolclass=NullPool)
    sm = async_sessionmaker(engine, expire_on_commit=False)
    settings = Settings(_env_file=None, kb_storage_dir=str(tmp_path / "kb"), rag_enabled=False)
    c = build_container(settings, FakeAsyncRedis(), sessionmaker=sm, use_llm=False)
    sink = Sink()
    c.services.notifier.register(Channel.TELEGRAM, sink)
    app = FastAPI()
    for r in (staff.router, operator.router, admin.router):
        app.include_router(r)
    app.state.container = c
    client = TestClient(app)
    with client:
        suffix = uuid.uuid4().hex[:8]
        logins = {}
        for role in StaffRole:
            login = f"t-{role.value}-{suffix}"
            client.portal.call(create_staff, sm, login, login, PASSWORD, role)
            logins[role] = login
        yield client, c, sink, sm, logins


def login(client: TestClient, login: str) -> dict[str, str]:
    resp = client.post("/staff/login", json={"login": login, "password": PASSWORD})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['token']}"}


def say(client, c, user: str, text: str = "", button: str | None = None) -> list[Outgoing]:
    return client.portal.call(
        c.orchestrator.handle, Incoming(Channel.TELEGRAM, user, text=text, button=button)
    )


# ---------- вход и роли ----------


def test_staff_login_roles_and_lockout(env) -> None:
    client, _, _, _, logins = env
    assert client.get("/operator/handoffs").status_code == 401
    op = login(client, logins[StaffRole.OPERATOR])
    assert client.get("/staff/me", headers=op).json()["role"] == "operator"
    assert client.get("/admin/faq", headers=op).status_code == 403
    adm = login(client, logins[StaffRole.ADMIN])
    assert client.get("/admin/faq", headers=adm).status_code == 200

    assert client.post("/staff/logout", headers=op).status_code == 204
    assert client.get("/staff/me", headers=op).status_code == 401

    bad = {"login": logins[StaffRole.OPERATOR], "password": "wrong"}
    for _ in range(5):
        assert client.post("/staff/login", json=bad).status_code == 401
    assert client.post("/staff/login", json=bad).status_code == 429


# ---------- панель оператора ----------


def test_operator_flow(env) -> None:
    client, c, sink, _, logins = env
    user = f"tg-{uuid.uuid4().hex[:8]}"
    say(client, c, user, "Здравствуйте")
    replies = say(client, c, user, "соедините с оператором")
    assert "Передал ваш вопрос" in replies[0].text
    assert say(client, c, user, "у меня вопрос про стипендию") == []  # бот молчит

    op = login(client, logins[StaffRole.OPERATOR])
    queue = client.get("/operator/handoffs", headers=op).json()
    (item,) = [h for h in queue if h["last_message"] == "у меня вопрос про стипендию"]
    hid = item["id"]
    assert item["status"] == "queued" and item["reason"] == "user_request"

    detail = client.get(f"/operator/handoffs/{hid}", headers=op).json()
    assert [m["role"] for m in detail["messages"]][:2] == ["user", "bot"]
    assert detail["student"] is None

    # ответить можно только взяв в работу
    assert (
        client.post(f"/operator/handoffs/{hid}/reply", headers=op, json={"text": "x"}).status_code
        == 409
    )
    assert (
        client.post(f"/operator/handoffs/{hid}/take", headers=op).json()["status"] == "in_progress"
    )
    adm = login(client, logins[StaffRole.ADMIN])
    assert client.post(f"/operator/handoffs/{hid}/take", headers=adm).status_code == 409

    resp = client.post(
        f"/operator/handoffs/{hid}/reply", headers=op, json={"text": "Стипендия — 25 числа."}
    )
    assert resp.status_code == 204
    recipient, out = sink.items[-1]
    assert recipient == Recipient(Channel.TELEGRAM, user)
    assert out.text == "Сотрудник деканата: Стипендия — 25 числа."

    assert client.post(f"/operator/handoffs/{hid}/close", headers=op).json()["status"] == "closed"
    assert "Оцените" in sink.items[-1][1].text  # бот вернулся и просит оценку
    replies = say(client, c, user, button="step:score:4")
    assert replies[0].text.startswith("Спасибо за оценку")

    roles = [
        m["role"] for m in client.get(f"/operator/handoffs/{hid}", headers=op).json()["messages"]
    ]
    assert "operator" in roles
    assert client.post(f"/operator/handoffs/{hid}/close", headers=op).status_code == 409


def test_operator_ws_events(env) -> None:
    client, c, _, _, logins = env
    op = login(client, logins[StaffRole.OPERATOR])
    token = op["Authorization"].removeprefix("Bearer ")
    user = f"tg-{uuid.uuid4().hex[:8]}"
    with client.websocket_connect("/operator/ws") as ws:
        ws.send_json({"type": "auth", "token": token})
        assert ws.receive_json()["type"] == "ready"
        say(client, c, user, "позовите сотрудника")
        event = ws.receive_json()
        assert event["type"] == "handoff.created" and event["reason"] == "user_request"
        say(client, c, user, "алло")
        assert ws.receive_json() == {
            "type": "message",
            "dialog_id": event["dialog_id"],
            "role": "user",
            "text": "алло",
        }


# ---------- база знаний и FAQ ----------

PDF = b"%PDF-1.7\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"


def test_kb_documents_editions(env) -> None:
    client, _, _, sm, logins = env
    adm = login(client, logins[StaffRole.ADMIN])
    title = f"Положение о практике {uuid.uuid4().hex[:6]}"

    def upload(edition: str, content: bytes = PDF, name: str = "doc.pdf"):
        return client.post(
            "/admin/kb/documents",
            headers=adm,
            data={"title": title, "edition": edition, "valid_from": "2026-09-01"},
            files={"file": (name, content, "application/pdf")},
        )

    first = upload("ред. 2025")
    assert first.status_code == 201, first.text
    assert first.json()["index_status"] == "pending" and first.json()["content_type"] == "pdf"
    second = upload("ред. 2026").json()
    assert second["replaces_id"] == first.json()["id"]

    docs = {d["id"]: d for d in client.get("/admin/kb/documents", headers=adm).json()}
    assert not docs[first.json()["id"]]["is_active"] and docs[second["id"]]["is_active"]

    # откат на старую редакцию
    resp = client.patch(
        f"/admin/kb/documents/{first.json()['id']}", headers=adm, json={"is_active": True}
    )
    assert resp.json()["is_active"]
    active = client.get("/admin/kb/documents?active_only=true", headers=adm).json()
    assert [d["edition"] for d in active if d["title"] == title] == ["ред. 2025"]

    assert upload("x", b"not a pdf").status_code == 422
    assert upload("x", PDF, "doc.exe").status_code == 422

    async def files() -> list[str]:
        async with sm() as s:
            return list(
                await s.scalars(select(KbDocument.source_uri).where(KbDocument.title == title))
            )

    assert len(client.portal.call(files)) == 2


def test_faq_crud_and_bot_answer(env) -> None:
    client, c, _, _, logins = env
    adm = login(client, logins[StaffRole.ADMIN])
    word = f"студбилет{uuid.uuid4().hex[:4]}"
    body = {
        "question": f"Где получить {word} студента?",
        "alt_questions": [f"потерял {word}"],
        "answer": "Обратитесь в деканат, каб. 101.",
    }
    created = client.post("/admin/faq", headers=adm, json=body)
    assert created.status_code == 201
    fid = created.json()["id"]

    user = f"tg-{uuid.uuid4().hex[:8]}"
    replies = say(client, c, user, f"я потерял {word}")
    assert replies[0].text == "Обратитесь в деканат, каб. 101."

    body["answer"] = "Новый ответ."
    assert (
        client.put(f"/admin/faq/{fid}", headers=adm, json=body).json()["answer"] == "Новый ответ."
    )
    assert say(client, c, user, f"я потерял {word}")[0].text == "Новый ответ."
    assert client.delete(f"/admin/faq/{fid}", headers=adm).status_code == 204
    assert client.delete(f"/admin/faq/{fid}", headers=adm).status_code == 404


# ---------- признак «решён», метрики, выгрузка, хранение ----------


async def _make_dialog(
    sm, journal: DbJournal, account_id: str, started: datetime, intents: list[str], **kw
) -> str:
    dialog_id = await journal.open_dialog(account_id)
    await journal.log(dialog_id, MessageRole.USER, "вопрос")
    for i, intent in enumerate(intents):
        await journal.log(
            dialog_id, MessageRole.BOT, "ответ", intent=intent, latency_ms=100 * (i + 1)
        )
    if kw.get("handoff"):
        from app.db.models import HandoffReason

        await journal.handoff(dialog_id, HandoffReason.LOW_CONFIDENCE, "HD-T")
    if kw.get("score"):
        await journal.feedback(dialog_id, kw["score"], "комментарий с ПДн")
    async with sm() as s:
        did = uuid.UUID(dialog_id)
        await s.execute(update(Dialog).where(Dialog.id == did).values(started_at=started))
        await s.execute(update(Message).where(Message.dialog_id == did).values(created_at=started))
        await s.commit()
    return dialog_id


def test_resolution_metrics_export_purge(env) -> None:
    client, c, _, sm, logins = env
    journal = DbJournal(sm)
    # Уникальный день в прошлом, чтобы не пересекаться с другими данными в БД
    day = date(2001, 1, 1) + timedelta(days=random.randint(0, 3000))
    t0 = datetime(day.year, day.month, day.day, 10, tzinfo=UTC)

    async def scenario() -> dict[str, str]:
        accounts = [
            await c.services.accounts.get_or_create(Channel.WIDGET, f"w-{uuid.uuid4().hex[:8]}")
            for _ in range(5)
        ]
        a = [x.account_id for x in accounts]
        ids = {
            "ok": await _make_dialog(sm, journal, a[0], t0, ["schedule"]),
            "handoff": await _make_dialog(sm, journal, a[1], t0, ["question"], handoff=True),
            "low": await _make_dialog(sm, journal, a[2], t0, ["certificate"], score=2),
            "repeat": await _make_dialog(sm, journal, a[3], t0, ["schedule"], score=5),
            "repeat2": await _make_dialog(sm, journal, a[3], t0 + timedelta(hours=3), ["schedule"]),
            "greet": await _make_dialog(sm, journal, a[4], t0, ["greeting", "menu"]),
        }
        await evaluate_resolution(sm, datetime.now(UTC))
        return ids

    ids = client.portal.call(scenario)

    async def resolved() -> dict[str, bool | None]:
        async with sm() as s:
            rows = await s.execute(
                select(Dialog.id, Dialog.resolved, Dialog.evaluated_at).where(
                    Dialog.id.in_([uuid.UUID(x) for x in ids.values()])
                )
            )
            out = {}
            for did, res, evaluated in rows:
                assert evaluated is not None
                out[str(did)] = res
            return out

    res = client.portal.call(resolved)
    assert res[ids["ok"]] is True
    assert res[ids["handoff"]] is False
    assert res[ids["low"]] is False
    assert res[ids["repeat"]] is False  # тот же интент через 3 ч
    assert res[ids["repeat2"]] is True
    assert res[ids["greet"]] is None  # не было запроса

    adm = login(client, logins[StaffRole.ADMIN])
    m = client.get(
        "/admin/metrics", headers=adm, params={"from": day.isoformat(), "to": day.isoformat()}
    ).json()
    assert m["dialogs"] == 6 and m["dialogs_by_channel"] == {"widget": 6}
    assert m["evaluated"] == 5 and m["resolved"] == 2 and m["resolution_rate"] == 0.4
    assert m["csat_count"] == 2 and m["csat_avg"] == 3.5
    assert m["handoffs_by_reason"] == {"low_confidence": 1}
    assert m["latency_question"]["count"] == 1
    assert dict(m["top_intents"])["schedule"] == 3
    op = login(client, logins[StaffRole.OPERATOR])
    assert client.get("/admin/metrics", headers=op).status_code == 403

    resp = client.get(
        "/admin/export/dialogs.csv",
        headers=adm,
        params={"from": day.isoformat(), "to": day.isoformat()},
    )
    assert resp.status_code == 200
    rows = list(csv.DictReader(io.StringIO(resp.text)))
    assert len(rows) == 6
    text = resp.text
    assert "комментарий" not in text and "вопрос" not in text
    assert not any(i in text for i in ids.values())  # только псевдонимы
    assert {r["resolved"] for r in rows} == {"1", "0", ""}

    async def purge() -> int:
        n = await purge_old_dialogs(sm, datetime.now(UTC), 365)
        async with sm() as s:
            left = await s.scalar(
                select(Feedback.id).where(Feedback.dialog_id == uuid.UUID(ids["low"]))
            )
        assert left is None
        return n

    assert client.portal.call(purge) >= 6
