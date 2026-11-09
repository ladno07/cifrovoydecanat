"""Привязка по одноразовой ссылке (dev-заглушка SSO) и отрисовка для Telegram."""

import pytest
from fakeredis import FakeAsyncRedis
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import auth
from app.channels.telegram.bot import render
from app.core.config import Settings
from app.db.models import Channel
from app.dialog.container import build_container
from app.dialog.messages import Button, Link, Outgoing
from app.dialog.repo import MemoryAccountRepo, MemoryJournal
from app.dialog.services import Recipient


class Sent:
    def __init__(self) -> None:
        self.items: list[tuple[Recipient, Outgoing]] = []

    async def send(self, recipient: Recipient, message: Outgoing) -> None:
        self.items.append((recipient, message))


@pytest.fixture
def setup():
    accounts = MemoryAccountRepo()
    c = build_container(
        Settings(_env_file=None),
        FakeAsyncRedis(),
        accounts=accounts,
        journal=MemoryJournal(),
        use_llm=False,
    )
    sent = Sent()
    c.services.notifier.register(Channel.TELEGRAM, sent)
    app = FastAPI()
    app.include_router(auth.router)
    app.state.container = c
    return TestClient(app), c, accounts, sent


def test_link_flow(setup) -> None:
    client, c, accounts, sent = setup
    with client:
        acc = client.portal.call(accounts.get_or_create, Channel.TELEGRAM, "42")
        token = client.portal.call(
            c.services.links.issue, acc.account_id, Recipient(Channel.TELEGRAM, "42")
        )

        assert client.get(f"/auth/link/{token}").status_code == 200
        assert client.get(f"/auth/link/{token}").status_code == 200  # GET не тратит токен

        resp = client.post(f"/auth/link/{token}", data={"external_id": "NOPE"})
        assert resp.status_code == 404  # опечатка не сжигает токен

        resp = client.post(f"/auth/link/{token}", data={"external_id": "S000001"})
        assert resp.status_code == 200
        linked = client.portal.call(accounts.get_or_create, Channel.TELEGRAM, "42")
        assert linked.student_external_id == "S000001"
        assert "привязан" in sent.items[-1][1].text

        assert (
            client.post(f"/auth/link/{token}", data={"external_id": "S000001"}).status_code == 410
        )
        assert client.get(f"/auth/link/{token}").status_code == 410


def test_unknown_token(setup) -> None:
    client, *_ = setup
    assert client.get("/auth/link/nope").status_code == 410


def test_render_buttons_and_links() -> None:
    out = Outgoing(
        "Текст",
        [[Button("A", "intent:menu")]],
        [Link("ЛК", "https://lk.example.edu/x"), Link("Вход", "http://localhost:8000/auth/link/t")],
    )
    text, markup = render(out)
    assert "Вход: http://localhost:8000/auth/link/t" in text
    assert markup is not None
    flat = [b for row in markup.inline_keyboard for b in row]
    assert flat[0].callback_data == "intent:menu"
    assert flat[1].url == "https://lk.example.edu/x"
    assert len(flat) == 2
