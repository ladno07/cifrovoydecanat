import asyncio
import json
import uuid
from datetime import date, time
from unittest.mock import AsyncMock
from urllib.parse import parse_qs

import httpx
import pytest
from fakeredis.aioredis import FakeRedis
from lxml import html

from app.channels.vk import VkBot
from app.channels.vk_diagnostics import message_key, recent_key, stream_key, watch_key
from app.db.models import Channel
from app.dialog.diagnostics import report_stage
from app.dialog.intents import Intent, IntentClassifier
from app.dialog.messages import Button, Incoming, Outgoing
from app.integrations.base import LessonKind
from app.integrations.osu_schedule import _class_lessons
from app.rag.index import Candidate
from app.rag.osu import OSU_DOCUMENT, DocumentError, OsuDocuments
from app.rag.pipeline import Scored, format_answer, sources_of


async def test_osu_import_follows_published_annex_and_preserves_provenance(monkeypatch) -> None:
    page = """
    <div class="center_col">
      <h2>Положение о материальной поддержке</h2>
      <p>от 28.06.2021 № 93</p><p>С изменениями № 4 от 05.11.2026.</p>
      <p><a href="/docs/current.doc?tm=4">Приложение 1. Перечень категорий</a></p>
      <p>3.1 Подайте заявление.</p>
      <p><a href="/docs/current.doc">Приложение 1. Перечень категорий</a></p>
      <p><a href="/docs/form.docx">Приложение 2. Бланк заявления</a></p>
      <p><a href="/docs/unavailable.pdf">Приложение 3. Протокол</a></p>
      <p><a href="https://other.invalid/doc.pdf">Приложение 4. Внешний файл</a></p>
    </div>
    """
    fetched = []

    def request(req: httpx.Request) -> httpx.Response:
        fetched.append(str(req.url))
        if req.url.path == "/doc/2619":
            return httpx.Response(
                200,
                content=page.encode("koi8-r", errors="xmlcharrefreplace"),
                headers={"Content-Type": "text/html;charset=koi8-r"},
            )
        if req.url.path == "/docs/unavailable.pdf":
            return httpx.Response(404)
        return httpx.Response(200, content=b"original DOC")

    # The converter runs in the app image. Exercise download selection separately from LibreOffice.
    convert = AsyncMock(return_value=b"converted DOCX")
    monkeypatch.setattr("app.rag.osu._convert_doc", convert)
    async with httpx.AsyncClient(transport=httpx.MockTransport(request)) as client:
        main, annex, form = await OsuDocuments(client, 100000).read(OSU_DOCUMENT)
    assert fetched == [
        OSU_DOCUMENT,
        "https://www.osu.ru/docs/current.doc?tm=4",
        "https://www.osu.ru/docs/form.docx",
        "https://www.osu.ru/docs/unavailable.pdf",
    ]
    assert "Подайте заявление" in main.content.decode()
    assert annex.file_name == "current.docx"
    assert form.file_name == "form.docx"
    assert "Стипендиальное обеспечение" in annex.source_path
    convert.assert_awaited_once_with(b"original DOC")

    candidate = Candidate(
        uuid.uuid4(),
        uuid.uuid4(),
        annex.title,
        annex.edition,
        "Приложение № 1",
        "Текст",
        source_url=annex.source_url,
        source_path=annex.source_path,
    )
    used = [Scored(candidate, 0.9)]
    answer = format_answer("По положению [1].", used)
    assert answer is not None
    assert annex.source_url in answer.text
    assert annex.source_path in answer.text
    assert sources_of(used)[0]["url"] == annex.source_url


async def test_osu_import_blocks_redirect_off_university_host() -> None:
    def redirect(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "www.osu.ru"
        return httpx.Response(302, headers={"Location": "https://other.invalid/doc/2619"})

    # The importer's explicit redirect validation must run even with client redirects enabled.
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(redirect), follow_redirects=True
    ) as client:
        with pytest.raises(DocumentError, match="официальный"):
            await OsuDocuments(client, 10000).read(OSU_DOCUMENT)


def test_osu_schedule_uses_slot_and_preserves_subgroup_and_source() -> None:
    table = html.fromstring("""
    <table><tr id="tableheader"><th>Дата</th><th>1 пара<br>08:00-09:30</th></tr>
    <tr><td>11.12.2026<br>(пятница)</td>
    <td pare_id="1" class="pr">
      <span class="dis" title="Иностранный язык (практическое занятие)">Ин.яз. (а)</span>
      <span class="lestype pr">(практическое занятие)</span>
      <a><span class="aud">20-511</span></a><br><a><span class="p">Сахарова Н.С.</span></a>
    </td></tr></table>
    """)
    day = date(2026, 12, 11)
    url = "https://www.osu.ru/pages/schedule/?group=17302"
    [lesson] = _class_lessons(table, "26БИ(б)ИСБА", url, day, day)
    assert (lesson.start, lesson.end, lesson.kind) == (time(8), time(9, 30), LessonKind.PRACTICE)
    assert (lesson.subject, lesson.room, lesson.teacher, lesson.source_url) == (
        "Иностранный язык (а)",
        "20-511",
        "Сахарова Н.С.",
        url,
    )


@pytest.mark.parametrize("keyboard_rejected", [False, True])
async def test_vk_deduplicates_messages_and_retries_with_same_random_id(
    keyboard_rejected: bool,
) -> None:
    class Orchestrator:
        handle = AsyncMock(return_value=[Outgoing("Ответ", [[Button("Меню", "intent:menu")]])])

    bodies = []

    def send(request: httpx.Request) -> httpx.Response:
        bodies.append(parse_qs(request.content.decode()))
        if len(bodies) == 1:
            if keyboard_rejected:
                return httpx.Response(200, json={"error": {"error_code": 912}})
            return httpx.Response(503)
        return httpx.Response(200, json={"response": 501})

    event = {
        "type": "message_new",
        "group_id": 25,
        "object": {
            "message": {
                "conversation_message_id": 9,
                "from_id": 55,
                "peer_id": 55,
                "text": "Расписание",
                "payload": '{"button":"intent:schedule"}',
            }
        },
    }
    async with (
        FakeRedis() as redis,
        httpx.AsyncClient(transport=httpx.MockTransport(send)) as client,
    ):
        bot = VkBot(client, "test", 25, redis, Orchestrator())
        if not keyboard_rejected:
            with pytest.raises(httpx.HTTPStatusError):
                await bot._handle(event)
        await bot._handle(event)
        await bot._handle(event)
    Orchestrator.handle.assert_awaited_once_with(
        Incoming(Channel.VK, "55", "Расписание", "intent:schedule")
    )
    assert len(bodies) == 2
    assert bodies[0]["random_id"] == bodies[1]["random_id"]
    assert json.loads(bodies[0]["keyboard"][0])["inline"] is True
    assert bodies[0]["message"] == bodies[1]["message"]
    assert ("keyboard" in bodies[1]) is not keyboard_rejected


@pytest.mark.parametrize("activity_fails", [False, True])
async def test_vk_typing_finishes_before_the_reply(monkeypatch, activity_fails: bool) -> None:
    monkeypatch.setattr("app.channels.vk.TYPING_DELAY", 0)
    monkeypatch.setattr("app.channels.vk.TYPING_INTERVAL", 0.001)
    ready = asyncio.Event()
    methods = []

    class Orchestrator:
        async def handle(self, _incoming):
            await asyncio.wait_for(ready.wait(), timeout=2)
            return [Outgoing("Ответ")]

    def request(req: httpx.Request) -> httpx.Response:
        methods.append(req.url.path.rsplit("/", 1)[-1])
        if methods[-1] == "messages.setActivity":
            params = parse_qs(req.content.decode())
            assert params["peer_id"] == ["55"]
            assert params["type"] == ["typing"]
            if activity_fails:
                ready.set()
                return httpx.Response(200, json={"error": {"error_code": 15}})
            if len(methods) == 2:
                ready.set()
        return httpx.Response(200, json={"response": 1})

    message = {"conversation_message_id": 1, "from_id": 55, "peer_id": 55, "text": "Вопрос"}
    async with (
        FakeRedis() as redis,
        httpx.AsyncClient(transport=httpx.MockTransport(request)) as client,
    ):
        bot = VkBot(client, "test", 25, redis, Orchestrator())
        await bot._handle({"type": "message_new", "object": {"message": message}})
        await asyncio.sleep(0.01)

    assert methods == ["messages.setActivity"] * (1 if activity_fails else 2) + ["messages.send"]


def test_financial_support_document_question_uses_knowledge_base() -> None:
    result = IntentClassifier.classify_rules(
        "Какие справки нужны для материальной поддержки, если мои родители пенсионеры?"
    )
    assert result is not None
    assert result.intent is Intent.QUESTION


@pytest.mark.parametrize("selection", ["next", "late", "off"])
async def test_vk_diagnostics_tracks_only_selected_request(selection: str) -> None:
    async with (
        FakeRedis(decode_responses=True) as redis,
        httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"response": 1}))
        ) as client,
    ):

        class Orchestrator:
            async def handle(self, incoming):
                if incoming.user_id == "55":
                    if selection == "late":
                        await redis.set(watch_key(25, "55", "4"), "trace")
                    await report_stage("generating")
                    await report_stage("delta", "Черновик")
                return [Outgoing("Ответ")]

        bot = VkBot(
            client, "test", 25, redis, Orchestrator(), diagnostics_enabled=selection != "off"
        )
        if selection != "late":
            await redis.set(watch_key(25, "55", "next"), "trace")
        for peer, message_id in ((56, 4), (55, 4)):
            message = {"peer_id": peer, "from_id": peer, "conversation_message_id": message_id}
            await bot._handle(
                {"type": "message_new", "object": {"message": message | {"text": "Вопрос"}}}
            )
        events = [event for _, event in await redis.xrange(stream_key("trace"))]
        recent = await redis.zrevrange(recent_key(25, "55"), 0, -1)
        history = message_key(25, "55", 4)
        saved = await redis.hgetall(history)
        if selection == "off":
            assert events == recent == []
            assert not saved
        else:
            assert recent == ["4"]
            assert saved == {
                "incoming": "Вопрос",
                "answer": "Ответ",
                "status": "sent",
                "error": "",
            }
            assert 0 < await redis.ttl(history) <= 24 * 60 * 60
            assert events[0]["detail"] == "VK user_id=55 message_id=4"
            assert [event["stage"] for event in events] == [
                "received",
                "generating",
                "delta",
                "sending",
                "sent",
                "done",
            ]
            assert events[2]["detail"] == "Черновик"
