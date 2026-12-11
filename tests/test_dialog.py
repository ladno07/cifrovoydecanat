"""Сценарии диалога на моках: Redis — fakeredis, БД — in-memory репозитории."""

from dataclasses import dataclass, field
from datetime import date

import pytest
from fakeredis import FakeAsyncRedis

from app.core.config import Settings
from app.db.models import Channel, DialogStatus, HandoffReason
from app.dialog.container import Container, build_container
from app.dialog.intents import Intent, IntentClassifier
from app.dialog.messages import Incoming, Outgoing
from app.dialog.repo import MemoryAccountRepo, MemoryJournal
from app.dialog.services import Answer, KnowledgeBaseUnavailableError, Recipient
from app.dialog.workers import check_order_statuses, flush_erp_queue
from app.integrations.base import CertificateStatus, IntegrationUnavailableError
from app.integrations.mock import MockErpClient, MockHelpdeskClient, MockScheduleProvider

TODAY = date(2026, 11, 9)  # понедельник
USER = "1001"


class FakeKb:
    def __init__(self) -> None:
        self.answer_value: Answer | None = None
        self.down = False

    async def answer(self, question: str, on_delta=None) -> Answer | None:
        if self.down:
            raise KnowledgeBaseUnavailableError
        return self.answer_value


class FlakyErp(MockErpClient):
    down = False

    async def create_certificate_order(self, *args, **kwargs):
        if self.down:
            raise IntegrationUnavailableError
        return await super().create_certificate_order(*args, **kwargs)


class CountingSchedule(MockScheduleProvider):
    calls = 0

    async def get_group_schedule(self, *args, **kwargs):
        self.calls += 1
        return await super().get_group_schedule(*args, **kwargs)


@dataclass
class Sent:
    items: list[tuple[Recipient, Outgoing]] = field(default_factory=list)

    async def send(self, recipient: Recipient, message: Outgoing) -> None:
        self.items.append((recipient, message))


@dataclass
class Env:
    c: Container
    accounts: MemoryAccountRepo
    journal: MemoryJournal
    erp: FlakyErp
    helpdesk: MockHelpdeskClient
    schedule: CountingSchedule
    kb: FakeKb
    sent: Sent

    async def say(self, text: str = "", button: str | None = None) -> list[Outgoing]:
        return await self.c.orchestrator.handle(
            Incoming(Channel.TELEGRAM, USER, text=text, button=button)
        )

    async def login(self, external_id: str = "S000001", consent: bool = True) -> None:
        acc = await self.accounts.get_or_create(Channel.TELEGRAM, USER)
        profile = await self.erp.get_student(external_id)
        assert profile is not None
        await self.accounts.link(acc.account_id, profile)
        if consent:
            await self.accounts.set_consent(acc.account_id)

    def dialog(self):
        (d,) = self.journal.dialogs.values()
        return d


@pytest.fixture
def env() -> Env:
    settings = Settings(_env_file=None, rate_limit_per_minute=20)
    accounts, journal = MemoryAccountRepo(), MemoryJournal()
    erp, helpdesk, schedule, kb = FlakyErp(), MockHelpdeskClient(), CountingSchedule(), FakeKb()
    c = build_container(
        settings,
        FakeAsyncRedis(),
        accounts=accounts,
        journal=journal,
        erp=erp,
        schedule=schedule,
        helpdesk=helpdesk,
        kb=kb,
        use_llm=False,
    )
    c.orchestrator._today = lambda: TODAY
    sent = Sent()
    c.services.notifier.register(Channel.TELEGRAM, sent)
    return Env(c, accounts, journal, erp, helpdesk, schedule, kb, sent)


def buttons(out: Outgoing) -> list[str]:
    return [b.data for row in out.buttons for b in row]


# ---------- общее ----------


async def test_start_shows_greeting_and_menu(env: Env) -> None:
    replies = await env.say("/start")
    assert "ассистент деканата" in replies[0].text
    assert "intent:certificate" in buttons(replies[-1])
    # входящее и ответы записаны в журнал
    roles = [m["role"].value for m in env.dialog().messages]
    assert roles == ["user", "bot", "bot"]
    assert env.dialog().messages[1]["intent"] == "greeting"
    assert env.dialog().messages[1]["latency_ms"] is not None


async def test_rate_limit(env: Env) -> None:
    for _ in range(20):
        assert not (await env.say("меню"))[0].text.startswith("Слишком много")
    replies = await env.say("меню")
    assert replies[0].text.startswith("Слишком много сообщений")


# ---------- справка (Ф-02) ----------


async def test_certificate_requires_login(env: Env) -> None:
    replies = await env.say(button="intent:certificate")
    assert "войдите" in replies[0].text
    assert replies[0].links and "/auth/link/" in replies[0].links[0].url


async def test_certificate_asks_consent_then_resumes(env: Env) -> None:
    await env.login(consent=False)
    replies = await env.say(button="intent:certificate")
    assert "согласие" in replies[0].text
    replies = await env.say(button="step:consent:yes")
    assert replies[0].text.startswith("Спасибо, согласие")
    assert replies[-1].text == "Какая справка нужна?"


async def test_certificate_declined_consent(env: Env) -> None:
    await env.login(consent=False)
    await env.say(button="intent:certificate")
    replies = await env.say(button="step:consent:no")
    assert "недоступны" in replies[0].text
    acc = await env.accounts.get_or_create(Channel.TELEGRAM, USER)
    assert not acc.pdn_consent


async def test_certificate_full_flow_with_back_and_validation(env: Env) -> None:
    await env.login()
    await env.say(button="intent:certificate")
    await env.say(button="step:kind:study")
    replies = await env.say("10")
    assert replies[0].text.startswith("Укажите число от 1 до 5")
    replies = await env.say(button="nav:back")
    assert replies[0].text == "Какая справка нужна?"
    await env.say(button="step:kind:study_sfr")
    replies = await env.say("2")
    assert "экземпляров: 2" in replies[0].text
    replies = await env.say(button="step:confirm:yes")
    assert "принята" in replies[0].text
    (order,) = env.erp._orders.values()
    assert order.copies == 2 and order.kind.value == "study_sfr"

    # статус по запросу; готовая справка — ссылкой на ЛК
    env.erp.set_order_status(order.id, CertificateStatus.READY)
    replies = await env.say("где моя справка?")
    assert "готова" in replies[0].text
    assert replies[0].links[0].url.endswith(f"/certificates/{order.id}")


async def test_certificate_cancel(env: Env) -> None:
    await env.login()
    await env.say(button="intent:certificate")
    replies = await env.say(button="nav:cancel")
    assert replies[0].text == "Действие отменено."
    assert "intent:certificate" in buttons(replies[-1])
    assert not env.erp._orders


async def test_erp_down_queues_request_and_retries(env: Env) -> None:
    await env.login()
    env.erp.down = True
    await env.say(button="intent:certificate")
    await env.say(button="step:kind:study")
    await env.say(button="step:copies:1")
    replies = await env.say(button="step:confirm:yes")
    assert "недоступна" in replies[0].text
    assert await env.c.services.erp_queue.size() == 1

    assert await flush_erp_queue(env.c.services) == 0  # всё ещё лежит
    assert await env.c.services.erp_queue.size() == 1

    env.erp.down = False
    assert await flush_erp_queue(env.c.services) == 1
    assert await env.c.services.erp_queue.size() == 0
    assert len(env.erp._orders) == 1
    assert "заявка №" in env.sent.items[-1][1].text


async def test_order_status_notification(env: Env) -> None:
    await env.login()
    await env.say(button="intent:certificate")
    await env.say(button="step:kind:study")
    await env.say(button="step:copies:1")
    await env.say(button="step:confirm:yes")
    (order,) = env.erp._orders.values()

    assert await check_order_statuses(env.c.services) == 0
    env.erp.set_order_status(order.id, CertificateStatus.READY)
    assert await check_order_statuses(env.c.services) == 1
    recipient, msg = env.sent.items[-1]
    assert recipient == Recipient(Channel.TELEGRAM, USER)
    assert "готова" in msg.text and msg.links
    assert await check_order_statuses(env.c.services) == 0  # повторно не шлём


# ---------- расписание (Ф-03) ----------


async def test_schedule_without_login_asks_group_and_caches(env: Env) -> None:
    await env.say("расписание")
    replies = await env.say(button="step:period:today")
    assert "номер группы" in replies[0].text
    replies = await env.say("пи-21")
    assert "Сегодня — группа ПИ-21" in replies[0].text
    assert "Пн, 09.11" in replies[0].text
    assert env.schedule.calls == 1

    await env.say(button="intent:schedule")
    await env.say(button="step:period:today")
    await env.say("ПИ-21")
    assert env.schedule.calls == 1  # из кэша


async def test_schedule_uses_linked_group(env: Env) -> None:
    await env.login()
    profile = await env.erp.get_student("S000001")
    await env.say(button="intent:schedule")
    replies = await env.say(button="step:period:week")
    assert f"группа {profile.group_code}" in replies[0].text


async def test_schedule_followup_asks_for_another_group_and_keeps_period(env: Env) -> None:
    await env.login()
    replies = await env.say("Какое завтра расписание у меня?")
    assert "Завтра — группа" in replies[0].text

    replies = await env.say("а другая группа?")
    assert "номер группы" in replies[0].text
    replies = await env.say("ИВТ-12")
    assert "Завтра — группа ИВТ-12" in replies[0].text


async def test_schedule_accepts_period_typed_without_button(env: Env) -> None:
    await env.say("расписание")
    replies = await env.say("Завтра")
    assert "номер группы" in replies[0].text
    replies = await env.say("ПИ-21")
    assert "Завтра — группа ПИ-21" in replies[0].text


@pytest.mark.parametrize("previous_message", [None, "/schedule", "спасибо"])
async def test_schedule_uses_date_and_explicit_osu_group_from_one_message(
    env: Env, previous_message: str | None
) -> None:
    await env.login()
    if previous_message:
        await env.say(previous_message)
    [reply] = await env.say("Какое завтра расписание у группы 26БИ(б)ИСБА?")
    assert "Завтра — группа 26БИ(б)ИСБА" in reply.text
    assert not reply.buttons
    assert env.schedule.calls == 1


# ---------- база знаний и оператор (Ф-04, Ф-07) ----------


@pytest.mark.parametrize(
    ("question", "source"),
    [
        ("Сколько я могу досдавать хвост?", "/doc/2433"),
        ("Как сдать хвост?", "/doc/2433"),
        ("Число попыток чтобы сдать хвост", "/doc/2433"),
        ("Как погасить академическую задолженность?", "/doc/2433"),
        ("Куда идти, чтобы получить аттестационный лист для пересдачи?", "/doc/2433"),
        ("Сколько пересдач можно сделать по одному предмету?", "/doc/2433"),
        ("Какие справки нужны для поступления в ВУЦ?", "/doc/5310"),
        ("Как попасть на военку?", "/doc/5310"),
        ("Какие доки нужны на военную кафедру?", "/doc/5310"),
        ("Как поступить в ОГУ?", "/doc/72"),
        ("Какие доки нужны для поступления?", "/doc/72"),
        ("Куда подать доки в ОГУ?", "/doc/72"),
    ],
)
async def test_university_questions_offer_source_before_handoff(
    env: Env, question: str, source: str
) -> None:
    for _ in range(2):
        [answer] = await env.say(question)
        assert answer.links[0].url.endswith(source)
        assert "intent:operator" in buttons(answer)
    assert not env.helpdesk.tickets


async def test_two_refusals_hand_off_and_bot_goes_silent(env: Env) -> None:
    replies = await env.say("сколько длится академический отпуск")
    assert "Не нашёл ответа" in replies[0].text
    replies = await env.say("а можно ли его продлить")
    assert "Передал ваш вопрос" in replies[0].text
    (ticket,) = env.helpdesk.tickets.values()
    assert "академический отпуск" in ticket["summary"]
    assert env.dialog().handoffs[0][0] is HandoffReason.REPEATED_FAILURE
    assert env.dialog().status is DialogStatus.HANDED_OFF

    assert await env.say("алло?") == []  # бот молчит, сообщение в журнале
    assert env.dialog().messages[-1]["text"] == "алло?"

    await env.c.orchestrator.release(Recipient(Channel.TELEGRAM, USER))
    assert "Оцените" in env.sent.items[-1][1].text


async def test_low_confidence_hands_off(env: Env) -> None:
    env.kb.answer_value = Answer("Ответ", 0.4, [{"document": "Положение", "section": "4.2"}])
    replies = await env.say("как перевестись на бюджет")
    assert "Передал" in replies[0].text
    assert env.dialog().handoffs[0][0] is HandoffReason.LOW_CONFIDENCE


async def test_confident_answer_with_sources(env: Env) -> None:
    src = [{"document": "Положение о практике", "edition": "2025", "section": "п. 3.1"}]
    env.kb.answer_value = Answer("Практика длится 4 недели (п. 3.1).", 0.9, src)
    replies = await env.say("сколько длится практика")
    assert replies[0].text.startswith("Практика")
    assert env.dialog().messages[-1]["sources"] == src


async def test_kb_unavailable_degrades(env: Env) -> None:
    env.kb.down = True
    replies = await env.say("сколько длится практика")
    assert "временно недоступен" in replies[0].text
    assert "intent:schedule" in buttons(replies[0])


async def test_operator_phrase_interrupts_scenario(env: Env) -> None:
    await env.say(button="intent:schedule")
    replies = await env.say("позовите оператора")
    assert "Передал" in replies[0].text
    assert env.dialog().handoffs[0][0] is HandoffReason.USER_REQUEST


# ---------- CSAT (Ф-06) ----------


async def test_csat_low_score_with_comment_closes_dialog(env: Env) -> None:
    await env.say("/start")
    replies = await env.say("спасибо")
    assert "Оцените" in replies[0].text
    replies = await env.say(button="step:score:2")
    assert "Что пошло не так" in replies[0].text
    await env.say("долго отвечал")
    d = env.dialog()
    assert (d.score, d.comment, d.status) == (2, "долго отвечал", DialogStatus.CLOSED)

    await env.say("/start")  # новый диалог
    assert len(env.journal.dialogs) == 2


async def test_csat_high_score(env: Env) -> None:
    await env.say("спасибо")
    replies = await env.say(button="step:score:5")
    assert replies[0].text.startswith("Спасибо за оценку")
    assert env.dialog().comment is None


# ---------- привязка (Ф-01) ----------


async def test_link_token_is_one_time(env: Env) -> None:
    links = env.c.services.links
    token = await links.issue("acc", Recipient(Channel.TELEGRAM, USER))
    assert await links.peek(token) is not None
    assert (await links.consume(token)).account_id == "acc"
    assert await links.consume(token) is None


async def test_unlink(env: Env) -> None:
    await env.login()
    replies = await env.say("/unlink")
    assert "отвязан" in replies[0].text
    acc = await env.accounts.get_or_create(Channel.TELEGRAM, USER)
    assert not acc.authenticated


# ---------- классификатор (Ф-05) ----------


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("Хочу заказать справку об обучении", Intent.CERTIFICATE),
        ("готова ли моя справка", Intent.CERTIFICATE_STATUS),
        ("Какие пары завтра?", Intent.SCHEDULE),
        ("когда пересдача по физике", Intent.SCHEDULE),
        ("соедините с сотрудником", Intent.OPERATOR),
        ("Здравствуйте!", Intent.GREETING),
        ("спасибо, всё понятно", Intent.THANKS),
        ("как оформить академический отпуск", Intent.QUESTION),
        ("/schedule@dekanat_bot", Intent.SCHEDULE),
        ("когда экзамен по матанализу", Intent.SCHEDULE),
        ("где будет пересдача завтра", Intent.SCHEDULE),
        ("справка", Intent.CERTIFICATE),
        ("нужна справка в военкомат", Intent.CERTIFICATE),
        # Тема сценария, но вопрос о правилах — в базу знаний
        ("Сколько раз можно пересдавать экзамен?", Intent.QUESTION),
        ("Кто принимает вторую пересдачу?", Intent.QUESTION),
        ("Я заболел и пропустил экзамен, что делать?", Intent.QUESTION),
        ("Можно ли пересдать экзамен, чтобы повысить оценку?", Intent.QUESTION),
        ("Что будет, если не сдать зачёт вовремя?", Intent.QUESTION),
        ("Сколько делается справка в военкомат?", Intent.QUESTION),
        ("в какой срок нужно закрыть пересдачи", Intent.QUESTION),
    ],
)
async def test_rules(text: str, intent: Intent) -> None:
    assert (await IntentClassifier().classify(text)).intent is intent


class FakeLlm:
    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply

    async def complete(self, messages, temperature=0.1, system=None) -> str:
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


async def test_llm_classification() -> None:
    clf = IntentClassifier(FakeLlm('```json\n{"intent": "schedule", "confidence": 0.8}\n```'))
    res = await clf.classify("во сколько начинается первая лента")
    assert (res.intent, res.confidence, res.source) == (Intent.SCHEDULE, 0.8, "llm")


@pytest.mark.parametrize("reply", ["не json", '{"intent": "unlink"}', ConnectionError()])
async def test_llm_bad_answers_fall_back_to_question(reply) -> None:
    res = await IntentClassifier(FakeLlm(reply)).classify("что-то непонятное")
    assert (res.intent, res.source) == (Intent.QUESTION, "default")
