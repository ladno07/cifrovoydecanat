"""Оркестратор диалога: канал → контекст → интент → сценарий / база знаний / оператор."""

import logging
import re
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import date

from app.db.models import HandoffReason, MessageRole
from app.dialog import texts
from app.dialog.diagnostics import report_stage
from app.dialog.events import OPERATOR_TOPIC
from app.dialog.fsm import Ctx, FsmEngine, StepOutcome
from app.dialog.intents import Classification, Intent, IntentClassifier, information_topic
from app.dialog.messages import Button, Incoming, Link, Outgoing
from app.dialog.scenarios import ALL as SCENARIOS
from app.dialog.scenarios import order_message, schedule_group, schedule_period
from app.dialog.services import (
    DeltaSink,
    KnowledgeBaseUnavailableError,
    Recipient,
    Services,
)
from app.dialog.state import DialogState, RateLimiter, StateStore

log = logging.getLogger(__name__)

MAIN_MENU = [
    [
        Button("Заказать справку", "intent:certificate"),
        Button("Статус справки", "intent:certificate_status"),
    ],
    [Button("Расписание", "intent:schedule")],
    [Button("Связаться с сотрудником", "intent:operator")],
]
RESOLVED_BUTTONS = [
    [Button("Вопрос решён", "intent:thanks"), Button("Нужен сотрудник", "intent:operator")]
]
REFUSALS_BEFORE_HANDOFF = 2  # Ф-07: два отказа подряд → оператор
# Интенты, которые прерывают активный сценарий, даже если пользователь набрал их текстом
INTERRUPTING = {Intent.OPERATOR, Intent.CANCEL, Intent.MENU, Intent.GREETING}
_CHANGE_SCHEDULE_GROUP = re.compile(
    r"(?:а\s+)?(?:друг(?:ая\s+группа|ую\s+группу)|для\s+другой\s+группы)[.!?]*",
    re.IGNORECASE,
)
_QUESTION_GUIDES = {
    "attestation": (
        "Уточните, вас интересует число попыток или срок закрытия задолженности?",
        "Положение о промежуточной аттестации",
        "https://www.osu.ru/doc/2433",
    ),
    "admissions": (
        "Уточните год поступления и программу: бакалавриат, специалитет, магистратура или СПО.",
        "Приёмная комиссия ОГУ",
        "https://www.osu.ru/doc/72",
    ),
    "vuc": (
        "Уточните, что вас интересует: сроки набора, документы или этапы отбора?",
        "Правила поступления в ВУЦ",
        "https://www.osu.ru/doc/5310",
    ),
}


class Orchestrator:
    def __init__(
        self,
        services: Services,
        store: StateStore,
        limiter: RateLimiter,
        classifier: IntentClassifier,
        clock: Callable[[], date] = date.today,
    ) -> None:
        self.sv = services
        self.store = store
        self.limiter = limiter
        self.classifier = classifier
        self.fsm = FsmEngine(SCENARIOS)
        self._today = clock

    async def handle(self, msg: Incoming, on_delta: DeltaSink | None = None) -> list[Outgoing]:
        t0 = time.perf_counter()
        if not await self.limiter.allow(msg.channel, msg.user_id, int(time.time() * 1000)):
            await report_stage("rate_limited")
            return [Outgoing(texts.RATE_LIMITED)]

        account = await self.sv.accounts.get_or_create(msg.channel, msg.user_id)
        state = await self.store.load(msg.channel, msg.user_id) or DialogState()
        if state.dialog_id is None:
            state.dialog_id = await self.sv.journal.open_dialog(account.account_id)
        await self.sv.journal.log(state.dialog_id, MessageRole.USER, msg.button or msg.text)

        if state.handed_off:
            await report_stage("operator")
            # Диалог у оператора: сообщение уже в журнале, оператор видит его в панели
            await self.store.save(msg.channel, msg.user_id, state)
            await self.sv.events.publish(
                OPERATOR_TOPIC,
                {
                    "type": "message",
                    "dialog_id": state.dialog_id,
                    "role": MessageRole.USER.value,
                    "text": msg.button or msg.text,
                },
            )
            return []

        ctx = Ctx(
            state=state,
            account=account,
            services=self.sv,
            recipient=Recipient(msg.channel, msg.user_id),
            today=self._today(),
            text=msg.text,
            button=msg.button,
            on_delta=on_delta,
        )
        await report_stage("routing")
        replies, cls, sources = await self._route(ctx)

        latency = int((time.perf_counter() - t0) * 1000)
        for i, out in enumerate(replies):
            await self.sv.journal.log(
                state.dialog_id,
                MessageRole.BOT,
                out.text,
                intent=cls.intent.value if cls else state.scenario,
                confidence=ctx.confidence
                if ctx.confidence is not None
                else (cls.confidence if cls else None),
                latency_ms=latency if i == 0 else None,
                sources=sources if i == len(replies) - 1 else None,
            )
        if state.closed:
            # Диалог завершён оценкой — следующее сообщение откроет новый
            await self.store.drop(msg.channel, msg.user_id)
        else:
            await self.store.save(msg.channel, msg.user_id, state)
        return replies

    async def release(self, recipient: Recipient, dialog_id: str | None = None) -> None:
        """Оператор закрыл обращение: бот снова отвечает и просит оценку (Ф-06)."""
        state = await self.store.load(recipient.channel, recipient.user_id)
        if state is None:
            if dialog_id is None:
                return
            # Состояние истекло — оценку всё равно привязываем к диалогу с оператором
            state = DialogState(dialog_id=dialog_id)
        elif dialog_id is not None and state.dialog_id != dialog_id:
            return  # пользователь уже в другом диалоге — не мешаем ему
        state.handed_off = False
        state.failures = 0
        account = await self.sv.accounts.get_or_create(recipient.channel, recipient.user_id)
        ctx = Ctx(state, account, self.sv, recipient, self._today())
        outcome = await self.fsm.start("csat", ctx)
        await self.store.save(recipient.channel, recipient.user_id, state)
        for out in outcome.replies:
            await self.sv.notifier.send(recipient, out)

    # ---------- маршрутизация ----------

    async def _route(self, ctx: Ctx) -> tuple[list[Outgoing], Classification | None, list | None]:
        st = ctx.state
        if (
            st.scenario
            and not ctx.button
            and schedule_group(ctx.text)
            and (rule := self.classifier.classify_rules(ctx.text))
            and rule.intent is Intent.SCHEDULE
        ):
            st.last_intent, st.failures = rule.intent.value, 0
            return await self._start_schedule(ctx), rule, None
        if not ctx.button and _CHANGE_SCHEDULE_GROUP.fullmatch(ctx.text.strip()):
            cls = Classification(Intent.SCHEDULE, 1.0, "rule")
            st.last_intent, st.failures = cls.intent.value, 0
            return await self._start_schedule(ctx, change_group=True), cls, None
        if st.scenario and not self._is_interrupt(ctx):
            outcome = await self.fsm.feed(ctx)
            return await self._after_step(ctx, outcome), None, None
        cls = await self.classifier.classify(ctx.text, ctx.button)
        # Сценарий, распознанный LLM с низкой уверенностью, обрабатываем как вопрос
        if cls.source == "llm" and cls.confidence < self.sv.confidence_threshold:
            cls = Classification(Intent.QUESTION, cls.confidence, cls.source)
        if st.scenario:
            self.fsm.reset(st)
        st.last_intent = cls.intent.value
        replies, sources = await self._dispatch(ctx, cls)
        return replies, cls, sources

    def _is_interrupt(self, ctx: Ctx) -> bool:
        if ctx.button:
            return ctx.button.startswith("intent:")
        if ctx.text.strip().startswith("/"):
            return True
        rule = self.classifier.classify_rules(ctx.text)
        return rule is not None and rule.intent in INTERRUPTING

    async def _dispatch(self, ctx: Ctx, cls: Classification) -> tuple[list[Outgoing], list | None]:
        st, intent = ctx.state, cls.intent
        if intent is not Intent.QUESTION:
            st.failures = 0
        match intent:
            case Intent.GREETING:
                return [Outgoing(texts.GREETING), self._menu()], None
            case Intent.MENU:
                return [self._menu()], None
            case Intent.CANCEL:
                return [Outgoing(texts.CANCELLED), self._menu()], None
            case Intent.SCHEDULE:
                return await self._start_schedule(ctx), None
            case Intent.CERTIFICATE:
                return await self.start_scenario(ctx, "certificate"), None
            case Intent.CERTIFICATE_STATUS:
                return await self._certificate_status(ctx), None
            case Intent.OPERATOR:
                return await self._handoff(ctx, HandoffReason.USER_REQUEST), None
            case Intent.LOGIN:
                return await self._login(ctx), None
            case Intent.UNLINK:
                return await self._unlink(ctx), None
            case Intent.THANKS:
                return (await self.fsm.start("csat", ctx)).replies, None
            case Intent.QUESTION:
                return await self._question(ctx)
        return [self._menu()], None

    async def _start_schedule(self, ctx: Ctx, *, change_group: bool = False) -> list[Outgoing]:
        period = schedule_period(ctx.text)
        group = schedule_group(ctx.text) if not ctx.button else None
        if change_group:
            period = period or ctx.state.last_schedule_period
        outcome = await self.fsm.start("schedule", ctx)
        if group is not None:
            ctx.state.data["requested_group"] = group
        if change_group:
            ctx.state.data["change_group"] = 1
        if period is None:
            return outcome.replies
        outcome = await self.fsm.feed(replace(ctx, text=period, button=None))
        return await self._after_step(ctx, outcome)

    async def start_scenario(self, ctx: Ctx, name: str) -> list[Outgoing]:
        sc = SCENARIOS[name]
        if sc.personal and not ctx.account.authenticated:
            return await self._login(ctx, prefix=texts.LOGIN_REQUIRED)
        if sc.personal and not ctx.account.pdn_consent:
            outcome = await self.fsm.start("consent", ctx)
            ctx.state.data["resume"] = name
            return outcome.replies
        return (await self.fsm.start(name, ctx)).replies

    async def _after_step(self, ctx: Ctx, outcome: StepOutcome) -> list[Outgoing]:
        replies = list(outcome.replies)
        if outcome.cancelled:
            return [*replies, self._menu()]
        if outcome.finished:
            ctx.state.failures = 0
            if outcome.scenario == "csat":
                await self.sv.journal.close_dialog(ctx.state.dialog_id)  # type: ignore[arg-type]
                ctx.state.closed = True
            if outcome.scenario == "consent" and outcome.then:
                # Согласие только что сохранено — обновляем снимок аккаунта
                ctx.account = replace(ctx.account, pdn_consent=True)
            if outcome.then:
                replies += await self.start_scenario(ctx, outcome.then)
        return replies

    # ---------- действия ----------

    async def _question(self, ctx: Ctx) -> tuple[list[Outgoing], list | None]:
        st = ctx.state
        # FAQ раньше RAG: мгновенно, без LLM и работает при её недоступности
        hit = await self.sv.faq.match(ctx.text)
        if hit is not None:
            await report_stage("faq")
            st.failures = 0
            return [Outgoing(hit.item.answer, RESOLVED_BUTTONS)], [
                {"faq_id": hit.item.id, "score": round(hit.score, 3)}
            ]
        try:
            answer = await self.sv.kb.answer(ctx.text, on_delta=ctx.on_delta)
        except KnowledgeBaseUnavailableError:
            return [Outgoing(texts.KB_UNAVAILABLE, MAIN_MENU)], None
        if (topic := information_topic(ctx.text)) and (
            answer is None or not answer.text or answer.confidence < self.sv.confidence_threshold
        ):
            st.failures = 0
            prompt, title, url = _QUESTION_GUIDES[topic]
            return [
                Outgoing(
                    f"Пока не нашёл точного ответа. {prompt}",
                    [[Button("Связаться с сотрудником", "intent:operator")]],
                    [Link(title, url)],
                )
            ], None
        if answer is None:
            st.failures += 1
            if st.failures >= REFUSALS_BEFORE_HANDOFF:
                return await self._handoff(ctx, HandoffReason.REPEATED_FAILURE), None
            return [
                Outgoing(
                    texts.NOT_FOUND,
                    [[Button("Связаться с сотрудником", "intent:operator")]],
                )
            ], None
        ctx.confidence = answer.confidence
        if answer.confidence < self.sv.confidence_threshold or not answer.text:
            return await self._handoff(ctx, HandoffReason.LOW_CONFIDENCE), answer.sources
        st.failures = 0
        return [Outgoing(answer.text, RESOLVED_BUTTONS)], answer.sources

    async def _handoff(self, ctx: Ctx, reason: HandoffReason) -> list[Outgoing]:
        st = ctx.state
        assert st.dialog_id is not None
        transcript = await self.sv.journal.transcript(st.dialog_id)
        first_question = next((m.text for m in transcript if m.role is MessageRole.USER), "")
        summary = f"[{reason.value}] {first_question[:200]}"
        lines = "\n".join(f"{m.role.value}: {m.text}" for m in transcript)
        try:
            ticket = await self.sv.helpdesk.create_ticket(st.dialog_id, summary, lines)
        except Exception:
            log.exception("helpdesk ticket creation failed")
            return [Outgoing(texts.HANDOFF_FAILED, MAIN_MENU)]
        handoff_id = await self.sv.journal.handoff(st.dialog_id, reason, ticket)
        await self.sv.events.publish(
            OPERATOR_TOPIC,
            {
                "type": "handoff.created",
                "handoff_id": handoff_id,
                "dialog_id": st.dialog_id,
                "reason": reason.value,
            },
        )
        st.handed_off = True
        st.failures = 0
        self.fsm.reset(st)
        return [Outgoing(texts.HANDOFF.format(ticket=ticket))]

    async def _certificate_status(self, ctx: Ctx) -> list[Outgoing]:
        if not ctx.account.authenticated:
            return await self._login(ctx, prefix=texts.LOGIN_REQUIRED)
        ids = await self.sv.orders.account_orders(ctx.account.account_id)
        orders = [o for i in reversed(ids) if (o := await self.sv.erp.get_certificate_order(i))]
        if not orders:
            return [
                Outgoing(
                    "Заказанных справок не найдено.",
                    [[Button("Заказать справку", "intent:certificate")]],
                )
            ]
        return [order_message(o, self.sv.lk_base_url) for o in orders]

    async def _login(self, ctx: Ctx, prefix: str | None = None) -> list[Outgoing]:
        token = await self.sv.links.issue(ctx.account.account_id, ctx.recipient)
        url = f"{self.sv.public_base_url}/auth/link/{token}"
        text = texts.LOGIN_LINK.format(minutes=self.sv.links.ttl_s // 60)
        if prefix:
            text = f"{prefix}\n\n{text}"
        return [Outgoing(text, links=[Link("Войти через учётную запись вуза", url)])]

    async def _unlink(self, ctx: Ctx) -> list[Outgoing]:
        if not ctx.account.authenticated:
            return [Outgoing(texts.NOT_LINKED)]
        await self.sv.accounts.unlink(ctx.account.account_id)
        return [Outgoing(texts.UNLINKED)]

    @staticmethod
    def _menu() -> Outgoing:
        return Outgoing(texts.MENU, MAIN_MENU)
