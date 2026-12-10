"""Сценарии: справка (Ф-02), расписание (Ф-03), согласие на ПДн, CSAT (Ф-06)."""

import logging
import re
from datetime import date, timedelta

from app.dialog import texts
from app.dialog.fsm import Ctx, Scenario, Step, Transition, nav_row, step_button
from app.dialog.messages import Button, Link, Outgoing
from app.dialog.services import PendingCertificate
from app.integrations.base import (
    CertificateKind,
    CertificateOrder,
    CertificateStatus,
    IntegrationUnavailableError,
    Lesson,
    LessonKind,
)

log = logging.getLogger(__name__)

DONE_BUTTONS = [[Button("Вопрос решён", "intent:thanks"), Button("Главное меню", "intent:menu")]]

KIND_TITLES = {
    CertificateKind.STUDY: "Справка об обучении",
    CertificateKind.STUDY_FOR_PENSION_FUND: "Справка об обучении для СФР",
}
STATUS_TITLES = {
    CertificateStatus.ACCEPTED: "принята",
    CertificateStatus.IN_PROGRESS: "в работе",
    CertificateStatus.READY: "готова",
    CertificateStatus.ISSUED: "выдана",
}
MAX_COPIES = 5


# ---------- Справка об обучении ----------


async def _kind_prompt(ctx: Ctx) -> Outgoing:
    return Outgoing(
        "Какая справка нужна?",
        [[step_button("kind", k.value, t)] for k, t in KIND_TITLES.items()] + [nav_row(False)],
    )


async def _kind_handle(ctx: Ctx) -> Transition:
    try:
        ctx.state.data["kind"] = CertificateKind(ctx.answer).value
    except ValueError:
        return Transition(error="Выберите вид справки кнопкой.")
    return Transition(next="copies")


async def _copies_prompt(ctx: Ctx) -> Outgoing:
    row = [step_button("copies", str(n), str(n)) for n in range(1, MAX_COPIES + 1)]
    return Outgoing("Сколько экземпляров?", [row, nav_row()])


async def _copies_handle(ctx: Ctx) -> Transition:
    value = ctx.answer
    if not value.isdigit() or not 1 <= int(value) <= MAX_COPIES:
        return Transition(error=f"Укажите число от 1 до {MAX_COPIES}.")
    ctx.state.data["copies"] = int(value)
    return Transition(next="confirm")


async def _confirm_prompt(ctx: Ctx) -> Outgoing:
    kind = CertificateKind(ctx.state.data["kind"])
    return Outgoing(
        f"Проверьте заявку:\n• {KIND_TITLES[kind]}\n• экземпляров: {ctx.state.data['copies']}\n\n"
        "Отправить в деканат?",
        [[step_button("confirm", "yes", "Отправить")], nav_row()],
    )


async def _confirm_handle(ctx: Ctx) -> Transition:
    if ctx.answer != "yes":
        return Transition(error="Нажмите «Отправить», «Назад» или «Отмена».")
    sv, acc = ctx.services, ctx.account
    assert acc.student_external_id is not None  # personal=True гарантирует привязку
    kind = CertificateKind(ctx.state.data["kind"])
    copies = int(ctx.state.data["copies"])
    rcpt = ctx.recipient
    try:
        order = await sv.erp.create_certificate_order(acc.student_external_id, kind, copies)
    except IntegrationUnavailableError:
        await sv.erp_queue.push(
            PendingCertificate(rcpt, acc.account_id, acc.student_external_id, kind, copies)
        )
        return Transition(finish=True, replies=[Outgoing(texts.ERP_UNAVAILABLE, DONE_BUTTONS)])
    await sv.orders.add(acc.account_id, rcpt, order)
    return Transition(
        finish=True,
        replies=[
            Outgoing(
                f"Заявка № {order.id} принята. Сообщу, когда справка будет готова. "
                "Статус можно узнать в меню «Статус справки».",
                DONE_BUTTONS,
            )
        ],
    )


CERTIFICATE = Scenario(
    name="certificate",
    first="kind",
    personal=True,
    steps={
        "kind": Step(_kind_prompt, _kind_handle),
        "copies": Step(_copies_prompt, _copies_handle),
        "confirm": Step(_confirm_prompt, _confirm_handle),
    },
)


def order_message(order: CertificateOrder, lk_base_url: str) -> Outgoing:
    """Готовая справка — ссылкой на личный кабинет, не файлом в мессенджер (ТЗ п. 4.8.3)."""
    text = (
        f"{KIND_TITLES[order.kind]}, заявка № {order.id} от {order.created_at:%d.%m.%Y}: "
        f"{STATUS_TITLES[order.status]}."
    )
    links = []
    if order.status is CertificateStatus.READY:
        text += " Скачать можно в личном кабинете, оригинал — в деканате."
        links.append(Link("Открыть в личном кабинете", f"{lk_base_url}/certificates/{order.id}"))
    return Outgoing(text, links=links)


# ---------- Расписание ----------

PERIODS = {
    "today": "Сегодня",
    "tomorrow": "Завтра",
    "week": "Неделя",
    "exams": "Экзамены и зачёты",
    "retakes": "Пересдачи",
}
_PERIOD_WORDS = {
    "retakes": re.compile(r"\bпересдач\w*\b"),
    "exams": re.compile(r"\b(?:экзамен|зач[её]т)\w*\b"),
    "today": re.compile(r"\bсегодня\b"),
    "tomorrow": re.compile(r"\bзавтра\b"),
    "week": re.compile(r"\bнедел\w*\b"),
}
_GROUP_CODE = re.compile(
    r"(?<![\w-])(?:"
    r"\d{2,4}[а-яёa-z][а-яёa-z0-9]*(?:\([а-яёa-z0-9]+\)[а-яёa-z0-9]*|[-–—][а-яёa-z0-9]+)*"
    r"|[а-яёa-z]{2,}[-–—]\d{2,}[а-яёa-z0-9]*"
    r")(?![\w(-])",
    re.IGNORECASE,
)


def schedule_period(text: str) -> str | None:
    value = text.strip().lower()
    if value in PERIODS:
        return value
    matches = (period for period, pattern in _PERIOD_WORDS.items() if pattern.search(value))
    return next(matches, None)


def schedule_group(text: str) -> str | None:
    match = _GROUP_CODE.search(text)
    if match is None or len(match[0]) > 32:
        return None
    return match[0].translate(str.maketrans("–—", "--"))


EXAM_KINDS = {LessonKind.EXAM, LessonKind.CREDIT}
EXAM_HORIZON_DAYS = 60
WEEKDAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
KIND_SHORT = {
    LessonKind.LECTURE: "лекция",
    LessonKind.PRACTICE: "практика",
    LessonKind.LAB: "лаб.",
    LessonKind.EXAM: "экзамен",
    LessonKind.CREDIT: "зачёт",
    LessonKind.RETAKE: "пересдача",
}


async def _period_prompt(ctx: Ctx) -> Outgoing:
    rows = [[step_button("period", k, t) for k, t in list(PERIODS.items())[:3]]]
    rows.append([step_button("period", k, t) for k, t in list(PERIODS.items())[3:]])
    return Outgoing("Какое расписание показать?", [*rows, nav_row(False)])


async def _period_handle(ctx: Ctx) -> Transition:
    period = schedule_period(ctx.answer)
    if period is None:
        return Transition(error="Выберите период или напишите, например, «завтра».")
    ctx.state.data["period"] = period
    if group := ctx.state.data.get("requested_group"):
        return Transition(finish=True, replies=[await _render_schedule(ctx, str(group))])
    if ctx.state.data.get("change_group"):
        return Transition(next="group")
    group = ctx.account.group_code or ctx.state.data.get("group")
    if not group:
        return Transition(next="group")
    return Transition(finish=True, replies=[await _render_schedule(ctx, str(group))])


async def _group_prompt(ctx: Ctx) -> Outgoing:
    return Outgoing(
        "Напишите номер группы, например ПИ-21. "
        "Чтобы бот запомнил группу, войдите через учётную запись вуза (/login).",
        [nav_row()],
    )


async def _group_handle(ctx: Ctx) -> Transition:
    group = ctx.answer.upper().replace(" ", "")
    if not 2 <= len(group) <= 32 or not any(ch.isdigit() for ch in group):
        return Transition(error="Не похоже на номер группы.")
    ctx.state.data["group"] = group
    return Transition(finish=True, replies=[await _render_schedule(ctx, group)])


async def _render_schedule(ctx: Ctx, group: str) -> Outgoing:
    period = str(ctx.state.data["period"])
    ctx.state.last_schedule_period = period
    buttons = [] if ctx.state.data.get("requested_group") else DONE_BUTTONS
    today = ctx.today
    if period == "today":
        start, end = today, today
    elif period == "tomorrow":
        start = end = today + timedelta(days=1)
    elif period == "week":
        start, end = today, today + timedelta(days=6)
    else:
        start, end = today, today + timedelta(days=EXAM_HORIZON_DAYS)
    try:
        lessons = await ctx.services.schedule.get_group_schedule(group, start, end)
    except IntegrationUnavailableError:
        return Outgoing("Система расписания сейчас недоступна, попробуйте позже.", buttons)
    if period == "exams":
        lessons = [x for x in lessons if x.kind in EXAM_KINDS]
    elif period == "retakes":
        lessons = [x for x in lessons if x.kind is LessonKind.RETAKE]
    title = f"{PERIODS[period]} — группа {group}"
    if not lessons:
        return Outgoing(f"{title}: занятий не найдено.", buttons)
    urls = dict.fromkeys(lesson.source_url for lesson in lessons if lesson.source_url)
    links = [Link("Расписание на сайте ОГУ", url) for url in urls]
    return Outgoing(f"{title}\n\n{format_lessons(lessons)}", buttons, links)


def format_lessons(lessons: list[Lesson]) -> str:
    """Текстовое расписание, одинаковое для Telegram и виджета."""
    lines: list[str] = []
    current: date | None = None
    for les in lessons:
        if les.day != current:
            if current is not None:
                lines.append("")
            lines.append(f"{WEEKDAYS[les.day.weekday()]}, {les.day:%d.%m}")
            current = les.day
        time_range = f"{les.start:%H:%M}"
        if les.start != les.end:
            time_range += f"–{les.end:%H:%M}"
        details = [f"{time_range} {les.subject} ({KIND_SHORT[les.kind]})"]
        if les.room:
            details.append(f"ауд. {les.room}")
        if les.teacher:
            details.append(les.teacher)
        lines.append(", ".join(details))
    return "\n".join(lines)


SCHEDULE = Scenario(
    name="schedule",
    first="period",
    steps={
        "period": Step(_period_prompt, _period_handle),
        "group": Step(_group_prompt, _group_handle),
    },
)


# ---------- Согласие на обработку ПДн ----------


async def _consent_prompt(ctx: Ctx) -> Outgoing:
    return Outgoing(
        texts.PDN_CONSENT,
        [[step_button("consent", "yes", "Согласен"), step_button("consent", "no", "Не согласен")]],
    )


async def _consent_handle(ctx: Ctx) -> Transition:
    if ctx.answer == "yes":
        await ctx.services.accounts.set_consent(ctx.account.account_id)
        resume = ctx.state.data.get("resume")
        return Transition(
            finish=True,
            replies=[Outgoing(texts.PDN_ACCEPTED)],
            then=str(resume) if resume else None,
        )
    if ctx.answer == "no":
        return Transition(finish=True, replies=[Outgoing(texts.PDN_DECLINED)])
    return Transition(error="Нажмите одну из кнопок.")


CONSENT = Scenario(
    name="consent", first="consent", steps={"consent": Step(_consent_prompt, _consent_handle)}
)


# ---------- CSAT ----------


async def _score_prompt(ctx: Ctx) -> Outgoing:
    return Outgoing(texts.CSAT_ASK, [[step_button("score", str(n), str(n)) for n in range(1, 6)]])


async def _score_handle(ctx: Ctx) -> Transition:
    if ctx.answer not in {"1", "2", "3", "4", "5"}:
        return Transition(error="Выберите оценку от 1 до 5.")
    score = int(ctx.answer)
    ctx.state.data["score"] = score
    if ctx.state.dialog_id:
        await ctx.services.journal.feedback(ctx.state.dialog_id, score)
    if score <= 2:
        return Transition(next="comment")
    return Transition(finish=True, replies=[Outgoing(texts.CSAT_THANKS)])


async def _comment_prompt(ctx: Ctx) -> Outgoing:
    return Outgoing(texts.CSAT_COMMENT, [[step_button("comment", "skip", "Пропустить")]])


async def _comment_handle(ctx: Ctx) -> Transition:
    if ctx.button is None and ctx.text.strip() and ctx.state.dialog_id:
        await ctx.services.journal.feedback(
            ctx.state.dialog_id, int(ctx.state.data["score"]), ctx.text.strip()[:2000]
        )
    return Transition(finish=True, replies=[Outgoing(texts.CSAT_THANKS)])


CSAT = Scenario(
    name="csat",
    first="score",
    steps={
        "score": Step(_score_prompt, _score_handle),
        "comment": Step(_comment_prompt, _comment_handle),
    },
)

ALL = {sc.name: sc for sc in (CERTIFICATE, SCHEDULE, CONSENT, CSAT)}
