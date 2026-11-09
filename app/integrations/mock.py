"""Моки внешних систем на синтетических данных (ТЗ п. 8.2: 500 профилей).

Данные детерминированы (фиксированный seed), чтобы тесты и демо были воспроизводимы.
Никаких реальных ПДн здесь нет и быть не должно.
"""

import random
import uuid
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta

from app.integrations.base import (
    CertificateKind,
    CertificateOrder,
    CertificateStatus,
    Lesson,
    LessonKind,
    StudentProfile,
)

SEED = 20261109
PROFILE_COUNT = 500

_LAST = [
    "Иванов",
    "Смирнов",
    "Кузнецов",
    "Попов",
    "Васильев",
    "Петров",
    "Соколов",
    "Михайлов",
    "Новиков",
    "Фёдоров",
    "Морозов",
    "Волков",
    "Алексеев",
    "Лебедев",
    "Семёнов",
    "Егоров",
]
_FIRST = [
    "Александр",
    "Дмитрий",
    "Максим",
    "Сергей",
    "Андрей",
    "Алексей",
    "Артём",
    "Илья",
    "Кирилл",
    "Михаил",
    "Никита",
    "Матвей",
    "Роман",
    "Егор",
    "Иван",
    "Тимур",
]
_MIDDLE = [
    "Александрович",
    "Дмитриевич",
    "Сергеевич",
    "Андреевич",
    "Алексеевич",
    "Игоревич",
    "Олегович",
    "Викторович",
]
_FACULTIES = {
    "ФИТ": ["ПИ", "ИВТ", "ИБ"],
    "ФЭУ": ["ЭК", "МН"],
    "ФМТ": ["МТ", "ТМ"],
}
_SUBJECTS = [
    "Математический анализ",
    "Программирование",
    "Базы данных",
    "Физика",
    "Иностранный язык",
    "Дискретная математика",
    "Операционные системы",
    "Экономика",
]
_TEACHERS = ["Костин В. Н.", "Щудро И. А.", "Орлова Е. П.", "Захаров М. С.", "Белова Н. А."]
_SLOTS = [
    (time(8, 30), time(10, 0)),
    (time(10, 10), time(11, 40)),
    (time(12, 20), time(13, 50)),
    (time(14, 0), time(15, 30)),
]


def generate_profiles(n: int = PROFILE_COUNT, seed: int = SEED) -> list[StudentProfile]:
    rnd = random.Random(seed)
    profiles = []
    for i in range(1, n + 1):
        faculty = rnd.choice(list(_FACULTIES))
        course = rnd.randint(1, 4)
        group = f"{rnd.choice(_FACULTIES[faculty])}-{course}{rnd.randint(1, 3)}"
        profiles.append(
            StudentProfile(
                external_id=f"S{i:06d}",
                full_name=f"{rnd.choice(_LAST)} {rnd.choice(_FIRST)} {rnd.choice(_MIDDLE)}",
                group_code=group,
                faculty=faculty,
                course=course,
                study_form=rnd.choices(["очная", "очно-заочная", "заочная"], [8, 1, 1])[0],
                status=rnd.choices(["обучается", "академический отпуск"], [19, 1])[0],
            )
        )
    return profiles


class MockErpClient:
    def __init__(self, profiles: list[StudentProfile] | None = None) -> None:
        self._students = {p.external_id: p for p in (profiles or generate_profiles())}
        self._orders: dict[str, CertificateOrder] = {}

    async def get_student(self, external_id: str) -> StudentProfile | None:
        return self._students.get(external_id)

    async def create_certificate_order(
        self, external_id: str, kind: CertificateKind, copies: int
    ) -> CertificateOrder:
        if external_id not in self._students:
            raise KeyError(f"студент {external_id} не найден")
        if not 1 <= copies <= 5:
            raise ValueError("количество экземпляров: от 1 до 5")
        order = CertificateOrder(
            id=uuid.uuid4().hex[:12],
            student_external_id=external_id,
            kind=kind,
            copies=copies,
            status=CertificateStatus.ACCEPTED,
            created_at=datetime.now(UTC),
        )
        self._orders[order.id] = order
        return order

    async def get_certificate_order(self, order_id: str) -> CertificateOrder | None:
        return self._orders.get(order_id)

    def set_order_status(self, order_id: str, status: CertificateStatus) -> CertificateOrder:
        """Только для тестов и демо: имитация работы сотрудника деканата."""
        order = self._orders[order_id]
        pdf = f"/files/certificates/{order_id}.pdf" if status is CertificateStatus.READY else None
        updated = replace(order, status=status, pdf_url=pdf or order.pdf_url)
        self._orders[order_id] = updated
        return updated


class MockScheduleProvider:
    """Генерирует расписание группы детерминированно по коду группы и дате."""

    async def get_group_schedule(
        self, group_code: str, date_from: date, date_to: date
    ) -> list[Lesson]:
        lessons: list[Lesson] = []
        day = date_from
        while day <= date_to:
            if day.weekday() < 6:  # пн–сб
                rnd = random.Random(f"{group_code}:{day.isoformat()}")
                for start, end in rnd.sample(_SLOTS, k=rnd.randint(2, 3)):
                    lessons.append(
                        Lesson(
                            day=day,
                            start=start,
                            end=end,
                            subject=rnd.choice(_SUBJECTS),
                            kind=rnd.choice(
                                [LessonKind.LECTURE, LessonKind.PRACTICE, LessonKind.LAB]
                            ),
                            room=f"{rnd.randint(1, 5)}-{rnd.randint(100, 429)}",
                            teacher=rnd.choice(_TEACHERS),
                            group_code=group_code,
                        )
                    )
            day += timedelta(days=1)
        return sorted(lessons, key=lambda les: (les.day, les.start))


class MockHelpdeskClient:
    def __init__(self) -> None:
        self.tickets: dict[str, dict[str, str]] = {}

    async def create_ticket(self, dialog_id: str, summary: str, transcript: str) -> str:
        ticket_id = f"HD-{len(self.tickets) + 1:05d}"
        self.tickets[ticket_id] = {
            "dialog_id": dialog_id,
            "summary": summary,
            "transcript": transcript,
        }
        return ticket_id
