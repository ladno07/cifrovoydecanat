import enum
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Protocol


class IntegrationUnavailableError(Exception):
    """Внешняя система недоступна: сценарий ставит заявку в очередь (ТЗ п. 4.2.2)."""


@dataclass(frozen=True, slots=True)
class StudentProfile:
    external_id: str
    full_name: str
    group_code: str
    faculty: str
    course: int
    study_form: str  # очная / очно-заочная / заочная
    status: str  # обучается / академический отпуск / ...


class CertificateKind(enum.StrEnum):
    STUDY = "study"  # справка об обучении
    STUDY_FOR_PENSION_FUND = "study_sfr"  # справка в СФР


class CertificateStatus(enum.StrEnum):
    ACCEPTED = "accepted"
    IN_PROGRESS = "in_progress"
    READY = "ready"
    ISSUED = "issued"


@dataclass(frozen=True, slots=True)
class CertificateOrder:
    id: str
    student_external_id: str
    kind: CertificateKind
    copies: int
    status: CertificateStatus
    created_at: datetime
    pdf_url: str | None = None


class LessonKind(enum.StrEnum):
    LECTURE = "lecture"
    PRACTICE = "practice"
    LAB = "lab"
    EXAM = "exam"
    CREDIT = "credit"
    RETAKE = "retake"


@dataclass(frozen=True, slots=True)
class Lesson:
    day: date
    start: time
    end: time
    subject: str
    kind: LessonKind
    room: str
    teacher: str
    group_code: str
    source_url: str | None = None


class ErpClient(Protocol):
    """«1С:Университет»: профиль студента и справки (Ф-02)."""

    async def get_student(self, external_id: str) -> StudentProfile | None: ...

    async def create_certificate_order(
        self, external_id: str, kind: CertificateKind, copies: int
    ) -> CertificateOrder: ...

    async def get_certificate_order(self, order_id: str) -> CertificateOrder | None: ...


class ScheduleProvider(Protocol):
    """Электронное расписание (Ф-03)."""

    async def get_group_schedule(
        self, group_code: str, date_from: date, date_to: date
    ) -> list[Lesson]: ...


class HelpdeskClient(Protocol):
    """Helpdesk вуза для передачи обращений (Ф-07, Ф-08)."""

    async def create_ticket(self, dialog_id: str, summary: str, transcript: str) -> str: ...
