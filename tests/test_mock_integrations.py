from datetime import date

import pytest

from app.integrations.base import CertificateKind, CertificateStatus
from app.integrations.mock import (
    PROFILE_COUNT,
    MockErpClient,
    MockHelpdeskClient,
    MockScheduleProvider,
    generate_profiles,
)


def test_profiles_are_deterministic_and_unique() -> None:
    a, b = generate_profiles(), generate_profiles()
    assert a == b
    assert len(a) == PROFILE_COUNT
    assert len({p.external_id for p in a}) == PROFILE_COUNT


async def test_certificate_order_lifecycle() -> None:
    erp = MockErpClient()
    student = await erp.get_student("S000001")
    assert student is not None

    order = await erp.create_certificate_order(student.external_id, CertificateKind.STUDY, 2)
    assert order.status is CertificateStatus.ACCEPTED
    assert order.pdf_url is None

    erp.set_order_status(order.id, CertificateStatus.READY)
    ready = await erp.get_certificate_order(order.id)
    assert ready is not None
    assert ready.status is CertificateStatus.READY
    assert ready.pdf_url


async def test_certificate_order_validation() -> None:
    erp = MockErpClient()
    with pytest.raises(KeyError):
        await erp.create_certificate_order("NOPE", CertificateKind.STUDY, 1)
    with pytest.raises(ValueError):
        await erp.create_certificate_order("S000001", CertificateKind.STUDY, 10)


async def test_schedule_is_stable_and_skips_sunday() -> None:
    provider = MockScheduleProvider()
    # 2026-11-09 — понедельник, 2026-11-15 — воскресенье
    week = await provider.get_group_schedule("ПИ-21", date(2026, 11, 9), date(2026, 11, 15))
    again = await provider.get_group_schedule("ПИ-21", date(2026, 11, 9), date(2026, 11, 15))
    assert week == again
    assert week
    assert all(lesson.day.weekday() < 6 for lesson in week)


async def test_helpdesk_ticket() -> None:
    hd = MockHelpdeskClient()
    ticket = await hd.create_ticket("dialog-1", "Вопрос о переводе", "...")
    assert ticket == "HD-00001"
    assert hd.tickets[ticket]["dialog_id"] == "dialog-1"
