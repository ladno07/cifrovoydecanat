"""Фоновые задачи: повтор отложенных заявок к 1С и уведомления о статусе справок."""

import asyncio
import logging
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.analytics.resolution import evaluate_resolution, purge_old_dialogs
from app.dialog.messages import Outgoing
from app.dialog.scenarios import KIND_TITLES, order_message
from app.dialog.services import Services
from app.integrations.base import IntegrationUnavailableError

log = logging.getLogger(__name__)


async def flush_erp_queue(sv: Services) -> int:
    """Отправить отложенные заявки. Останавливается на первой недоступности 1С."""
    sent = 0
    while (item := await sv.erp_queue.pop()) is not None:
        try:
            order = await sv.erp.create_certificate_order(
                item.student_external_id, item.kind, item.copies
            )
        except IntegrationUnavailableError:
            await sv.erp_queue.push_front(item)
            break
        except Exception:
            # Заявку, которую 1С отвергла, не повторяем бесконечно
            log.exception("pending certificate rejected by erp")
            await sv.notifier.send(
                item.recipient,
                Outgoing("Не удалось оформить отложенную заявку на справку. Обратитесь в деканат."),
            )
            continue
        await sv.orders.add(item.account_id, item.recipient, order)
        await sv.notifier.send(
            item.recipient,
            Outgoing(
                f"Учётная система снова доступна. {KIND_TITLES[order.kind]}: "
                f"заявка № {order.id} принята."
            ),
        )
        sent += 1
    return sent


async def check_order_statuses(sv: Services) -> int:
    """Уведомить о смене статуса заказанных справок (Ф-02)."""
    changed = 0
    for order_id, (recipient, old_status) in (await sv.orders.watched()).items():
        try:
            order = await sv.erp.get_certificate_order(order_id)
        except IntegrationUnavailableError:
            return changed
        if order is None or order.status is old_status:
            continue
        await sv.orders.update_status(order_id, order.status)
        await sv.notifier.send(recipient, order_message(order, sv.lk_base_url))
        changed += 1
    return changed


async def run_periodic(sv: Services, interval_s: float) -> None:
    while True:
        try:
            await flush_erp_queue(sv)
            await check_order_statuses(sv)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("background worker iteration failed")
        await asyncio.sleep(interval_s)


async def run_maintenance(
    sm: async_sessionmaker[AsyncSession],
    interval_s: float,
    retention_days: int,
    window_h: int,
) -> None:
    """Признак «решён» (Ф-10) и удаление журналов старше срока хранения (ТЗ п. 4.8.1)."""
    while True:
        try:
            now = datetime.now(UTC)
            evaluated = await evaluate_resolution(sm, now, window_h)
            purged = await purge_old_dialogs(sm, now, retention_days)
            if evaluated or purged:
                log.info("maintenance: evaluated %d dialogs, purged %d", evaluated, purged)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("maintenance iteration failed")
        await asyncio.sleep(interval_s)
