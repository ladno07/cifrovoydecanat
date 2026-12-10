from functools import lru_cache

from app.core.config import get_settings
from app.integrations.base import ErpClient, HelpdeskClient, ScheduleProvider
from app.integrations.mock import MockErpClient, MockHelpdeskClient, MockScheduleProvider
from app.integrations.osu_schedule import OsuScheduleProvider


@lru_cache
def get_erp() -> ErpClient:
    if get_settings().erp_backend == "real":
        raise NotImplementedError("Клиент 1С (OData) ещё не реализован: ждём доступы от вуза")
    return MockErpClient()


@lru_cache
def get_schedule() -> ScheduleProvider:
    backend = get_settings().schedule_backend
    if backend == "osu":
        return OsuScheduleProvider()
    if backend == "real":
        raise NotImplementedError("Клиент системы расписания ещё не реализован")
    return MockScheduleProvider()


@lru_cache
def get_helpdesk() -> HelpdeskClient:
    if get_settings().helpdesk_backend == "real":
        raise NotImplementedError("Клиент helpdesk ещё не реализован")
    return MockHelpdeskClient()
