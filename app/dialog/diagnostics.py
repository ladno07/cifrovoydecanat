"""Stages emitted by the current request when a local observer is attached."""

from collections.abc import Awaitable, Callable
from contextvars import ContextVar

Observer = Callable[[str, str], Awaitable[None]]
request_observer: ContextVar[Observer | None] = ContextVar("request_observer", default=None)


async def report_stage(stage: str, detail: str = "") -> None:
    if observer := request_observer.get():
        await observer(stage, detail)
