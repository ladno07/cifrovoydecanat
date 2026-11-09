"""Единая модель входящих и исходящих сообщений для всех каналов."""

from dataclasses import dataclass, field

from app.db.models import Channel


@dataclass(frozen=True, slots=True)
class Button:
    text: str
    # Данные нажатия: команда вида "intent:certificate" или "step:copies:2"
    data: str


@dataclass(frozen=True, slots=True)
class Link:
    title: str
    url: str


@dataclass(frozen=True, slots=True)
class Incoming:
    channel: Channel
    user_id: str  # идентификатор пользователя в канале
    text: str = ""
    # Нажатие кнопки (callback_data); если есть — текст игнорируется
    button: str | None = None


@dataclass(slots=True)
class Outgoing:
    text: str
    # Ряды кнопок
    buttons: list[list[Button]] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)
