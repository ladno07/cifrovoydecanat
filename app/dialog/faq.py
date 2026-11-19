"""FAQ: готовые ответы без LLM (Ф-09). Работают и при недоступной LLM (ТЗ п. 4.2.3).

Сопоставление — по пересечению нормализованных слов (коэффициент Дайса) с вопросом
и его альтернативными формулировками. Грубая «основа» слова — первые 6 букв.
"""

import re
import time
from dataclasses import dataclass, field
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import FaqEntry

_WORD = re.compile(r"[a-zа-я0-9]+")
_STOP = {
    "как", "что", "где", "когда", "какой", "какая", "какие", "каком", "мне", "меня", "можно",
    "нужно", "надо", "для", "это", "или", "если", "при", "про", "под", "над", "без", "так",
    "уже", "ещё", "еще", "все", "всё", "его", "она", "они", "вас", "нас", "мой", "моя", "мои",
    "свой", "быть", "есть", "будет", "the", "and", "чтобы", "ли", "бы", "же", "по", "на", "в",
}  # fmt: skip


def tokens(text: str) -> frozenset[str]:
    norm = text.lower().replace("ё", "е")
    return frozenset(w[:6] for w in _WORD.findall(norm) if len(w) >= 3 and w not in _STOP)


def similarity(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


@dataclass(frozen=True, slots=True)
class FaqItem:
    id: str
    question: str
    answer: str
    alt_questions: tuple[str, ...] = ()
    keys: tuple[frozenset[str], ...] = field(default=(), compare=False)

    @classmethod
    def make(cls, id: str, question: str, answer: str, alt: list[str] | tuple = ()) -> "FaqItem":
        keys = tuple(tokens(q) for q in (question, *alt))
        return cls(id, question, answer, tuple(alt), keys)


@dataclass(frozen=True, slots=True)
class FaqHit:
    item: FaqItem
    score: float


def best_match(items: list[FaqItem], question: str, min_score: float) -> FaqHit | None:
    q = tokens(question)
    best: FaqHit | None = None
    for item in items:
        score = max((similarity(q, k) for k in item.keys), default=0.0)
        if score >= min_score and (best is None or score > best.score):
            best = FaqHit(item, score)
    return best


class FaqProvider(Protocol):
    async def match(self, question: str) -> FaqHit | None: ...


class MemoryFaq:
    def __init__(self, items: list[FaqItem] | None = None, min_score: float = 0.6) -> None:
        self.items = items or []
        self._min = min_score

    async def match(self, question: str) -> FaqHit | None:
        return best_match(self.items, question, self._min)


class DbFaq:
    """Активные записи FAQ из БД с кэшем в памяти процесса.

    Админка сбрасывает кэш своего процесса сразу, остальные процессы — через `ttl_s`.
    """

    def __init__(
        self, sessionmaker: async_sessionmaker[AsyncSession], min_score: float, ttl_s: float = 60
    ) -> None:
        self._sm = sessionmaker
        self._min = min_score
        self._ttl = ttl_s
        self._items: list[FaqItem] = []
        self._loaded_at = float("-inf")

    def invalidate(self) -> None:
        self._loaded_at = float("-inf")

    async def _load(self) -> list[FaqItem]:
        if time.monotonic() - self._loaded_at > self._ttl:
            async with self._sm() as s:
                rows = (await s.scalars(select(FaqEntry).where(FaqEntry.is_active))).all()
            self._items = [
                FaqItem.make(str(r.id), r.question, r.answer, r.alt_questions or []) for r in rows
            ]
            self._loaded_at = time.monotonic()
        return self._items

    async def match(self, question: str) -> FaqHit | None:
        return best_match(await self._load(), question, self._min)
