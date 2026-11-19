"""Глоссарий: разговорные слова студентов → термины регламентов.

Реранкер и полнотекстовый поиск плохо связывают «хвосты» с «академической задолженностью».
Перед поиском к вопросу дописываются официальные термины; LLM видит исходный вопрос.
Формат файла — см. `glossary.txt` (его может вести сотрудник без программирования).
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_PATH = Path(__file__).with_name("glossary.txt")


@dataclass(frozen=True)
class _Rule:
    pattern: re.Pattern[str]
    terms: tuple[str, ...]


def _compile(word: str) -> re.Pattern[str]:
    word = word.strip().lower()
    stem, star = (word[:-1], True) if word.endswith("*") else (word, False)
    body = r"\s+".join(re.escape(p) for p in stem.split())
    return re.compile(rf"(?<!\w){body}{r'\w*' if star else ''}(?!\w)")


class Glossary:
    def __init__(self, rules: list[_Rule]) -> None:
        self._rules = rules

    @classmethod
    def parse(cls, text: str) -> "Glossary":
        rules = []
        for n, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            left, sep, right = line.partition("=")
            terms = tuple(t.strip() for t in right.split(",") if t.strip())
            words = [w for w in left.split(",") if w.strip().rstrip("*")]
            if not sep or not terms or not words:
                log.warning("glossary line %d skipped: %r", n, line)
                continue
            rules += [_Rule(_compile(w), terms) for w in words]
        return cls(rules)

    @classmethod
    def load(cls, path: Path | str | None = None) -> "Glossary":
        p = Path(path) if path else DEFAULT_PATH
        return cls.parse(p.read_text(encoding="utf-8"))

    def terms(self, question: str) -> list[str]:
        q = question.lower().replace("ё", "е")
        found: list[str] = []
        for r in self._rules:
            if r.pattern.search(q) or r.pattern.search(question.lower()):
                found += [t for t in r.terms if t not in found]
        return found

    def expand(self, question: str) -> str:
        """Вопрос + термины, которых в нём ещё нет: «… (академическая задолженность)»."""
        low = question.lower()
        extra = [t for t in self.terms(question) if t.lower() not in low]
        return f"{question} ({', '.join(extra)})" if extra else question
