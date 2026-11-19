"""Метрики качества RAG по эталонному набору (ТЗ п. 6.1, 8.3).

Определения (см. eval/README.md):
- answer_rate          — доля вопросов с ответом в базе, на которые бот ответил (не отказ,
                         не перевод оператору);
- fact_accuracy        — из отвеченных вопросов с ответом: ответ верен по оценке судьи;
- citation_accuracy    — из отвеченных вопросов с ответом: хотя бы одна ссылка совпала
                         с эталонной (документ + пункт);
- refusal_accuracy     — доля вопросов без ответа, где бот отказал или перевёл оператору;
- hallucination_rate   — из всех ответов: ответ на вопрос без ответа в базе или ответ,
                         не подтверждённый фрагментами (по оценке судьи).
"""

import math
import re
from dataclasses import asdict, dataclass, field

TARGETS = {"fact_accuracy": 0.92, "citation_accuracy": 0.95, "hallucination_rate": 0.02}
LATENCY_TARGET_MS = {"total_p95": 10_000, "first_token_p95": 3_000}


@dataclass
class ItemResult:
    id: str
    question: str
    answerable: bool
    outcome: str  # answered | no_context | low_confidence | llm_refused | no_citation | ...
    answer: str = ""
    confidence: float | None = None
    sources: list[dict] = field(default_factory=list)
    reference_sources: list[dict] = field(default_factory=list)
    citation_ok: bool | None = None
    correct: bool | None = None  # оценка судьи; None — судья не запускался
    supported: bool | None = None
    total_ms: int = 0
    first_token_ms: int | None = None
    search_query: str = ""  # вопрос с терминами глоссария
    agree: bool = False  # уверенность поднята согласием поиска и реранкера
    error: str | None = None

    @property
    def answered(self) -> bool:
        return self.outcome == "answered"


def _norm_title(t: str) -> str:
    t = re.sub(r"[«»\"'“”]", "", t.casefold().replace("ё", "е"))
    return re.sub(r"\s+", " ", t).strip()


def _norm_section(s: str | None) -> str:
    """«п. 5.3.» → «5.3»; «прил. 1, п. 2» → «прил1/2»."""
    if not s:
        return ""
    s = s.casefold().replace(" ", "")
    s = re.sub(r"(пункт|п\.)", "", s).replace(",", "/")
    return s.strip(".")


def source_matches(pred: dict, ref: dict) -> bool:
    pt, rt = _norm_title(pred.get("document", "")), _norm_title(ref.get("document", ""))
    if not pt or not rt or not (pt == rt or pt in rt or rt in pt):
        return False
    rs = _norm_section(ref.get("section"))
    if not rs:
        return True  # в эталоне указан только документ
    ps = _norm_section(pred.get("section"))
    # Подпункт эталонного пункта тоже верная ссылка: 5.3.1 для 5.3
    return ps == rs or ps.startswith(rs + ".")


def citation_ok(pred: list[dict], refs: list[dict]) -> bool:
    return any(source_matches(p, r) for p in pred for r in refs)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _ratio(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def aggregate(items: list[ItemResult]) -> dict:
    ans = [i for i in items if i.answerable and not i.error]
    unans = [i for i in items if not i.answerable and not i.error]
    ans_answered = [i for i in ans if i.answered]
    judged = [i for i in ans_answered if i.correct is not None]
    all_answered = [i for i in items if i.answered]
    # Без судьи учитываются только ответы на вопросы без ответа — нижняя оценка
    hallucinated = [i for i in all_answered if not i.answerable or i.supported is False]
    totals = [i.total_ms for i in items if not i.error]
    first = [i.first_token_ms for i in items if i.first_token_ms is not None]
    outcomes: dict[str, int] = {}
    for i in items:
        key = "error" if i.error else i.outcome
        outcomes[key] = outcomes.get(key, 0) + 1
    return {
        "n": len(items),
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
        "errors": sum(1 for i in items if i.error),
        "answer_rate": _ratio(len(ans_answered), len(ans)),
        "fact_accuracy": _ratio(sum(1 for i in judged if i.correct), len(judged)),
        "citation_accuracy": _ratio(
            sum(1 for i in ans_answered if i.citation_ok), len(ans_answered)
        ),
        "refusal_accuracy": _ratio(sum(1 for i in unans if not i.answered), len(unans)),
        "hallucination_rate": _ratio(len(hallucinated), len(all_answered)),
        "judged": len(judged),
        "latency_ms": {
            "total_p50": percentile(totals, 0.5),
            "total_p95": percentile(totals, 0.95),
            "first_token_p50": percentile(first, 0.5),
            "first_token_p95": percentile(first, 0.95),
        },
        "outcomes": outcomes,
    }


def check_targets(metrics: dict) -> dict[str, bool | None]:
    out: dict[str, bool | None] = {}
    for k, target in TARGETS.items():
        v = metrics.get(k)
        out[k] = None if v is None else (v <= target if k == "hallucination_rate" else v >= target)
    lat = metrics.get("latency_ms", {})
    for k, target in LATENCY_TARGET_MS.items():
        v = lat.get(k)
        out[f"latency.{k}"] = None if v is None else v <= target
    return out


def compare(old: dict, new: dict) -> list[str]:
    """Сравнение двух прогонов: метрики и вопросы, которые сломались / починились."""
    lines = []
    om, nm = old["metrics"], new["metrics"]
    for k in ("answer_rate", "fact_accuracy", "citation_accuracy", "refusal_accuracy",
              "hallucination_rate"):  # fmt: skip
        a, b = om.get(k), nm.get(k)
        delta = "" if a is None or b is None else f"  ({b - a:+.4f})"
        lines.append(f"{k:20} {a} → {b}{delta}")
    for k in ("total_p95", "first_token_p95"):
        a, b = om["latency_ms"].get(k), nm["latency_ms"].get(k)
        lines.append(f"latency.{k:12} {a} → {b}")

    def good(i: dict) -> bool:
        if not i["answerable"]:
            return i["outcome"] != "answered"
        return (
            i["outcome"] == "answered"
            and bool(i.get("citation_ok"))
            and i.get("correct") is not False
        )

    before = {i["id"]: good(i) for i in old["items"]}
    broken = [i["id"] for i in new["items"] if before.get(i["id"]) is True and not good(i)]
    fixed = [i["id"] for i in new["items"] if before.get(i["id"]) is False and good(i)]
    lines.append(f"сломались ({len(broken)}): {', '.join(broken[:30])}")
    lines.append(f"починились ({len(fixed)}): {', '.join(fixed[:30])}")
    return lines


def item_dict(i: ItemResult) -> dict:
    return asdict(i)
