"""Student schedules published by Orenburg State University."""

import ast
import asyncio
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from time import monotonic
from urllib.parse import urlencode

import httpx
from lxml import etree, html

from app.integrations.base import IntegrationUnavailableError, Lesson, LessonKind

SCHEDULE_URL = "https://www.osu.ru/pages/schedule/"
ENDPOINT = f"{SCHEDULE_URL}index.php"
DATE = re.compile(r"\b\d{2}\.\d{2}\.\d{4}\b")
TIME = re.compile(r"\b(\d{1,2}):(\d{2})\b")
CLASS_TYPES = {"l": LessonKind.LECTURE, "pr": LessonKind.PRACTICE, "lb": LessonKind.LAB}
DIRECTORY_TTL = 60 * 60


def osu_today() -> date:
    return datetime.now(timezone(timedelta(hours=5))).date()


@dataclass(frozen=True)
class Group:
    faculty: str
    cohort: str
    id: str

    def params(self, what: int, request: str) -> dict:
        return {
            "who": 1,
            "what": what,
            "request": request,
            "mode": "full",
            "filial": 1,
            "facult": self.faculty,
            "potok": self.cohort,
            "group": self.id,
        }


def _normalize(value: str) -> str:
    return re.sub(r"\s+", "", value).translate(str.maketrans("–—", "--")).casefold()


def _text(node: html.HtmlElement) -> str:
    # Separating adjacent nodes is important for table cells with <b>date</b><br>time.
    return " ".join(" ".join(node.itertext()).split())


def _class(name: str) -> str:
    return f'contains(concat(" ", normalize-space(@class), " "), " {name} ")'


def _times(value: str) -> list[time]:
    return [time(int(hour), int(minute)) for hour, minute in TIME.findall(value)]


def _class_lessons(
    table: html.HtmlElement, group: str, url: str, first: date, last: date
) -> list[Lesson]:
    headers = table.xpath('.//tr[@id="tableheader"]/th')
    slots = {
        number: times
        for number, header in enumerate(headers[1:], 1)
        if len(times := _times(_text(header))) == 2
    }
    lessons = []
    for row in table.xpath(".//tr[td[@pare_id]]"):
        day_match = DATE.search(_text(row[0]))
        if not day_match:
            continue
        day = datetime.strptime(day_match[0], "%d.%m.%Y").date()
        if not first <= day <= last:
            continue
        for cell in row.xpath("./td[@pare_id]"):
            slot = int(cell.attrib["pare_id"])
            if slot not in slots:
                raise ValueError(f"В таблице ОГУ нет времени пары {slot}")
            start, end = slots[slot]
            for name in cell.xpath(f".//span[{_class('dis')}]"):
                # Each subject starts a block; a cell can list multiple subgroups.
                title = name.get("title") or _text(name)
                titles = re.sub(r"\s+\([^()]*\)\s*$", "", title)
                short = _text(name)
                subgroup = re.search(r"\(([^()]+)\)$", short)
                if subgroup:
                    titles += f" ({subgroup[1]})"
                kind = LessonKind.PRACTICE
                rooms, teachers = [], []
                for part in name.itersiblings():
                    if "dis" in part.get("class", "").split():
                        break
                    if "lestype" in part.get("class", "").split():
                        for css in part.get("class", "").split():
                            if css in CLASS_TYPES:
                                kind = CLASS_TYPES[css]
                    rooms.extend(_text(n) for n in part.xpath(f".//span[{_class('aud')}]"))
                    teachers.extend(_text(n) for n in part.xpath(f".//span[{_class('p')}]"))
                    if part.tag == "span" and "aud" in part.get("class", "").split():
                        rooms.append(_text(part))
                    if part.tag == "span" and "p" in part.get("class", "").split():
                        teachers.append(_text(part))
                lessons.append(
                    Lesson(
                        day,
                        start,
                        end,
                        titles,
                        kind,
                        ", ".join(rooms),
                        ", ".join(teachers),
                        group,
                        url,
                    )
                )
    return lessons


def _assessment_lessons(
    table: html.HtmlElement, group: str, url: str, first: date, last: date
) -> list[Lesson]:
    lessons = []
    for row in table.xpath(".//tr[td]"):
        cells = [_text(cell) for cell in row.xpath("./td")]
        if len(cells) < 6 or not (day_match := DATE.search(cells[1])):
            continue
        day = datetime.strptime(day_match[0], "%d.%m.%Y").date()
        times = _times(cells[1])
        if not first <= day <= last or not times:
            continue
        subject = cells[2]
        kind = LessonKind.EXAM
        if "пересдач" in subject.lower():
            kind = LessonKind.RETAKE
        elif re.search("зач[её]т", subject, re.IGNORECASE):
            kind = LessonKind.CREDIT
        if cells[3]:
            subject += f" ({cells[3]})"
        lessons.append(Lesson(day, times[0], times[-1], subject, kind, *cells[4:6], group, url))
    return lessons


class OsuScheduleProvider:
    def __init__(self) -> None:
        self._groups: dict[str, Group] = {}
        self._cohorts: list[tuple[str, str]] = []
        self._loaded: set[tuple[str, str]] = set()
        self._directory_expires = 0.0
        self._lookup_lock = asyncio.Lock()
        self._requests = asyncio.Semaphore(4)

    async def _options(self, client: httpx.AsyncClient, **params: str) -> list[dict]:
        async with self._requests:
            response = await client.get(
                ENDPOINT,
                params={"who": 1, "what": 1, "mode": "full", "filial": 1, **params},
                headers={"X-Requested-With": "XMLHttpRequest"},
            )
        response.raise_for_status()
        # The public form returns a JS object literal of strings and lists. Never execute it.
        if len(response.content) > 1024**2:
            raise ValueError("Слишком большой ответ формы ОГУ")
        data = ast.literal_eval(response.text)
        return data["list"]

    async def _refresh_directory(self, client: httpx.AsyncClient) -> None:
        if monotonic() >= self._directory_expires:
            response = await client.get(SCHEDULE_URL)
            response.raise_for_status()
            faculties = html.fromstring(response.text).xpath(
                '//select[@id="facult"]/option[@value!=""]/@value'
            )
            if not faculties:
                raise ValueError("На сайте ОГУ не найдены факультеты")
            choices = await asyncio.gather(
                *(self._options(client, facult=faculty, request="potok") for faculty in faculties)
            )
            self._cohorts = [
                (faculty, cohort["id"])
                for faculty, cohorts in zip(faculties, choices, strict=True)
                for cohort in cohorts
            ]
            self._groups.clear()
            self._loaded.clear()
            self._directory_expires = monotonic() + DIRECTORY_TTL

    async def _find_group(self, client: httpx.AsyncClient, name: str) -> Group | None:
        async with self._lookup_lock:
            await self._refresh_directory(client)
            if name in self._groups:
                return self._groups[name]
            pairs = [pair for pair in self._cohorts if pair not in self._loaded]
            likely = [pair for pair in pairs if pair[1][-2:] == name[:2]]
            for batch in (likely, [pair for pair in pairs if pair not in likely]):
                for offset in range(0, len(batch), 4):
                    query = batch[offset : offset + 4]
                    groups = await asyncio.gather(
                        *(
                            self._options(client, facult=fac, potok=year, request="group")
                            for fac, year in query
                        )
                    )
                    for (fac, year), items in zip(query, groups, strict=True):
                        self._loaded.add((fac, year))
                        for item in items:
                            code = _normalize(item["name"])
                            self._groups[code] = Group(fac, year, item["id"])
                    if name in self._groups:
                        return self._groups[name]
        return None

    async def _lessons(
        self,
        client: httpx.AsyncClient,
        group: Group,
        code: str,
        start: date,
        end: date,
        what: int,
        request: str,
    ) -> list[Lesson]:
        params = group.params(what, request)
        response = await client.get(ENDPOINT, params=params)
        response.raise_for_status()
        root = html.fromstring(response.text)
        results = root.xpath('//div[@id="res"]')
        if not results:
            raise ValueError("Сайт ОГУ не вернул расписание группы")
        tables = results[0].xpath(".//table")
        if not tables and "расписание отсутствует" not in _text(results[0]).lower():
            raise ValueError("Неизвестный формат таблицы расписания ОГУ")
        source = f"{ENDPOINT}?{urlencode(params)}"
        parse = _class_lessons if what == 1 else _assessment_lessons
        return [lesson for table in tables for lesson in parse(table, code, source, start, end)]

    async def get_group_schedule(
        self, group_code: str, date_from: date, date_to: date
    ) -> list[Lesson]:
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                group = await self._find_group(client, _normalize(group_code))
                if group is None:
                    return []
                batches = await asyncio.gather(
                    *(
                        self._lessons(client, group, group_code, date_from, date_to, what, request)
                        for what, request in ((1, "rasp"), (2, "test"), (3, "exam"))
                    )
                )
        except (httpx.HTTPError, etree.ParserError, ValueError, SyntaxError, KeyError) as error:
            raise IntegrationUnavailableError("Расписание ОГУ недоступно") from error
        # The same credit can appear on both assessment tabs.
        lessons = {}
        for batch in batches:
            for lesson in batch:
                key = (lesson.day, lesson.start, lesson.subject, lesson.room, lesson.teacher)
                lessons.setdefault(key, lesson)
        return sorted(
            lessons.values(), key=lambda lesson: (lesson.day, lesson.start, lesson.subject)
        )
