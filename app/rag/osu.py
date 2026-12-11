"""Import official OSU regulations and their published annexes."""

import asyncio
import logging
import re
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import httpx
from lxml import etree, html
from sqlalchemy import select

from app.db.models import FaqEntry, KbChunk
from app.rag.documents import DocumentError, NewDocument

OSU_DOCUMENT = "https://www.osu.ru/doc/2619"
OSU_SOCIAL_DOCUMENTS = "https://www.osu.ru/doc/378"
OSU_STUDENT_SECTIONS = (OSU_SOCIAL_DOCUMENTS, "https://www.osu.ru/doc/626")
OSU_ADMISSIONS = "https://www.osu.ru/doc/72"
OSU_VUC = "https://www.osu.ru/doc/5310"
OSU_ATTESTATION = "https://www.osu.ru/doc/2433"
OSU_UNIVERSITY_SECTIONS = (
    OSU_ADMISSIONS,
    *OSU_STUDENT_SECTIONS,
    *(
        f"https://www.osu.ru/doc/{number}"
        for number in (4126, 461, 844, 377, 379, 382, 3306, 3533, 5736)
    ),
)
OSU_PATH = "Университет → Официальные документы"
SOCIAL_PATH = f"{OSU_PATH} → Социально-воспитательная работа → Стипендиальное обеспечение"
HOSTS = {"osu.ru", "www.osu.ru"}
ATTACHMENT = re.compile(
    r"^(?:приложение|бланк|форма|образец|перечень|инструкция|памятка)\b", re.IGNORECASE
)
ANNEX_NUMBER = re.compile(r"^приложение\s*(?:№\s*)?(\d+)\b", re.IGNORECASE)
DOCUMENT_TITLES = (
    "положение ",
    "порядок ",
    "приказ ",
    "правила ",
    "регламент ",
    "инструкция ",
    "памятка ",
    "график учебного процесса",
)
MAX_REDIRECTS = 5
DOWNLOAD_SUFFIXES = {".pdf", ".docx", ".doc"}
log = logging.getLogger(__name__)
ATTESTATION_FAQ_ID = uuid.UUID("bf1d66cf-f456-4882-a663-0f5f4a739bff")
ATTESTATION_PROCEDURE_FAQ_ID = uuid.UUID("02bcbdce-020a-4b35-ae3c-f46ee1fc6f4a")


async def sync_attestation_faq(sessionmaker, document_id: uuid.UUID) -> None:
    async with sessionmaker() as session:
        sections = await session.scalars(
            select(KbChunk.text).where(KbChunk.document_id == document_id)
        )
        text = " ".join(" ".join(sections).lower().split())
        has_schedule = "в индивидуальных графиках ликвидации академической задолженности" in text
        rules = [
            (
                ATTESTATION_FAQ_ID,
                "Сколько раз можно пересдать академическую задолженность и в какой срок?",
                [
                    "Сколько я могу досдавать хвост?",
                    "Сколько раз можно пересдать хвост?",
                    "Сколько времени есть, чтобы закрыть хвост?",
                    "До какого срока нужно закрыть академическую задолженность?",
                    "Число попыток чтобы сдать хвост",
                    "Сколько попыток дают на пересдачу хвоста?",
                    "Сколько раз можно сдать хвост?",
                    "Сколько попыток на ликвидацию академической задолженности?",
                    "Сколько пересдач можно сделать по одному предмету?",
                ],
                "Академическую задолженность по дисциплине или практике можно пересдать "
                "не более двух раз. Конкретные сроки указаны в индивидуальном графике "
                "ликвидации академической задолженности.",
                has_schedule and "не более двух раз в сроки, определяемые университетом" in text,
            ),
            (
                ATTESTATION_PROCEDURE_FAQ_ID,
                "Как ликвидировать академическую задолженность?",
                [
                    "Как сдать хвост?",
                    "Как закрыть хвост по предмету?",
                    "Как погасить академическую задолженность?",
                    "Что делать, если остался хвост по предмету?",
                    "Куда идти, чтобы получить аттестационный лист для пересдачи?",
                    "Где посмотреть индивидуальный график закрытия хвостов?",
                ],
                "Посмотрите сроки пересдачи по нужной дисциплине в индивидуальном графике "
                "ликвидации академической задолженности. За аттестационным листом обратитесь "
                "в деканат факультета или учебную часть института. При отсутствии в вузе "
                "копию графика направляют в личный кабинет обучающегося и на электронную почту.",
                has_schedule
                and "за получением аттестационного листа" in text
                and "направляет электронную копию индивидуального графика" in text,
            ),
        ]
        for faq_id, question, aliases, answer, supported in rules:
            entry = await session.get(FaqEntry, faq_id)
            if not supported:
                if entry:
                    entry.is_active = False
                continue
            if entry:
                entry.alt_questions = list(dict.fromkeys([*(entry.alt_questions or []), *aliases]))
            else:
                session.add(
                    FaqEntry(
                        id=faq_id,
                        question=question,
                        alt_questions=aliases,
                        answer=f"{answer}\n\nИсточник — п. 4.9 положения ОГУ\n{OSU_ATTESTATION}",
                    )
                )
        await session.commit()


@dataclass(frozen=True)
class PublishedLink:
    url: str
    title: str | None = None
    path: str | None = None


def _official_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.netloc.lower() not in HOSTS or parts.scheme not in {"http", "https"}:
        raise DocumentError("Допустимы только ссылки на официальный сайт ОГУ (osu.ru)")
    return urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))


def _published_url(url: str) -> str:
    parts = urlsplit(_official_url(url))
    return urlunsplit(("https", "www.osu.ru", parts.path, parts.query, ""))


def _text(element: html.HtmlElement) -> str:
    return " ".join(element.text_content().split())


class OsuDocuments:
    def __init__(self, client: httpx.AsyncClient, max_bytes: int) -> None:
        self._client = client
        self._max_bytes = max_bytes

    async def _fetch(self, url: str) -> tuple[bytes, str | None]:
        for _ in range(MAX_REDIRECTS + 1):
            async with self._client.stream(
                "GET", _official_url(url), follow_redirects=False
            ) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["location"])
                    continue
                response.raise_for_status()
                data = bytearray()
                async for part in response.aiter_bytes():
                    if len(data) + len(part) > self._max_bytes:
                        raise DocumentError("Документ ОГУ превышает лимит загрузки")
                    data.extend(part)
                return bytes(data), response.charset_encoding
        raise DocumentError("Слишком много перенаправлений на сайте ОГУ")

    async def _page(self, url: str) -> html.HtmlElement:
        data, charset = await self._fetch(url)
        try:
            page = html.fromstring(data, parser=html.HTMLParser(encoding=charset))
        except (etree.ParserError, LookupError) as error:
            raise DocumentError(f"Не удалось разобрать страницу ОГУ: {url}") from error
        content = page.xpath(
            '//div[contains(concat(" ", normalize-space(@class), " "), " center_col ")]'
        )
        if not content:
            raise DocumentError(f"На странице ОГУ не найден официальный документ: {url}")
        return content[0]

    async def section_links(self, url: str) -> list[PublishedLink]:
        content = await self._page(url)
        headings = content.xpath(".//h2[1]")
        section = _text(headings[0]) if headings else "Документы ОГУ"
        found = {}
        for link in content.xpath(".//a[@href]"):
            title = _text(link)
            href = urljoin(url, link.attrib["href"])
            parts = urlsplit(href)
            if parts.netloc.lower() not in HOSTS:
                continue
            href = _published_url(href)
            policy = title.lower().startswith(DOCUMENT_TITLES)
            if policy and re.fullmatch(r"/doc/\d+", parts.path):
                found[href] = PublishedLink(href)
            elif Path(parts.path).suffix.lower() in DOWNLOAD_SUFFIXES and (
                policy or ATTACHMENT.match(title)
            ):
                # The section links to the consolidated file, with amendments listed separately.
                path = f"{OSU_PATH} → {section} → {title}"
                found[href] = PublishedLink(href, title, path)
        return list(found.values())

    async def read(
        self, url: str, *, title: str | None = None, path: str | None = None
    ) -> list[NewDocument]:
        url = _published_url(url)
        if Path(urlsplit(url).path).suffix.lower() in DOWNLOAD_SUFFIXES:
            file_name, data = await self._download(url)
            return [
                NewDocument(
                    title=(title or Path(file_name).stem)[:512],
                    edition="версия на сайте ОГУ",
                    file_name=file_name,
                    content=data,
                    source_url=url,
                    source_path=(path or OSU_PATH)[:1024],
                )
            ]
        if not re.fullmatch(r"/doc/\d+", urlsplit(url).path):
            raise DocumentError("Укажите URL страницы официального документа ОГУ (/doc/номер)")
        content = await self._page(url)
        headings = content.xpath(".//h2[1]")
        if not headings or not (title := _text(headings[0])):
            raise DocumentError(f"На странице нет названия документа: {url}")
        paragraphs = [_text(p) for p in headings[0].itersiblings("p")][:4]
        edition = (
            " ".join(p for p in paragraphs if p.lower().startswith(("от ", "с изменениями")))
            or "версия на сайте ОГУ"
        )
        parents = [_text(link) for link in content.xpath('./span[@class="submenu"]/a')]
        path = " → ".join(["Университет", *parents]) if parents else OSU_PATH
        if url == OSU_DOCUMENT:
            path = SOCIAL_PATH
        path = f"{path} → {title}"
        document_id = urlsplit(url).path.rsplit("/", 1)[-1]
        for node in content.xpath(".//script | .//style | .//nav | .//form | .//iframe"):
            node.drop_tree()
        # The official page has the consolidated text. The main PDF may be the original edition.
        page_body = [headings[0], *headings[0].itersiblings()]
        file_name = f"osu-{document_id}.html"
        primary_url = url
        data = (
            b"<article>"
            + b"".join(html.tostring(node, encoding="utf-8", with_tail=False) for node in page_body)
            + b"</article>"
        )
        direct_links = content.xpath(".//a[@href]")
        if not any(re.match(r"^\d+\.\d+", _text(p)) for p in content.xpath(".//p")):
            downloads = [
                link
                for link in direct_links
                if "скачать" in _text(link).lower()
                and Path(urlsplit(link.attrib["href"]).path).suffix.lower() in DOWNLOAD_SUFFIXES
            ]
            if downloads:
                preferred = next(
                    (
                        link
                        for link in downloads
                        if any(
                            mark in _text(link).lower() for mark in ("актуальн", "с изменениями")
                        )
                    ),
                    downloads[0],
                )
                href = _published_url(urljoin(url, preferred.attrib["href"]))
                file_name, data = await self._download(href)
                primary_url = href
        documents = [
            NewDocument(
                title=title[:512],
                edition=edition[:128],
                file_name=file_name,
                content=data,
                source_url=primary_url,
                source_path=path[:1024],
            )
        ]
        seen = set()
        for link in direct_links:
            label = _text(link)
            target = urljoin(url, link.attrib["href"])
            parts = urlsplit(target)
            if (
                not (ATTACHMENT.match(label) or (url == OSU_VUC and label))
                or parts.netloc.lower() not in HOSTS
                or Path(parts.path).suffix.lower() not in DOWNLOAD_SUFFIXES
            ):
                continue
            href = _published_url(target)
            annex = ANNEX_NUMBER.match(label)
            key = ("annex", annex[1]) if annex else ("path", parts.path)
            if href == primary_url or key in seen:
                continue
            try:
                file_name, raw = await self._download(href)
            except (DocumentError, httpx.HTTPError) as error:
                log.warning("Пропускаю вложение ОГУ %s: %s", href, error)
                continue
            seen.add(key)
            documents.append(
                NewDocument(
                    title=f"{title} — {label}"[:512],
                    edition=edition[:128],
                    file_name=file_name,
                    content=raw,
                    source_url=href,
                    source_path=f"{path} → {label}"[:1024],
                )
            )
        return documents

    async def _download(self, url: str) -> tuple[str, bytes]:
        name = Path(urlsplit(url).path).name
        data, _ = await self._fetch(url)
        if name.lower().endswith(".doc"):
            return f"{name}x", await _convert_doc(data)
        return name, data


async def _convert_doc(raw: bytes) -> bytes:
    if not raw.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
        raise DocumentError("Сайт ОГУ вернул файл, не соответствующий формату DOC")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        original = root / "annex.doc"
        original.write_bytes(raw)
        try:
            process = await asyncio.create_subprocess_exec(
                "soffice",
                f"-env:UserInstallation={(root / 'profile').as_uri()}",
                "--headless",
                "--convert-to",
                "docx",
                "--outdir",
                directory,
                str(original),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except FileNotFoundError as error:
            raise DocumentError("Для импорта приложения DOC нужен LibreOffice (soffice)") from error
        try:
            async with asyncio.timeout(60):
                await process.wait()
        except TimeoutError as error:
            process.kill()
            await process.wait()
            raise DocumentError("Истекло время преобразования приложения DOC") from error
        output = root / "annex.docx"
        if process.returncode or not output.is_file():
            raise DocumentError("LibreOffice не смог преобразовать приложение из DOC в DOCX")
        # Normalize the archive and discard the timestamp added by the conversion.
        normalized = root / "normalized.docx"
        with ZipFile(output) as converted, ZipFile(normalized, "w") as archive:
            for name in sorted(converted.namelist()):
                data = converted.read(name)
                if name == "docProps/core.xml":
                    core = etree.fromstring(data)
                    for child in list(core):
                        if etree.QName(child).localname in {"modified", "lastModifiedBy"}:
                            core.remove(child)
                    data = etree.tostring(core)
                archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
        return normalized.read_bytes()
