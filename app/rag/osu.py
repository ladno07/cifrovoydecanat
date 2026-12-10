"""Import official OSU regulations and their published annexes."""

import asyncio
import logging
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import httpx
from lxml import etree, html

from app.rag.documents import DocumentError, NewDocument

OSU_DOCUMENT = "https://www.osu.ru/doc/2619"
OSU_SOCIAL_DOCUMENTS = "https://www.osu.ru/doc/378"
OSU_STUDENT_SECTIONS = (OSU_SOCIAL_DOCUMENTS, "https://www.osu.ru/doc/626")
OSU_PATH = "Университет → Официальные документы"
SOCIAL_PATH = f"{OSU_PATH} → Социально-воспитательная работа → Стипендиальное обеспечение"
HOSTS = {"osu.ru", "www.osu.ru"}
ATTACHMENT = re.compile(
    r"^(?:приложение|бланк|форма|образец|перечень|инструкция|памятка)\b", re.IGNORECASE
)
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
            if parts.netloc.lower() not in HOSTS or not title.lower().startswith(DOCUMENT_TITLES):
                continue
            href = _published_url(href)
            if re.fullmatch(r"/doc/\d+", parts.path):
                found[href] = PublishedLink(href)
            elif Path(parts.path).suffix.lower() in DOWNLOAD_SUFFIXES:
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
                not ATTACHMENT.match(label)
                or parts.netloc.lower() not in HOSTS
                or Path(parts.path).suffix.lower() not in DOWNLOAD_SUFFIXES
            ):
                continue
            href = _published_url(target)
            if href == primary_url or parts.path in seen:
                continue
            try:
                file_name, raw = await self._download(href)
            except (DocumentError, httpx.HTTPError) as error:
                log.warning("Пропускаю вложение ОГУ %s: %s", href, error)
                continue
            seen.add(parts.path)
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
