"""Разбор документов базы знаний и разбиение на фрагменты с номером пункта (Ф-04).

PDF/DOCX/HTML → абзацы → разделы по нумерации пунктов («5.», «5.3.», «Глава 2»,
«Приложение 1») → фрагменты не длиннее `max_chars`. У каждого фрагмента есть ссылка
для ответа (`section_ref`): «п. 5.3», «прил. 1, п. 2», а если нумерации нет — «стр. 4».
"""

import io
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

MAX_CHARS = 1500
OVERLAP_CHARS = 200
MIN_SECTION_CHARS = 40  # раздел из одного заголовка не индексируем отдельно


@dataclass(frozen=True, slots=True)
class Block:
    """Абзац исходного документа."""

    text: str
    page: int | None = None


@dataclass(frozen=True, slots=True)
class Chunk:
    ordinal: int
    section_ref: str | None
    text: str


class ParseError(ValueError):
    pass


# ---------- извлечение текста ----------


def extract_blocks(kind: str, data: bytes) -> list[Block]:
    try:
        if kind == "pdf":
            blocks = _pdf_blocks(data)
        elif kind == "docx":
            blocks = _docx_blocks(data)
        elif kind == "html":
            blocks = _html_blocks(data)
        else:
            raise ParseError(f"Неизвестный тип документа: {kind}")
    except ParseError:
        raise
    except Exception as e:  # повреждённый файл — понятная ошибка в админке
        raise ParseError(f"Не удалось прочитать {kind.upper()}: {e}") from e
    blocks = [b for b in blocks if b.text]
    if not blocks:
        raise ParseError("В документе нет текста (скан без текстового слоя?)")
    return blocks


def _clean(text: str) -> str:
    text = text.replace("­", "").replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _pdf_blocks(data: bytes) -> list[Block]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    blocks: list[Block] = []
    for page_no, page in enumerate(reader.pages, start=1):
        lines = [ln.strip() for ln in (page.extract_text() or "").splitlines()]
        for para in _join_lines([ln for ln in lines if ln and not _is_page_number(ln)]):
            blocks.append(Block(para, page_no))
    return blocks


def _is_page_number(line: str) -> bool:
    return bool(re.fullmatch(r"(стр\.?\s*)?\d{1,3}(\s*из\s*\d{1,3})?", line, re.IGNORECASE))


def _join_lines(lines: list[str]) -> list[str]:
    """Склеивает строки PDF в абзацы: новый абзац — с пункта или после конца предложения."""
    paras: list[str] = []
    cur: list[str] = []
    for line in lines:
        starts_new = bool(_heading(line)) or (
            cur and cur[-1].endswith((".", ":", ";")) and line[:1].isupper()
        )
        if cur and starts_new:
            paras.append(_clean(" ".join(cur)))
            cur = []
        if cur and cur[-1].endswith("-") and line[:1].islower():
            cur[-1] = cur[-1][:-1] + line  # перенос слова
        else:
            cur.append(line)
    if cur:
        paras.append(_clean(" ".join(cur)))
    return paras


def _docx_blocks(data: bytes) -> list[Block]:
    from docx import Document

    doc = Document(io.BytesIO(data))
    blocks: list[Block] = []
    body = doc.element.body
    # Абзацы и таблицы в порядке следования
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = "".join(t.text or "" for t in child.iter() if t.tag.endswith("}t"))
            blocks.append(Block(_clean(text)))
        elif tag == "tbl":
            for row in child.iter():
                if not row.tag.endswith("}tr"):
                    continue
                cells = []
                for cell in row.iter():
                    if cell.tag.endswith("}tc"):
                        cells.append(
                            _clean(
                                "".join(t.text or "" for t in cell.iter() if t.tag.endswith("}t"))
                            )
                        )
                blocks.append(Block(" | ".join(c for c in cells if c)))
    return blocks


class _HtmlText(HTMLParser):
    BLOCK = {
        "p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "br", "section",
        "article", "blockquote", "pre", "dt", "dd", "table", "ul", "ol",
    }  # fmt: skip
    SKIP = {"script", "style", "noscript", "template", "head"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.paras: list[str] = []
        self._buf: list[str] = []
        self._skip = 0

    def _flush(self) -> None:
        text = _clean("".join(self._buf))
        if text:
            self.paras.append(text)
        self._buf = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self._flush()
        elif tag in ("td", "th"):
            self._buf.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag in self.BLOCK:
            self._flush()

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._buf.append(data)


def _decode_html(data: bytes) -> str:
    m = re.search(rb"charset=[\"']?([\w-]+)", data[:2048], re.IGNORECASE)
    for enc in [m.group(1).decode() if m else None, "utf-8", "cp1251"]:
        if not enc:
            continue
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def _html_blocks(data: bytes) -> list[Block]:
    parser = _HtmlText()
    parser.feed(_decode_html(data))
    parser.close()
    parser._flush()
    return [Block(re.sub(r"^\|\s*|\s*\|$", "", p).strip()) for p in parser.paras]


# ---------- разделы ----------

_NUM = re.compile(r"^(\d{1,2}(?:\.\d{1,3}){1,4})\.?\s+(?=\S)|^(\d{1,2})\.\s+(?=\S)")
_NAMED = re.compile(
    r"^(глава|раздел|статья|приложение)\s+(№\s*)?([IVXLC]+|\d{1,3}(?:\.\d{1,3})*)\b\.?",
    re.IGNORECASE,
)
_NAMED_REF = {"глава": "гл.", "раздел": "разд.", "статья": "ст.", "приложение": "прил."}


def _heading(text: str) -> tuple[str, str] | None:
    """('num', '5.3') | ('глава', '2') | None."""
    m = _NAMED.match(text)
    if m:
        return m.group(1).lower(), m.group(3)
    m = _NUM.match(text)
    if m:
        return "num", (m.group(1) or m.group(2))
    return None


def _key(num: str) -> tuple[int, ...]:
    return tuple(int(x) for x in num.split("."))


def _plausible_next(cur: tuple[int, ...] | None, new: tuple[int, ...]) -> bool:
    """Нумерация пунктов идёт вперёд: после 5.2 — 5.3, 5.2.1, 6, 6.1.

    Отсекает нумерованные списки внутри пункта («1. …» внутри п. 5.2)."""
    if cur is None:
        return True
    if new <= cur:
        return False
    # Первый уровень, на котором номера расходятся
    d = next((i for i in range(min(len(new), len(cur))) if new[i] != cur[i]), None)
    if d is None:  # 5.2 → 5.2.1: начало подпунктов
        return len(new) == len(cur) + 1 and new[-1] <= 2
    # 5.2 → 5.3 / 6 / 6.1: шаг вперёд (допускаем пропуск одного номера),
    # глубже — только начало нумерации
    return new[d] - cur[d] <= 2 and all(x <= 2 for x in new[d + 1 :])


@dataclass
class _Section:
    ref: str | None
    heading: str
    parts: list[str] = field(default_factory=list)
    page: int | None = None


def split_sections(blocks: list[Block]) -> list[_Section]:
    sections: list[_Section] = [_Section(None, "")]
    cur_num: tuple[int, ...] | None = None
    prefix = ""  # «прил. 1, » внутри приложения
    top_headings: dict[str, str] = {}  # «5» → «5. Порядок пересдачи» — контекст подпунктов
    for b in blocks:
        h = _heading(b.text)
        ref = None
        if h and h[0] == "num":
            k = _key(h[1])
            if _plausible_next(cur_num, k):
                cur_num = k
                ref = f"{prefix}п. {h[1]}"
                if len(b.text) <= 200:
                    top_headings[prefix + h[1]] = b.text
        elif h:
            kind, num = h
            ref = f"{_NAMED_REF[kind]} {num}"
            if kind == "приложение":
                prefix, cur_num = f"{ref}, ", None
            elif kind in ("глава", "раздел"):
                cur_num = None if not num.isdigit() else cur_num
        if ref is not None:
            sections.append(_Section(ref, b.text, [b.text], b.page))
        else:
            sec = sections[-1]
            sec.parts.append(b.text)
            if sec.page is None:
                sec.page = b.page
    # Контекст: к подпункту добавляем заголовок раздела верхнего уровня
    for sec in sections:
        if sec.ref and "п. " in sec.ref:
            num = sec.ref.split("п. ", 1)[1]
            pfx = sec.ref.split("п. ", 1)[0]
            top = num.split(".")[0]
            parent = top_headings.get(pfx + top)
            if parent and top != num and len(parent) <= 120:
                sec.parts.insert(0, f"[{parent}]")
    return [s for s in sections if s.parts]


# ---------- фрагменты ----------


def _split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    out, cur = [], ""
    for sent in re.split(r"(?<=[.!?;])\s+", text):
        while len(sent) > max_chars:  # одно огромное «предложение» — режем по словам
            cut = sent.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            if cur:
                out.append(cur)
                cur = ""
            out.append(sent[:cut].strip())
            sent = sent[cut:].strip()
        if cur and len(cur) + 1 + len(sent) > max_chars:
            out.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        out.append(cur)
    return out


def _pack(parts: list[str], max_chars: int, overlap: int) -> list[str]:
    pieces = [p for part in parts for p in _split_long(part, max_chars)]
    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for p in pieces:
        if cur and size + len(p) + 1 > max_chars:
            chunks.append("\n".join(cur))
            # Перекрытие: хвост предыдущего фрагмента, если он короткий
            tail = cur[-1] if len(cur[-1]) <= overlap else ""
            cur = [tail] if tail else []
            size = len(tail)
        cur.append(p)
        size += len(p) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def _heading_only(text: str) -> bool:
    return len(text) < MIN_SECTION_CHARS or (len(text) <= 120 and not text.endswith((".", ";")))


def _by_page(blocks: list[Block]) -> list[_Section]:
    sections: list[_Section] = []
    for b in blocks:
        if not sections or sections[-1].page != b.page:
            sections.append(_Section(f"стр. {b.page}" if b.page else None, "", [], b.page))
        sections[-1].parts.append(b.text)
    return sections


def chunk_blocks(
    blocks: list[Block], max_chars: int = MAX_CHARS, overlap: int = OVERLAP_CHARS
) -> list[Chunk]:
    sections = split_sections(blocks)
    if not any(s.ref for s in sections):
        # Нумерации пунктов нет — ссылаемся на страницы (PDF)
        sections = _by_page(blocks)
    chunks: list[Chunk] = []
    for sec in sections:
        body = "\n".join(sec.parts)
        if sec.ref and len(sec.parts) == 1 and _heading_only(body):
            continue  # только заголовок; он попадёт в контекст подпунктов
        for text in _pack(sec.parts, max_chars, overlap):
            chunks.append(Chunk(len(chunks), sec.ref, text))
    if not chunks:  # документ из одних заголовков
        chunks = [Chunk(0, None, t) for t in _pack([b.text for b in blocks], max_chars, overlap)]
    return chunks


def parse_document(kind: str, data: bytes, max_chars: int = MAX_CHARS) -> list[Chunk]:
    return chunk_blocks(extract_blocks(kind, data), max_chars)
