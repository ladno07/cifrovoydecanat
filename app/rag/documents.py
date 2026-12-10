"""Документы базы знаний (Ф-09): хранение файлов, редакции, передача в индексацию.

Разбор, разбиение на фрагменты и эмбеддинги — зона RAG-конвейера: он реализует
протокол `Indexer` (`app.rag.index.ChunkIndexer`). Без RAG документ остаётся в `pending`.
"""

import hashlib
import logging
import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Protocol

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import IndexStatus, KbDocument

log = logging.getLogger(__name__)

# Расширение → тип и проверка сигнатуры файла
ALLOWED = {".pdf": "pdf", ".docx": "docx", ".html": "html", ".htm": "html"}


class DocumentError(ValueError):
    pass


def detect_type(file_name: str, head: bytes) -> str:
    ext = Path(file_name).suffix.lower()
    kind = ALLOWED.get(ext)
    if kind is None:
        raise DocumentError("Допустимы только PDF, DOCX и HTML")
    ok = {
        "pdf": head.startswith(b"%PDF-"),
        "docx": head.startswith(b"PK\x03\x04"),
        "html": b"<" in head[:1024] and b"\x00" not in head[:1024],
    }[kind]
    if not ok:
        raise DocumentError("Содержимое файла не соответствует расширению")
    return kind


class Indexer(Protocol):
    async def index(self, document_id: str) -> None:
        """Разобрать файл документа, записать фрагменты и эмбеддинги, выставить index_status."""
        ...


class PendingIndexer:
    """Заглушка до появления RAG-конвейера: документ ждёт индексации."""

    async def index(self, document_id: str) -> None:
        log.info("kb document %s queued for indexing (indexer not configured)", document_id)


@dataclass(frozen=True, slots=True)
class NewDocument:
    title: str
    edition: str
    file_name: str
    content: bytes
    valid_from: date | None = None
    valid_to: date | None = None
    replaces_id: uuid.UUID | None = None
    source_url: str | None = None
    source_path: str | None = None


class DocumentStore:
    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession], root: str | Path) -> None:
        self._sm = sessionmaker
        self._root = Path(root)

    async def add(self, doc: NewDocument, *, activate: bool = True) -> KbDocument:
        """Сохранить новую редакцию. Предыдущая редакция (явно указанная или активная
        с тем же названием) деактивируется и исключается из поиска."""
        kind = detect_type(doc.file_name, doc.content[:2048])
        if doc.valid_from and doc.valid_to and doc.valid_to < doc.valid_from:
            raise DocumentError("Дата окончания действия раньше даты начала")
        digest = hashlib.sha256(doc.content).hexdigest()
        doc_id = uuid.uuid4()
        path = self._root / f"{doc_id}{Path(doc.file_name).suffix.lower()}"
        self._root.mkdir(parents=True, exist_ok=True)
        path.write_bytes(doc.content)
        try:
            async with self._sm() as s:
                if doc.replaces_id is not None:
                    old = await s.get(KbDocument, doc.replaces_id)
                    if old is None:
                        raise DocumentError("Заменяемый документ не найден")
                    previous = [old]
                else:
                    previous = list(
                        (
                            await s.scalars(
                                select(KbDocument).where(
                                    KbDocument.title == doc.title, KbDocument.is_active
                                )
                            )
                        ).all()
                    )
                if activate:
                    for old in previous:
                        old.is_active = False
                row = KbDocument(
                    id=doc_id,
                    title=doc.title,
                    edition=doc.edition,
                    source_uri=str(path),
                    source_url=doc.source_url,
                    source_path=doc.source_path,
                    file_name=Path(doc.file_name).name[:255],
                    content_type=kind,
                    sha256=digest,
                    valid_from=doc.valid_from,
                    valid_to=doc.valid_to,
                    is_active=activate,
                    index_status=IndexStatus.PENDING,
                    replaces_id=previous[0].id if previous else None,
                )
                s.add(row)
                await s.commit()
                return row
        except Exception:
            path.unlink(missing_ok=True)
            raise

    async def find_import(self, doc: NewDocument) -> KbDocument | None:
        digest = hashlib.sha256(doc.content).hexdigest()
        async with self._sm() as s:
            return await s.scalar(
                select(KbDocument)
                .where(
                    KbDocument.source_url == doc.source_url,
                    KbDocument.title == doc.title,
                    KbDocument.edition == doc.edition,
                    KbDocument.sha256 == digest,
                )
                .order_by(KbDocument.is_active.desc(), KbDocument.uploaded_at.desc())
                .limit(1)
            )

    async def list(self, active_only: bool = False) -> list[KbDocument]:
        q = select(KbDocument).order_by(KbDocument.title, KbDocument.uploaded_at.desc())
        if active_only:
            q = q.where(KbDocument.is_active)
        async with self._sm() as s:
            return list((await s.scalars(q)).all())

    async def get(self, document_id: uuid.UUID) -> KbDocument | None:
        async with self._sm() as s:
            return await s.get(KbDocument, document_id)

    async def set_active(self, document_id: uuid.UUID, active: bool) -> KbDocument | None:
        """Включить редакцию (остальные редакции с тем же названием выключаются) или выключить."""
        async with self._sm() as s:
            doc = await s.get(KbDocument, document_id)
            if doc is None:
                return None
            if active:
                await s.execute(
                    update(KbDocument)
                    .where(KbDocument.title == doc.title, KbDocument.id != doc.id)
                    .values(is_active=False)
                )
            doc.is_active = active
            await s.commit()
            return doc
