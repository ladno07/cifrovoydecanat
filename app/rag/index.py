"""Индексация документов в `kb_chunks` и поиск фрагментов в pgvector (Ф-04, Ф-09).

Поиск — только по активным проиндексированным редакциям, действующим на сегодня.
Кандидаты: ближайшие по косинусу + полнотекстовые совпадения (номера, термины);
дальше их сортирует реранкер.
"""

import asyncio
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

from sqlalchemy import delete, func, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import IndexStatus, KbChunk, KbDocument
from app.rag.models import Embedder
from app.rag.parsing import MAX_CHARS, ParseError, parse_document

log = logging.getLogger(__name__)


def embedding_input(title: str, chunk_text: str) -> str:
    """Текст для эмбеддинга: название документа помогает отличать похожие пункты."""
    return f"{title}\n{chunk_text}"


class ChunkIndexer:
    """Реализация `app.rag.documents.Indexer`: разбор → фрагменты → эмбеддинги → БД."""

    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        embedder: Embedder,
        max_chars: int = MAX_CHARS,
    ) -> None:
        self._sm = sessionmaker
        self._embedder = embedder
        self._max_chars = max_chars
        self._lock = asyncio.Lock()  # индексация тяжёлая для CPU — по одному документу

    async def index(self, document_id: str) -> None:
        async with self._lock:
            await self._index(uuid.UUID(str(document_id)))

    async def _index(self, doc_id: uuid.UUID) -> None:
        async with self._sm() as s:
            doc = await s.get(KbDocument, doc_id)
            if doc is None:
                log.warning("kb document %s not found for indexing", doc_id)
                return
            title, kind, path = doc.title, doc.content_type, doc.source_uri
        try:
            if not path or not kind:
                raise ParseError("У документа нет файла")
            data = await asyncio.to_thread(Path(path).read_bytes)
            chunks = await asyncio.to_thread(parse_document, kind, data, self._max_chars)
            vectors = await self._embedder.embed_documents(
                [embedding_input(title, c.text) for c in chunks]
            )
        except Exception as e:
            log.exception("kb document %s indexing failed", doc_id)
            await self._set_status(doc_id, IndexStatus.FAILED, _short_error(e))
            return
        async with self._sm() as s:
            await s.execute(delete(KbChunk).where(KbChunk.document_id == doc_id))
            s.add_all(
                KbChunk(
                    document_id=doc_id,
                    ordinal=c.ordinal,
                    section_ref=c.section_ref,
                    text=c.text,
                    embedding=v,
                )
                for c, v in zip(chunks, vectors, strict=True)
            )
            await s.execute(
                update(KbDocument)
                .where(KbDocument.id == doc_id)
                .values(
                    index_status=IndexStatus.INDEXED,
                    index_error=None,
                    indexed_at=datetime.now(UTC),
                    chunk_count=len(chunks),
                )
            )
            await s.commit()
        log.info("kb document %s indexed: %d chunks", doc_id, len(chunks))

    async def _set_status(self, doc_id: uuid.UUID, st: IndexStatus, error: str | None) -> None:
        async with self._sm() as s:
            await s.execute(
                update(KbDocument)
                .where(KbDocument.id == doc_id)
                .values(index_status=st, index_error=error)
            )
            await s.commit()

    async def index_pending(self) -> int:
        """Проиндексировать документы, оставшиеся в `pending` (загружены до запуска
        конвейера или процесс упал во время индексации)."""
        async with self._sm() as s:
            ids = list(
                (
                    await s.scalars(
                        select(KbDocument.id).where(
                            KbDocument.index_status == IndexStatus.PENDING,
                            # The OSU import indexes and activates its staged editions itself.
                            or_(KbDocument.is_active, KbDocument.source_url.is_(None)),
                        )
                    )
                ).all()
            )
        for doc_id in ids:
            await self.index(str(doc_id))
        return len(ids)

    async def reindex_all(self, active_only: bool = True) -> int:
        """Переиндексация (например, после смены модели эмбеддингов)."""
        q = select(KbDocument.id)
        if active_only:
            q = q.where(KbDocument.is_active)
        async with self._sm() as s:
            ids = list((await s.scalars(q)).all())
        for doc_id in ids:
            await self.index(str(doc_id))
        return len(ids)


def _short_error(e: Exception) -> str:
    msg = str(e) if isinstance(e, ParseError) else f"{type(e).__name__}: {e}"
    return msg[:500]


# ---------- поиск ----------


@dataclass(frozen=True, slots=True)
class Candidate:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    title: str
    edition: str
    section_ref: str | None
    text: str
    distance: float | None = None  # косинусное расстояние; None — найден полнотекстом
    source_url: str | None = None
    source_path: str | None = None


_WORD = re.compile(r"[0-9a-zа-яё]{3,}", re.IGNORECASE)
# Частые слова вопросов, которые в полнотекстовом поиске только шумят
_STOP = {
    "как", "что", "где", "когда", "какой", "какая", "какие", "каком", "сколько", "можно",
    "нужно", "надо", "если", "или", "для", "это", "мне", "меня", "чем", "почему", "ли",
}  # fmt: skip


def _fts_query(question: str) -> str | None:
    words = [w.lower() for w in _WORD.findall(question) if w.lower() not in _STOP]
    words = list(dict.fromkeys(words))[:12]
    return " | ".join(words) if words else None


class ChunkSearch:
    def __init__(
        self, sessionmaker: async_sessionmaker[AsyncSession], ef_search: int = 100
    ) -> None:
        self._sm = sessionmaker
        self._ef = ef_search

    @staticmethod
    def _active(today: date):
        return (
            KbDocument.is_active,
            KbDocument.index_status == IndexStatus.INDEXED,
            or_(KbDocument.valid_from.is_(None), KbDocument.valid_from <= today),
            or_(KbDocument.valid_to.is_(None), KbDocument.valid_to >= today),
        )

    async def search(
        self,
        question: str,
        query_vec: list[float],
        k_dense: int = 20,
        k_text: int = 10,
        today: date | None = None,
    ) -> list[Candidate]:
        today = today or date.today()
        cols = (
            KbChunk.id,
            KbChunk.document_id,
            KbDocument.title,
            KbDocument.edition,
            KbChunk.section_ref,
            KbChunk.text,
            KbDocument.source_url,
            KbDocument.source_path,
        )
        dist = KbChunk.embedding.cosine_distance(query_vec).label("distance")
        async with self._sm() as s:
            # Фильтр по редакциям после HNSW может «съесть» результаты — расширяем поиск
            await s.execute(text(f"SET LOCAL hnsw.ef_search = {int(self._ef)}"))
            await s.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
            dense = (
                await s.execute(
                    select(*cols, dist)
                    .join(KbDocument, KbDocument.id == KbChunk.document_id)
                    .where(*self._active(today), KbChunk.embedding.is_not(None))
                    .order_by(dist)
                    .limit(k_dense)
                )
            ).all()
            out = [
                Candidate(*row[:6], distance=float(row[8]), source_url=row[6], source_path=row[7])
                for row in dense
            ]
            fts = _fts_query(question)
            if fts and k_text > 0:
                tsq = func.to_tsquery("russian", fts)
                tsv = func.to_tsvector("russian", KbChunk.text)
                rank = func.ts_rank_cd(tsv, tsq).label("rank")
                lexical = (
                    await s.execute(
                        select(*cols, rank)
                        .join(KbDocument, KbDocument.id == KbChunk.document_id)
                        .where(*self._active(today), tsv.op("@@")(tsq))
                        .order_by(rank.desc())
                        .limit(k_text)
                    )
                ).all()
                seen = {c.chunk_id for c in out}
                out += [
                    Candidate(*row[:6], source_url=row[6], source_path=row[7])
                    for row in lexical
                    if row[0] not in seen
                ]
            await s.commit()
        return out
