"""Админка (роль admin): база знаний и FAQ (Ф-09), метрики и выгрузка (Ф-10)."""

import uuid
from datetime import UTC, date, datetime, time, timedelta
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.analytics.metrics import Metrics, compute_metrics, export_dialogs_csv
from app.api.deps import AdminDep, ContainerDep, SessionmakerDep
from app.db.models import FaqEntry, IndexStatus, KbChunk, KbDocument
from app.dialog.faq import DbFaq
from app.dialog.services import KnowledgeBaseUnavailableError
from app.rag.documents import DocumentError, DocumentStore, NewDocument

router = APIRouter(prefix="/admin", tags=["admin"])


# ---------- документы базы знаний ----------


class DocumentOut(BaseModel):
    id: uuid.UUID
    title: str
    edition: str
    file_name: str | None
    content_type: str | None
    source_url: str | None
    source_path: str | None
    sha256: str | None
    valid_from: date | None
    valid_to: date | None
    is_active: bool
    index_status: IndexStatus
    index_error: str | None
    indexed_at: datetime | None
    chunk_count: int | None
    replaces_id: uuid.UUID | None
    uploaded_at: datetime

    @classmethod
    def of(cls, d: KbDocument) -> "DocumentOut":
        return cls.model_validate(d, from_attributes=True)


class ActiveIn(BaseModel):
    is_active: bool


def _store(c: ContainerDep, sm: SessionmakerDep) -> DocumentStore:
    return DocumentStore(sm, c.settings.kb_storage_dir)


@router.get("/kb/documents")
async def list_documents(
    c: ContainerDep, sm: SessionmakerDep, _: AdminDep, active_only: bool = False
) -> list[DocumentOut]:
    return [DocumentOut.of(d) for d in await _store(c, sm).list(active_only)]


@router.post("/kb/documents", status_code=201)
async def upload_document(
    c: ContainerDep,
    sm: SessionmakerDep,
    _: AdminDep,
    background: BackgroundTasks,
    file: Annotated[UploadFile, File(description="PDF, DOCX или HTML")],
    title: Annotated[str, Form(min_length=1, max_length=512)],
    edition: Annotated[str, Form(min_length=1, max_length=128, description="Редакция")],
    valid_from: Annotated[date | None, Form()] = None,
    valid_to: Annotated[date | None, Form()] = None,
    replaces_id: Annotated[
        uuid.UUID | None,
        Form(description="Какую редакцию заменяет; по умолчанию — активную с тем же названием"),
    ] = None,
) -> DocumentOut:
    limit = c.settings.kb_max_upload_mb * 1024 * 1024
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(413, f"Файл больше {c.settings.kb_max_upload_mb} МБ")
    if not content:
        raise HTTPException(422, "Пустой файл")
    try:
        doc = await _store(c, sm).add(
            NewDocument(
                title=title.strip(),
                edition=edition.strip(),
                file_name=file.filename or "document",
                content=content,
                valid_from=valid_from,
                valid_to=valid_to,
                replaces_id=replaces_id,
            )
        )
    except DocumentError as e:
        raise HTTPException(422, str(e)) from None
    background.add_task(c.indexer.index, str(doc.id))
    return DocumentOut.of(doc)


@router.patch("/kb/documents/{document_id}")
async def set_document_active(
    document_id: uuid.UUID, body: ActiveIn, c: ContainerDep, sm: SessionmakerDep, _: AdminDep
) -> DocumentOut:
    """Включить редакцию (другие редакции того же документа выключатся) или выключить."""
    doc = await _store(c, sm).set_active(document_id, body.is_active)
    if doc is None:
        raise HTTPException(404, "Документ не найден")
    return DocumentOut.of(doc)


@router.post("/kb/documents/{document_id}/reindex", status_code=202)
async def reindex_document(
    document_id: uuid.UUID,
    c: ContainerDep,
    sm: SessionmakerDep,
    _: AdminDep,
    background: BackgroundTasks,
) -> DocumentOut:
    """Переиндексировать документ (после ошибки или смены настроек разбиения)."""
    async with sm() as s:
        doc = await s.get(KbDocument, document_id)
        if doc is None:
            raise HTTPException(404, "Документ не найден")
        doc.index_status = IndexStatus.PENDING
        doc.index_error = None
        await s.commit()
    background.add_task(c.indexer.index, str(document_id))
    return DocumentOut.of(doc)


class ChunkOut(BaseModel):
    ordinal: int
    section_ref: str | None
    text: str


@router.get("/kb/documents/{document_id}/chunks")
async def document_chunks(
    document_id: uuid.UUID, sm: SessionmakerDep, _: AdminDep
) -> list[ChunkOut]:
    """Фрагменты документа — проверить, правильно ли распознаны пункты."""
    async with sm() as s:
        if await s.get(KbDocument, document_id) is None:
            raise HTTPException(404, "Документ не найден")
        rows = (
            await s.scalars(
                select(KbChunk).where(KbChunk.document_id == document_id).order_by(KbChunk.ordinal)
            )
        ).all()
    return [ChunkOut.model_validate(r, from_attributes=True) for r in rows]


class SearchHit(BaseModel):
    document: str
    edition: str
    section: str | None
    score: float
    text: str


@router.get("/kb/search")
async def kb_search(
    c: ContainerDep,
    _: AdminDep,
    q: Annotated[str, Query(min_length=3, max_length=1000)],
) -> list[SearchHit]:
    """Что найдёт база знаний по вопросу (без генерации ответа) — для отладки и наполнения."""
    if c.rag is None:
        raise HTTPException(503, "RAG выключен")
    try:
        ranked = await c.rag.kb.retrieve(q)
    except KnowledgeBaseUnavailableError:
        raise HTTPException(503, "База знаний недоступна") from None
    return [
        SearchHit(
            document=s.cand.title,
            edition=s.cand.edition,
            section=s.cand.section_ref,
            score=round(s.score, 3),
            text=s.cand.text,
        )
        for s in ranked[:10]
    ]


# ---------- FAQ ----------


class FaqIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    alt_questions: list[Annotated[str, Field(min_length=3, max_length=1000)]] = Field(
        default_factory=list, max_length=20
    )
    answer: str = Field(min_length=1, max_length=4000)
    is_active: bool = True


class FaqOut(FaqIn):
    id: uuid.UUID
    updated_at: datetime


def _invalidate_faq(c: ContainerDep) -> None:
    if isinstance(c.services.faq, DbFaq):
        c.services.faq.invalidate()


@router.get("/faq")
async def list_faq(sm: SessionmakerDep, _: AdminDep) -> list[FaqOut]:
    async with sm() as s:
        rows = (await s.scalars(select(FaqEntry).order_by(FaqEntry.question))).all()
    return [FaqOut.model_validate(r, from_attributes=True) for r in rows]


@router.post("/faq", status_code=201)
async def create_faq(body: FaqIn, c: ContainerDep, sm: SessionmakerDep, _: AdminDep) -> FaqOut:
    async with sm() as s:
        row = FaqEntry(**body.model_dump())
        s.add(row)
        await s.commit()
        await s.refresh(row)
    _invalidate_faq(c)
    return FaqOut.model_validate(row, from_attributes=True)


@router.put("/faq/{faq_id}")
async def update_faq(
    faq_id: uuid.UUID, body: FaqIn, c: ContainerDep, sm: SessionmakerDep, _: AdminDep
) -> FaqOut:
    async with sm() as s:
        row = await s.get(FaqEntry, faq_id)
        if row is None:
            raise HTTPException(404, "Запись FAQ не найдена")
        for k, v in body.model_dump().items():
            setattr(row, k, v)
        await s.commit()
        await s.refresh(row)
    _invalidate_faq(c)
    return FaqOut.model_validate(row, from_attributes=True)


@router.delete("/faq/{faq_id}", status_code=204)
async def delete_faq(faq_id: uuid.UUID, c: ContainerDep, sm: SessionmakerDep, _: AdminDep) -> None:
    async with sm() as s:
        row = await s.get(FaqEntry, faq_id)
        if row is None:
            raise HTTPException(404, "Запись FAQ не найдена")
        await s.delete(row)
        await s.commit()
    _invalidate_faq(c)


# ---------- метрики и выгрузка ----------


def _period(date_from: date | None, date_to: date | None) -> tuple[datetime, datetime]:
    """Период по дням включительно, по умолчанию — последние 30 дней."""
    today = datetime.now(UTC).date()
    to = date_to or today
    frm = date_from or to - timedelta(days=29)
    if frm > to:
        raise HTTPException(422, "Начало периода позже конца")
    return (
        datetime.combine(frm, time.min, UTC),
        datetime.combine(to + timedelta(days=1), time.min, UTC),
    )


@router.get("/metrics")
async def metrics(
    sm: SessionmakerDep,
    _: AdminDep,
    date_from: Annotated[date | None, Query(alias="from")] = None,
    date_to: Annotated[date | None, Query(alias="to")] = None,
) -> Metrics:
    """Resolution Rate, CSAT, p50/p95 задержки, передачи оператору, топ тем."""
    return await compute_metrics(sm, *_period(date_from, date_to))


@router.get("/export/dialogs.csv")
async def export_csv(
    c: ContainerDep,
    sm: SessionmakerDep,
    _: AdminDep,
    date_from: Annotated[date | None, Query(alias="from")] = None,
    date_to: Annotated[date | None, Query(alias="to")] = None,
) -> StreamingResponse:
    """Обезличенная выгрузка по диалогам: без текстов, комментариев и ПДн."""
    frm, to = _period(date_from, date_to)
    name = f"dialogs_{frm.date()}_{(to - timedelta(days=1)).date()}.csv"
    return StreamingResponse(
        export_dialogs_csv(sm, frm, to, c.settings.analytics_salt.get_secret_value()),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )
