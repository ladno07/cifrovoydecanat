"""Сборка RAG-конвейера из настроек."""

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.models import EMBEDDING_DIM
from app.rag.glossary import Glossary
from app.rag.index import ChunkIndexer, ChunkSearch
from app.rag.models import CrossEncoderReranker, Embedder, Reranker, SentenceTransformerEmbedder
from app.rag.pipeline import ChatModel, RagKnowledgeBase


@dataclass
class Rag:
    kb: RagKnowledgeBase
    indexer: ChunkIndexer
    embedder: Embedder
    reranker: Reranker

    def warm_up(self) -> None:
        """Загрузить модели (блокирующе — вызывать в отдельном потоке)."""
        for m in (self.embedder, self.reranker):
            warm = getattr(m, "warm_up", None)
            if warm:
                warm()


def build_rag(
    settings: Settings,
    sessionmaker: async_sessionmaker[AsyncSession],
    llm: ChatModel,
    *,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> Rag:
    if settings.embedding_dim != EMBEDDING_DIM:
        raise ValueError(
            f"EMBEDDING_DIM={settings.embedding_dim}, а в схеме БД {EMBEDDING_DIM}: "
            "смена модели эмбеддингов = миграция + переиндексация"
        )
    embedder = embedder or SentenceTransformerEmbedder(
        settings.embedding_model, settings.embedding_dim
    )
    reranker = reranker or CrossEncoderReranker(settings.reranker_model)
    kb = RagKnowledgeBase(
        ChunkSearch(sessionmaker),
        embedder,
        reranker,
        llm,
        confidence_threshold=settings.confidence_threshold,
        min_score=settings.rag_min_score,
        top_k=settings.rag_top_k,
        glossary=Glossary.load(settings.rag_glossary_path or None)
        if settings.rag_glossary_enabled
        else None,
        agree_cos=settings.rag_agree_cos,
        agree_boost=settings.rag_agree_boost,
    )
    indexer = ChunkIndexer(sessionmaker, embedder, settings.rag_chunk_chars)
    return Rag(kb, indexer, embedder, reranker)
