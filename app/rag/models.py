"""Эмбеддинги (BGE-M3) и реранкер (bge-reranker-v2-m3) на CPU.

GPU на машине разработки занят LLM, поэтому модели работают на CPU в отдельном потоке.
Модели загружаются лениво при первом обращении (или заранее — `RAG_PRELOAD`).
`EMBEDDING_MODEL` / `RERANKER_MODEL` могут быть локальным путём — для контура без интернета.
"""

import asyncio
import logging
import threading
from typing import Any, Protocol

log = logging.getLogger(__name__)


class Embedder(Protocol):
    dim: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    async def score(self, query: str, texts: list[str]) -> list[float]:
        """Релевантность каждого текста запросу, 0…1."""
        ...


class _Lazy:
    """Загрузка модели один раз, потокобезопасно; вызовы модели — по одному (CPU)."""

    def __init__(self, loader) -> None:
        self._loader = loader
        self._model: Any = None
        self._load_lock = threading.Lock()
        self._run_lock = asyncio.Lock()

    def get(self) -> Any:
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    self._model = self._loader()
        return self._model

    async def run(self, fn, *args, **kwargs):
        async with self._run_lock:
            return await asyncio.to_thread(lambda: fn(self.get(), *args, **kwargs))


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, dim: int, batch_size: int = 16) -> None:
        self.dim = dim
        self.model_name = model_name
        self._batch = batch_size
        self._lazy = _Lazy(self._load)

    def _load(self):
        from sentence_transformers import SentenceTransformer

        log.info("loading embedding model %s (cpu)", self.model_name)
        model = SentenceTransformer(self.model_name, device="cpu")
        # Фрагменты ≤ 1500 символов; длинный контекст BGE-M3 (8192) только тратит память
        model.max_seq_length = 1024
        got = model.get_sentence_embedding_dimension()
        if got != self.dim:
            raise RuntimeError(f"embedding dim {got} != EMBEDDING_DIM {self.dim}")
        return model

    def warm_up(self) -> None:
        self._lazy.get()

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = await self._lazy.run(
            lambda m: m.encode(texts, batch_size=self._batch, normalize_embeddings=True)
        )
        return [v.tolist() for v in vecs]

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]


class CrossEncoderReranker:
    def __init__(self, model_name: str, batch_size: int = 8) -> None:
        self.model_name = model_name
        self._batch = batch_size
        self._lazy = _Lazy(self._load)

    def _load(self):
        import torch
        from sentence_transformers import CrossEncoder

        log.info("loading reranker %s (cpu)", self.model_name)
        return CrossEncoder(
            self.model_name, device="cpu", max_length=1024, activation_fn=torch.nn.Sigmoid()
        )

    def warm_up(self) -> None:
        self._lazy.get()

    async def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        pairs = [(query, t) for t in texts]
        scores = await self._lazy.run(lambda m: m.predict(pairs, batch_size=self._batch))
        return [min(1.0, max(0.0, float(s))) for s in scores]
