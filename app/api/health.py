import asyncio

from fastapi import APIRouter, Response, status
from redis.asyncio import Redis
from sqlalchemy import text

from app.core.config import get_settings
from app.db.session import get_engine
from app.llm.client import get_llm

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def live() -> dict[str, str]:
    """Процесс жив (для автоперезапуска контейнера, ТЗ п. 4.2.5)."""
    return {"status": "ok"}


async def _check_db() -> bool:
    try:
        async with get_engine().connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


async def _check_redis() -> bool:
    client = Redis.from_url(get_settings().redis_url)
    try:
        return bool(await client.ping())
    except Exception:
        return False
    finally:
        await client.aclose()


@router.get("/ready")
async def ready(response: Response) -> dict[str, object]:
    """Готовность зависимостей. LLM не обязательна: без неё работают сценарии (п. 4.2.3)."""
    db, redis, llm = await asyncio.gather(_check_db(), _check_redis(), get_llm().is_ready())
    ok = db and redis
    if not ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "ok" if ok else "degraded", "db": db, "redis": redis, "llm": llm}
