"""Сотрудники: вход по логину и паролю, сессии в Redis, роли (Ф-08).

Локальные учётки — до подключения SSO вуза. Пароль хранится как scrypt-хэш,
токен сессии — только как SHA-256 в Redis.
"""

import json
import uuid
from dataclasses import asdict, dataclass

from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.security import hash_password, new_token, token_key, verify_password
from app.db.models import StaffRole, StaffUser

MAX_FAILED_LOGINS = 5  # за окно блокировки
LOCK_WINDOW_S = 15 * 60


@dataclass(frozen=True, slots=True)
class StaffSession:
    id: str
    login: str
    name: str
    role: StaffRole

    @property
    def is_admin(self) -> bool:
        return self.role is StaffRole.ADMIN


class LoginLockedError(Exception):
    """Слишком много неудачных попыток входа."""


class StaffAuth:
    def __init__(
        self, sessionmaker: async_sessionmaker[AsyncSession], redis: Redis, ttl_s: int
    ) -> None:
        self._sm = sessionmaker
        self._redis = redis
        self._ttl = ttl_s

    async def login(self, login: str, password: str) -> tuple[str, StaffSession] | None:
        fail_key = f"staff:fail:{login.lower()}"
        if int(await self._redis.get(fail_key) or 0) >= MAX_FAILED_LOGINS:
            raise LoginLockedError
        async with self._sm() as s:
            user = await s.scalar(select(StaffUser).where(StaffUser.login == login))
        if user is None or not user.is_active or not verify_password(password, user.password_hash):
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.incr(fail_key)
                pipe.expire(fail_key, LOCK_WINDOW_S)
                await pipe.execute()
            return None
        await self._redis.delete(fail_key)
        sess = StaffSession(str(user.id), user.login, user.display_name, user.role)
        token = new_token()
        payload = {**asdict(sess), "role": sess.role.value}
        await self._redis.set(f"staff:sess:{token_key(token)}", json.dumps(payload), ex=self._ttl)
        return token, sess

    async def session(self, token: str) -> StaffSession | None:
        raw = await self._redis.get(f"staff:sess:{token_key(token)}")
        if raw is None:
            return None
        d = json.loads(raw)
        return StaffSession(d["id"], d["login"], d["name"], StaffRole(d["role"]))

    async def logout(self, token: str) -> None:
        await self._redis.delete(f"staff:sess:{token_key(token)}")


async def create_staff(
    sessionmaker: async_sessionmaker[AsyncSession],
    login: str,
    display_name: str,
    password: str,
    role: StaffRole,
) -> str:
    """Создать сотрудника или сменить пароль/роль существующему."""
    async with sessionmaker() as s:
        user = await s.scalar(select(StaffUser).where(StaffUser.login == login))
        if user is None:
            user = StaffUser(id=uuid.uuid4(), login=login)
            s.add(user)
        user.display_name = display_name
        user.password_hash = hash_password(password)
        user.role = role
        user.is_active = True
        await s.commit()
        return str(user.id)
