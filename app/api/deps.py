"""Общие зависимости роутов: контейнер, БД, текущий сотрудник и роль."""

from typing import Annotated

from fastapi import Depends, HTTPException, Request, WebSocket
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import StaffRole
from app.dialog.container import Container
from app.operator.staff import StaffAuth, StaffSession

_bearer = HTTPBearer(auto_error=False, description="Токен из POST /staff/login")


def get_container(request: Request) -> Container:
    return request.app.state.container


def ws_container(ws: WebSocket) -> Container:
    return ws.app.state.container


ContainerDep = Annotated[Container, Depends(get_container)]


def get_sessionmaker(c: ContainerDep) -> async_sessionmaker[AsyncSession]:
    if c.sessionmaker is None:
        raise HTTPException(503, "База данных не подключена")
    return c.sessionmaker


SessionmakerDep = Annotated[async_sessionmaker[AsyncSession], Depends(get_sessionmaker)]


def staff_auth(c: Container) -> StaffAuth:
    if c.sessionmaker is None:
        raise HTTPException(503, "База данных не подключена")
    return StaffAuth(c.sessionmaker, c.redis, c.settings.staff_session_ttl_s)


async def current_staff(
    c: ContainerDep,
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> StaffSession:
    if creds is None:
        raise HTTPException(401, "Нужен вход", headers={"WWW-Authenticate": "Bearer"})
    sess = await staff_auth(c).session(creds.credentials)
    if sess is None:
        raise HTTPException(401, "Сессия истекла", headers={"WWW-Authenticate": "Bearer"})
    return sess


StaffDep = Annotated[StaffSession, Depends(current_staff)]


async def require_admin(staff: StaffDep) -> StaffSession:
    if staff.role is not StaffRole.ADMIN:
        raise HTTPException(403, "Нужна роль администратора")
    return staff


AdminDep = Annotated[StaffSession, Depends(require_admin)]
