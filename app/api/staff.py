"""Вход сотрудников в панель оператора и админку."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.api.deps import ContainerDep, StaffDep, staff_auth
from app.db.models import StaffRole
from app.operator.staff import LoginLockedError

router = APIRouter(prefix="/staff", tags=["staff"])


class LoginIn(BaseModel):
    login: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class StaffOut(BaseModel):
    login: str
    name: str
    role: StaffRole


class LoginOut(BaseModel):
    token: str
    expires_in: int
    staff: StaffOut


@router.post("/login")
async def login(body: LoginIn, c: ContainerDep) -> LoginOut:
    try:
        result = await staff_auth(c).login(body.login, body.password)
    except LoginLockedError:
        raise HTTPException(429, "Слишком много попыток входа, подождите 15 минут") from None
    if result is None:
        raise HTTPException(401, "Неверный логин или пароль")
    token, sess = result
    return LoginOut(
        token=token,
        expires_in=c.settings.staff_session_ttl_s,
        staff=StaffOut(login=sess.login, name=sess.name, role=sess.role),
    )


@router.post("/logout", status_code=204)
async def logout(
    c: ContainerDep,
    _: StaffDep,
    creds: Annotated[HTTPAuthorizationCredentials, Depends(HTTPBearer())],
) -> None:
    await staff_auth(c).logout(creds.credentials)


@router.get("/me")
async def me(staff: StaffDep) -> StaffOut:
    return StaffOut(login=staff.login, name=staff.name, role=staff.role)
