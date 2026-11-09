"""Привязка канала к учётной записи вуза по одноразовой ссылке (Ф-01).

Пока нет стенда SSO, работает dev-заглушка: вход по идентификатору мок-профиля.
В prod заглушка запрещена; OIDC-клиент появится, когда вуз определится с Keycloak/ADFS.
"""

import html

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse

from app.core.config import get_settings
from app.dialog import texts
from app.dialog.container import Container
from app.dialog.messages import Outgoing

router = APIRouter(prefix="/auth", tags=["auth"])

_PAGE = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Цифровой деканат — вход</title>
<style>body{{font-family:system-ui,sans-serif;max-width:28rem;margin:3rem auto;padding:0 1rem}}
input,button{{font-size:1rem;padding:.5rem;width:100%;box-sizing:border-box;margin:.25rem 0}}
.warn{{background:#fff3cd;padding:.5rem;border-radius:4px}}</style></head><body>{body}</body></html>"""


def _page(body: str, status: int = 200) -> HTMLResponse:
    return HTMLResponse(_PAGE.format(body=body), status_code=status)


def _dev_only() -> None:
    s = get_settings()
    if s.sso_backend != "dev" or s.app_env == "prod":
        raise HTTPException(501, "Вход через SSO вуза ещё не подключён")


def _container(request: Request) -> Container:
    return request.app.state.container


@router.get("/link/{token}", response_class=HTMLResponse)
async def link_form(token: str, request: Request) -> HTMLResponse:
    _dev_only()
    # GET не тратит токен: превью ссылок в мессенджерах тоже делают GET
    if await _container(request).services.links.peek(token) is None:
        return _page("<h1>Ссылка недействительна</h1><p>Запросите новую командой /login.</p>", 410)
    return _page(
        '<h1>Вход</h1><p class="warn">Тестовый вход: стенд SSO вуза ещё не подключён. '
        "Используйте идентификатор синтетического профиля, например S000001.</p>"
        f'<form method="post" action="/auth/link/{html.escape(token)}">'
        '<input name="external_id" placeholder="S000001" required maxlength="64" autofocus>'
        "<button>Войти</button></form>"
    )


@router.post("/link/{token}", response_class=HTMLResponse)
async def link_submit(token: str, request: Request, external_id: str = Form(...)) -> HTMLResponse:
    _dev_only()
    sv = _container(request).services
    profile = await sv.erp.get_student(external_id.strip())
    if profile is None:
        # Токен не тратим: пользователь может исправить опечатку
        if await sv.links.peek(token) is None:
            return _page("<h1>Ссылка недействительна</h1>", 410)
        return _page("<h1>Профиль не найден</h1><p>Вернитесь назад и проверьте номер.</p>", 404)
    req = await sv.links.consume(token)
    if req is None:
        return _page("<h1>Ссылка уже использована или истекла</h1>", 410)
    await sv.accounts.link(req.account_id, profile)
    await sv.notifier.send(req.recipient, Outgoing(texts.LOGIN_DONE))
    return _page("<h1>Готово</h1><p>Аккаунт привязан, можно вернуться в чат.</p>")
