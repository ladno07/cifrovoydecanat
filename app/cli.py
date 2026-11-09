"""Служебные команды.

    uv run python -m app.cli create-staff ivanova --name "Иванова А. А." --role operator
    uv run python -m app.cli evaluate-resolution

Пароль спрашивается в терминале и не попадает в историю команд.
"""

import argparse
import asyncio
import getpass
import sys
from datetime import UTC, datetime

from app.analytics.resolution import evaluate_resolution
from app.core.config import get_settings
from app.db.models import StaffRole
from app.db.session import get_engine, get_sessionmaker
from app.operator.staff import create_staff

MIN_PASSWORD_LEN = 10


async def _create_staff(args: argparse.Namespace) -> int:
    password = getpass.getpass("Пароль: ")
    if len(password) < MIN_PASSWORD_LEN:
        print(f"Пароль короче {MIN_PASSWORD_LEN} символов", file=sys.stderr)
        return 1
    if getpass.getpass("Повторите пароль: ") != password:
        print("Пароли не совпадают", file=sys.stderr)
        return 1
    await create_staff(
        get_sessionmaker(), args.login, args.name or args.login, password, StaffRole(args.role)
    )
    print(f"Сотрудник {args.login} ({args.role}) сохранён")
    return 0


async def _evaluate(_: argparse.Namespace) -> int:
    n = await evaluate_resolution(
        get_sessionmaker(), datetime.now(UTC), get_settings().resolution_window_h
    )
    print(f"Оценено диалогов: {n}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="app.cli")
    cmds = parser.add_subparsers(dest="cmd", required=True)
    p = cmds.add_parser("create-staff", help="создать сотрудника или сменить пароль/роль")
    p.add_argument("login")
    p.add_argument("--name", help="отображаемое имя")
    p.add_argument("--role", choices=[r.value for r in StaffRole], default=StaffRole.OPERATOR)
    p.set_defaults(func=_create_staff)
    p = cmds.add_parser("evaluate-resolution", help="посчитать признак «решён» сейчас")
    p.set_defaults(func=_evaluate)
    args = parser.parse_args()

    async def run() -> int:
        try:
            return await args.func(args)
        finally:
            await get_engine().dispose()

    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
