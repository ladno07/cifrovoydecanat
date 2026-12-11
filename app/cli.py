"""Служебные команды.

    uv run python -m app.cli create-staff ivanova --name "Иванова А. А." --role operator
    uv run python -m app.cli evaluate-resolution
    uv run python -m app.cli kb-import docs/polozhenie.pdf --title "Положение о …" --edition 2025
    uv run python -m app.cli kb-reindex [--pending | --all]

Пароль спрашивается в терминале и не попадает в историю команд.
"""

import argparse
import asyncio
import getpass
import sys
from datetime import UTC, datetime

from sqlalchemy import text

from app.analytics.resolution import evaluate_resolution
from app.channels.vk_diagnostics_cli import register_vk_commands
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


def _rag():
    from app.llm.client import get_llm
    from app.rag.factory import build_rag

    return build_rag(get_settings(), get_sessionmaker(), get_llm())


async def _kb_import(args: argparse.Namespace) -> int:
    from pathlib import Path

    from app.rag.documents import DocumentError, DocumentStore, NewDocument

    path = Path(args.file)
    store = DocumentStore(get_sessionmaker(), get_settings().kb_storage_dir)
    try:
        doc = await store.add(
            NewDocument(
                title=args.title or path.stem,
                edition=args.edition,
                file_name=path.name,
                content=await asyncio.to_thread(path.read_bytes),
            )
        )
    except DocumentError as e:
        print(e, file=sys.stderr)
        return 1
    await _rag().indexer.index(str(doc.id))
    doc = await store.get(doc.id)
    assert doc is not None
    print(f"{doc.id} {doc.index_status.value} фрагментов: {doc.chunk_count or 0}")
    if doc.index_error:
        print(doc.index_error, file=sys.stderr)
    return 0 if doc.index_status.value == "indexed" else 1


async def _kb_reindex(args: argparse.Namespace) -> int:
    indexer = _rag().indexer
    n = await (indexer.index_pending() if args.pending else indexer.reindex_all(not args.all))
    print(f"Обработано документов: {n}")
    return 0


async def _kb_import_osu(args: argparse.Namespace) -> int:
    if not get_settings().rag_enabled:
        print("Для импорта ОГУ установите RAG_ENABLED=true.", file=sys.stderr)
        return 1
    async with get_engine().begin() as connection:
        locked = await connection.scalar(
            text("SELECT pg_try_advisory_xact_lock(hashtext('dekanat:kb-import-osu'))")
        )
        if not locked:
            print("Импорт ОГУ уже выполняется.", file=sys.stderr)
            return 1
        return await _import_osu_documents(args)


async def _import_osu_documents(args: argparse.Namespace) -> int:
    import httpx

    from app.db.models import IndexStatus
    from app.rag.documents import DocumentError, DocumentStore
    from app.rag.osu import (
        OSU_ATTESTATION,
        OSU_DOCUMENT,
        OSU_SOCIAL_DOCUMENTS,
        OSU_STUDENT_SECTIONS,
        OSU_UNIVERSITY_SECTIONS,
        OSU_VUC,
        OsuDocuments,
        PublishedLink,
        sync_attestation_faq,
    )

    settings = get_settings()
    store = DocumentStore(get_sessionmaker(), settings.kb_storage_dir)
    indexer = _rag().indexer
    failed = False
    async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
        osu = OsuDocuments(client, settings.kb_max_upload_mb * 1024**2)
        sections = [*args.section, *([OSU_SOCIAL_DOCUMENTS] if args.social else [])]
        if args.student_docs:
            sections.extend(OSU_STUDENT_SECTIONS)
        urls = list(args.urls or [OSU_DOCUMENT])
        if args.university_docs:
            urls = [OSU_ATTESTATION, OSU_VUC, *urls]
            sections = [*OSU_UNIVERSITY_SECTIONS, *sections]
        entries = [PublishedLink(url) for url in urls]
        for section in dict.fromkeys(sections):
            try:
                entries.extend(await osu.section_links(section))
            except (DocumentError, httpx.HTTPError) as error:
                print(f"Раздел {section}: {error}", file=sys.stderr)
                failed = True
        unique = {entry.url: entry for entry in entries}
        for url, entry in unique.items():
            try:
                for doc in await osu.read(url, title=entry.title, path=entry.path):
                    try:
                        row = await store.find_import(doc) or await store.add(doc, activate=False)
                    except DocumentError as error:
                        print(f"{doc.source_url}: {error}", file=sys.stderr)
                        failed = True
                        continue
                    if row.index_status != IndexStatus.INDEXED:
                        await indexer.index(str(row.id))
                        row = await store.get(row.id)
                    if row is None or row.index_status != IndexStatus.INDEXED:
                        failed = True
                        detail = row.index_error if row else "документ не найден"
                        print(f"{doc.title}: {detail}", file=sys.stderr)
                        continue
                    if not row.is_active:
                        await store.set_active(row.id, True)
                    if doc.source_url == OSU_ATTESTATION:
                        await sync_attestation_faq(get_sessionmaker(), row.id)
                    print(f"{doc.title} — {row.chunk_count} фрагментов — {doc.source_url}")
            except (DocumentError, httpx.HTTPError) as error:
                print(f"{url}: {error}", file=sys.stderr)
                failed = True
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(prog="app.cli")
    cmds = parser.add_subparsers(dest="cmd", required=True)
    register_vk_commands(cmds)
    p = cmds.add_parser("create-staff", help="создать сотрудника или сменить пароль/роль")
    p.add_argument("login")
    p.add_argument("--name", help="отображаемое имя")
    p.add_argument("--role", choices=[r.value for r in StaffRole], default=StaffRole.OPERATOR)
    p.set_defaults(func=_create_staff)
    p = cmds.add_parser("evaluate-resolution", help="посчитать признак «решён» сейчас")
    p.set_defaults(func=_evaluate)
    p = cmds.add_parser("kb-import", help="загрузить документ в базу знаний и проиндексировать")
    p.add_argument("file")
    p.add_argument("--title", help="название; по умолчанию — имя файла")
    p.add_argument("--edition", required=True, help="редакция, например «от 01.09.2025»")
    p.set_defaults(func=_kb_import)
    p = cmds.add_parser("kb-import-osu", help="импортировать официальные документы ОГУ")
    p.add_argument("urls", nargs="*", help="публичные страницы ОГУ /doc/номер")
    p.add_argument("--social", action="store_true", help="найти положения в разделе /doc/378")
    p.add_argument(
        "--student-docs", action="store_true", help="импортировать учебный и социальный разделы"
    )
    p.add_argument("--section", action="append", default=[], help="найти документы в разделе ОГУ")
    p.add_argument(
        "--university-docs", action="store_true", help="импортировать основные разделы сайта ОГУ"
    )
    p.set_defaults(func=_kb_import_osu)
    p = cmds.add_parser("kb-reindex", help="переиндексировать документы базы знаний")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--pending", action="store_true", help="только ожидающие индексации")
    g.add_argument("--all", action="store_true", help="включая неактивные редакции")
    p.set_defaults(func=_kb_reindex)
    args = parser.parse_args()

    async def run() -> int:
        try:
            return await args.func(args)
        finally:
            await get_engine().dispose()

    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
