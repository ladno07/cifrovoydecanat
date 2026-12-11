"""Messages for a VK community, delivered through Bots Long Poll."""

import asyncio
import hashlib
import json
import logging
import secrets
from contextlib import suppress
from urllib.parse import urlsplit

import httpx
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

from app.channels.vk_diagnostics import message_key, observe, store_message
from app.db.models import Channel
from app.dialog.diagnostics import report_stage, request_observer
from app.dialog.messages import Incoming, Outgoing
from app.dialog.orchestrator import Orchestrator
from app.dialog.services import Recipient

log = logging.getLogger(__name__)
API_VERSION = "5.199"
POLL_WAIT = 25
MESSAGE_LIMIT = 4000
REPLY_TTL = 2 * 24 * 60 * 60
BOT_FEATURES_DISABLED = 912
TYPING_DELAY = 0.6
TYPING_INTERVAL = 4


class VkError(RuntimeError):
    def __init__(self, method: str, code: int) -> None:
        super().__init__(f"VK {method}: код {code}")
        self.code = code


def _incoming(event: dict) -> tuple[Incoming, int] | None:
    if event.get("type") != "message_new":
        return None
    raw = event.get("object")
    if not isinstance(raw, dict):
        return None
    message = raw.get("message", raw)
    if not isinstance(message, dict):
        return None
    user, peer = message.get("from_id"), message.get("peer_id")
    message_id = message.get("conversation_message_id") or message.get("id")
    if (
        not isinstance(user, int)
        or user <= 0
        or user != peer
        or not isinstance(message_id, int)
        or message_id <= 0
        or message.get("out")
    ):
        return None
    text = message.get("text", "")
    payload = message.get("payload")
    button = None
    if isinstance(payload, str):
        try:
            data = json.loads(payload)
        except ValueError:
            data = None
        if isinstance(data, dict) and isinstance(data.get("button"), str):
            button = data["button"]
    return Incoming(
        Channel.VK, str(user), text if isinstance(text, str) else "", button
    ), message_id


def _render(message: Outgoing) -> list[dict]:
    text = "\n\n".join([message.text, *(f"{link.title}\n{link.url}" for link in message.links)])
    parts = []
    while len(text) > MESSAGE_LIMIT:
        boundary = text.rfind("\n", 0, MESSAGE_LIMIT)
        if boundary < MESSAGE_LIMIT // 2:
            boundary = text.rfind(" ", MESSAGE_LIMIT // 2, MESSAGE_LIMIT)
        boundary = boundary if boundary > 0 else MESSAGE_LIMIT
        parts.append({"message": text[:boundary]})
        text = text[boundary:].lstrip()
    parts.append({"message": text})
    if message.buttons:
        keyboard = {
            "inline": True,
            "buttons": [
                [
                    {
                        "action": {
                            "type": "text",
                            "label": button.text[:40],
                            "payload": json.dumps({"button": button.data}, ensure_ascii=False),
                        },
                        "color": "secondary",
                    }
                    for button in row
                ]
                for row in message.buttons
            ],
        }
        parts[-1]["keyboard"] = json.dumps(keyboard, ensure_ascii=False)
    return parts


def _random_id(key: str, index: int) -> int:
    digest = hashlib.blake2s(f"{key}:{index}".encode(), digest_size=4).digest()
    return (int.from_bytes(digest, "big") & 0x7FFFFFFF) or 1


class VkBot:
    def __init__(
        self,
        client: httpx.AsyncClient,
        token: str,
        group_id: int,
        redis: Redis,
        orchestrator: Orchestrator,
        *,
        diagnostics_enabled: bool = True,
    ) -> None:
        self._client = client
        self._token = token
        self._group = group_id
        self._redis = redis
        self._orchestrator = orchestrator
        self._diagnostics_enabled = diagnostics_enabled
        self._cursor = f"vk:cursor:{group_id}"

    async def _api(self, method: str, **params) -> dict | int:
        response = await self._client.post(
            f"https://api.vk.com/method/{method}",
            data={"access_token": self._token, "v": API_VERSION, **params},
        )
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            raise VkError(method, int(data["error"]["error_code"]))
        return data["response"]

    async def send(self, recipient: Recipient, message: Outgoing) -> None:
        for part in _render(message):
            await self._send_part(recipient.user_id, secrets.randbelow(2**31 - 1) + 1, part)

    async def _send_part(self, peer_id: str, random_id: int, part: dict) -> None:
        try:
            await self._api("messages.send", peer_id=peer_id, random_id=random_id, **part)
        except VkError as error:
            if error.code != BOT_FEATURES_DISABLED or "keyboard" not in part:
                raise
            log.warning("VK: включите «Возможности ботов»; отправляю ответ без кнопок (код 912)")
            await self._api(
                "messages.send", peer_id=peer_id, random_id=random_id, message=part["message"]
            )

    async def _show_typing(self, peer_id: str) -> None:
        await asyncio.sleep(TYPING_DELAY)
        while True:
            try:
                await self._api("messages.setActivity", peer_id=peer_id, type="typing")
            except (VkError, httpx.HTTPError, ValueError, KeyError) as error:
                log.debug("VK не показал статус набора: %s", type(error).__name__)
                return
            await asyncio.sleep(TYPING_INTERVAL)

    async def _handle(self, event: dict) -> None:
        if event.get("group_id", self._group) != self._group:
            return
        parsed = _incoming(event)
        if parsed is None:
            return
        incoming, message_id = parsed
        key = f"vk:reply:{self._group}:{incoming.user_id}:{message_id}"
        cached = await self._redis.get(key)
        if cached in (b"[]", "[]"):
            return
        history = None
        observer = None
        if self._diagnostics_enabled:
            history = message_key(self._group, incoming.user_id, message_id)
            await store_message(
                self._redis,
                history,
                incoming=incoming.text or incoming.button or "",
                status="processing",
            )
            if cached is None:
                observer = await observe(self._redis, self._group, incoming.user_id, message_id)
        context = request_observer.set(observer)
        try:
            await self._handle_request(incoming, key, cached, history)
        except Exception as error:
            await store_message(self._redis, history, status="retry", error=type(error).__name__)
            await report_stage("error", type(error).__name__)
            raise
        else:
            await report_stage("done")
        finally:
            request_observer.reset(context)

    async def _handle_request(
        self, incoming: Incoming, key: str, cached: bytes | None, history: str | None
    ) -> None:
        if cached is None:
            if incoming.text.strip() or incoming.button:
                typing = asyncio.create_task(self._show_typing(incoming.user_id))
                try:
                    replies = await self._orchestrator.handle(incoming)
                finally:
                    typing.cancel()
                    with suppress(asyncio.CancelledError):
                        await typing
            else:
                replies = [Outgoing("Напишите вопрос текстом или нажмите кнопку.")]
            parts = [part for reply in replies for part in _render(reply)]
            await self._redis.set(key, json.dumps(parts, ensure_ascii=False), ex=REPLY_TTL)
        else:
            parts = json.loads(cached)
        await store_message(
            self._redis,
            history,
            answer="\n\n".join(part["message"] for part in parts),
            status="prepared",
            error="",
        )
        status = "sent" if parts else "no_reply"
        delivery_error = ""
        for index, part in enumerate(parts):
            await report_stage("sending", part["message"])
            try:
                await self._send_part(incoming.user_id, _random_id(key, index), part)
            except VkError as error:
                await report_stage("delivery_error", str(error.code))
                status, delivery_error = "delivery_error", str(error.code)
                if error.code == BOT_FEATURES_DISABLED:
                    log.warning("VK отклонил текстовый ответ; продолжаю опрос (код 912)")
                    break
                if error.code not in {900, 901, 902}:
                    raise
                log.info("VK: получатель запретил сообщения (код %d)", error.code)
                break
            else:
                await report_stage("sent")
        await store_message(self._redis, history, status=status, error=delivery_error)
        await self._redis.set(key, "[]", ex=REPLY_TTL)

    async def poll(self) -> None:
        ts = None
        read_cursor = True
        wait = 1
        server = None
        while True:
            try:
                if read_cursor:
                    ts = await self._redis.get(self._cursor)
                    if isinstance(ts, bytes):
                        ts = ts.decode("ascii")
                    read_cursor = False
                if server is None:
                    server = await self._api("groups.getLongPollServer", group_id=self._group)
                    if not isinstance(server, dict):
                        server = None
                        raise ValueError("Неизвестный ответ groups.getLongPollServer")
                    url = urlsplit(server["server"])
                    host = url.hostname or ""
                    if url.scheme != "https" or not host.endswith((".vk.com", ".vk.ru")):
                        server = None
                        raise ValueError("Неизвестный адрес Long Poll")
                    ts = ts or str(server["ts"])
                    log.info("VK Long Poll подключён")
                response = await self._client.get(
                    server["server"],
                    params={"act": "a_check", "key": server["key"], "ts": ts, "wait": POLL_WAIT},
                    timeout=POLL_WAIT + 10,
                )
                response.raise_for_status()
                data = response.json()
                failure = data.get("failed")
                if failure == 1:
                    ts = str(data["ts"])
                elif failure in {2, 3}:
                    server = None
                    if failure == 3:
                        ts = None
                    await asyncio.sleep(1)
                    continue
                elif failure:
                    server = None
                    raise ValueError(f"Ошибка Long Poll {failure}")
                else:
                    for event in data["updates"]:
                        await self._handle(event)
                    ts = str(data["ts"])
                await self._redis.set(self._cursor, ts)
                wait = 1
            except (
                VkError,
                httpx.HTTPError,
                RedisError,
                SQLAlchemyError,
                ValueError,
                KeyError,
            ) as error:
                # HTTP exceptions may contain the Long Poll key in their request URL.
                log.warning(
                    "VK Long Poll: %s",
                    error if isinstance(error, VkError) else type(error).__name__,
                )
                await asyncio.sleep(wait)
                wait = min(wait * 2, 30)
