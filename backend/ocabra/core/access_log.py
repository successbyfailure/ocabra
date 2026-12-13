"""Registro de accesos (tabla ``access_log``): quién y desde qué IP.

``record()`` no toca la base de datos: deja la entrada en una cola que un
bucle vuelca cada pocos segundos (una inserción por tanda), así que se puede
llamar desde un middleware sin frenar la petición. ``purge_expired()`` borra
lo que pasa de ``access_log_retention_days``.

Nunca se guarda el cuerpo de una petición, solo método, ruta y resultado. En
modo ``zero_data`` no se guarda la IP.
"""

from __future__ import annotations

import asyncio
import uuid
from collections import deque
from datetime import UTC, datetime, timedelta
from typing import Any

import sqlalchemy as sa
import structlog

from ocabra import database
from ocabra.config import settings

logger = structlog.get_logger(__name__)

#: Tope de entradas pendientes de volcar (si la BD no responde, lo más viejo
#: se pierde antes que crecer sin límite).
MAX_PENDING = 5000
FLUSH_INTERVAL_S = 3.0

EVENTS = (
    "login",
    "login_failed",
    "logout",
    "action",
    "page",
    "websocket",
    "service_start",
    "denied",
)
SOURCES = ("panel", "gateway", "oidc")

_pending: deque[dict[str, Any]] = deque(maxlen=MAX_PENDING)


def _clip(value: Any, size: int) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text[:size] or None


def _as_uuid(value: Any) -> uuid.UUID | None:
    if not value:
        return None
    try:
        return uuid.UUID(str(value))
    except (TypeError, ValueError):
        return None


def record(
    *,
    source: str,
    event: str,
    user_id: Any = None,
    username: str | None = None,
    client_ip: str | None = None,
    method: str | None = None,
    path: str | None = None,
    service: str | None = None,
    status: int | None = None,
    user_agent: str | None = None,
    at: datetime | None = None,
) -> None:
    """Queue one entry (written within ``FLUSH_INTERVAL_S``)."""
    from ocabra.core import privacy

    if settings.access_log_retention_days <= 0:
        return
    _pending.append(
        {
            "id": uuid.uuid4(),
            "at": at or datetime.now(UTC),
            "source": source if source in SOURCES else "panel",
            "event": event if event in EVENTS else "action",
            "user_id": _as_uuid(user_id),
            "username": _clip(username, 128),
            "client_ip": None if privacy.zero_data() else _clip(client_ip, 64),
            "method": _clip(method, 10),
            "path": _clip(path, 512),
            "service": _clip(service, 64),
            "status": int(status) if isinstance(status, int) else None,
            "user_agent": _clip(user_agent, 256),
        }
    )


async def flush() -> int:
    """Write what is queued. Returns the rows written."""
    from ocabra.db.access_log import AccessLogEntry

    if not _pending:
        return 0
    rows = []
    while _pending:
        rows.append(_pending.popleft())
    try:
        async with database.AsyncSessionLocal() as session:
            # A user deleted between the request and the flush: keep the
            # entry without the link (the name is still there).
            known = set()
            ids = {r["user_id"] for r in rows if r["user_id"] is not None}
            if ids:
                from ocabra.db.auth import User

                result = await session.execute(
                    sa.select(User.id, User.username).where(User.id.in_(ids))
                )
                names = {row.id: row.username for row in result}
                known = set(names)
            for r in rows:
                if r["user_id"] is not None and r["user_id"] not in known:
                    r["user_id"] = None
                elif r["user_id"] is not None and not r["username"]:
                    r["username"] = names[r["user_id"]]
            await session.execute(sa.insert(AccessLogEntry), rows)
            await session.commit()
    except Exception as exc:  # noqa: BLE001 - never break a request for the log
        logger.warning("access_log_flush_failed", rows=len(rows), error=str(exc)[:200])
        return 0
    return len(rows)


async def purge_expired() -> int:
    from ocabra.db.access_log import AccessLogEntry

    days = settings.access_log_retention_days
    if days <= 0:
        return 0
    cutoff = datetime.now(UTC) - timedelta(days=days)
    async with database.AsyncSessionLocal() as session:
        result = await session.execute(sa.delete(AccessLogEntry).where(AccessLogEntry.at < cutoff))
        await session.commit()
    return int(result.rowcount or 0)


async def access_log_loop(stop_event: asyncio.Event) -> None:
    """Flush every few seconds; purge expired entries once an hour."""
    next_purge = 0.0
    loop = asyncio.get_running_loop()
    while not stop_event.is_set():
        await flush()
        if loop.time() >= next_purge:
            try:
                removed = await purge_expired()
                if removed:
                    logger.info("access_log_purged", removed=removed)
            except Exception as exc:  # noqa: BLE001
                logger.warning("access_log_purge_failed", error=str(exc)[:200])
            next_purge = loop.time() + 3600
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=FLUSH_INTERVAL_S)
        except TimeoutError:
            continue
    await flush()


async def query(
    *,
    from_dt: datetime | None = None,
    to_dt: datetime | None = None,
    username: str | None = None,
    client_ip: str | None = None,
    source: str | None = None,
    service: str | None = None,
    event: str | None = None,
    limit: int = 200,
    offset: int = 0,
) -> dict[str, Any]:
    from ocabra.db.access_log import AccessLogEntry as A

    await flush()
    cond = []
    if from_dt is not None:
        cond.append(A.at >= from_dt)
    if to_dt is not None:
        cond.append(A.at <= to_dt)
    if username:
        cond.append(A.username.ilike(f"%{username}%"))
    if client_ip:
        cond.append(A.client_ip.like(f"{client_ip}%"))
    if source:
        cond.append(A.source == source)
    if service:
        cond.append(A.service == service)
    if event:
        cond.append(A.event == event)
    limit = max(1, min(int(limit), 1000))
    async with database.AsyncSessionLocal() as session:
        total = (
            await session.execute(sa.select(sa.func.count()).select_from(A).where(*cond))
        ).scalar_one()
        rows = (
            (
                await session.execute(
                    sa.select(A).where(*cond).order_by(A.at.desc()).limit(limit).offset(offset)
                )
            )
            .scalars()
            .all()
        )
    return {
        "total": int(total),
        "items": [
            {
                "id": str(r.id),
                "at": r.at.isoformat(),
                "source": r.source,
                "event": r.event,
                "userId": str(r.user_id) if r.user_id else None,
                "username": r.username,
                "clientIp": r.client_ip,
                "method": r.method,
                "path": r.path,
                "service": r.service,
                "status": r.status,
                "userAgent": r.user_agent,
            }
            for r in rows
        ],
    }


def client_ip_of(headers: Any, peer: str | None) -> str | None:
    """The client IP as the api sees it: Caddy overwrites ``X-Real-IP`` with
    the address it resolved (through the trusted openresty)."""
    real = (headers.get("x-real-ip") or "").strip()
    return real[:64] or peer


_MUTATING = frozenset({"POST", "PUT", "PATCH", "DELETE"})
#: Read-only calculations the editor fires on every change: not actions.
_QUIET_SUFFIXES = ("/estimate", "/preview", "/auto-placement")
#: Recorded by their own handler (with the username tried) or by the gateway.
_OWN_HANDLER = ("/ocabra/auth/login", "/ocabra/auth/logout", "/ocabra/access-log")
#: Identities that are not a person: the gateway (it records its own users)
#: and the api calling itself (batches).
_NOT_PEOPLE = frozenset({"__gateway__"})


def _is_panel_action(method: str, path: str) -> bool:
    if method not in _MUTATING or not path.startswith("/ocabra/"):
        return False
    if path.startswith(_OWN_HANDLER):
        return False
    return not path.endswith(_QUIET_SUFFIXES)


class AccessLogMiddleware:
    """Pure ASGI: every panel action (``POST/PUT/PATCH/DELETE /ocabra/*``)
    with the user who made it, the real IP and the status code."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "")
        path = scope.get("path", "")
        if not _is_panel_action(method, path):
            await self.app(scope, receive, send)
            return
        status: dict[str, int] = {}

        async def capture(message: dict) -> None:
            if message.get("type") == "http.response.start":
                status["code"] = int(message.get("status", 0))
            await send(message)

        try:
            await self.app(scope, receive, capture)
        finally:
            try:
                self._record(scope, method, path, status.get("code", 500))
            except Exception as exc:  # noqa: BLE001
                logger.warning("access_log_record_failed", error=str(exc)[:200])

    @staticmethod
    def _record(scope: dict, method: str, path: str, code: int) -> None:
        user = (scope.get("state") or {}).get("auth_user")
        username = getattr(user, "username", None)
        if username in _NOT_PEOPLE:
            return
        headers = {
            k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers") or []
        }
        client = scope.get("client")
        peer = client[0] if client else None
        anonymous = user is None or getattr(user, "is_anonymous", False)
        record(
            source="panel",
            event="denied" if code in (401, 403) else "action",
            user_id=None if anonymous else getattr(user, "user_id", None),
            username=None if anonymous else username,
            client_ip=client_ip_of(headers, peer),
            method=method,
            path=path,
            status=code,
            user_agent=headers.get("user-agent"),
        )
