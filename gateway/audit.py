"""Access log of the gateway: who (user) did what on which service, and from
which real IP. Events are queued and sent to the api in batches
(``POST /ocabra/access-log/gateway``), never blocking a request. Only method,
path and status: never a request body.
"""
from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
from collections import deque
from datetime import UTC, datetime
from typing import Any

import httpx
from config import GATEWAY_SERVICE_TOKEN, OCABRA_API_URL, TRUSTED_PROXIES

logger = logging.getLogger("gateway.audit")

FLUSH_INTERVAL_S = 3.0
MAX_PENDING = 5000
_pending: deque[dict[str, Any]] = deque(maxlen=MAX_PENDING)

_STATIC = re.compile(
    r"\.(js|mjs|css|map|png|jpe?g|gif|webp|svg|ico|woff2?|ttf|otf|json|wasm)$", re.I
)


def _networks(spec: str) -> list[ipaddress._BaseNetwork]:
    out = []
    for item in re.split(r"[\s,]+", spec or ""):
        if not item:
            continue
        try:
            out.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            logger.warning("bad_trusted_proxy value=%s", item)
    return out


_TRUSTED = _networks(TRUSTED_PROXIES)


def _trusted(addr: str | None) -> bool:
    if not addr:
        return False
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return False
    return any(ip in net for net in _TRUSTED)


def client_ip(headers: Any, peer: str | None) -> str | None:
    """Real client IP. Only a trusted proxy's headers count: its X-Real-IP,
    else the right-most X-Forwarded-For entry that is not a trusted proxy."""
    if not _trusted(peer):
        return peer
    real = (headers.get("x-real-ip") or "").strip()
    if real:
        return real[:64]
    hops = [h.strip() for h in (headers.get("x-forwarded-for") or "").split(",") if h.strip()]
    for hop in reversed(hops):
        if not _trusted(hop):
            return hop[:64]
    return peer


def is_page_or_action(method: str, path: str, accept: str) -> str | None:
    """``page`` for a browser navigation, ``action`` for anything that changes
    something (a ComfyUI prompt, an A1111 txt2img…); None for the rest
    (assets, polling)."""
    if method in ("POST", "PUT", "PATCH", "DELETE"):
        return "action"
    if method == "GET" and "text/html" in accept and not _STATIC.search(path):
        return "page"
    return None


def record(
    event: str,
    *,
    user: dict | None,
    ip: str | None,
    method: str | None = None,
    path: str | None = None,
    service: str | None = None,
    status: int | None = None,
    user_agent: str | None = None,
) -> None:
    _pending.append(
        {
            "at": datetime.now(UTC).isoformat(),
            "event": event,
            "user_id": (user or {}).get("id"),
            "username": (user or {}).get("username"),
            "client_ip": ip,
            "method": method,
            "path": (path or "")[:2048] or None,
            "service": service,
            "status": status,
            "user_agent": (user_agent or "")[:1024] or None,
        }
    )


async def flush() -> None:
    if not _pending or not GATEWAY_SERVICE_TOKEN:
        return
    batch = []
    while _pending and len(batch) < 1000:
        batch.append(_pending.popleft())
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                f"{OCABRA_API_URL}/ocabra/access-log/gateway",
                json={"events": batch},
                headers={"X-Gateway-Token": GATEWAY_SERVICE_TOKEN},
            )
        if r.status_code >= 400:
            logger.warning("access_log_send_failed status=%s", r.status_code)
    except Exception as exc:  # noqa: BLE001 - the log must never break the proxy
        logger.warning("access_log_send_failed error=%s", exc)
        # Put them back (oldest first) for the next attempt.
        for item in reversed(batch):
            _pending.appendleft(item)


async def flush_loop() -> None:
    while True:
        await asyncio.sleep(FLUSH_INTERVAL_S)
        await flush()
