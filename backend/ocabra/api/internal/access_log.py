"""Registro de accesos: consulta (admin) e ingesta desde el gateway."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from ocabra.api._deps_auth import UserContext, get_current_user, require_role
from ocabra.core import access_log

router = APIRouter(tags=["access-log"])


class GatewayAccessEvent(BaseModel):
    at: datetime | None = None
    event: Literal[
        "login", "login_failed", "logout", "action", "page", "websocket", "service_start", "denied"
    ]
    user_id: str | None = None
    username: str | None = Field(default=None, max_length=128)
    client_ip: str | None = Field(default=None, max_length=64)
    method: str | None = Field(default=None, max_length=10)
    path: str | None = Field(default=None, max_length=2048)
    service: str | None = Field(default=None, max_length=64)
    status: int | None = None
    user_agent: str | None = Field(default=None, max_length=1024)


class GatewayAccessBatch(BaseModel):
    events: list[GatewayAccessEvent] = Field(default_factory=list, max_length=1000)


@router.post(
    "/access-log/gateway",
    summary="Ingest gateway access events",
    description="Entries from the services gateway (ComfyUI, A1111…). Service token only.",
)
async def ingest_gateway_events(
    body: GatewayAccessBatch,
    user: UserContext = Depends(get_current_user),
) -> dict:
    """Queue the gateway's access events (who opened/used which service and
    from which IP).

    Parameters:
        body: ``{"events": [...]}``; each event has ``event``, ``username``,
            ``user_id``, ``client_ip``, ``method``, ``path``, ``service``,
            ``status``, ``user_agent`` and ``at``.

    Returns:
        ``{"queued": n}``. 403 unless called with the gateway service token.
    """
    if user.username != "__gateway__":
        raise HTTPException(status_code=403, detail="Gateway service token required")
    for e in body.events:
        access_log.record(
            source="gateway",
            event=e.event,
            user_id=e.user_id,
            username=e.username,
            client_ip=e.client_ip,
            method=e.method,
            path=e.path,
            service=e.service,
            status=e.status,
            user_agent=e.user_agent,
            at=e.at,
        )
    return {"queued": len(body.events)}


@router.get(
    "/access-log",
    summary="Access log",
    description="Who did what, from which real IP, in the panel and the services gateway.",
)
async def list_access_log(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    username: str | None = Query(None, max_length=128),
    client_ip: str | None = Query(None, alias="ip", max_length=64),
    source: Literal["panel", "gateway"] | None = None,
    service: str | None = Query(None, max_length=64),
    event: str | None = Query(None, max_length=32),
    limit: int = Query(200, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    _admin: UserContext = Depends(require_role("system_admin")),
) -> dict:
    """List access-log entries, newest first (system_admin only).

    Parameters:
        from, to: time window (ISO 8601).
        username: part of the user name; ip: IP prefix.
        source: ``panel`` or ``gateway``; service: gateway service id;
        event: ``login``, ``login_failed``, ``logout``, ``action``, ``page``,
            ``websocket``, ``service_start`` or ``denied``.
        limit, offset: paging.

    Returns:
        ``{"total": n, "items": [{at, source, event, username, clientIp,
        method, path, service, status, userAgent, ...}]}``.
    """
    return await access_log.query(
        from_dt=from_dt,
        to_dt=to_dt,
        username=username,
        client_ip=client_ip,
        source=source,
        service=service,
        event=event,
        limit=limit,
        offset=offset,
    )
