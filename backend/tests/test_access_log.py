"""Registro de accesos: usuario + IP real de las acciones del panel y del
gateway de servicios.

2026-12-12: alguien lanzó un prompt en ComfyUI y arrancó A1111 mientras
gemma4 cargaba en la misma GPU, y no había forma de saber quién: el gateway
no registraba usuario, veía la IP del openresty y los logs del api se habían
perdido al recrear el contenedor.
"""

from __future__ import annotations

import importlib
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from ocabra.config import settings
from ocabra.core import access_log


@pytest.fixture
def captured(monkeypatch):
    entries: list[dict] = []
    monkeypatch.setattr(access_log, "record", lambda **kw: entries.append(kw))
    return entries


def _app(user=None, status=200):
    async def endpoint(request: Request):
        if user is not None:
            request.state.auth_user = user
        return JSONResponse({}, status_code=status)

    app = Starlette(
        routes=[
            Route("/ocabra/{rest:path}", endpoint, methods=["GET", "POST", "DELETE"]),
            Route("/v1/{rest:path}", endpoint, methods=["POST"]),
        ]
    )
    app.add_middleware(access_log.AccessLogMiddleware)
    return TestClient(app)


ALICE = SimpleNamespace(
    user_id="11111111-1111-1111-1111-111111111111", username="alice", is_anonymous=False
)


def test_a_panel_action_is_recorded_with_user_and_real_ip(captured):
    client = _app(ALICE)
    client.post("/ocabra/services/comfyui/start", headers={"X-Real-IP": "79.117.1.2"})
    assert len(captured) == 1
    entry = captured[0]
    assert entry["username"] == "alice" and entry["user_id"] == ALICE.user_id
    assert entry["client_ip"] == "79.117.1.2"
    assert entry["path"] == "/ocabra/services/comfyui/start"
    assert entry["event"] == "action" and entry["status"] == 200


def test_reads_and_inference_are_not_panel_actions(captured):
    client = _app(ALICE)
    client.get("/ocabra/services")
    client.post("/v1/chat/completions")
    client.post("/ocabra/models/x/estimate")
    assert captured == []


def test_the_gateway_service_token_is_not_a_person(captured):
    _app(SimpleNamespace(user_id=None, username="__gateway__", is_anonymous=False)).post(
        "/ocabra/services/comfyui/touch"
    )
    assert captured == []


def test_a_refused_action_is_recorded_as_denied(captured):
    _app(None, status=401).delete("/ocabra/models/x")
    assert captured[0]["event"] == "denied"
    assert captured[0]["username"] is None


def test_zero_data_keeps_the_entry_without_the_ip(monkeypatch):
    access_log._pending.clear()
    monkeypatch.setattr(settings, "privacy_mode", "zero_data")
    access_log.record(source="panel", event="action", username="alice", client_ip="1.2.3.4")
    assert access_log._pending[-1]["client_ip"] is None
    assert access_log._pending[-1]["username"] == "alice"
    access_log._pending.clear()


def test_retention_zero_turns_it_off(monkeypatch):
    access_log._pending.clear()
    monkeypatch.setattr(settings, "access_log_retention_days", 0)
    access_log.record(source="panel", event="action", username="alice")
    assert not access_log._pending


@pytest.mark.asyncio
async def test_only_the_gateway_may_send_its_events():
    from ocabra.api.internal.access_log import GatewayAccessBatch, ingest_gateway_events

    with pytest.raises(HTTPException) as exc:
        await ingest_gateway_events(GatewayAccessBatch(events=[]), user=ALICE)
    assert exc.value.status_code == 403


# ── Gateway: real IP only from a trusted proxy ──────────────────────────────


@pytest.fixture
def gateway_audit(monkeypatch):
    gateway_dir = Path(__file__).resolve().parents[2] / "gateway"
    if not (gateway_dir / "audit.py").exists():
        pytest.skip("gateway/ not in this checkout")
    monkeypatch.setenv("GATEWAY_TRUSTED_PROXIES", "10.0.8.5/32")
    monkeypatch.syspath_prepend(str(gateway_dir))
    saved = {name: sys.modules.pop(name) for name in ("config", "audit") if name in sys.modules}
    try:
        yield importlib.import_module("audit")
    finally:
        for name in ("config", "audit"):
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def test_the_gateway_takes_the_real_ip_from_the_front_proxy(gateway_audit):
    headers = {"x-real-ip": "79.117.11.114", "x-forwarded-for": "79.117.11.114"}
    assert gateway_audit.client_ip(headers, "10.0.8.5") == "79.117.11.114"


def test_the_gateway_ignores_forged_headers_from_anyone_else(gateway_audit):
    headers = {"x-real-ip": "1.1.1.1", "x-forwarded-for": "1.1.1.1"}
    assert gateway_audit.client_ip(headers, "192.168.1.50") == "192.168.1.50"


def test_without_x_real_ip_the_rightmost_untrusted_hop_counts(gateway_audit):
    headers = {"x-forwarded-for": "6.6.6.6, 79.117.11.114"}  # 6.6.6.6 forged by the client
    assert gateway_audit.client_ip(headers, "10.0.8.5") == "79.117.11.114"


def test_the_gateway_logs_pages_and_actions_not_assets(gateway_audit):
    kind = gateway_audit.is_page_or_action
    assert kind("POST", "/api/prompt", "*/*") == "action"
    assert kind("GET", "/", "text/html,application/xhtml+xml") == "page"
    assert kind("GET", "/assets/index.js", "text/html") is None
    assert kind("GET", "/api/queue", "application/json") is None


# ── Base de datos ───────────────────────────────────────────────────────────


@pytest.mark.requires_db
@pytest.mark.asyncio
async def test_entries_are_written_queried_and_expire(monkeypatch):
    import sqlalchemy as sa

    from ocabra import database
    from ocabra.db.access_log import AccessLogEntry

    async with database.AsyncSessionLocal() as session:
        await session.execute(sa.delete(AccessLogEntry))
        await session.commit()
    access_log._pending.clear()
    old = datetime.now(UTC) - timedelta(days=settings.access_log_retention_days + 1)
    access_log.record(
        source="gateway",
        event="action",
        username="alice",
        client_ip="79.117.1.2",
        method="POST",
        path="/api/prompt",
        service="comfyui",
        status=200,
    )
    access_log.record(source="panel", event="login", username="bob", client_ip="95.18.1.1", at=old)
    # a user id that does not exist: kept, without the link
    access_log.record(
        source="panel",
        event="action",
        user_id="22222222-2222-2222-2222-222222222222",
        username="ghost",
    )
    assert await access_log.flush() == 3

    found = await access_log.query(service="comfyui")
    assert found["total"] == 1
    assert found["items"][0]["clientIp"] == "79.117.1.2"
    assert (await access_log.query(username="ghost"))["items"][0]["userId"] is None

    assert await access_log.purge_expired() == 1
    assert (await access_log.query(username="bob"))["total"] == 0
