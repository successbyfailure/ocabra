"""POST /ocabra/3d/generate: el Playground manda una imagen a TRELLIS.2 (03/12)."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ocabra.api._deps_auth import UserContext, get_current_user
from ocabra.api.internal import mesh3d


class _Services:
    def __init__(self, enabled=True):
        self.state = SimpleNamespace(enabled=enabled)
        self.started = 0
        self.touched = 0
        self.details: list[str] = []

    async def get_state(self, sid):
        return self.state if sid == "trellis2" else None

    async def start_service(self, sid):
        self.started += 1

    async def touch(self, sid, **kw):
        self.touched += 1
        if kw.get("detail"):
            self.details.append(kw["detail"])


def _gradio(handler_log):
    def handler(req: httpx.Request) -> httpx.Response:
        handler_log.append(f"{req.method} {req.url.path}")
        path = req.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if path == "/gradio_api/upload":
            return httpx.Response(200, json=["/tmp/gradio/in.png"])
        if path == "/gradio_api/call/_generate":
            return httpx.Response(200, json={"event_id": "ev1"})
        if path == "/gradio_api/call/_generate/ev1":
            body = (
                "event: generating\ndata: [null, \"Generando\", null, null]\n\n"
                "event: complete\ndata: [{\"path\": \"/tmp/out/model.glb\"}, \"Generado en 74.2s (worker=x)\", null, null]\n\n"
            )
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        if path.startswith("/gradio_api/file="):
            return httpx.Response(200, content=b"glTF-binary")
        return httpx.Response(404)

    return handler


@pytest.fixture
def app(monkeypatch):
    log: list[str] = []
    transport = httpx.MockTransport(_gradio(log))
    monkeypatch.setattr(mesh3d, "_client", lambda timeout: httpx.AsyncClient(transport=transport, base_url="http://t"))
    from ocabra.config import settings

    monkeypatch.setattr(settings, "trellis2_base_url", "http://t")
    application = FastAPI()
    application.include_router(mesh3d.router, prefix="/ocabra")
    services = _Services()
    application.state.service_manager = services
    application.dependency_overrides[get_current_user] = lambda: UserContext(user_id="u", username="u", role="user")
    return application, services, log


def test_genera_el_glb_y_devuelve_los_segundos(app):
    application, services, log = app
    resp = TestClient(application).post("/ocabra/3d/generate", files={"image": ("cubo.png", b"png", "image/png")}, data={"seed": "7"})
    assert resp.status_code == 200, resp.text
    assert resp.content == b"glTF-binary"
    assert resp.headers["content-type"] == "model/gltf-binary"
    assert resp.headers["x-ocabra-seconds"] == "74.2"
    assert "POST /gradio_api/call/_generate" in log and services.touched >= 1
    assert services.started == 0  # ya estaba vivo
    # Cada fase llega al estado del servicio (Servicios y Playground la enseñan).
    assert "Generando" in services.details and services.details[-1].startswith("Generado en 74.2s")


def test_servicio_desactivado_da_409(app):
    application, services, _ = app
    services.state.enabled = False
    resp = TestClient(application).post("/ocabra/3d/generate", files={"image": ("a.png", b"png", "image/png")})
    assert resp.status_code == 409
