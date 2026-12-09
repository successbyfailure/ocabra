"""Scopes de API keys (core/api_key_scopes.py) y su aplicación en la autenticación."""

from __future__ import annotations

import pytest
from fastapi import Depends, FastAPI, HTTPException, WebSocket
from httpx import ASGITransport, AsyncClient

from ocabra.core.api_key_scopes import (
    PRESETS,
    SCOPES,
    ScopeError,
    normalize_scopes,
    scopes_allow,
    scopes_within,
)

# ── normalize_scopes ─────────────────────────────────────────────────────────


def test_none_sigue_siendo_sin_restriccion():
    assert normalize_scopes(None) is None
    assert scopes_allow(None, "DELETE", "/ocabra/users/x")


def test_normaliza_ordena_y_quita_duplicados():
    assert normalize_scopes(["chat", " read ", "chat", "post  /v1/embeddings"]) == [
        "POST /v1/embeddings",
        "chat",
        "read",
    ]


@pytest.mark.parametrize(
    "bad",
    [
        "superpoderes",
        "POST v1/chat",  # sin barra inicial
        "FETCH /v1/models",  # método desconocido
        "GET /health",  # fuera de /v1, /api, /ocabra
        "GET /v1/../ocabra/users",
        "GET /v1//models",
        "GET /v1/mod*",  # solo se admite el comodín /*
    ],
)
def test_rechaza_scopes_invalidos(bad):
    with pytest.raises(ScopeError):
        normalize_scopes([bad])


def test_limite_de_scopes():
    with pytest.raises(ScopeError):
        normalize_scopes([f"GET /v1/files/f{i}" for i in range(70)])


def test_los_presets_solo_usan_scopes_que_existen():
    for scopes in PRESETS.values():
        assert normalize_scopes(list(scopes)) == sorted(scopes)


# ── scopes_allow ─────────────────────────────────────────────────────────────


def test_read_permite_cualquier_get_y_nada_mas():
    assert scopes_allow(["read"], "GET", "/v1/models")
    assert scopes_allow(["read"], "HEAD", "/v1/files/abc/content")
    assert scopes_allow(["read"], "GET", "/ocabra/models")
    assert not scopes_allow(["read"], "POST", "/v1/chat/completions")
    assert not scopes_allow(["read"], "DELETE", "/v1/files/abc")
    assert not scopes_allow(["read"], "PATCH", "/ocabra/models/x")
    assert not scopes_allow(["read"], "WS", "/v1/realtime")


def test_chat_solo_cubre_chat():
    assert scopes_allow(["chat"], "POST", "/v1/chat/completions")
    assert scopes_allow(["chat"], "POST", "/api/chat")
    assert not scopes_allow(["chat"], "POST", "/v1/embeddings")
    assert not scopes_allow(["chat"], "GET", "/v1/models")
    assert not scopes_allow(["chat"], "POST", "/ocabra/auth/keys")


def test_subrutas_y_metodos():
    assert scopes_allow(["files"], "DELETE", "/v1/files/f1")
    assert scopes_allow(["files"], "GET", "/v1/files")
    assert not scopes_allow(["files"], "GET", "/v1/filesystem")  # no es prefijo de ruta
    assert scopes_allow(["models:read"], "GET", "/v1/models/qwen3:8b")
    assert not scopes_allow(["models:read"], "DELETE", "/api/delete")
    assert scopes_allow(["audio"], "WS", "/v1/realtime")
    assert scopes_allow(["admin"], "DELETE", "/ocabra/models/x")
    assert not scopes_allow(["admin"], "POST", "/v1/chat/completions")


def test_reglas_de_endpoint():
    rules = ["POST /v1/chat/completions", "GET /ocabra/stats/*", "* /v1/batches/*"]
    assert scopes_allow(rules, "POST", "/v1/chat/completions")
    assert scopes_allow(rules, "POST", "/v1/chat/completions/")
    assert not scopes_allow(rules, "POST", "/v1/completions")
    assert scopes_allow(rules, "GET", "/ocabra/stats")
    assert scopes_allow(rules, "GET", "/ocabra/stats/recent")
    assert not scopes_allow(rules, "DELETE", "/ocabra/stats/recent")
    assert scopes_allow(rules, "POST", "/v1/batches/b1/cancel")


def test_sin_scopes_solo_puede_preguntar_quien_es():
    assert scopes_allow([], "GET", "/ocabra/auth/me")
    assert not scopes_allow([], "GET", "/v1/models")


# ── scopes_within (una clave que crea otra) ───────────────────────────────────


def test_hija_dentro_de_la_madre():
    assert scopes_within(["chat"], None)
    assert scopes_within(["chat"], ["chat", "read"])
    assert scopes_within([], ["chat"])
    assert scopes_within(["POST /v1/chat/completions"], ["chat"])
    assert scopes_within(["GET /v1/models"], ["read"])
    assert scopes_within(["chat"], ["POST /v1/chat/completions", "POST /v1/completions",
                                    "POST /api/chat", "POST /api/generate"])  # fmt: skip


def test_hija_mas_ancha_que_la_madre():
    assert not scopes_within(None, ["chat"])
    assert not scopes_within(["read"], ["chat"])
    assert not scopes_within(["admin"], ["read"])
    assert not scopes_within(["POST /v1/embeddings"], ["chat"])
    assert not scopes_within(["* /v1/chat/completions"], ["chat"])
    assert not scopes_within(["GET /ocabra/*"], ["read"])  # subárbol: se rechaza


def test_todos_los_scopes_tienen_texto_para_el_panel():
    for scope in SCOPES.values():
        assert scope.label and scope.description


# ── aplicación en get_current_user ───────────────────────────────────────────


def _scoped_ctx(scopes, role="system_admin"):
    from ocabra.api._deps_auth import UserContext

    return UserContext(
        user_id="u1",
        username="admin",
        role=role,
        via_api_key=True,
        api_key_name="limitada",
        key_scopes=scopes,
    )


def _app() -> FastAPI:
    from ocabra.api._deps_auth import get_current_user, require_role

    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(user=Depends(get_current_user)):
        return {"ok": True}

    @app.get("/v1/models")
    async def models(user=Depends(get_current_user)):
        return {"ok": True}

    @app.delete("/ocabra/models/{mid}")
    async def delete_model(mid: str, user=Depends(require_role("system_admin"))):
        return {"ok": True}

    return app


@pytest.fixture
def resolve_key(monkeypatch):
    holder = {}

    async def fake_resolve(raw_key, session):
        return holder.get("ctx")

    monkeypatch.setattr("ocabra.api._deps_auth._resolve_api_key", fake_resolve)
    return holder


async def _call(method, path):
    transport = ASGITransport(app=_app())
    async with AsyncClient(transport=transport, base_url="http://t") as client:
        return await client.request(method, path, headers={"Authorization": "Bearer sk-x"})


async def test_clave_de_solo_lectura_de_un_admin(resolve_key):
    resolve_key["ctx"] = _scoped_ctx(["read"])
    assert (await _call("GET", "/v1/models")).status_code == 200
    denied = await _call("POST", "/v1/chat/completions")
    assert denied.status_code == 403
    assert denied.json()["detail"]["error"]["code"] == "insufficient_scope"
    # El rol de administrador no basta: la clave no tiene «admin».
    assert (await _call("DELETE", "/ocabra/models/x")).status_code == 403


async def test_clave_solo_chat(resolve_key):
    resolve_key["ctx"] = _scoped_ctx(["chat"])
    assert (await _call("POST", "/v1/chat/completions")).status_code == 200
    assert (await _call("GET", "/v1/models")).status_code == 403


async def test_clave_sin_scopes_hereda_todo(resolve_key):
    resolve_key["ctx"] = _scoped_ctx(None)
    assert (await _call("POST", "/v1/chat/completions")).status_code == 200
    assert (await _call("DELETE", "/ocabra/models/x")).status_code == 200


async def test_el_scope_no_sube_el_rol(resolve_key):
    # «admin» deja llegar a /ocabra, pero el rol del dueño sigue mandando.
    resolve_key["ctx"] = _scoped_ctx(["admin"], role="user")
    assert (await _call("DELETE", "/ocabra/models/x")).status_code == 403
    resp = await _call("DELETE", "/ocabra/models/x")
    assert "insufficient_scope" not in resp.text


# ── creación de claves por otra clave ────────────────────────────────────────


def test_resolve_new_key_scopes():
    from ocabra.api.internal.auth import resolve_new_key_scopes

    session_admin = _scoped_ctx(None)
    session_admin.via_api_key = False
    assert resolve_new_key_scopes(None, session_admin) is None
    assert resolve_new_key_scopes(["read"], session_admin) == ["read"]

    scoped = _scoped_ctx(["admin", "chat"])
    assert resolve_new_key_scopes(None, scoped) == ["admin", "chat"]  # hereda
    assert resolve_new_key_scopes(["chat"], scoped) == ["chat"]
    with pytest.raises(HTTPException) as exc:
        resolve_new_key_scopes(["read"], scoped)
    assert exc.value.status_code == 403
    with pytest.raises(HTTPException) as exc:
        resolve_new_key_scopes(["nope"], session_admin)
    assert exc.value.status_code == 400


# ── WebSocket de Realtime ───────────────────────────────────────────────────


async def test_realtime_rechaza_clave_sin_audio(monkeypatch):
    from ocabra.api.openai import realtime

    holder = {"ctx": _scoped_ctx(["chat"])}

    async def fake_resolve(raw_key, session):
        return holder["ctx"]

    monkeypatch.setattr("ocabra.api._deps_auth._resolve_api_key", fake_resolve)

    class _WS:
        headers = {"authorization": "Bearer sk-x"}
        cookies: dict = {}

        class url:  # noqa: N801
            path = "/v1/realtime"

    ws: WebSocket = _WS()  # type: ignore[assignment]
    assert await realtime._authenticate_ws(ws) is None
    holder["ctx"] = _scoped_ctx(["audio"])
    assert (await realtime._authenticate_ws(ws)) is holder["ctx"]


# ── admisión: una clave sin el scope no ocupa hueco ──────────────────────────


async def test_admision_marca_scope_denegado(resolve_key):
    from starlette.requests import Request

    from ocabra.core.admission import resolve_inflight_auth_meta

    def _req(method, path):
        return Request(
            {
                "type": "http",
                "method": method,
                "path": path,
                "headers": [(b"authorization", b"Bearer sk-x")],
                "query_string": b"",
            }
        )

    resolve_key["ctx"] = _scoped_ctx(["read"])
    meta = await resolve_inflight_auth_meta(_req("POST", "/v1/chat/completions"))
    assert meta["scope_denied"] is True
    resolve_key["ctx"] = _scoped_ctx(["chat"])
    meta = await resolve_inflight_auth_meta(_req("POST", "/v1/chat/completions"))
    assert meta["scope_denied"] is False
