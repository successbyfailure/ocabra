"""``api_keys.scopes`` contra Postgres real (migración 0070).

Crear claves limitadas (propias y de otro usuario como administrador), que la
identidad resuelta lleve los scopes, editarlos y quitarlos, y que una clave
limitada no pueda crear otra más ancha.
"""

from __future__ import annotations

import uuid

import sqlalchemy as sa
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tests.conftest import requires_db

pytestmark = requires_db


def _app(ctx) -> FastAPI:
    from ocabra.api._deps_auth import get_current_user
    from ocabra.api.internal.auth import router as auth_router
    from ocabra.api.internal.users import router as users_router

    app = FastAPI()
    app.include_router(auth_router, prefix="/ocabra")
    app.include_router(users_router, prefix="/ocabra")
    app.dependency_overrides[get_current_user] = lambda: ctx
    return app


async def _user(role: str = "user"):
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    async with AsyncSessionLocal() as session:
        user = User(username=f"sc-{uuid.uuid4().hex[:8]}", hashed_password="x", role=role)
        session.add(user)
        await session.commit()
        return user.id, user.username


async def _cleanup(*user_ids):
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey, User

    async with AsyncSessionLocal() as session:
        await session.execute(sa.delete(ApiKey).where(ApiKey.user_id.in_(user_ids)))
        await session.execute(sa.delete(User).where(User.id.in_(user_ids)))
        await session.commit()


def _ctx(user_id, username, role="user", via_api_key=False, key_scopes=None):
    from ocabra.api._deps_auth import UserContext

    return UserContext(
        user_id=str(user_id),
        username=username,
        role=role,
        via_api_key=via_api_key,
        key_scopes=key_scopes,
    )


async def _resolve(raw_key):
    from ocabra.api._deps_auth import _resolve_api_key
    from ocabra.database import AsyncSessionLocal

    async with AsyncSessionLocal() as session:
        return await _resolve_api_key(raw_key, session)


async def test_clave_propia_limitada_se_crea_resuelve_edita_y_libera():
    user_id, username = await _user("system_admin")
    try:
        transport = ASGITransport(app=_app(_ctx(user_id, username, "system_admin")))
        async with AsyncClient(transport=transport, base_url="http://t") as client:
            created = await client.post(
                "/ocabra/auth/keys", json={"name": "lectura", "scopes": ["read"]}
            )
            assert created.status_code == 201, created.text
            body = created.json()
            assert body["scopes"] == ["read"]
            ctx = await _resolve(body["key"])
            assert ctx.key_scopes == ["read"] and ctx.role == "system_admin"

            plain = await client.post("/ocabra/auth/keys", json={"name": "todo"})
            assert plain.json()["scopes"] is None
            assert (await _resolve(plain.json()["key"])).key_scopes is None

            bad = await client.post(
                "/ocabra/auth/keys", json={"name": "mal", "scopes": ["superpoderes"]}
            )
            assert bad.status_code == 400

            patched = await client.patch(
                f"/ocabra/auth/keys/{body['id']}",
                json={"scopes": ["chat", "POST /v1/embeddings"]},
            )
            assert patched.status_code == 200, patched.text
            assert patched.json()["scopes"] == ["POST /v1/embeddings", "chat"]
            # Cambiar solo la clase no toca los scopes.
            only_class = await client.patch(
                f"/ocabra/auth/keys/{body['id']}", json={"request_class": "background"}
            )
            assert only_class.json()["scopes"] == ["POST /v1/embeddings", "chat"]
            freed = await client.patch(f"/ocabra/auth/keys/{body['id']}", json={"scopes": None})
            assert freed.json()["scopes"] is None
            assert (await _resolve(body["key"])).key_scopes is None

            listed = (await client.get("/ocabra/auth/keys")).json()
            assert {k["name"]: k["scopes"] for k in listed} == {"lectura": None, "todo": None}

            catalog = (await client.get("/ocabra/auth/scopes")).json()
            assert "read" in {s["id"] for s in catalog["scopes"]}
    finally:
        await _cleanup(user_id)


async def test_admin_crea_clave_limitada_para_otro_usuario():
    admin_id, admin_name = await _user("system_admin")
    target_id, _ = await _user("model_manager")
    try:
        transport = ASGITransport(app=_app(_ctx(admin_id, admin_name, "system_admin")))
        async with AsyncClient(transport=transport, base_url="http://t") as client:
            created = await client.post(
                f"/ocabra/users/{target_id}/keys",
                json={"name": "solo-chat", "scopes": ["chat", "models:read"]},
            )
            assert created.status_code == 201, created.text
            assert created.json()["scopes"] == ["chat", "models:read"]
            key_id = created.json()["id"]
            assert (await _resolve(created.json()["key"])).key_scopes == ["chat", "models:read"]

            patched = await client.patch(
                f"/ocabra/users/{target_id}/keys/{key_id}", json={"scopes": ["read"]}
            )
            assert patched.json()["scopes"] == ["read"]
            listed = (await client.get(f"/ocabra/users/{target_id}/keys")).json()
            assert listed[0]["scopes"] == ["read"]
            all_keys = (await client.get("/ocabra/api-keys")).json()
            assert any(k["id"] == key_id and k["scopes"] == ["read"] for k in all_keys)
    finally:
        await _cleanup(admin_id, target_id)


async def test_clave_limitada_no_crea_claves_mas_anchas():
    user_id, username = await _user("system_admin")
    try:
        parent = _ctx(
            user_id, username, "system_admin", via_api_key=True, key_scopes=["admin", "chat"]
        )
        transport = ASGITransport(app=_app(parent))
        async with AsyncClient(transport=transport, base_url="http://t") as client:
            inherited = await client.post(
                "/ocabra/auth/keys", json={"name": "hija", "expires_in_days": 30}
            )
            assert inherited.status_code == 201, inherited.text
            assert inherited.json()["scopes"] == ["admin", "chat"]
            wider = await client.post(
                "/ocabra/auth/keys",
                json={"name": "ancha", "expires_in_days": 30, "scopes": ["read"]},
            )
            assert wider.status_code == 403
    finally:
        await _cleanup(user_id)
