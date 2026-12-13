"""Jerarquía de API keys contra Postgres real (migración 0073, ``core/api_key_tree.py``).

Una clave que crea claves queda como madre de ellas. Con una API key solo se
ven y revocan las descendientes propias; con sesión del panel, todo. Revocar
una clave revoca su subárbol. ``keys:manage`` no se hereda.

Las peticiones con clave pasan por el ``get_current_user`` real (cabecera
Bearer), así que también se ejercita ``enforce_key_scopes``.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import sqlalchemy as sa
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tests.conftest import requires_db

pytestmark = requires_db


def _app(session_ctx=None) -> FastAPI:
    from ocabra.api._deps_auth import get_current_user
    from ocabra.api.internal.auth import router as auth_router
    from ocabra.api.internal.users import router as users_router

    app = FastAPI()
    app.include_router(auth_router, prefix="/ocabra")
    app.include_router(users_router, prefix="/ocabra")
    if session_ctx is not None:
        app.dependency_overrides[get_current_user] = lambda: session_ctx
    return app


def _session_client(user_id, username, role="user") -> AsyncClient:
    from ocabra.api._deps_auth import UserContext

    ctx = UserContext(user_id=str(user_id), username=username, role=role)
    return AsyncClient(transport=ASGITransport(app=_app(ctx)), base_url="http://t")


def _key_client(raw_key: str) -> AsyncClient:
    return AsyncClient(
        transport=ASGITransport(app=_app()),
        base_url="http://t",
        headers={"Authorization": f"Bearer {raw_key}"},
    )


async def _user(role: str = "user"):
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    async with AsyncSessionLocal() as session:
        user = User(username=f"kh-{uuid.uuid4().hex[:8]}", hashed_password="x", role=role)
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


async def _resolve(raw_key):
    from ocabra.api._deps_auth import _resolve_api_key
    from ocabra.database import AsyncSessionLocal

    async with AsyncSessionLocal() as session:
        return await _resolve_api_key(raw_key, session)


async def _create(client: AsyncClient, name: str, **extra) -> dict:
    if "expires_in_days" not in extra and "Authorization" in client.headers:
        extra["expires_in_days"] = 30
    resp = await client.post("/ocabra/auth/keys", json={"name": name, **extra})
    assert resp.status_code == 201, resp.text
    return resp.json()


async def test_una_clave_solo_ve_y_revoca_su_descendencia():
    user_id, username = await _user()
    try:
        async with _session_client(user_id, username) as panel:
            fulcrum = await _create(panel, "fulcrum", scopes=["chat", "keys:manage"])
            otra = await _create(panel, "otra-integracion")
            assert fulcrum["parent_key_id"] is None

        async with _key_client(fulcrum["key"]) as fk:
            me = (await fk.get("/ocabra/auth/me")).json()
            assert me["key_id"] == fulcrum["id"] and me["parent_key_id"] is None

            assert (await fk.get("/ocabra/auth/keys")).json() == []
            c1 = await _create(fk, "fulcrum:contenedor-1")
            c2 = await _create(fk, "fulcrum:contenedor-2", scopes=["chat", "keys:manage"])
            assert c1["parent_key_id"] == fulcrum["id"]
            # Sin scopes explícitos hereda los de la madre, menos keys:manage.
            assert c1["scopes"] == ["chat"]
            assert c2["scopes"] == ["chat", "keys:manage"]

        async with _key_client(c2["key"]) as c2k:
            nieta = await _create(c2k, "fulcrum:contenedor-2:sub")
            assert nieta["parent_key_id"] == c2["id"]
            # c2 solo ve a su hija, no a su hermana ni a su madre.
            assert [k["id"] for k in (await c2k.get("/ocabra/auth/keys")).json()] == [nieta["id"]]
            # Ni la madre ni una hermana están a su alcance: 404, como si no existieran.
            assert (await c2k.delete(f"/ocabra/auth/keys/{fulcrum['id']}")).status_code == 404
            assert (await c2k.delete(f"/ocabra/auth/keys/{c1['id']}")).status_code == 404

        async with _key_client(fulcrum["key"]) as fk:
            listed = {
                k["id"]: k["parent_key_id"] for k in (await fk.get("/ocabra/auth/keys")).json()
            }
            # Toda la descendencia (cualquier profundidad) y nada más.
            assert listed == {
                c1["id"]: fulcrum["id"],
                c2["id"]: fulcrum["id"],
                nieta["id"]: c2["id"],
            }
            assert otra["id"] not in listed
            # Las demás claves del usuario no se pueden revocar con esta.
            assert (await fk.delete(f"/ocabra/auth/keys/{otra['id']}")).status_code == 404
            # Revocar una hija revoca a su nieta.
            assert (await fk.delete(f"/ocabra/auth/keys/{c2['id']}")).status_code == 204
        assert await _resolve(c2["key"]) is None
        assert await _resolve(nieta["key"]) is None
        assert await _resolve(c1["key"]) is not None
        assert await _resolve(otra["key"]) is not None

        # Con sesión se ve todo, con su madre.
        async with _session_client(user_id, username) as panel:
            rows = {k["id"]: k for k in (await panel.get("/ocabra/auth/keys")).json()}
            assert set(rows) == {fulcrum["id"], otra["id"], c1["id"], c2["id"], nieta["id"]}
            assert rows[nieta["id"]]["parent_key_id"] == c2["id"]
            assert rows[nieta["id"]]["is_revoked"] is True
    finally:
        await _cleanup(user_id)


async def test_revocar_la_madre_desde_el_panel_revoca_en_cascada():
    user_id, username = await _user()
    try:
        async with _session_client(user_id, username) as panel:
            root = await _create(panel, "fulcrum")
        async with _key_client(root["key"]) as rk:
            child = await _create(rk, "hija", scopes=["keys:manage", "chat"])
        async with _key_client(child["key"]) as ck:
            grandchild = await _create(ck, "nieta")
        async with _session_client(user_id, username) as panel:
            assert (await panel.delete(f"/ocabra/auth/keys/{root['id']}")).status_code == 204
        for raw in (root["key"], child["key"], grandchild["key"]):
            assert await _resolve(raw) is None
    finally:
        await _cleanup(user_id)


async def test_hija_sin_keys_manage_no_gestiona_claves_pero_puede_revocarse():
    user_id, username = await _user()
    try:
        async with _session_client(user_id, username) as panel:
            root = await _create(panel, "integracion")  # sin scopes: todo
        async with _key_client(root["key"]) as rk:
            # Raíz sin scopes: hija sin scopes explícitos → sin límite de
            # endpoints, pero no puede gestionar claves (no lleva keys:manage).
            child = await _create(rk, "contenedor")
            assert child["scopes"] is None
            sibling = await _create(rk, "contenedor-2")
        async with _key_client(child["key"]) as ck:
            assert (await ck.get("/ocabra/auth/keys")).status_code == 403
            denied = await ck.post("/ocabra/auth/keys", json={"name": "x", "expires_in_days": 1})
            assert denied.status_code == 403
            assert denied.json()["detail"]["error"]["code"] == "insufficient_scope"
            assert (await ck.delete(f"/ocabra/auth/keys/{sibling['id']}")).status_code == 403
            assert (await ck.delete("/ocabra/auth/keys/revoked")).status_code == 403
            # Revocarse a sí misma siempre se puede.
            assert (await ck.delete(f"/ocabra/auth/keys/{child['id']}")).status_code == 204
        assert await _resolve(child["key"]) is None
        assert await _resolve(sibling["key"]) is not None
    finally:
        await _cleanup(user_id)


async def test_hija_limitada_sin_keys_manage_la_frena_el_scope():
    user_id, username = await _user()
    try:
        async with _session_client(user_id, username) as panel:
            root = await _create(panel, "fulcrum", scopes=["keys:manage", "chat"])
            # keys:manage solo no da inferencia ni lectura de modelos.
            solo = await _create(panel, "solo-claves", scopes=["keys:manage"])
        async with _key_client(root["key"]) as rk:
            child = await _create(rk, "contenedor")
            assert child["scopes"] == ["chat"]
            # Una hija no puede pedir más que su madre.
            wider = await rk.post(
                "/ocabra/auth/keys",
                json={"name": "ancha", "expires_in_days": 1, "scopes": ["admin"]},
            )
            assert wider.status_code == 403
        async with _key_client(child["key"]) as ck:
            resp = await ck.get("/ocabra/auth/keys")
            assert resp.status_code == 403
            assert resp.json()["detail"]["error"]["code"] == "insufficient_scope"
        async with _key_client(solo["key"]) as sk:
            assert (await sk.get("/ocabra/auth/keys")).status_code == 200
            assert (await sk.get("/ocabra/users")).status_code == 403
    finally:
        await _cleanup(user_id)


async def test_la_hija_no_caduca_despues_que_la_madre():
    user_id, username = await _user()
    try:
        async with _session_client(user_id, username) as panel:
            root = await _create(panel, "fulcrum", expires_in_days=5)
        async with _key_client(root["key"]) as rk:
            child = await _create(rk, "contenedor", expires_in_days=60)
        root_exp = datetime.fromisoformat(root["expires_at"])
        child_exp = datetime.fromisoformat(child["expires_at"])
        assert child_exp == root_exp
        assert child_exp < datetime.now(UTC) + timedelta(days=6)
    finally:
        await _cleanup(user_id)


async def test_purga_con_clave_solo_borra_su_descendencia_revocada():
    user_id, username = await _user()
    try:
        async with _session_client(user_id, username) as panel:
            root = await _create(panel, "fulcrum", scopes=["keys:manage"])
            ajena = await _create(panel, "ajena")
            assert (await panel.delete(f"/ocabra/auth/keys/{ajena['id']}")).status_code == 204
        async with _key_client(root["key"]) as rk:
            child = await _create(rk, "contenedor")
            assert (await rk.delete(f"/ocabra/auth/keys/{child['id']}")).status_code == 204
            purged = await rk.delete("/ocabra/auth/keys/revoked")
            assert purged.status_code == 200 and purged.json() == {"deleted": 1}
        async with _session_client(user_id, username) as panel:
            ids = {k["id"] for k in (await panel.get("/ocabra/auth/keys")).json()}
            # La revocada ajena sigue ahí: con clave no se toca.
            assert ids == {root["id"], ajena["id"]}
    finally:
        await _cleanup(user_id)


async def test_admin_revoca_en_cascada_y_reasigna_el_subarbol():
    admin_id, admin_name = await _user("system_admin")
    owner_id, owner_name = await _user()
    target_id, _ = await _user()
    try:
        async with _session_client(owner_id, owner_name) as panel:
            root = await _create(panel, "fulcrum")
            root2 = await _create(panel, "fulcrum-2")
        async with _key_client(root["key"]) as rk:
            child = await _create(rk, "contenedor", scopes=["chat", "keys:manage"])
        async with _key_client(child["key"]) as ck:
            grandchild = await _create(ck, "sub")
        async with _key_client(root2["key"]) as rk2:
            child2 = await _create(rk2, "contenedor-2")

        async with _session_client(admin_id, admin_name, "system_admin") as admin:
            all_keys = {k["id"]: k for k in (await admin.get("/ocabra/api-keys")).json()}
            assert all_keys[child["id"]]["parent_key_id"] == root["id"]

            # Reasignar la hija: se lleva a su nieta y deja de colgar de su madre.
            moved = await admin.post(
                "/ocabra/api-keys/reassign",
                json={"key_ids": [child["id"]], "target_user_id": str(target_id)},
            )
            assert moved.json()["reassigned"] == 1
            target_keys = {
                k["id"]: k for k in (await admin.get(f"/ocabra/users/{target_id}/keys")).json()
            }
            assert set(target_keys) == {child["id"], grandchild["id"]}
            assert target_keys[child["id"]]["parent_key_id"] is None
            assert target_keys[grandchild["id"]]["parent_key_id"] == child["id"]

            # El admin revoca root2 y cae también su hija.
            resp = await admin.delete(f"/ocabra/users/{owner_id}/keys/{root2['id']}")
            assert resp.status_code == 204
        assert await _resolve(root2["key"]) is None
        assert await _resolve(child2["key"]) is None
        assert await _resolve(root["key"]) is not None
    finally:
        await _cleanup(admin_id, owner_id, target_id)


async def test_borrar_la_fila_madre_borra_las_hijas():
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey

    user_id, username = await _user()
    try:
        async with _session_client(user_id, username) as panel:
            root = await _create(panel, "fulcrum")
        async with _key_client(root["key"]) as rk:
            child = await _create(rk, "contenedor")
        async with _session_client(user_id, username) as panel:
            await panel.delete(f"/ocabra/auth/keys/{root['id']}")
            purged = await panel.delete("/ocabra/auth/keys/revoked")
            assert purged.json()["deleted"] >= 1
        async with AsyncSessionLocal() as session:
            left = await session.execute(
                sa.select(ApiKey.id).where(ApiKey.id.in_([uuid.UUID(child["id"])]))
            )
            assert left.first() is None
    finally:
        await _cleanup(user_id)
