"""``api_keys.max_role`` contra Postgres real (migración 0069).

Un administrador crea claves con menos privilegios que él (propias o de otro
usuario); la identidad resuelta lleva el rol rebajado; una clave con tope no
puede crear otra sin él; y la migración sube y baja.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tests.conftest import requires_db

pytestmark = requires_db
BACKEND_DIR = Path(__file__).resolve().parent.parent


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
        user = User(username=f"mr-{uuid.uuid4().hex[:8]}", hashed_password="x", role=role)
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


async def _resolve(raw_key: str):
    from ocabra.api._deps_auth import _resolve_api_key
    from ocabra.database import AsyncSessionLocal

    async with AsyncSessionLocal() as session:
        return await _resolve_api_key(raw_key, session)


def _ctx(user_id, username, role="user", via_api_key=False):
    from ocabra.api._deps_auth import UserContext

    return UserContext(user_id=str(user_id), username=username, role=role, via_api_key=via_api_key)


async def test_admin_crea_una_clave_propia_con_menos_privilegios():
    admin_id, admin_name = await _user("system_admin")
    try:
        transport = ASGITransport(app=_app(_ctx(admin_id, admin_name, "system_admin")))
        async with AsyncClient(transport=transport, base_url="http://t") as client:
            capped = await client.post(
                "/ocabra/auth/keys", json={"name": "glados", "max_role": "model_manager"}
            )
            assert capped.status_code == 201, capped.text
            assert capped.json()["max_role"] == "model_manager"
            full = await client.post("/ocabra/auth/keys", json={"name": "yo"})
            assert full.json()["max_role"] is None
            listed = {
                k["name"]: k["max_role"] for k in (await client.get("/ocabra/auth/keys")).json()
            }
            assert listed == {"glados": "model_manager", "yo": None}

            ctx = await _resolve(capped.json()["key"])
            assert ctx.role == "model_manager" and not ctx.is_admin
            assert (await _resolve(full.json()["key"])).role == "system_admin"

            # Bajar más el tope, y quitarlo.
            key_id = capped.json()["id"]
            lowered = await client.patch(f"/ocabra/auth/keys/{key_id}", json={"max_role": "user"})
            assert lowered.status_code == 200 and lowered.json()["max_role"] == "user"
            assert lowered.json()["request_class"] == "interactive"
            assert (await _resolve(capped.json()["key"])).role == "user"
            cleared = await client.patch(f"/ocabra/auth/keys/{key_id}", json={"max_role": None})
            assert cleared.json()["max_role"] is None
            assert (await _resolve(capped.json()["key"])).role == "system_admin"
            # Cambiar solo la clase no toca el tope.
            await client.patch(f"/ocabra/auth/keys/{key_id}", json={"max_role": "user"})
            only_class = await client.patch(
                f"/ocabra/auth/keys/{key_id}", json={"request_class": "background"}
            )
            assert only_class.json()["max_role"] == "user"
    finally:
        await _cleanup(admin_id)


async def test_nadie_crea_claves_por_encima_de_su_rol():
    user_id, username = await _user("model_manager")
    try:
        transport = ASGITransport(app=_app(_ctx(user_id, username, "model_manager")))
        async with AsyncClient(transport=transport, base_url="http://t") as client:
            res = await client.post(
                "/ocabra/auth/keys", json={"name": "x", "max_role": "system_admin"}
            )
            assert res.status_code == 400
            ok = await client.post("/ocabra/auth/keys", json={"name": "x", "max_role": "user"})
            assert ok.status_code == 201
            up = await client.patch(
                f"/ocabra/auth/keys/{ok.json()['id']}", json={"max_role": "system_admin"}
            )
            assert up.status_code == 400
    finally:
        await _cleanup(user_id)


async def test_una_clave_con_tope_no_crea_otra_sin_el():
    admin_id, admin_name = await _user("system_admin")
    try:
        transport = ASGITransport(app=_app(_ctx(admin_id, admin_name, "system_admin")))
        async with AsyncClient(transport=transport, base_url="http://t") as client:
            capped = await client.post(
                "/ocabra/auth/keys", json={"name": "bot", "max_role": "user"}
            )
        ctx = await _resolve(capped.json()["key"])
        assert ctx.role == "user" and ctx.via_api_key
        transport = ASGITransport(app=_app(ctx))
        async with AsyncClient(transport=transport, base_url="http://t") as client:
            child = await client.post(
                "/ocabra/auth/keys", json={"name": "hija", "expires_in_days": 1}
            )
            assert child.status_code == 201, child.text
            assert child.json()["max_role"] == "user"
            assert (await _resolve(child.json()["key"])).role == "user"
            escalate = await client.post(
                "/ocabra/auth/keys",
                json={"name": "hija2", "expires_in_days": 1, "max_role": "system_admin"},
            )
            assert escalate.status_code == 400
    finally:
        await _cleanup(admin_id)


async def test_admin_crea_y_rebaja_claves_de_otro_usuario():
    admin_id, admin_name = await _user("system_admin")
    target_id, _ = await _user("model_manager")
    try:
        transport = ASGITransport(app=_app(_ctx(admin_id, admin_name, "system_admin")))
        async with AsyncClient(transport=transport, base_url="http://t") as client:
            created = await client.post(
                f"/ocabra/users/{target_id}/keys", json={"name": "corrala", "max_role": "user"}
            )
            assert created.status_code == 201, created.text
            assert created.json()["maxRole"] == "user"
            assert (await _resolve(created.json()["key"])).role == "user"
            too_high = await client.post(
                f"/ocabra/users/{target_id}/keys",
                json={"name": "x", "max_role": "system_admin"},
            )
            assert too_high.status_code == 400

            key_id = created.json()["id"]
            listed = (await client.get(f"/ocabra/users/{target_id}/keys")).json()
            assert [k["max_role"] for k in listed] == ["user"]
            all_keys = {
                k["id"]: k["max_role"] for k in (await client.get("/ocabra/api-keys")).json()
            }
            assert all_keys[key_id] == "user"

            cleared = await client.patch(
                f"/ocabra/users/{target_id}/keys/{key_id}", json={"max_role": None}
            )
            assert cleared.status_code == 200 and cleared.json()["max_role"] is None
            assert (await _resolve(created.json()["key"])).role == "model_manager"
            bad = await client.patch(
                f"/ocabra/users/{target_id}/keys/{key_id}", json={"max_role": "system_admin"}
            )
            assert bad.status_code == 400
    finally:
        await _cleanup(admin_id, target_id)


async def test_la_base_rechaza_un_tope_desconocido():
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey

    user_id, _ = await _user()
    try:
        with pytest.raises(sa.exc.IntegrityError):
            async with AsyncSessionLocal() as session:
                session.add(
                    ApiKey(user_id=user_id, name="x", key_hash=uuid.uuid4().hex,
                           key_prefix="sk", max_role="root")
                )  # fmt: skip
                await session.commit()
    finally:
        await _cleanup(user_id)


async def test_migracion_0069_sube_y_baja():
    """En una base desechable: 0069 → 0068 (sin columna) → 0069."""
    import asyncio
    import os
    import subprocess
    import sys
    from urllib.parse import urlsplit, urlunsplit

    import asyncpg

    from ocabra.config import settings

    parts = urlsplit(settings.database_url.replace("+asyncpg", ""))
    name = f"ocabra_mr{uuid.uuid4().hex[:8]}_test"
    admin_url = urlunsplit(parts._replace(path="/postgres"))
    db_url = urlunsplit(parts._replace(path=f"/{name}"))

    async def run_sql(url: str, sql: str):
        conn = await asyncpg.connect(url)
        try:
            return await conn.fetch(sql)
        finally:
            await conn.close()

    def alembic(*args: str) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "alembic", *args],
            cwd=BACKEND_DIR,
            env={**os.environ,
                 "DATABASE_URL": db_url.replace("postgresql://", "postgresql+asyncpg://", 1)},
            capture_output=True,
            text=True,
        )  # fmt: skip
        assert result.returncode == 0, result.stderr[-3000:]

    columns_sql = (
        "SELECT is_nullable FROM information_schema.columns "
        "WHERE table_name = 'api_keys' AND column_name = 'max_role'"
    )
    await run_sql(admin_url, f'CREATE DATABASE "{name}"')
    try:
        await asyncio.to_thread(alembic, "upgrade", "0069")
        (row,) = await run_sql(db_url, columns_sql)
        assert row["is_nullable"] == "YES"
        await asyncio.to_thread(alembic, "downgrade", "0068")
        assert await run_sql(db_url, columns_sql) == []
        await asyncio.to_thread(alembic, "upgrade", "0069")
        assert len(await run_sql(db_url, columns_sql)) == 1
    finally:
        await run_sql(admin_url, f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
