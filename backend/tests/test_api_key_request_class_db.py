"""``api_keys.request_class`` contra Postgres real (migración 0066).

Crear, listar y cambiar la clase de una clave (propia y de otro usuario como
administrador), que la identidad resuelta la lleve, que las claves temporales
de palabras de activación nazcan ``background`` y que la migración suba y baje.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace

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
        user = User(username=f"rc-{uuid.uuid4().hex[:8]}", hashed_password="x", role=role)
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


def _ctx(user_id, username, role="user", via_api_key=False):
    from ocabra.api._deps_auth import UserContext

    return UserContext(
        user_id=str(user_id), username=username, role=role, via_api_key=via_api_key
    )


async def test_clave_propia_se_crea_lista_y_cambia_de_clase():
    from ocabra.api._deps_auth import _resolve_api_key
    from ocabra.database import AsyncSessionLocal

    user_id, username = await _user()
    try:
        transport = ASGITransport(app=_app(_ctx(user_id, username)))
        async with AsyncClient(transport=transport, base_url="http://t") as client:
            created = await client.post(
                "/ocabra/auth/keys", json={"name": "fondo", "request_class": "background"}
            )
            assert created.status_code == 201, created.text
            assert created.json()["request_class"] == "background"
            plain = await client.post("/ocabra/auth/keys", json={"name": "normal"})
            assert plain.json()["request_class"] == "interactive"
            bad = await client.post("/ocabra/auth/keys", json={"name": "x", "request_class": "y"})
            assert bad.status_code == 422

            listed = {k["name"]: k["request_class"] for k in (await client.get("/ocabra/auth/keys")).json()}
            assert listed == {"fondo": "background", "normal": "interactive"}

            async with AsyncSessionLocal() as session:
                ctx = await _resolve_api_key(created.json()["key"], session)
            assert ctx.request_class == "background" and ctx.via_api_key

            key_id = created.json()["id"]
            patched = await client.patch(
                f"/ocabra/auth/keys/{key_id}", json={"request_class": "interactive"}
            )
            assert patched.status_code == 200 and patched.json()["request_class"] == "interactive"
            async with AsyncSessionLocal() as session:
                ctx = await _resolve_api_key(created.json()["key"], session)
            assert ctx.request_class == "interactive"
            missing = await client.patch(
                f"/ocabra/auth/keys/{uuid.uuid4()}", json={"request_class": "background"}
            )
            assert missing.status_code == 404

        # Una clave no puede reclasificarse a sí misma.
        transport = ASGITransport(app=_app(_ctx(user_id, username, via_api_key=True)))
        async with AsyncClient(transport=transport, base_url="http://t") as client:
            denied = await client.patch(
                f"/ocabra/auth/keys/{key_id}", json={"request_class": "background"}
            )
            assert denied.status_code == 403
    finally:
        await _cleanup(user_id)


async def test_administrador_crea_y_cambia_la_clase_de_claves_ajenas():
    admin_id, admin_name = await _user("system_admin")
    target_id, _ = await _user()
    try:
        transport = ASGITransport(app=_app(_ctx(admin_id, admin_name, "system_admin")))
        async with AsyncClient(transport=transport, base_url="http://t") as client:
            created = await client.post(
                f"/ocabra/users/{target_id}/keys",
                json={"name": "bot", "request_class": "background"},
            )
            assert created.status_code == 201, created.text
            assert created.json()["requestClass"] == "background"
            key_id = created.json()["id"]
            listed = (await client.get(f"/ocabra/users/{target_id}/keys")).json()
            assert [k["request_class"] for k in listed] == ["background"]
            all_keys = (await client.get("/ocabra/api-keys")).json()
            assert {k["id"]: k["request_class"] for k in all_keys}[key_id] == "background"
            patched = await client.patch(
                f"/ocabra/users/{target_id}/keys/{key_id}", json={"request_class": "interactive"}
            )
            assert patched.status_code == 200 and patched.json()["request_class"] == "interactive"
            wrong_owner = await client.patch(
                f"/ocabra/users/{admin_id}/keys/{key_id}", json={"request_class": "background"}
            )
            assert wrong_owner.status_code == 404
    finally:
        await _cleanup(admin_id, target_id)


async def test_la_base_rechaza_una_clase_desconocida():
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey

    user_id, _ = await _user()
    try:
        with pytest.raises(sa.exc.IntegrityError):
            async with AsyncSessionLocal() as session:
                session.add(
                    ApiKey(user_id=user_id, name="x", key_hash=uuid.uuid4().hex,
                           key_prefix="sk", request_class="urgent")
                )  # fmt: skip
                await session.commit()
    finally:
        await _cleanup(user_id)


async def test_clave_temporal_de_palabras_de_activacion_nace_de_fondo():
    from ocabra.core import wakeword_manager as wm
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey

    user_id, _ = await _user("model_manager")
    try:
        manager = wm.WakewordManager.__new__(wm.WakewordManager)
        job = SimpleNamespace(created_by=user_id, wake_word="Oye Cabra", config={})
        _, key_id = await manager._mint_job_key(job)
        async with AsyncSessionLocal() as session:
            assert (await session.get(ApiKey, key_id)).request_class == "background"
    finally:
        await _cleanup(user_id)


async def test_migracion_0066_sube_y_baja():
    """En una base desechable: head → 0065 (sin columna) → head (con columna)."""
    import asyncio
    import subprocess
    import sys
    from urllib.parse import urlsplit, urlunsplit

    import asyncpg

    from ocabra.config import settings

    parts = urlsplit(settings.database_url.replace("+asyncpg", ""))
    name = f"ocabra_rc{uuid.uuid4().hex[:8]}_test"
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
            env={**__import__("os").environ,
                 "DATABASE_URL": db_url.replace("postgresql://", "postgresql+asyncpg://", 1)},
            capture_output=True,
            text=True,
        )  # fmt: skip
        assert result.returncode == 0, result.stderr[-3000:]

    columns_sql = (
        "SELECT column_name, column_default FROM information_schema.columns "
        "WHERE table_name = 'api_keys' AND column_name = 'request_class'"
    )
    await run_sql(admin_url, f'CREATE DATABASE "{name}"')
    try:
        await asyncio.to_thread(alembic, "upgrade", "0066")
        (row,) = await run_sql(db_url, columns_sql)
        assert "interactive" in row["column_default"]
        await asyncio.to_thread(alembic, "downgrade", "0065")
        assert await run_sql(db_url, columns_sql) == []
        await asyncio.to_thread(alembic, "upgrade", "0066")
        assert len(await run_sql(db_url, columns_sql)) == 1
    finally:
        await run_sql(admin_url, f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
