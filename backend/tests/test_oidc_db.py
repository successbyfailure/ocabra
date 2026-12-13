"""OIDC contra Postgres real y un Keycloak falso (``tests/oidc_fake_provider.py``).

Login del panel (code + PKCE), migración de cuentas existentes por email
verificado y por usuario, alta automática, rol que manda el proveedor,
errores de vuelta a /login y el intercambio de token para integradores.
"""

from __future__ import annotations

import uuid
from urllib.parse import parse_qs, urlparse

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tests.conftest import requires_db
from tests.oidc_fake_provider import CLIENT_ID, ISSUER, FakeProvider

pytestmark = requires_db


@pytest.fixture
def provider(monkeypatch):
    from ocabra.config import settings
    from ocabra.core import oidc

    fake = FakeProvider()
    for name, value in {
        "oidc_enabled": True,
        "oidc_issuer": ISSUER,
        "oidc_client_id": CLIENT_ID,
        "oidc_client_secret": "s3cret",
        "oidc_redirect_uri": "https://ocabra.test/ocabra/auth/oidc/callback",
        "oidc_auto_create": True,
        "oidc_link_by": "email,username",
        "oidc_sync_role": True,
        "oidc_roles_claim": "",
        "oidc_exchange_audience": "ocabra",
        "oidc_exchange_allowed_clients": "",
        "new_user_group_names": [],
    }.items():
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr(oidc, "_http_client", fake.client_factory())
    oidc.reset_cache()
    yield fake
    oidc.reset_cache()


def _app() -> FastAPI:
    from ocabra.api.internal.auth import router as auth_router
    from ocabra.api.internal.oidc import router as oidc_router

    app = FastAPI()
    app.include_router(auth_router, prefix="/ocabra")
    app.include_router(oidc_router, prefix="/ocabra")
    return app


def _client() -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=_app()), base_url="https://ocabra.test")


async def _user(*, username=None, email=None, role="user", active=True, password="x"):
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    async with AsyncSessionLocal() as session:
        user = User(
            username=username or f"oi-{uuid.uuid4().hex[:8]}",
            email=email,
            hashed_password=password,
            role=role,
            is_active=active,
        )
        session.add(user)
        await session.commit()
        return user.id


async def _get_user(**where):
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    async with AsyncSessionLocal() as session:
        cond = [getattr(User, k) == v for k, v in where.items()]
        return (await session.execute(sa.select(User).where(*cond))).scalar_one_or_none()


@pytest.fixture
async def cleanup():
    """Collects usernames/subjects to delete after the test."""
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey, User

    names: list[str] = []
    subs: list[str] = []
    yield names, subs
    async with AsyncSessionLocal() as session:
        ids = (
            (
                await session.execute(
                    sa.select(User.id).where(
                        sa.or_(User.username.in_(names), User.oidc_subject.in_(subs))
                    )
                )
            )
            .scalars()
            .all()
        )
        if ids:
            await session.execute(sa.delete(ApiKey).where(ApiKey.user_id.in_(ids)))
            await session.execute(sa.delete(User).where(User.id.in_(ids)))
        await session.commit()


async def _login(provider: FakeProvider, claims: dict, *, next_path="/models"):
    """Full browser round trip; returns the final callback response."""
    provider.next_claims = claims
    async with _client() as client:
        start = await client.get(
            "/ocabra/auth/oidc/login", params={"next": next_path, "remember": "true"}
        )
        assert start.status_code == 302, start.text
        query = provider.remember_login(start.headers["location"])
        assert start.headers["location"].startswith(f"{ISSUER}/protocol/openid-connect/auth?")
        assert query["code_challenge_method"] == "S256" and query["client_id"] == CLIENT_ID
        return await client.get(
            "/ocabra/auth/oidc/callback", params={"code": "good-code", "state": query["state"]}
        )


def _oidc_error(resp) -> str | None:
    assert resp.status_code == 302
    return parse_qs(urlparse(resp.headers["location"]).query).get("oidc_error", [None])[0]


async def test_config_publica(provider):
    async with _client() as client:
        body = (await client.get("/ocabra/auth/oidc/config")).json()
    assert body["enabled"] is True and body["password_login"] is True


async def test_desactivado_da_404(provider, monkeypatch):
    from ocabra.config import settings

    monkeypatch.setattr(settings, "oidc_enabled", False)
    async with _client() as client:
        assert (await client.get("/ocabra/auth/oidc/login")).status_code == 404
        assert (await client.get("/ocabra/auth/oidc/config")).json()["enabled"] is False


async def test_migra_cuenta_por_email_verificado_y_conserva_la_contrasena(provider, cleanup):
    names, subs = cleanup
    name = f"oi-{uuid.uuid4().hex[:8]}"
    email = f"{name}@example.org"
    sub = str(uuid.uuid4())
    names.append(name)
    await _user(username=name, email=email, password="$2b$12$keepme")

    resp = await _login(
        provider,
        {
            "sub": sub,
            "email": email.upper(),
            "email_verified": True,
            "preferred_username": "otro-nombre",
            "resource_access": {CLIENT_ID: {"roles": ["ocabra-model-manager"]}},
        },
    )
    assert resp.headers["location"] == "/models"
    assert "ocabra_session=" in resp.headers.get("set-cookie", "")
    user = await _get_user(username=name)
    assert user.oidc_subject == sub and user.oidc_issuer == ISSUER
    assert user.hashed_password == "$2b$12$keepme"
    # El rol lo manda el proveedor (aquí, desde el access token).
    assert user.role == "model_manager"

    # Segunda vez: misma cuenta por (iss, sub), aunque cambie el email.
    provider.next_claims = {}
    resp = await _login(provider, {"sub": sub, "email": "nuevo@example.org"})
    assert _oidc_error(resp) is None
    again = await _get_user(oidc_subject=sub)
    assert again.id == user.id and again.role == "user"


async def test_email_sin_verificar_no_vincula_pero_el_usuario_si(provider, cleanup):
    names, subs = cleanup
    name = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(name)
    other = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(other)
    await _user(username=other, email=f"{name}@example.org")
    target = await _user(username=name)
    sub = str(uuid.uuid4())

    resp = await _login(
        provider,
        {
            "sub": sub,
            "email": f"{name}@example.org",
            "email_verified": False,
            "preferred_username": name,
        },
    )
    assert _oidc_error(resp) is None
    assert (await _get_user(oidc_subject=sub)).id == target


async def test_alta_automatica_con_nombre_libre(provider, cleanup):
    names, subs = cleanup
    name = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(name)
    first_sub, second_sub = str(uuid.uuid4()), str(uuid.uuid4())
    subs += [first_sub, second_sub]
    # Una cuenta ya vinculada a otra identidad con ese nombre: es otra persona.
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    async with AsyncSessionLocal() as session:
        session.add(
            User(
                username=name,
                hashed_password="x",
                role="user",
                oidc_issuer=ISSUER,
                oidc_subject=first_sub,
            )
        )
        await session.commit()

    resp = await _login(provider, {"sub": second_sub, "preferred_username": name})
    assert _oidc_error(resp) is None
    created = await _get_user(oidc_subject=second_sub)
    assert created.username == f"{name}-2"
    assert created.role == "user"
    from ocabra.core.auth_manager import verify_password
    from ocabra.core.oidc_users import NO_PASSWORD

    assert created.hashed_password == NO_PASSWORD
    assert verify_password("cualquiera", created.hashed_password) is False


async def test_email_de_cuenta_vinculada_a_otro_es_conflicto(provider, cleanup):
    names, subs = cleanup
    name = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(name)
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    async with AsyncSessionLocal() as session:
        session.add(
            User(
                username=name,
                email=f"{name}@example.org",
                hashed_password="x",
                role="user",
                oidc_issuer=ISSUER,
                oidc_subject=str(uuid.uuid4()),
            )
        )
        await session.commit()
    resp = await _login(
        provider,
        {"sub": str(uuid.uuid4()), "email": f"{name}@example.org", "email_verified": True},
    )
    assert _oidc_error(resp) == "account_conflict"
    assert "ocabra_session=" not in resp.headers.get("set-cookie", "")


async def test_cuenta_desactivada_y_sin_alta(provider, cleanup, monkeypatch):
    from ocabra.config import settings

    names, subs = cleanup
    name = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(name)
    await _user(username=name, active=False)
    resp = await _login(provider, {"sub": str(uuid.uuid4()), "preferred_username": name})
    assert _oidc_error(resp) == "account_disabled"

    monkeypatch.setattr(settings, "oidc_auto_create", False)
    resp = await _login(provider, {"sub": str(uuid.uuid4()), "preferred_username": "nadie-xyz"})
    assert _oidc_error(resp) == "not_registered"


async def test_estado_y_codigo_invalidos(provider):
    async with _client() as client:
        start = await client.get("/ocabra/auth/oidc/login")
        provider.remember_login(start.headers["location"])
        bad_state = await client.get(
            "/ocabra/auth/oidc/callback", params={"code": "good-code", "state": "otro"}
        )
        assert _oidc_error(bad_state) == "state_mismatch"
    async with _client() as client:
        start = await client.get("/ocabra/auth/oidc/login", params={"next": "https://evil.test"})
        query = provider.remember_login(start.headers["location"])
        provider.next_claims = {"sub": "x"}
        bad_code = await client.get(
            "/ocabra/auth/oidc/callback", params={"code": "bad", "state": query["state"]}
        )
        assert _oidc_error(bad_code) == "token_exchange_failed"
        cancelled = await client.get(
            "/ocabra/auth/oidc/callback", params={"error": "access_denied"}
        )
        assert _oidc_error(cancelled) == "provider_error"


async def test_redireccion_abierta_imposible(provider, cleanup):
    names, subs = cleanup
    sub = str(uuid.uuid4())
    subs.append(sub)
    resp = await _login(provider, {"sub": sub}, next_path="//evil.test/x")
    assert resp.headers["location"] == "/"


async def test_intercambio_de_token_da_clave_raiz_que_crea_hijas(provider, cleanup):
    from ocabra.api._deps_auth import _resolve_api_key
    from ocabra.database import AsyncSessionLocal

    names, subs = cleanup
    name = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(name)
    sub = str(uuid.uuid4())
    await _user(username=name)
    token = provider.access_token(
        sub,
        preferred_username=name,
        resource_access={CLIENT_ID: {"roles": ["ocabra-admin"]}},
    )
    async with _client() as client:
        resp = await client.post("/ocabra/auth/oidc/token-exchange", json={"subject_token": token})
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["token_type"] == "Bearer" and body["access_token"].startswith("sk-ocabra-")
        assert body["key"]["name"] == "fulcrum"
        assert body["key"]["origin"] == "oidc_exchange"
        assert body["key"]["parent_key_id"] is None
        assert "keys:manage" in body["key"]["scopes"] and "chat" in body["key"]["scopes"]
        assert body["user"]["username"] == name and body["user"]["role"] == "system_admin"
        assert 29 * 86400 < body["expires_in"] <= 30 * 86400

        # La clave sirve para crear hijas (jerarquía de 0.206).
        child = await client.post(
            "/ocabra/auth/keys",
            json={"name": "fulcrum:c1", "expires_in_days": 7},
            headers={"Authorization": f"Bearer {body['access_token']}"},
        )
        assert child.status_code == 201, child.text
        assert child.json()["parent_key_id"] == body["key"]["id"]

        # Rotar: revoke_previous revoca la anterior con su descendencia.
        again = await client.post(
            "/ocabra/auth/oidc/token-exchange",
            json={"subject_token": token, "revoke_previous": True},
        )
        assert again.status_code == 201 and again.json()["revoked"] == 2
    async with AsyncSessionLocal() as session:
        assert await _resolve_api_key(body["access_token"], session) is None
        assert await _resolve_api_key(child.json()["key"], session) is None
        assert await _resolve_api_key(again.json()["access_token"], session) is not None


async def test_intercambio_rechaza_audiencia_firma_y_cliente(provider, cleanup, monkeypatch):
    from cryptography.hazmat.primitives.asymmetric import rsa

    from ocabra.config import settings

    names, subs = cleanup
    sub = str(uuid.uuid4())
    subs.append(sub)
    async with _client() as client:
        wrong_aud = provider.access_token(sub, aud="account")
        r = await client.post("/ocabra/auth/oidc/token-exchange", json={"subject_token": wrong_aud})
        assert r.status_code == 401

        forged_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        forged = provider.sign({"sub": sub, "aud": "ocabra"}, key=forged_key)
        r = await client.post("/ocabra/auth/oidc/token-exchange", json={"subject_token": forged})
        assert r.status_code == 401

        r = await client.post(
            "/ocabra/auth/oidc/token-exchange",
            json={"subject_token": provider.access_token(sub), "scopes": ["poderes"]},
        )
        assert r.status_code == 400

        monkeypatch.setattr(settings, "oidc_exchange_allowed_clients", "otro-cliente")
        r = await client.post(
            "/ocabra/auth/oidc/token-exchange",
            json={"subject_token": provider.access_token(sub)},
        )
        assert r.status_code == 403
        assert r.json()["detail"]["error"]["code"] == "client_not_allowed"


async def test_admin_desvincula(provider, cleanup):
    from ocabra.api._deps_auth import UserContext, get_current_user
    from ocabra.api.internal.users import router as users_router

    names, subs = cleanup
    sub = str(uuid.uuid4())
    subs.append(sub)
    await _login(provider, {"sub": sub})
    user = await _get_user(oidc_subject=sub)
    names.append(user.username)

    app = FastAPI()
    app.include_router(users_router, prefix="/ocabra")
    admin = UserContext(user_id=str(uuid.uuid4()), username="admin", role="system_admin")
    app.dependency_overrides[get_current_user] = lambda: admin
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        listed = (await client.get(f"/ocabra/users/{user.id}")).json()
        assert listed["oidc_linked"] is True
        r = await client.delete(f"/ocabra/users/{user.id}/oidc")
        assert r.status_code == 200 and r.json()["oidc_linked"] is False
    assert (await _get_user(id=user.id)).oidc_subject is None
