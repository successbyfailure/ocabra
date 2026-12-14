"""OIDC contra Postgres real y un Keycloak falso (``tests/oidc_fake_provider.py``).

Sigue los casos que pide la guía del SSO de Makespace: socio activo sin roles,
persona con cada rol asignado, cuenta no socia o suspendida, token de otro
cliente o caducado, cierre de sesión; más la migración de cuentas existentes
(nunca solo por email) y el intercambio de token para integradores.
"""

from __future__ import annotations

import time
import uuid
from urllib.parse import parse_qs, urlparse

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tests.conftest import requires_db
from tests.oidc_fake_provider import CLIENT_ID, ISSUER, FakeProvider

pytestmark = requires_db

MEMBER = {"groups": ["members-active", "/otro"]}


def _roles(*names: str) -> dict:
    return {"resource_access": {CLIENT_ID: {"roles": list(names)}}}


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
        "oidc_link_by": "email+username",
        "oidc_sync_role": True,
        "oidc_roles_claim": "",
        "oidc_admin_roles": "system_admin",
        "oidc_model_manager_roles": "model_manager",
        "oidc_groups_claim": "groups",
        "oidc_required_groups": "members-active",
        "oidc_denied_groups": "members-suspended",
        "oidc_exchange_audience": "ocabra",
        "oidc_exchange_allowed_clients": "",
        "new_user_group_names": [],
        "public_url": "https://ocabra.test",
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


def _client(**kwargs) -> AsyncClient:
    return AsyncClient(
        transport=ASGITransport(app=_app()), base_url="https://ocabra.test", **kwargs
    )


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
    """Usernames and subjects to delete after the test."""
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


async def _login(
    provider: FakeProvider, claims: dict, *, next_path="/models", client=None, **params
):
    """Browser round trip to the provider and back; returns the callback response."""
    provider.next_claims = claims
    own = client is None
    client = client or _client()
    try:
        start = await client.get(
            "/ocabra/auth/oidc/login",
            params={"next": next_path, "remember": "true", **params},
        )
        assert start.status_code == 302, start.text
        location = start.headers["location"]
        if not location.startswith(ISSUER):
            return start  # refused before reaching the provider
        query = provider.remember_login(location)
        assert query["code_challenge_method"] == "S256" and query["client_id"] == CLIENT_ID
        assert query["state"] and query["nonce"]
        return await client.get(
            "/ocabra/auth/oidc/callback", params={"code": "good-code", "state": query["state"]}
        )
    finally:
        if own:
            await client.aclose()


def _oidc_error(resp) -> str | None:
    assert resp.status_code == 302, resp.text
    return parse_qs(urlparse(resp.headers["location"]).query).get("oidc_error", [None])[0]


def _new_sub(subs: list[str]) -> str:
    sub = str(uuid.uuid4())
    subs.append(sub)
    return sub


async def test_config_publica_y_desactivado(provider, monkeypatch):
    from ocabra.config import settings

    async with _client() as client:
        body = (await client.get("/ocabra/auth/oidc/config")).json()
        assert body["enabled"] is True and body["password_login"] is True
        monkeypatch.setattr(settings, "oidc_enabled", False)
        assert (await client.get("/ocabra/auth/oidc/login")).status_code == 404
        assert (await client.get("/ocabra/auth/oidc/callback")).status_code == 404


async def test_socio_activo_sin_roles_entra_como_user(provider, cleanup):
    names, subs = cleanup
    sub = _new_sub(subs)
    resp = await _login(provider, {"sub": sub, "preferred_username": f"oi-{sub[:8]}", **MEMBER})
    assert _oidc_error(resp) is None and resp.headers["location"] == "/models"
    assert "ocabra_session=" in resp.headers.get("set-cookie", "")
    user = await _get_user(oidc_subject=sub)
    assert user.role == "user" and user.oidc_issuer == ISSUER


@pytest.mark.parametrize(
    ("roles", "expected"),
    [
        (("model_manager",), "model_manager"),
        (("system_admin",), "system_admin"),
        (("user", "model_manager", "system_admin"), "system_admin"),  # el de mayor nivel
    ],
)
async def test_cada_rol_asignado_y_se_retira_si_desaparece(provider, cleanup, roles, expected):
    names, subs = cleanup
    sub = _new_sub(subs)
    await _login(provider, {"sub": sub, **MEMBER, **_roles(*roles)})
    assert (await _get_user(oidc_subject=sub)).role == expected
    # En el siguiente login ya no lo tiene: se retira (hay más admins activos).
    await _user(role="system_admin", username=f"oi-adm-{sub[:6]}")
    names.append(f"oi-adm-{sub[:6]}")
    await _login(provider, {"sub": sub, **MEMBER, **_roles("user")})
    assert (await _get_user(oidc_subject=sub)).role == "user"


async def test_no_concede_por_roles_de_reino_ni_de_otros_clientes(provider, cleanup):
    names, subs = cleanup
    sub = _new_sub(subs)
    claims = {
        "sub": sub,
        **MEMBER,
        "realm_access": {"roles": ["system_admin", "ADMIN", "admins"]},
        "resource_access": {"otro-cliente": {"roles": ["system_admin"]}},
        "groups": ["members-active", "board", "infra-admins"],
    }
    await _login(provider, claims)
    assert (await _get_user(oidc_subject=sub)).role == "user"


@pytest.mark.parametrize(
    ("groups", "code"),
    [
        ([], "not_a_member"),
        (["members"], "not_a_member"),
        (["members-active", "members-suspended"], "member_suspended"),
        (["/members-suspended"], "member_suspended"),
    ],
)
async def test_no_socios_y_suspendidos_no_entran(provider, cleanup, groups, code):
    names, subs = cleanup
    sub = _new_sub(subs)
    resp = await _login(provider, {"sub": sub, "groups": groups, **_roles("system_admin")})
    assert _oidc_error(resp) == code
    assert "ocabra_session=" not in resp.headers.get("set-cookie", "")
    assert await _get_user(oidc_subject=sub) is None


async def test_migra_por_usuario_y_email_verificado_y_conserva_la_contrasena(provider, cleanup):
    names, subs = cleanup
    name = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(name)
    sub = _new_sub(subs)
    await _user(username=name, email=f"{name}@example.org", password="$2b$12$keepme")

    resp = await _login(
        provider,
        {
            "sub": sub,
            "preferred_username": name,
            "email": f"{name.upper()}@example.org",
            "email_verified": True,
            **MEMBER,
            **_roles("model_manager"),
        },
    )
    assert _oidc_error(resp) is None
    user = await _get_user(username=name)
    assert user.oidc_subject == sub and user.hashed_password == "$2b$12$keepme"
    assert user.role == "model_manager"
    # Después se reconoce por (iss, sub) aunque cambien email y usuario.
    await _login(provider, {"sub": sub, "preferred_username": "otro", "email": "x@y.z", **MEMBER})
    assert (await _get_user(oidc_subject=sub)).id == user.id


@pytest.mark.parametrize(
    "partial", ["solo_email", "solo_usuario", "solo_usuario_email_sin_verificar"]
)
async def test_coincidencia_parcial_no_vincula_ni_duplica(provider, cleanup, partial):
    names, subs = cleanup
    name = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(name)
    await _user(username=name, email=f"{name}@example.org")
    claims = {"sub": _new_sub(subs), **MEMBER}
    if partial == "solo_email":
        claims |= {
            "preferred_username": "otro-nombre",
            "email": f"{name}@example.org",
            "email_verified": True,
        }
    elif partial == "solo_usuario":
        claims |= {"preferred_username": name, "email": "otro@example.org", "email_verified": True}
    else:
        claims |= {
            "preferred_username": name,
            "email": "otro@example.org",
            "email_verified": False,
        }
    resp = await _login(provider, claims)
    assert _oidc_error(resp) == "link_required"
    assert await _get_user(oidc_subject=claims["sub"]) is None
    assert (await _get_user(username=name)).oidc_subject is None


async def test_usuario_y_email_sin_verificar_vincula(provider, cleanup):
    """Las cuentas locales nunca verificaron su email: si coinciden usuario y
    email (sin distinguir mayúsculas), se vincula aunque el proveedor no lo
    marque como verificado."""
    names, subs = cleanup
    name = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(name)
    await _user(username=name, email=f"{name.upper()}@Example.org")
    claims = {
        "sub": _new_sub(subs),
        "preferred_username": name,
        "email": f"{name}@example.org",
        "email_verified": False,
        **MEMBER,
    }
    resp = await _login(provider, claims)
    assert _oidc_error(resp) is None
    assert (await _get_user(username=name)).oidc_subject == claims["sub"]


@pytest.mark.parametrize("verified", [True, False])
async def test_usuario_igual_al_email_vincula_si_esta_verificado(provider, cleanup, verified):
    """En el SSO de Makespace el usuario es el email: no hay usuario aparte
    con el que comparar, así que vincula el email verificado (y solo él)."""
    names, subs = cleanup
    name = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(name)
    await _user(username=name, email=f"{name}@example.org")
    claims = {
        "sub": _new_sub(subs),
        "preferred_username": f"{name.upper()}@example.org",
        "email": f"{name}@example.org",
        "email_verified": verified,
        **MEMBER,
    }
    resp = await _login(provider, claims)
    if verified:
        assert _oidc_error(resp) is None
        assert (await _get_user(username=name)).oidc_subject == claims["sub"]
    else:
        assert _oidc_error(resp) == "link_required"
        assert (await _get_user(username=name)).oidc_subject is None


async def test_vincular_desde_la_sesion_con_contrasena(provider, cleanup):
    from ocabra.core.auth_manager import create_access_token

    names, subs = cleanup
    name = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(name)
    user_id = await _user(username=name, email=f"{name}@old.example.org")
    sub = _new_sub(subs)

    # Sin sesión: no se puede vincular.
    resp = await _login(provider, {"sub": sub, **MEMBER}, link="true")
    assert _oidc_error(resp) == "session_required"

    cookie = create_access_token(user_id=str(user_id), role="user")
    async with _client(cookies={"ocabra_session": cookie}) as client:
        resp = await _login(
            provider,
            {
                "sub": sub,
                "preferred_username": "nombre-en-keycloak",
                **MEMBER,
                **_roles("model_manager"),
            },
            next_path="/api-keys",
            client=client,
            link="true",
        )
        assert _oidc_error(resp) is None and resp.headers["location"] == "/api-keys"
    user = await _get_user(id=user_id)
    assert user.oidc_subject == sub and user.role == "model_manager"

    # Otra persona no puede llevarse esa identidad a su cuenta.
    other_name = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(other_name)
    other_id = await _user(username=other_name)
    cookie = create_access_token(user_id=str(other_id), role="user")
    async with _client(cookies={"ocabra_session": cookie}) as client:
        resp = await _login(
            provider, {"sub": sub, **MEMBER}, next_path="/api-keys", client=client, link="true"
        )
    assert resp.headers["location"].startswith("/api-keys?")
    assert _oidc_error(resp) == "account_conflict"

    # Y un no socio no puede vincular.
    third = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(third)
    third_id = await _user(username=third)
    cookie = create_access_token(user_id=str(third_id), role="user")
    async with _client(cookies={"ocabra_session": cookie}) as client:
        resp = await _login(
            provider, {"sub": _new_sub(subs), "groups": []}, client=client, link="true"
        )
    assert _oidc_error(resp) == "not_a_member"
    assert (await _get_user(id=third_id)).oidc_subject is None


async def test_alta_automatica_con_nombre_libre(provider, cleanup):
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    names, subs = cleanup
    name = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(name)
    first, second = _new_sub(subs), _new_sub(subs)
    async with AsyncSessionLocal() as session:
        session.add(
            User(
                username=name,
                hashed_password="x",
                role="user",
                oidc_issuer=ISSUER,
                oidc_subject=first,
            )
        )
        await session.commit()
    resp = await _login(provider, {"sub": second, "preferred_username": name, **MEMBER})
    assert _oidc_error(resp) is None
    created = await _get_user(oidc_subject=second)
    assert created.username == f"{name}-2"

    from ocabra.core.auth_manager import verify_password
    from ocabra.core.oidc_users import NO_PASSWORD

    assert created.hashed_password == NO_PASSWORD
    assert verify_password("cualquiera", created.hashed_password) is False


async def test_conflicto_desactivada_y_sin_alta(provider, cleanup, monkeypatch):
    from ocabra.config import settings
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    names, subs = cleanup
    linked = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(linked)
    async with AsyncSessionLocal() as session:
        session.add(
            User(
                username=linked,
                email=f"{linked}@example.org",
                hashed_password="x",
                role="user",
                oidc_issuer=ISSUER,
                oidc_subject=str(uuid.uuid4()),
            )
        )
        await session.commit()
    resp = await _login(
        provider,
        {"sub": _new_sub(subs), "email": f"{linked}@example.org", "email_verified": True, **MEMBER},
    )
    assert _oidc_error(resp) == "account_conflict"

    off = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(off)
    await _user(username=off, email=f"{off}@example.org", active=False)
    resp = await _login(
        provider,
        {
            "sub": _new_sub(subs),
            "preferred_username": off,
            "email": f"{off}@example.org",
            "email_verified": True,
            **MEMBER,
        },
    )
    assert _oidc_error(resp) == "account_disabled"

    monkeypatch.setattr(settings, "oidc_auto_create", False)
    resp = await _login(
        provider, {"sub": _new_sub(subs), "preferred_username": "nadie-xyz", **MEMBER}
    )
    assert _oidc_error(resp) == "not_registered"


async def test_estado_codigo_y_redireccion(provider, cleanup):
    names, subs = cleanup
    async with _client() as client:
        start = await client.get("/ocabra/auth/oidc/login")
        provider.remember_login(start.headers["location"])
        bad_state = await client.get(
            "/ocabra/auth/oidc/callback", params={"code": "good-code", "state": "otro"}
        )
        assert _oidc_error(bad_state) == "state_mismatch"
    async with _client() as client:
        start = await client.get("/ocabra/auth/oidc/login")
        query = provider.remember_login(start.headers["location"])
        provider.next_claims = {"sub": "x", **MEMBER}
        bad_code = await client.get(
            "/ocabra/auth/oidc/callback", params={"code": "bad", "state": query["state"]}
        )
        assert _oidc_error(bad_code) == "token_exchange_failed"
        cancelled = await client.get(
            "/ocabra/auth/oidc/callback", params={"error": "access_denied"}
        )
        assert _oidc_error(cancelled) == "provider_error"
    resp = await _login(provider, {"sub": _new_sub(subs), **MEMBER}, next_path="//evil.test/x")
    assert resp.headers["location"] == "/"


async def test_cierre_de_sesion_tambien_en_el_proveedor(provider, cleanup):
    names, subs = cleanup
    async with _client() as client:
        resp = await _login(provider, {"sub": _new_sub(subs), **MEMBER}, client=client)
        assert "ocabra_session=" in resp.headers.get("set-cookie", "")
        out = await client.post("/ocabra/auth/logout")
        body = out.json()
        assert body["ok"] is True
        url = urlparse(body["end_session_url"])
        assert (
            f"{url.scheme}://{url.netloc}{url.path}" == f"{ISSUER}/protocol/openid-connect/logout"
        )
        q = parse_qs(url.query)
        assert q["client_id"] == [CLIENT_ID]
        assert q["post_logout_redirect_uri"] == ["https://ocabra.test/login"]
        assert 'ocabra_session=""' in out.headers.get(
            "set-cookie", ""
        ) or "Max-Age=0" in out.headers.get("set-cookie", "")
    # Una sesión con contraseña no manda al proveedor.
    from ocabra.core.auth_manager import create_access_token

    name = f"oi-{uuid.uuid4().hex[:8]}"
    names.append(name)
    uid = await _user(username=name)
    async with _client(cookies={"ocabra_session": create_access_token(str(uid), "user")}) as client:
        assert "end_session_url" not in (await client.post("/ocabra/auth/logout")).json()


async def test_intercambio_de_token_da_clave_raiz_que_crea_hijas(provider, cleanup):
    from ocabra.api._deps_auth import _resolve_api_key
    from ocabra.database import AsyncSessionLocal

    names, subs = cleanup
    sub = _new_sub(subs)
    token = provider.access_token(
        sub, preferred_username=f"oi-{sub[:8]}", **MEMBER, **_roles("system_admin")
    )
    async with _client() as client:
        resp = await client.post("/ocabra/auth/oidc/token-exchange", json={"subject_token": token})
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["access_token"].startswith("sk-ocabra-")
        assert body["key"]["origin"] == "oidc_exchange" and body["key"]["parent_key_id"] is None
        assert "keys:manage" in body["key"]["scopes"]
        assert body["user"]["role"] == "system_admin"

        child = await client.post(
            "/ocabra/auth/keys",
            json={"name": "fulcrum:c1", "expires_in_days": 7},
            headers={"Authorization": f"Bearer {body['access_token']}"},
        )
        assert child.status_code == 201, child.text
        again = await client.post(
            "/ocabra/auth/oidc/token-exchange",
            json={"subject_token": token, "revoke_previous": True},
        )
        assert again.status_code == 201 and again.json()["revoked"] == 2
    async with AsyncSessionLocal() as session:
        assert await _resolve_api_key(body["access_token"], session) is None
        assert await _resolve_api_key(child.json()["key"], session) is None


async def test_intercambio_rechaza_otro_cliente_caducado_falso_y_no_socio(
    provider, cleanup, monkeypatch
):
    from cryptography.hazmat.primitives.asymmetric import rsa

    from ocabra.config import settings

    names, subs = cleanup
    sub = _new_sub(subs)
    url = "/ocabra/auth/oidc/token-exchange"
    async with _client() as client:
        # Token para otro cliente (aud) → 401.
        r = await client.post(
            url, json={"subject_token": provider.access_token(sub, aud="account", **MEMBER)}
        )
        assert r.status_code == 401
        # Caducado → 401.
        now = int(time.time())
        expired = provider.sign(
            {"sub": sub, "aud": "ocabra", "iat": now - 900, "exp": now - 600, **MEMBER}
        )
        r = await client.post(url, json={"subject_token": expired})
        assert r.status_code == 401
        # Firmado por otra clave → 401.
        forged = provider.sign(
            {"sub": sub, "aud": "ocabra", **MEMBER},
            key=rsa.generate_private_key(public_exponent=65537, key_size=2048),
        )
        r = await client.post(url, json={"subject_token": forged})
        assert r.status_code == 401
        # No socio / suspendido → 403.
        r = await client.post(url, json={"subject_token": provider.access_token(sub, groups=[])})
        assert r.status_code == 403 and r.json()["detail"]["error"]["code"] == "not_a_member"
        r = await client.post(
            url,
            json={
                "subject_token": provider.access_token(
                    sub, groups=["members-active", "members-suspended"]
                )
            },
        )
        assert r.json()["detail"]["error"]["code"] == "member_suspended"
        # Cliente no permitido → 403.
        monkeypatch.setattr(settings, "oidc_exchange_allowed_clients", "otro-cliente")
        r = await client.post(url, json={"subject_token": provider.access_token(sub, **MEMBER)})
        assert r.status_code == 403 and r.json()["detail"]["error"]["code"] == "client_not_allowed"
    assert await _get_user(oidc_subject=sub) is None


async def test_admin_desvincula(provider, cleanup):
    from ocabra.api._deps_auth import UserContext, get_current_user
    from ocabra.api.internal.users import router as users_router

    names, subs = cleanup
    sub = _new_sub(subs)
    await _login(provider, {"sub": sub, **MEMBER})
    user = await _get_user(oidc_subject=sub)

    app = FastAPI()
    app.include_router(users_router, prefix="/ocabra")
    admin = UserContext(user_id=str(uuid.uuid4()), username="admin", role="system_admin")
    app.dependency_overrides[get_current_user] = lambda: admin
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        assert (await client.get(f"/ocabra/users/{user.id}")).json()["oidc_linked"] is True
        r = await client.delete(f"/ocabra/users/{user.id}/oidc")
        assert r.status_code == 200 and r.json()["oidc_linked"] is False
    names.append(user.username)
