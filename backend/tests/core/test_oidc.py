"""Piezas de OIDC que no necesitan base de datos."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import jwt
import pytest

from ocabra.config import settings
from ocabra.core import oidc
from ocabra.core.oidc import OidcError, role_names, safe_next, verify_token
from ocabra.core.oidc_users import _sync_role, mapped_role
from tests.oidc_fake_provider import CLIENT_ID, ISSUER, FakeProvider


@pytest.fixture
def provider(monkeypatch):
    fake = FakeProvider()
    monkeypatch.setattr(settings, "oidc_enabled", True)
    monkeypatch.setattr(settings, "oidc_issuer", ISSUER)
    monkeypatch.setattr(settings, "oidc_client_id", CLIENT_ID)
    monkeypatch.setattr(settings, "oidc_roles_claim", "")
    monkeypatch.setattr(oidc, "_http_client", fake.client_factory())
    oidc.reset_cache()
    yield fake
    oidc.reset_cache()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("/models", "/models"),
        ("/models?x=1", "/models?x=1"),
        (None, "/"),
        ("", "/"),
        ("https://evil.test", "/"),
        ("//evil.test", "/"),
        ("/\\evil.test", "/"),
        ("/a\nb", "/"),
    ],
)
def test_safe_next(value, expected):
    assert safe_next(value) == expected


def test_roles_de_cliente_y_de_reino(monkeypatch):
    monkeypatch.setattr(settings, "oidc_client_id", "ocabra")
    monkeypatch.setattr(settings, "oidc_roles_claim", "")
    claims = {
        "resource_access": {"ocabra": {"roles": ["ocabra-model-manager"]}},
        "realm_access": {"roles": ["offline_access"]},
    }
    assert role_names(claims) == {"ocabra-model-manager", "offline_access"}
    assert mapped_role(claims) == "model_manager"
    claims["realm_access"]["roles"].append("ocabra-admin")
    assert mapped_role(claims) == "system_admin"
    assert mapped_role({}) == "user"


def test_claim_de_roles_configurable(monkeypatch):
    monkeypatch.setattr(settings, "oidc_roles_claim", "groups")
    monkeypatch.setattr(settings, "oidc_admin_roles", "admins, ops")
    assert mapped_role({"groups": ["ops"]}) == "system_admin"
    # El de Keycloak ya no se mira.
    assert mapped_role({"realm_access": {"roles": ["ocabra-admin"]}}) == "user"


def test_cliente_con_puntos(monkeypatch):
    monkeypatch.setattr(settings, "oidc_client_id", "ocabra.makers")
    monkeypatch.setattr(settings, "oidc_roles_claim", "")
    claims = {"resource_access": {"ocabra.makers": {"roles": ["ocabra-admin"]}}}
    assert mapped_role(claims) == "system_admin"


async def test_verify_token_valido_y_rotacion_de_claves(provider):
    claims = await verify_token(provider.access_token("u1"), audience="ocabra")
    assert claims["sub"] == "u1"
    # Clave nueva en el proveedor: un kid desconocido recarga el JWKS.
    from cryptography.hazmat.primitives.asymmetric import rsa

    provider.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    provider.kid = "k2"
    oidc._jwks.fetched_at -= oidc._JWKS_MIN_REFETCH_S  # the last fetch was a while ago
    assert (await verify_token(provider.access_token("u2"), audience="ocabra"))["sub"] == "u2"


async def test_verify_token_rechaza(provider):
    with pytest.raises(OidcError):
        await verify_token(provider.access_token("u", aud="otra"), audience="ocabra")
    # Algoritmo simétrico / none: nunca.
    hs = jwt.encode({"sub": "u", "iss": ISSUER, "aud": "ocabra"}, "x" * 32, algorithm="HS256")
    with pytest.raises(OidcError):
        await verify_token(hs, audience="ocabra")
    none = jwt.encode({"sub": "u", "iss": ISSUER}, None, algorithm="none")
    with pytest.raises(OidcError):
        await verify_token(none)
    # Otro emisor.
    other = jwt.encode(
        {"sub": "u", "iss": "https://evil.test", "aud": "ocabra", "iat": 1, "exp": 9999999999},
        provider.key,
        algorithm="RS256",
        headers={"kid": provider.kid},
    )
    with pytest.raises(OidcError):
        await verify_token(other, audience="ocabra")
    # Nonce del login.
    with pytest.raises(OidcError):
        await verify_token(provider.sign({"sub": "u", "nonce": "a"}), nonce="b")


async def test_discovery_con_otro_issuer_falla(provider, monkeypatch):
    monkeypatch.setattr(settings, "oidc_issuer", ISSUER + "-otro")
    with pytest.raises(OidcError) as exc:
        await oidc.metadata()
    assert exc.value.code in {"provider_misconfigured", "provider_unreachable"}


def _session_with_other_admins(count: int):
    session = MagicMock()
    result = MagicMock()
    result.scalar_one.return_value = count
    session.execute = AsyncMock(return_value=result)
    return session


async def test_no_degrada_al_ultimo_admin(monkeypatch):
    monkeypatch.setattr(settings, "oidc_sync_role", True)
    user = SimpleNamespace(id="u", username="root", role="system_admin")
    await _sync_role(_session_with_other_admins(0), user, {})
    assert user.role == "system_admin"
    await _sync_role(_session_with_other_admins(1), user, {})
    assert user.role == "user"


async def test_sin_sincronizar_rol(monkeypatch):
    monkeypatch.setattr(settings, "oidc_sync_role", False)
    user = SimpleNamespace(id="u", username="x", role="model_manager")
    await _sync_role(MagicMock(), user, {})
    assert user.role == "model_manager"


def test_contrasena_no_bcrypt_no_revienta():
    from ocabra.core.auth_manager import verify_password
    from ocabra.core.oidc_users import NO_PASSWORD

    assert verify_password("loquesea", NO_PASSWORD) is False


async def test_kid_desconocido_no_inunda_el_jwks(provider):
    await verify_token(provider.access_token("u1"), audience="ocabra")
    calls = []
    original = provider.handler

    def counting(request):
        if request.url.path.endswith("/certs"):
            calls.append(1)
        return original(request)

    provider.handler = counting
    oidc._http_client = provider.client_factory()
    for i in range(5):
        with pytest.raises(OidcError):
            await verify_token(provider.sign({"sub": "u"}, kid=f"x{i}"))
    assert calls == []
