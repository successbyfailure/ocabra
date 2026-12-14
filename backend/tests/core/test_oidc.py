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


@pytest.fixture
def role_defaults(monkeypatch):
    monkeypatch.setattr(settings, "oidc_client_id", "ocabra")
    monkeypatch.setattr(settings, "oidc_roles_claim", "")
    monkeypatch.setattr(settings, "oidc_admin_roles", "system_admin")
    monkeypatch.setattr(settings, "oidc_model_manager_roles", "model_manager")


def test_solo_cuentan_los_roles_de_este_cliente(role_defaults):
    claims = {
        "resource_access": {
            "ocabra": {"roles": ["user", "model_manager"]},
            "otro-cliente": {"roles": ["system_admin"]},
        },
        "realm_access": {"roles": ["system_admin", "ADMIN", "admins"]},
        "groups": ["board", "infra-admins"],
    }
    assert role_names(claims) == {"user", "model_manager"}
    assert mapped_role(claims) == "model_manager"
    claims["resource_access"]["ocabra"]["roles"].append("system_admin")
    assert mapped_role(claims) == "system_admin"
    assert mapped_role({}) == "user"


def test_claim_de_roles_configurable(role_defaults, monkeypatch):
    monkeypatch.setattr(settings, "oidc_roles_claim", "groups")
    monkeypatch.setattr(settings, "oidc_admin_roles", "admins, ops")
    assert mapped_role({"groups": ["ops"]}) == "system_admin"
    assert mapped_role({"resource_access": {"ocabra": {"roles": ["system_admin"]}}}) == "user"


def test_cliente_con_puntos(role_defaults, monkeypatch):
    monkeypatch.setattr(settings, "oidc_client_id", "ocabra.makers")
    claims = {"resource_access": {"ocabra.makers": {"roles": ["system_admin"]}}}
    assert mapped_role(claims) == "system_admin"


@pytest.mark.parametrize(
    ("groups", "error"),
    [
        (["members-active"], None),
        (["/members-active", "otros"], None),
        ("members-active", None),
        ([], "not_a_member"),
        (None, "not_a_member"),
        (["members-active", "members-suspended"], "member_suspended"),
    ],
)
def test_acceso_por_grupos(monkeypatch, groups, error):
    from ocabra.core.oidc_users import check_access

    monkeypatch.setattr(settings, "oidc_groups_claim", "groups")
    monkeypatch.setattr(settings, "oidc_required_groups", "members-active")
    monkeypatch.setattr(settings, "oidc_denied_groups", "members-suspended")
    claims = {} if groups is None else {"groups": groups}
    if error is None:
        check_access(claims)
    else:
        with pytest.raises(OidcError) as exc:
            check_access(claims)
        assert exc.value.code == error


def test_sin_grupos_configurados_no_se_exige_nada(monkeypatch):
    from ocabra.core.oidc_users import check_access

    monkeypatch.setattr(settings, "oidc_required_groups", "")
    monkeypatch.setattr(settings, "oidc_denied_groups", "")
    check_access({})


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
