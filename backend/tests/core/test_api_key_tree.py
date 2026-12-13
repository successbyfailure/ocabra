"""Reglas de la jerarquía de API keys que no necesitan base de datos."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from ocabra.api._deps_auth import UserContext
from ocabra.core.api_key_scopes import (
    KEYS_MANAGE,
    PRESETS,
    SCOPES,
    normalize_scopes,
    scopes_allow,
    scopes_within,
)
from ocabra.core.api_key_tree import inherited_scopes, require_key_management


def _key(scopes=None, parent="p-1", key_id="k-1") -> UserContext:
    return UserContext(
        user_id="u",
        username="u",
        role="user",
        via_api_key=True,
        key_scopes=scopes,
        api_key_id=key_id,
        api_key_parent_id=parent,
    )


def test_keys_manage_es_un_scope_valido_fuera_de_los_atajos():
    assert KEYS_MANAGE in SCOPES
    assert normalize_scopes(["keys:manage"]) == ["keys:manage"]
    assert all(KEYS_MANAGE not in preset for preset in PRESETS.values())


def test_keys_manage_cubre_crear_listar_y_revocar_pero_no_editar():
    s = ["keys:manage"]
    assert scopes_allow(s, "GET", "/ocabra/auth/keys")
    assert scopes_allow(s, "POST", "/ocabra/auth/keys")
    assert scopes_allow(s, "DELETE", "/ocabra/auth/keys/123e4567-e89b-12d3-a456-426614174000")
    assert scopes_allow(s, "DELETE", "/ocabra/auth/keys/revoked")
    # PATCH sigue siendo solo de sesión, y nada más del panel ni de inferencia.
    assert not scopes_allow(s, "PATCH", "/ocabra/auth/keys/x")
    assert not scopes_allow(s, "GET", "/ocabra/users")
    assert not scopes_allow(s, "POST", "/v1/chat/completions")


def test_la_hija_no_puede_pedir_keys_manage_si_la_madre_no_lo_tiene():
    assert not scopes_within(["keys:manage"], ["chat"])
    assert scopes_within(["keys:manage", "chat"], ["chat", "keys:manage"])
    assert scopes_within(["keys:manage"], None)


def test_herencia_quita_keys_manage():
    assert inherited_scopes(["chat", "keys:manage", "read"]) == ["chat", "read"]
    assert inherited_scopes(["keys:manage"]) == []


def test_resolve_new_key_scopes_no_hereda_keys_manage():
    from ocabra.api.internal.auth import resolve_new_key_scopes

    creator = _key(["chat", "keys:manage"], parent=None)
    assert resolve_new_key_scopes(None, creator) == ["chat"]
    assert resolve_new_key_scopes(["keys:manage"], creator) == ["keys:manage"]
    # Una sesión crea lo que pida.
    session = UserContext(user_id="u", username="u", role="user")
    assert resolve_new_key_scopes(None, session) is None


@pytest.mark.parametrize(
    ("ctx", "allowed"),
    [
        (UserContext(user_id="u", username="u", role="user"), True),  # sesión
        (_key(None, parent=None), True),  # clave raíz sin límite (Coder)
        (_key(["chat"], parent=None), True),  # raíz: la frena su scope, no esto
        (_key(None), False),  # hija sin límite, pero sin keys:manage
        (_key(["admin"]), False),  # admin heredado no basta
        (_key(["keys:manage"]), True),
    ],
)
def test_require_key_management(ctx, allowed):
    if allowed:
        require_key_management(ctx)
    else:
        with pytest.raises(HTTPException) as exc:
            require_key_management(ctx)
        assert exc.value.status_code == 403
