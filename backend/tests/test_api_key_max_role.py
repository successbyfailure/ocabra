"""Tope de rol de las claves (``api_keys.max_role``), sin base de datos."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from ocabra.api._deps_auth import check_key_max_role, effective_role


@pytest.mark.parametrize(
    ("owner", "cap", "expected"),
    [
        ("system_admin", None, "system_admin"),
        ("system_admin", "model_manager", "model_manager"),
        ("system_admin", "user", "user"),
        ("model_manager", "user", "user"),
        # El tope nunca sube: un usuario con tope de admin sigue siendo usuario.
        ("user", "system_admin", "user"),
        ("model_manager", "model_manager", "model_manager"),
        ("system_admin", "desconocido", "system_admin"),
    ],
)
def test_rol_efectivo_es_el_menor(owner, cap, expected):
    assert effective_role(owner, cap) == expected


def test_no_se_pide_un_tope_por_encima_de_quien_crea():
    check_key_max_role(None, "user")
    check_key_max_role("user", "model_manager")
    check_key_max_role("model_manager", "model_manager")
    with pytest.raises(HTTPException) as err:
        check_key_max_role("system_admin", "model_manager")
    assert err.value.status_code == 400
