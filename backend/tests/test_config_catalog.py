"""ocabra.config_catalog in step with what the config API persists, and the
panel-overrides routes (list / reset)."""

from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ocabra.config import Settings
from ocabra.config_catalog import ENV_INSTALL, ENV_REQUIRED, PANEL_LOCATIONS, where

API = Path(__file__).resolve().parents[1] / "ocabra" / "api" / "internal"


def _persisted_keys() -> set[str]:
    text = (API / "config.py").read_text(encoding="utf-8")
    keys = set(re.findall(r'_persist\(\s*"([a-z0-9_]+)"', text))
    for block in re.findall(r"for (?:field_name|key)(?:, caster)? in \((.*?)\):", text, re.S):
        keys |= set(re.findall(r'"([a-z0-9_]+)"', block))
    for prefix in re.findall(r'\("([a-z0-9]+)", "\1"\)', text):
        for suffix in ("idle_unload_seconds", "generation_grace_period_s", "preferred_gpu"):
            keys.add(f"{prefix}_{suffix}")
    update = (API / "system_update.py").read_text(encoding="utf-8")
    keys |= set(re.findall(r'save_override\(\s*session,\s*"([a-z0-9_]+)"', update))
    return keys


def test_todo_lo_que_guarda_la_api_esta_en_el_catalogo():
    faltan = sorted(_persisted_keys() - set(PANEL_LOCATIONS))
    assert not faltan, f"ajustes que el panel guarda sin entrada en PANEL_LOCATIONS: {faltan}"


def test_el_catalogo_solo_nombra_ajustes_reales():
    fields = set(Settings.model_fields)
    assert not sorted(set(PANEL_LOCATIONS) - fields)
    # Las de .env que son campos de config.py no pueden ser también del panel.
    for key in (*ENV_REQUIRED, *ENV_INSTALL):
        assert key.lower() not in PANEL_LOCATIONS, key


def test_donde():
    assert where("IDLE_TIMEOUT_SECONDS") == "Ajustes → General"
    assert where("llama_cpp_multi_gpu_reserve_mb") == "Ajustes → GPUs"
    assert "setup.sh" in where("JWT_SECRET")
    assert "avanzado" in where("BITNET_BUILD_JOBS")


@pytest.fixture
def fake_db(monkeypatch):
    from ocabra.api.internal import config as cfg
    from ocabra.db import server_config

    saved = {
        "idle_timeout_seconds": json.dumps(900),
        "llama_cpp_multi_gpu_reserve_mb": json.dumps({"0": 3300}),
        "federation_node_id": json.dumps("abc"),  # estado interno: no se lista
    }
    session = SimpleNamespace(
        execute=AsyncMock(side_effect=lambda *_: SimpleNamespace(rowcount=1)),
        commit=AsyncMock(),
    )

    @asynccontextmanager
    async def _session():
        yield session

    monkeypatch.setattr(cfg, "AsyncSessionLocal", _session)
    monkeypatch.setattr(server_config, "load_overrides", AsyncMock(return_value=saved))
    return session


@pytest.mark.asyncio
async def test_lista_lo_guardado_con_su_alternativa(fake_db, monkeypatch):
    from ocabra.api.internal.config import list_config_overrides

    monkeypatch.setenv("IDLE_TIMEOUT_SECONDS", "600")
    monkeypatch.delenv("LLAMA_CPP_MULTI_GPU_RESERVE_MB", raising=False)
    rows = {row["key"]: row for row in await list_config_overrides(_user=None)}
    assert set(rows) == {"idle_timeout_seconds", "llama_cpp_multi_gpu_reserve_mb"}
    idle = rows["idle_timeout_seconds"]
    assert idle["value"] == 900 and idle["fallback"] == 600 and idle["fallbackSource"] == "env"
    reserve = rows["llama_cpp_multi_gpu_reserve_mb"]
    assert reserve["fallback"] == {} and reserve["fallbackSource"] == "default"
    assert reserve["location"] == "Ajustes → GPUs" and reserve["resettable"]


@pytest.mark.asyncio
async def test_restablecer_aplica_env_o_defecto_en_caliente(fake_db, monkeypatch):
    from ocabra.api.internal.config import reset_config_override
    from ocabra.config import settings

    monkeypatch.delenv("MAX_TEMPERATURE_C", raising=False)
    monkeypatch.setattr(settings, "max_temperature_c", 70)
    gm = SimpleNamespace(max_temperature_c=70)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(gpu_manager=gm)))
    out = await reset_config_override("max_temperature_c", request, _user=None)
    default = Settings.model_fields["max_temperature_c"].default
    assert out == {"key": "max_temperature_c", "value": default, "source": "default"}
    assert settings.max_temperature_c == default and gm.max_temperature_c == default
    fake_db.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_restablecer_rechaza_lo_que_no_es_del_panel(fake_db):
    from fastapi import HTTPException

    from ocabra.api.internal.config import reset_config_override

    request = SimpleNamespace(app=SimpleNamespace(state=MagicMock()))
    with pytest.raises(HTTPException) as exc:
        await reset_config_override("jwt_secret", request, _user=None)
    assert exc.value.status_code == 404
    with pytest.raises(HTTPException) as exc:
        await reset_config_override("ollama_num_parallel", request, _user=None)
    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_patch_guarda_la_carga_multi_gpu(fake_db, monkeypatch):
    from ocabra.api.internal import config as cfg
    from ocabra.config import settings

    saved = AsyncMock()
    monkeypatch.setattr(cfg, "save_override", saved)
    monkeypatch.setattr(cfg, "_build_config_response", lambda _r: {})
    monkeypatch.setattr(cfg, "_load_global_schedules", AsyncMock(return_value=[]))
    monkeypatch.setattr(settings, "llama_cpp_multi_gpu_reserve_mb", {})
    monkeypatch.setattr(settings, "llama_cpp_return_to_initial_seconds", 120)
    patch = cfg.ServerConfigPatch.model_validate(
        {"llamaCppMultiGpuReserveMb": {"0": 3300, "1": 0}, "llamaCppReturnToInitialSeconds": 300}
    )
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))
    await cfg.patch_config(patch, request, _user=None)
    assert settings.llama_cpp_multi_gpu_reserve_mb == {"0": 3300}  # 0 MB = sin reserva
    assert settings.llama_cpp_return_to_initial_seconds == 300
    keys = [call.args[1] for call in saved.await_args_list]
    assert keys == ["llama_cpp_multi_gpu_reserve_mb", "llama_cpp_return_to_initial_seconds"]
