"""Token de Hugging Face para nodos en la nube en modo 0 data: solo en memoria."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest


@pytest.mark.asyncio
async def test_el_nodo_lo_guarda_solo_en_memoria(monkeypatch):
    from ocabra.api.internal import config as config_api

    saved = []

    async def no_persist(*args, **kwargs):  # pragma: no cover — no debe llamarse
        saved.append(args)

    monkeypatch.setattr(config_api, "save_override", no_persist)
    monkeypatch.setattr(config_api.settings, "hf_token", "")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    out = await config_api.set_hf_token_in_memory(config_api.HfTokenIn(token="hf_abc"), _user=None)
    assert out == {"hf_token": True}
    assert config_api.settings.hf_token == "hf_abc" and os.environ["HF_TOKEN"] == "hf_abc"
    assert saved == []
    monkeypatch.delenv("HF_TOKEN", raising=False)


def _manager(token: str):
    from ocabra.core.cloud.manager import CloudNodeManager

    manager = CloudNodeManager.__new__(CloudNodeManager)
    manager.fm = SimpleNamespace(settings=SimpleNamespace(hf_token=token))
    manager._hf_token_sent = {}
    return manager


@pytest.mark.asyncio
async def test_el_hub_lo_entrega_a_nodos_sin_token(monkeypatch):
    from ocabra.core.cloud import preload

    calls = []

    async def fake_node_json(fm, peer, method, path, body):
        calls.append((method, path, body))

    monkeypatch.setattr(preload, "_node_json", fake_node_json)
    row = SimpleNamespace(privacy_mode="zero_data", name="pod-1")
    peer = SimpleNamespace(peer_id="p1", hf_token=False)
    manager = _manager("hf_hub")

    await manager._deliver_hf_token(row, peer, {"pass_hf_token": True})
    assert (
        calls == [("PUT", "/ocabra/config/hf-token", {"token": "hf_hub"})] and peer.hf_token is True
    )

    # También en modo funcional: ningún pod lo lleva ya en su env de RunPod.
    calls.clear()
    await _manager("hf_hub")._deliver_hf_token(
        SimpleNamespace(privacy_mode="functional", name="x"),
        SimpleNamespace(peer_id="p3", hf_token=False),
        {"pass_hf_token": True},
    )
    assert calls == [("PUT", "/ocabra/config/hf-token", {"token": "hf_hub"})]

    # No se manda: opción apagada, hub sin token, nodo que ya lo tiene o
    # versión antigua (None).
    cases = [
        (row, False, {"pass_hf_token": False}, "hf_hub"),
        (row, False, {"pass_hf_token": True}, ""),
        (row, True, {"pass_hf_token": True}, "hf_hub"),
        (row, None, {"pass_hf_token": True}, "hf_hub"),
    ]
    for case_row, has, cfg, token in cases:
        calls.clear()
        await _manager(token)._deliver_hf_token(
            case_row, SimpleNamespace(peer_id="p2", hf_token=has), cfg
        )
        assert calls == []

    # Tras reiniciar el pod lo vuelve a pedir, pero sin martillear: 2 min entre intentos.
    calls.clear()
    peer.hf_token = False
    await manager._deliver_hf_token(row, peer, {"pass_hf_token": True})
    assert calls == []
    manager._hf_token_sent["p1"] = 0.0
    await manager._deliver_hf_token(row, peer, {"pass_hf_token": True})
    assert len(calls) == 1
