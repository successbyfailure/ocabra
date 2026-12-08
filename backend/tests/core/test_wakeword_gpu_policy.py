"""Reserva de GPU del entrenamiento de palabras de activación.

``config.train.gpu_policy``: ``free_only`` (defecto) espera sin expulsar a que
haya VRAM libre y lo refleja en ``progress.waiting``; ``make_room`` expulsa
como antes. El gestor guarda y borra ``progress.waiting``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ocabra.core import wakeword_manager as wm


def test_politica_por_defecto_es_free_only():
    assert wm.gpu_policy(None) == "free_only"
    assert wm.gpu_policy({"train": {}}) == "free_only"
    assert wm.gpu_policy({"train": {"gpu_policy": "rara"}}) == "free_only"
    assert wm.gpu_policy({"train": {"gpu_policy": "make_room"}}) == "make_room"


def test_progress_waiting_se_guarda_y_se_borra_al_reanudar():
    job = SimpleNamespace(progress={"stage": "clones", "done": 25}, curve=None)
    wm.apply_event(job, {"event": "progress", "stage": "clones",
                         "waiting": {"reason": "tráfico", "since": 1.0}})  # fmt: skip
    assert job.progress["waiting"] == {"reason": "tráfico", "since": 1.0}
    assert job.progress["done"] == 25
    wm.apply_event(job, {"event": "progress", "stage": "clones", "waiting": None})
    assert "waiting" not in job.progress
    assert job.progress["done"] == 25


class _Gpu:
    def __init__(self, frees: list[int]):
        self.frees = frees

    async def get_free_vram(self, gpu: int) -> int:
        return self.frees.pop(0) if len(self.frees) > 1 else self.frees[0]


def _manager(monkeypatch):
    manager = wm.WakewordManager.__new__(wm.WakewordManager)
    events: list = []

    async def apply(job_id, evs, *, force=False):
        events.extend(evs)

    monkeypatch.setattr(manager, "_apply_events", apply)
    monkeypatch.setattr(wm, "GPU_WAIT_POLL_S", 0)
    return manager, events


async def test_free_only_espera_sin_expulsar_y_avisa(monkeypatch):
    manager, events = _manager(monkeypatch)
    await manager._wait_for_free_vram("job", _Gpu([1_000, 2_000, 9_000]), 0, 8_000)
    assert len(events) == 2
    waiting = events[0]["waiting"]
    assert "8000 MB" in waiting["reason"] and "GPU 0" in waiting["reason"]
    assert events[0]["stage"] == "reserving"
    assert events[1] == {"event": "progress", "waiting": None}


async def test_free_only_con_sitio_no_avisa(monkeypatch):
    manager, events = _manager(monkeypatch)
    await manager._wait_for_free_vram("job", _Gpu([9_000]), 0, 8_000)
    assert events == []


async def test_free_only_se_cancela_con_el_trabajo(monkeypatch):
    manager, events = _manager(monkeypatch)
    monkeypatch.setattr(wm, "GPU_WAIT_POLL_S", 0.01)
    task = asyncio.create_task(manager._wait_for_free_vram("job", _Gpu([0]), 0, 8_000))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(events) == 1 and events[0]["waiting"]


@pytest.mark.parametrize(("policy", "evicts"), [("free_only", False), ("make_room", True)])
async def test_run_reserva_segun_la_politica(monkeypatch, tmp_path, policy, evicts):
    import uuid

    manager = wm.WakewordManager.__new__(wm.WakewordManager)
    manager._lock = asyncio.Lock()
    job_id = uuid.uuid4()
    job = SimpleNamespace(
        id=job_id, gpu=0, status="training", wake_word="oye cabra", config={"train": {"gpu_policy": policy}}
    )
    gm = SimpleNamespace(
        get_free_vram=AsyncMock(return_value=10**6), lock_vram=AsyncMock(), unlock_vram=AsyncMock()
    )
    mm = SimpleNamespace(ensure_vram_free=AsyncMock())
    manager._app = SimpleNamespace(state=SimpleNamespace(gpu_manager=gm, model_manager=mm))
    monkeypatch.setattr(manager, "_claim", AsyncMock(return_value=job))
    monkeypatch.setattr(manager, "prepare_folder", AsyncMock(return_value=tmp_path))
    monkeypatch.setattr(manager, "_set", AsyncMock(return_value=job))
    monkeypatch.setattr(manager, "_mint_job_key", AsyncMock(return_value=("sk", uuid.uuid4())))
    monkeypatch.setattr(manager, "_revoke_key", AsyncMock())
    monkeypatch.setattr(manager, "_stream", AsyncMock(return_value=0))
    monkeypatch.setattr(manager, "_finalize", AsyncMock())
    await manager._run(job_id)
    assert mm.ensure_vram_free.await_count == (1 if evicts else 0)
    gm.lock_vram.assert_awaited_once()
    gm.unlock_vram.assert_awaited_once()
