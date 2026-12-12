"""Un modelo recién cargado no se expulsa antes de que lleguen sus peticiones.

2026-12-11 05:14 y 06:11: rpdcst esperaba a que gemma4:26b cargase; una carga
de ornith en cola detrás la expulsó en cuanto terminó, antes de que sus
peticiones la alcanzasen, y murieron con «All connection attempts failed».
"""

from __future__ import annotations

import asyncio

import pytest

from ocabra.config import settings
from ocabra.core.model_manager import ModelStatus
from tests.core.vram_world import GPU_3090, Env


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(settings, "pressure_eviction_drain_timeout_s", 5)
    monkeypatch.setattr(settings, "max_drain_timeout_s", 5)
    monkeypatch.setattr(settings, "eviction_followup_grace_s", 0.0)
    monkeypatch.setattr(settings, "eviction_fresh_load_grace_s", 1.0)


@pytest.fixture
def env():
    with Env(publish_lag_s=0.05) as e:
        yield e


async def test_a_queued_load_waits_for_the_requests_of_a_model_that_just_loaded(env):
    env.configure("gemma", 20_000, preferred_gpu=GPU_3090)
    env.configure("ornith", 20_000, preferred_gpu=GPU_3090)
    await env.mm.load("gemma")
    assert env.mm.is_fresh("gemma")
    queued = asyncio.create_task(env.mm.load("ornith"))
    await asyncio.sleep(0.3)
    # the request that waited for gemma reaches it now: it must find it loaded
    assert env.status("gemma") == ModelStatus.LOADED
    request_id = env.mm.begin_request("gemma")
    assert not env.mm.is_fresh("gemma")
    await asyncio.sleep(0.3)
    assert env.status("gemma") == ModelStatus.LOADED  # drained, not killed
    env.mm.end_request("gemma", request_id)
    await asyncio.wait_for(queued, 10)
    assert env.backend.unloads == ["gemma"]


async def test_without_requests_the_grace_ends_and_the_load_goes_ahead(env):
    env.configure("gemma", 20_000, preferred_gpu=GPU_3090)
    env.configure("ornith", 20_000, preferred_gpu=GPU_3090)
    await env.mm.load("gemma")
    loop = asyncio.get_running_loop()
    started = loop.time()
    await asyncio.wait_for(env.mm.load("ornith"), 10)
    assert env.backend.unloads == ["gemma"]
    assert loop.time() - started >= 0.8  # waited for the grace, bounded
    assert not env.mm.claim_for_eviction("ornith")  # it is fresh itself


class _Sessions:
    def __init__(self, held: set[str]) -> None:
        self.held = held

    def has_active_session_holding(self, worker_key, *, exclude_session_id=None):
        return worker_key in self.held


def _forced_on_3090(env, model_id, size):
    return env.configure(
        model_id,
        size,
        extra_config={"_runtime": {"gpu_indices": [GPU_3090]}},
    )


async def test_a_card_held_by_a_voice_session_fails_at_once(env, monkeypatch):
    from ocabra.core.scheduler import GPUHeldBySessionError

    monkeypatch.setattr(settings, "eviction_fresh_load_grace_s", 0.0)
    await env.resident("gemma", 20_000, [GPU_3090], last_used_s_ago=60)
    env.mm.set_session_registry(_Sessions({"gemma"}))
    _forced_on_3090(env, "qwen", 20_000)
    loop = asyncio.get_running_loop()
    started = loop.time()
    with pytest.raises(GPUHeldBySessionError, match="voice"):
        await env.mm.load("qwen")
    assert loop.time() - started < 1.0  # not the ~25 s of waits
    assert env.status("gemma") == ModelStatus.LOADED


async def test_without_the_session_the_same_load_evicts_as_before(env, monkeypatch):
    monkeypatch.setattr(settings, "eviction_fresh_load_grace_s", 0.0)
    await env.resident("gemma", 20_000, [GPU_3090], last_used_s_ago=60)
    env.mm.set_session_registry(_Sessions(set()))
    _forced_on_3090(env, "qwen", 20_000)
    await asyncio.wait_for(env.mm.load("qwen"), 10)
    assert env.backend.unloads == ["gemma"]


async def test_an_eviction_is_recorded_with_its_reason_requester_and_requests(env, monkeypatch):
    from ocabra.core import model_churn

    monkeypatch.setattr(settings, "eviction_fresh_load_grace_s", 0.0)
    recorded: list[dict] = []

    async def capture(**kwargs):
        recorded.append(kwargs)

    monkeypatch.setattr(model_churn, "record_unload", capture)
    env.configure("gemma", 20_000, preferred_gpu=GPU_3090)
    env.configure("ornith", 20_000, preferred_gpu=GPU_3090)
    await env.mm.load("gemma")
    for _ in range(3):
        env.mm.end_request("gemma", env.mm.begin_request("gemma"))
    await asyncio.wait_for(env.mm.load("ornith"), 10)
    await asyncio.sleep(0.05)  # the stat is written in the background
    assert len(recorded) == 1
    row = recorded[0]
    assert row["model_id"] == "gemma"
    assert row["reason"] in ("vram_pressure", "pressure")
    assert row["evicted_for"] == "ornith"
    assert row["requests_served"] == 3
    assert row["loaded_at"] is not None


class _Services:
    """ComfyUI holding the card after generating (outside the model manager)."""

    def __init__(self, world, gpu: int, mb: int) -> None:
        self.world = world
        self.gpu = gpu
        self.pid = world.new_pid()
        world.allocate(self.pid, {gpu: mb})
        self.evicted: list[str] = []

    def get_pressure_eviction_candidates(self, preferred_gpu=None):
        if self.evicted or preferred_gpu not in (None, self.gpu):
            return []
        return ["comfyui"]

    async def pressure_evict(self, service_id: str) -> bool:
        self.evicted.append(service_id)
        self.world.release(self.pid)
        return True


async def test_a_load_placed_on_a_card_stops_the_service_that_holds_it(env):
    """2026-12-12 11:58–12:11: ComfyUI had just generated on GPU 1 and kept
    22 GB; gemma4 (placed on that card) failed 12 times with «need 22398 MB,
    only 1311 MB available after eviction»: the forced-placement admission
    only tried model workers, never the services."""
    services = _Services(env.world, GPU_3090, 22_000)
    env.mm.set_service_manager(services)
    _forced_on_3090(env, "gemma", 20_000)
    await asyncio.wait_for(env.mm.load("gemma"), 10)
    assert services.evicted == ["comfyui"]
    assert env.status("gemma") == ModelStatus.LOADED


async def test_a_service_on_another_card_is_left_alone(env):
    from tests.core.vram_world import TOTALS

    other = next(g for g in TOTALS if g != GPU_3090)
    services = _Services(env.world, other, 4_000)
    env.mm.set_service_manager(services)
    _forced_on_3090(env, "gemma", 20_000)
    await asyncio.wait_for(env.mm.load("gemma"), 10)
    assert services.evicted == []


async def test_a_polite_load_that_finds_no_room_leaves_the_model_as_it_was(env, monkeypatch):
    """2026-12-12 13:57: the soft-pin watcher saw GPU 1 free while an image
    model was still loading there; its load (not allowed to evict) failed,
    left gemma4 in ERROR (which also stopped the watcher) and the chat request
    that had joined it got a 500. Now the model goes back to how it was and
    the waiting request knows to start its own load, which may evict."""
    from ocabra.core.scheduler import InsufficientVRAMError

    monkeypatch.setattr(settings, "eviction_fresh_load_grace_s", 0.0)
    await env.resident("image", 22_000, [GPU_3090], last_used_s_ago=60)
    state = _forced_on_3090(env, "gemma", 20_000)
    status_before = state.status
    with pytest.raises(InsufficientVRAMError):
        await env.mm._load_model("gemma", allow_pressure_eviction=False)
    assert env.status("gemma") == status_before  # not ERROR
    assert env.mm.background_load_gave_up("gemma")
    # the request's own load evicts as usual
    await asyncio.wait_for(env.mm.load("gemma"), 10)
    assert env.backend.unloads == ["image"]
