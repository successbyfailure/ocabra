"""Reparto multi-GPU automático que se adapta a la VRAM libre al cargar (0.198).

qwen4, 2026-12-09: su reparto automático pedía 10.156 MB en la 3060 y, con un
escritorio remoto ocupando esa tarjeta, solo quedaban 9.660 tras expulsar
todo; la 3090 tenía 7 GB de sobra y cada carga fallaba con 409.
"""

from __future__ import annotations

import pytest

from ocabra.config import settings
from ocabra.core.model_manager import LoadPolicy
from ocabra.core.scheduler import InsufficientVRAMError
from ocabra.core.split_rebalance import rebalanced_ratios, rebalanced_shards
from tests.core.vram_world import GPU_3060, GPU_3090, Env, assert_quiescent


def test_the_share_a_card_cannot_hold_moves_to_the_others():
    new = rebalanced_shards({GPU_3090: 15_944, GPU_3060: 10_156}, {GPU_3060: 9_660})
    assert new is not None
    assert new[GPU_3060] <= 9_660 - 256
    assert new[GPU_3060] + new[GPU_3090] >= 15_944 + 10_156
    # every card short, or almost nothing left: no rebalancing
    assert rebalanced_shards({0: 8_000, 1: 8_000}, {0: 6_000, 1: 6_000}) is None
    assert rebalanced_shards({0: 8_000, 1: 8_000}, {0: 1_000}) is None


def test_the_ratio_of_the_shrinking_card_drops_more_than_its_memory():
    ratios = rebalanced_ratios(
        [GPU_3090, GPU_3060],
        [23_175.0, 10_809.0],
        {GPU_3090: 15_944, GPU_3060: 10_156},
        {GPU_3090: 17_000, GPU_3060: 9_100},
    )
    share = ratios[1] / sum(ratios)
    assert share < 10_809 / (23_175 + 10_809) * 9_100 / 10_156


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(settings, "pressure_eviction_drain_timeout_s", 1)
    monkeypatch.setattr(settings, "max_drain_timeout_s", 5)
    monkeypatch.setattr(settings, "llama_cpp_observed_vram_apply", False)
    monkeypatch.setattr("ocabra.core.backend_installer.cuda_driver_available", lambda: True)
    # The wait for memory being released before declaring a card short.
    monkeypatch.setattr("ocabra.core.model_manager._VRAM_RELEASE_MAX_S", 0.5)


@pytest.fixture
def env():
    with Env(publish_lag_s=0.05) as e:
        yield e


def _dual_preset(env: Env, *, auto: bool):
    state = env.configure(
        "qwen4",
        26_000,
        extra_config={
            "llama_cpp": {"tensor_split": [16_000.0, 10_000.0], "gpu_layers": 99},
            "_runtime": {
                "gpu_indices": [GPU_3090, GPU_3060],
                "placement": {"auto": auto, "tensor_split": [16_000.0, 10_000.0]},
            },
        },
    )
    state.backend_type = "llama_cpp"
    env.pool.register_backend("llama_cpp", env.backend)
    seen: list[list[float]] = []
    load = env.backend.load

    async def capture(model_id, gpu_indices, **kwargs):
        split = (kwargs.get("extra_config") or {}).get("llama_cpp", {}).get("tensor_split")
        seen.append(split)
        total = sum(split)
        env.backend.splits[model_id] = {
            gpu: int(26_000 * share / total) for gpu, share in zip(gpu_indices, split, strict=True)
        }
        return await load(model_id, gpu_indices, **kwargs)

    env.backend.load = capture
    return seen


async def test_an_automatic_split_moves_to_the_card_with_room(env):
    # Something oCabra cannot evict takes 3.5 GB of the 3060.
    await env.resident("desktop", 3_500, [GPU_3060], policy=LoadPolicy.PIN, pin_permanent=True)
    seen = _dual_preset(env, auto=True)
    await env.mm.load("qwen4")
    assert seen and seen[0] is not None
    split = seen[0]
    assert split[1] / sum(split) < 10_000 / 26_000  # less on the 3060
    locks = env.gpu.locks_snapshot(GPU_3060)
    assert locks["qwen4"] <= 12_288 - 3_500
    assert_quiescent(env)


async def test_a_split_set_by_hand_is_never_changed(env):
    await env.resident("desktop", 3_500, [GPU_3060], policy=LoadPolicy.PIN, pin_permanent=True)
    _dual_preset(env, auto=False)
    with pytest.raises(InsufficientVRAMError, match="GPU 0 shard"):
        await env.mm.load("qwen4")


async def test_with_room_the_automatic_split_is_left_as_it_is(env):
    seen = _dual_preset(env, auto=True)
    await env.mm.load("qwen4")
    assert seen == [[16_000.0, 10_000.0]]


async def test_the_next_load_reuses_the_adapted_split_without_waiting(env):
    import time

    await env.resident("desktop", 3_500, [GPU_3060], policy=LoadPolicy.PIN, pin_permanent=True)
    seen = _dual_preset(env, auto=True)
    await env.mm.load("qwen4")
    await env.mm.unload("qwen4")
    started = time.monotonic()
    await env.mm.load("qwen4")
    assert time.monotonic() - started < 0.9  # no wait on the short card
    assert len(seen) == 2 and seen[1] == seen[0]
