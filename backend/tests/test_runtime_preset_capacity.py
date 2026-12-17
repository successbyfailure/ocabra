from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ocabra.core.runtime_preset_capacity import resolve_profile_runtime_capacities
from ocabra.core.vram_capacity import ArchResolution
from ocabra.core.vram_planner import ModelArch


def _preset(
    key: str,
    *,
    mode: str,
    tokens: int | None,
    placement: str = "auto",
    gpus: list[int] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        preset_key=key,
        context_mode=mode,
        context_tokens=tokens,
        parallelism=2,
        kv_cache_dtype="q8",
        placement_policy=placement,
        preferred_gpus=gpus,
        priority=10,
    )


@pytest.mark.asyncio
async def test_resolves_fixed_and_max_on_the_3090(monkeypatch) -> None:
    arch = ModelArch(
        layers=32,
        n_kv_heads=8,
        key_length=128,
        value_length=128,
        context_length=262_144,
    )
    monkeypatch.setattr(
        "ocabra.core.runtime_preset_capacity.resolve_arch_and_weights",
        AsyncMock(return_value=ArchResolution(arch, 10_000, "")),
    )
    profile = SimpleNamespace(
        base_model_id="ollama/gemma4:12b",
        load_overrides=None,
        runtime_policy=None,
        runtime_presets=[
            _preset("64k", mode="fixed", tokens=65_536, placement="forced", gpus=[1]),
            _preset("max", mode="max", tokens=None, placement="forced", gpus=[1]),
        ],
    )
    state = SimpleNamespace(
        backend_type="ollama",
        preferred_gpu=1,
        extra_config={},
    )
    gpu_states = [
        SimpleNamespace(index=0, total_vram_mb=12_288),
        SimpleNamespace(index=1, total_vram_mb=24_576),
    ]

    rows = await resolve_profile_runtime_capacities(profile, state, gpu_states)

    assert rows[0]["preset_key"] == "64k"
    assert rows[0]["effective_context"] == 65_536
    assert rows[0]["target_gpus"] == [1]
    assert rows[0]["fits"] is True
    # 113_408 was the pre-DEFAULT_KV_SAFETY_FACTOR value (no 0.90 margin).
    # vram_planner.max_context_tokens applies that margin since the gemma4:26b
    # incident (262k reported as fitting, Ollama rejected the load with
    # HTTP 500) — 113_408 * 0.90 = 102_067.
    # planned against total − unattributed (512 default) − vram_buffer_mb, like the admission
    assert rows[1]["effective_context"] == 94_694
    assert rows[1]["runtime_key"].startswith("runtime:")


@pytest.mark.asyncio
async def test_ollama_forced_multi_gpu_resolves_via_shared_pool(monkeypatch) -> None:
    """Ollama is the one backend with a real shared-pool multi-GPU mode
    (OLLAMA_SCHED_SPREAD=1, see the ``ocabra-ollama-shared-*`` containers) —
    unlike vLLM/sglang, whose tensor-parallel sharding planner isn't
    integrated here, forced multi-GPU placement for Ollama resolves against
    the *summed* capacity of the requested GPUs, same formula and safety
    margin as the single-GPU case."""
    arch = ModelArch(32, 8, 128, 128, context_length=262_144)
    monkeypatch.setattr(
        "ocabra.core.runtime_preset_capacity.resolve_arch_and_weights",
        AsyncMock(return_value=ArchResolution(arch, 10_000, "")),
    )
    profile = SimpleNamespace(
        base_model_id="ollama/gemma4:12b",
        load_overrides=None,
        runtime_policy=None,
        runtime_presets=[_preset("dual", mode="max", tokens=None, placement="forced", gpus=[0, 1])],
    )
    state = SimpleNamespace(backend_type="ollama", preferred_gpu=1, extra_config={})
    gpus = [
        SimpleNamespace(index=0, total_vram_mb=12_288),
        SimpleNamespace(index=1, total_vram_mb=24_576),
    ]

    row = (await resolve_profile_runtime_capacities(profile, state, gpus))[0]

    assert row["resolved"] is True
    assert row["target_gpus"] == [0, 1]
    # (12_288 + 24_576 - 10_000 weights - 400 overhead) * 0.90 safety margin
    # / 0.0625 MB-per-token / 2 slots.
    assert row["effective_context"] == 175_795
    assert row["fits"] is True


@pytest.mark.asyncio
async def test_llama_cpp_forced_multi_gpu_resolves_via_layer_split(monkeypatch) -> None:
    """llama.cpp's default --split-mode layer does the same real proportional
    multi-GPU spread as Ollama's shared pool (not vLLM-style tensor-parallel
    sharding) — validated empirically against a real asymmetric 3060+3090
    load (2026-10-26, qwen3.8:27b self-MTP). Same sum-capacity formula."""
    arch = ModelArch(32, 8, 128, 128, context_length=262_144)
    monkeypatch.setattr(
        "ocabra.core.runtime_preset_capacity.resolve_arch_and_weights",
        AsyncMock(return_value=ArchResolution(arch, 10_000, "")),
    )
    profile = SimpleNamespace(
        base_model_id="llama_cpp/qwen3.8-27b",
        load_overrides=None,
        runtime_policy=None,
        runtime_presets=[_preset("dual", mode="max", tokens=None, placement="forced", gpus=[0, 1])],
    )
    state = SimpleNamespace(backend_type="llama_cpp", preferred_gpu=1, extra_config={})
    gpus = [
        SimpleNamespace(index=0, total_vram_mb=12_288),
        SimpleNamespace(index=1, total_vram_mb=24_576),
    ]

    row = (await resolve_profile_runtime_capacities(profile, state, gpus))[0]

    assert row["resolved"] is True
    assert row["target_gpus"] == [0, 1]
    assert row["effective_context"] == 175_795
    assert row["fits"] is True


@pytest.mark.asyncio
async def test_llama_cpp_unified_preset_context_is_aggregate_pool(monkeypatch) -> None:
    arch = ModelArch(32, 8, 128, 128, context_length=262_144)
    monkeypatch.setattr(
        "ocabra.core.runtime_preset_capacity.resolve_arch_and_weights",
        AsyncMock(return_value=ArchResolution(arch, 10_000, "")),
    )
    profile = SimpleNamespace(
        base_model_id="llama_cpp/qwen3.8-27b",
        load_overrides=None,
        runtime_policy={"max_context_tokens": 262_144},
        runtime_presets=[
            _preset("normal", mode="fixed", tokens=98_304, placement="forced", gpus=[1]),
            _preset("dual", mode="fixed", tokens=262_144, placement="forced", gpus=[0, 1]),
        ],
    )
    state = SimpleNamespace(
        backend_type="llama_cpp",
        preferred_gpu=1,
        extra_config={"llama_cpp": {"kv_unified": True}},
    )
    gpus = [
        SimpleNamespace(index=0, total_vram_mb=12_288),
        SimpleNamespace(index=1, total_vram_mb=24_576),
    ]

    rows = await resolve_profile_runtime_capacities(profile, state, gpus)
    by_key = {row["preset_key"]: row for row in rows}

    assert by_key["normal"]["effective_context"] == 98_304
    assert by_key["normal"]["target_gpus"] == [1]
    assert by_key["dual"]["effective_context"] == 262_144
    assert by_key["dual"]["target_gpus"] == [0, 1]


@pytest.mark.asyncio
async def test_empirically_validated_fixed_pool_overrides_conservative_estimate(
    monkeypatch,
) -> None:
    arch = ModelArch(32, 8, 128, 128, context_length=262_144)
    monkeypatch.setattr(
        "ocabra.core.runtime_preset_capacity.resolve_arch_and_weights",
        AsyncMock(return_value=ArchResolution(arch, 20_000, "")),
    )
    profile = SimpleNamespace(
        base_model_id="llama_cpp/qwen3.8-27b",
        load_overrides=None,
        runtime_policy={
            "max_context_tokens": 262_144,
            "validated_context_tokens": {"normal": 98_304},
        },
        runtime_presets=[
            _preset("normal", mode="fixed", tokens=98_304, placement="forced", gpus=[1])
        ],
    )
    state = SimpleNamespace(
        backend_type="llama_cpp",
        preferred_gpu=1,
        extra_config={"llama_cpp": {"kv_unified": True}},
    )

    row = (
        await resolve_profile_runtime_capacities(
            profile,
            state,
            [SimpleNamespace(index=1, total_vram_mb=24_576)],
        )
    )[0]

    assert row["effective_context"] == 98_304
    assert row["hardware_max"] == 98_304
    assert row["warnings"] == []
    assert row["fits"] is True


@pytest.mark.asyncio
async def test_auto_setup_preset_keeps_its_fixed_context(monkeypatch) -> None:
    """gpt-oss-20b on Mapache's 1660 (2026-12-17): llama-fit-params planned
    131k; this table's formula said 90k, marked it «does not fit» and every
    request got 400. A preset from the automatic setup keeps its context; a
    hand-made one with the same numbers still does not fit."""
    arch = ModelArch(32, 8, 128, 128, context_length=262_144)
    monkeypatch.setattr(
        "ocabra.core.runtime_preset_capacity.resolve_arch_and_weights",
        AsyncMock(return_value=ArchResolution(arch, 20_000, "")),
    )
    state = SimpleNamespace(
        backend_type="llamacpp_mks", preferred_gpu=1, extra_config={"llama_cpp": {}}
    )

    async def _row(placement):
        preset = _preset("normal", mode="fixed", tokens=262_144, placement="forced", gpus=[1])
        preset.placement = placement
        profile = SimpleNamespace(
            base_model_id="llamacpp_mks/m",
            load_overrides=None,
            runtime_policy=None,
            runtime_presets=[preset],
        )
        rows = await resolve_profile_runtime_capacities(
            profile, state, [SimpleNamespace(index=1, total_vram_mb=24_576)]
        )
        return rows[0]

    hand = await _row({"n_cpu_moe": 20})
    assert hand["fits"] is False and hand["effective_context"] < 262_144
    auto = await _row({"n_cpu_moe": 20, "auto": True})
    assert auto["fits"] is True and auto["effective_context"] == 262_144


@pytest.mark.asyncio
async def test_non_ollama_backend_does_not_fake_explicit_multi_gpu_capacity(
    monkeypatch,
) -> None:
    """vLLM/sglang genuine tensor-parallel sharding isn't modeled here — forced
    multi-GPU placement for those backends must stay unresolved rather than
    silently (and wrongly) sum capacity across GPUs that don't share a pool."""
    arch = ModelArch(32, 8, 128, 128, context_length=262_144)
    monkeypatch.setattr(
        "ocabra.core.runtime_preset_capacity.resolve_arch_and_weights",
        AsyncMock(return_value=ArchResolution(arch, 10_000, "")),
    )
    profile = SimpleNamespace(
        base_model_id="vllm/some-model",
        load_overrides=None,
        runtime_policy=None,
        runtime_presets=[_preset("dual", mode="max", tokens=None, placement="forced", gpus=[0, 1])],
    )
    state = SimpleNamespace(backend_type="vllm", preferred_gpu=1, extra_config={})
    gpus = [
        SimpleNamespace(index=0, total_vram_mb=12_288),
        SimpleNamespace(index=1, total_vram_mb=24_576),
    ]

    row = (await resolve_profile_runtime_capacities(profile, state, gpus))[0]

    assert row["resolved"] is False
    assert row["effective_context"] is None
    assert "multi-GPU" in row["warnings"][0]


@pytest.mark.asyncio
async def test_profile_policy_caps_calculated_max(monkeypatch) -> None:
    arch = ModelArch(32, 2, 128, 128, context_length=262_144)
    monkeypatch.setattr(
        "ocabra.core.runtime_preset_capacity.resolve_arch_and_weights",
        AsyncMock(return_value=ArchResolution(arch, 10_000, "")),
    )
    profile = SimpleNamespace(
        profile_id="qwen3.8:27b",
        base_model_id="ollama/qwen3.8:27b",
        load_overrides=None,
        runtime_policy={"max_context_tokens": 163_840},
        runtime_presets=[
            SimpleNamespace(
                preset_key="max",
                context_mode="max",
                context_tokens=None,
                parallelism=1,
                kv_cache_dtype="q8",
                placement_policy="forced",
                preferred_gpus=[1],
                priority=10,
            )
        ],
    )
    state = SimpleNamespace(
        backend_type="ollama",
        backend_model_id="qwen3.8:27b",
        preferred_gpu=1,
        extra_config={},
        updated_at=None,
    )
    gpus = [SimpleNamespace(index=1, total_vram_mb=24_576)]

    row = (await resolve_profile_runtime_capacities(profile, state, gpus))[0]

    assert row["hardware_max"] > 163_840
    assert row["policy_max"] == 163_840
    assert row["effective_context"] == 163_840
    assert row["fits"] is True


@pytest.mark.asyncio
async def test_runtime_parallelism_cap_is_used_for_capacity_and_identity(monkeypatch) -> None:
    arch = ModelArch(32, 8, 128, 128, context_length=262_144)
    monkeypatch.setattr(
        "ocabra.core.runtime_preset_capacity.resolve_arch_and_weights",
        AsyncMock(return_value=ArchResolution(arch, 10_000, "")),
    )
    profile = SimpleNamespace(
        base_model_id="ollama/qwen3.8:27b",
        load_overrides=None,
        runtime_policy=None,
        runtime_presets=[_preset("64k", mode="fixed", tokens=65_536)],
    )
    state = SimpleNamespace(
        backend_type="ollama",
        preferred_gpu=1,
        extra_config={"runtime_capabilities": {"max_parallelism": 1}},
    )

    row = (
        await resolve_profile_runtime_capacities(
            profile,
            state,
            [SimpleNamespace(index=1, total_vram_mb=24_576)],
        )
    )[0]

    assert row["requested_parallelism"] == 2
    assert row["effective_parallelism"] == 1
    assert row["fits"] is True
    assert any("p2" in warning and "p1" in warning for warning in row["warnings"])


def test_capacity_uses_the_admission_fixed_margins_not_current_free_vram() -> None:
    """2026-11-08: resolved planned against the raw card total and said fits for
    presets the load admission then refused (need 23761 MB, 23647 available).
    The budget must subtract the same FIXED margins as the admission — and must
    NOT depend on what is currently loaded, or a busy card would make every
    preset unfit and the profile reject all requests."""
    from ocabra.config import settings
    from ocabra.core.gpu_manager import GPUProcessInfo
    from ocabra.core.runtime_preset_capacity import _gpu_dict

    empty = SimpleNamespace(index=1, total_vram_mb=24_576, free_vram_mb=24_158, processes=[])
    busy = SimpleNamespace(
        index=1,
        total_vram_mb=24_576,
        free_vram_mb=1_776,
        processes=[
            GPUProcessInfo(
                pid=1, process_name="llama-server", process_type="C", used_vram_mb=22_378
            )
        ],
    )
    buffer = int(settings.vram_buffer_mb)
    assert _gpu_dict(empty)["total_mb"] == 24_576 - 418 - buffer
    assert _gpu_dict(busy)["total_mb"] == 24_576 - 422 - buffer
    # a busy sample without per-process info can't attribute usage: fall back, don't collapse
    unknown = SimpleNamespace(index=1, total_vram_mb=24_576, free_vram_mb=1_776, processes=[])
    assert _gpu_dict(unknown)["total_mb"] == 24_576 - 512 - buffer


def test_a_desktop_on_the_card_is_not_planned_for() -> None:
    """Mapache (27/11): GTX 1660 with ~1 GB of desktop. Counted as an evictable
    process, "max" context planned bonsai-2:9b for 5366 MB and every load
    failed with 4327 MB available after evicting everything."""
    from ocabra.config import settings
    from ocabra.core.gpu_manager import GPUProcessInfo
    from ocabra.core.runtime_preset_capacity import _gpu_dict

    processes = [
        GPUProcessInfo(
            pid=75, process_name="python3.11", process_type="compute", used_vram_mb=1198
        ),
        GPUProcessInfo(pid=1865, process_name=None, process_type="graphics", used_vram_mb=568),
        GPUProcessInfo(pid=632300, process_name=None, process_type="graphics", used_vram_mb=400),
        # The same process in both lists (C+G) is a worker: not foreign.
        GPUProcessInfo(pid=75, process_name="python3.11", process_type="graphics", used_vram_mb=0),
    ]
    gpu = SimpleNamespace(index=0, total_vram_mb=6144, free_vram_mb=3407, processes=processes)
    buffer = int(settings.vram_buffer_mb)
    unattributed = 6144 - 3407 - (1198 + 568 + 400)
    # Lo del escritorio más su margen (sube y baja con lo que haya abierto).
    assert _gpu_dict(gpu)["total_mb"] == 6144 - unattributed - (968 + 256) - buffer
