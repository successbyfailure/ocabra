"""gemma4 E4B was cut to 15572 tokens of context on a 6 GB RTX 3060 (backends#58).

The tester's laptop (oCabra 0.218.2, unsloth gemma-4-E4B-it-qat UD-Q4_K_XL,
llamacpp_mks, 1 slot, q8_0 KV): the context probe measured 131072 at 4460 MiB,
13.5 MiB per 1k tokens, but every load logged «contexto 131072 no cabe con 1
slots (máx 15572)» and a 19324-token request got a 400.

Two causes, both covered here:

* the planner applied the gemma4:26b calibration (+13396 elements per token,
  +1266 MiB) to E4B and counted the whole file as VRAM, although its 1512 MiB
  per-layer embedding table stays on the CPU, and the KV of the 18 layers that
  share it with earlier ones;
* the load re-planned the use case with that formula and ignored the context
  measured for the same preset.

The metadata below is E4B's, read from the published GGUF header (HF range
request, 2026-12-23); the tensor table only keeps the sizes that matter.
"""

from __future__ import annotations

import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ocabra.core import vram_planner as vp
from ocabra.core.measured_context import (
    measurement_config,
    preset_measurement_config,
    trusted_measured_context,
)
from ocabra.core.vram_capacity import ArchResolution, resolve_use_case

MIB = 1024 * 1024
RTX_3060_6GB_MB = 6144
Q8 = 1.0  # KV_CACHE_TYPE_BYTES["q8_0"]

E4B_KV = {
    "general.architecture": "gemma4",
    "gemma4.block_count": 42,
    "gemma4.context_length": 131072,
    "gemma4.embedding_length": 2560,
    "gemma4.attention.head_count": 8,
    "gemma4.attention.head_count_kv": 2,
    "gemma4.attention.key_length": 512,
    "gemma4.attention.value_length": 512,
    "gemma4.attention.key_length_swa": 256,
    "gemma4.attention.value_length_swa": 256,
    "gemma4.attention.sliding_window": 512,
    "gemma4.attention.shared_kv_layers": 18,
    "gemma4.embedding_length_per_layer_input": 256,
    "gemma4.attention.sliding_window_pattern": [1, 1, 1, 1, 1, 0] * 7,
}
#: name -> MiB, adding up to the real file (4020 MiB).
E4B_TENSORS_MB = {
    "blk.0.attn_q.weight": 2148,
    "token_embd.weight": 360,
    "per_layer_token_embd.weight": 1512,
}

#: gemma4 12B (production Ollama blob): neither per-layer embeddings nor shared KV.
GEMMA4_12B_KV = {
    "general.architecture": "gemma4",
    "gemma4.block_count": 48,
    "gemma4.context_length": 262144,
    "gemma4.embedding_length": 3840,
    "gemma4.attention.head_count": 16,
    "gemma4.attention.head_count_kv": [8, 8, 8, 8, 8, 1] * 8,
    "gemma4.attention.key_length": 512,
    "gemma4.attention.value_length": 512,
    "gemma4.attention.key_length_swa": 256,
    "gemma4.attention.sliding_window": 1024,
    "gemma4.attention.shared_kv_layers": 0,
    "gemma4.embedding_length_per_layer_input": 0,
    "gemma4.attention.sliding_window_pattern": [1, 1, 1, 1, 1, 0] * 8,
}


def _str(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_gguf(path: Path, kv: dict, tensors_mb: dict[str, int] | None = None) -> str:
    """GGUF v3 with ``kv`` (str, int, list of small ints) and a tensor table
    laid out in order; the data is a sparse hole, so the file has the real size
    without taking disk."""
    body = b""
    for key, value in kv.items():
        body += _str(key)
        if isinstance(value, str):
            body += struct.pack("<I", 8) + _str(value)
        elif isinstance(value, list):
            body += struct.pack("<I", 9) + struct.pack("<I", 7) + struct.pack("<Q", len(value))
            body += b"".join(struct.pack("<B", int(v)) for v in value)
        else:
            body += struct.pack("<I", 4) + struct.pack("<I", int(value))
    tensors = tensors_mb or {}
    offset = 0
    for name, size_mb in tensors.items():
        body += _str(name) + struct.pack("<I", 1) + struct.pack("<Q", 1) + struct.pack("<I", 0)
        body += struct.pack("<Q", offset)
        offset += size_mb * MIB
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors))
    head += struct.pack("<Q", len(kv)) + body
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(len(head) + offset)
    return str(path)


@pytest.fixture
def e4b(tmp_path):
    path = _write_gguf(tmp_path / "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf", E4B_KV, E4B_TENSORS_MB)
    arch = vp.arch_from_gguf(path)
    assert arch is not None
    return arch, Path(path).stat().st_size / MIB


# -- the estimate without any measurement ---------------------------------


def test_e4b_only_counts_kv_of_layers_that_own_it(e4b):
    arch, _ = e4b
    # 4 global layers among the first 24 (42 - 18 shared) * 2 heads * 1024,
    # plus the 26B's context residual scaled to 8 query heads of 16.
    assert arch.kv_elements_per_token_override == 4 * 2 * 1024 + 13396 // 2
    assert arch.cpu_only_weights_mb == pytest.approx(1512)
    # Bounded sliding-window cache of the 20 local layers that own KV, f16.
    assert arch.fixed_load_overhead_mb == pytest.approx(20 * 2 * 512 * (512 + 512) * 2 / MIB)


def test_e4b_fits_its_trained_context_on_a_6gb_3060(e4b):
    """Before: «contexto 131072 no cabe con 1 slots (máx 15572)»."""
    arch, weights_mb = e4b
    plan = vp.plan_use_case(
        "llamacpp_mks",
        arch,
        weights_mb,
        gpu_total_mb=RTX_3060_6GB_MB,
        requested_context=131072,
        slots=1,
        kv_dtype_bytes=Q8,
    )
    assert plan["effective_context"] == 131072
    assert plan["warnings"] == []


def test_e4b_estimate_stays_close_to_and_above_the_measurement(e4b):
    """The probe measured 4460 MiB at 131072 tokens, 13.5 MiB per 1k."""
    arch, weights_mb = e4b
    total = vp.estimate_total_vram_mb(weights_mb, arch, 131072, kv_dtype_bytes=Q8)
    assert 4460 <= total <= 4460 * 1.15
    per_1k = vp.kv_vram_mb(arch, 1024, Q8)
    assert 13.5 <= per_1k <= 13.5 * 1.15


def test_e4b_still_refuses_what_cannot_fit(e4b):
    """A 4 GB card: the formula keeps protecting the load."""
    arch, weights_mb = e4b
    plan = vp.plan_use_case(
        "llamacpp_mks",
        arch,
        weights_mb,
        gpu_total_mb=4096,
        requested_context=131072,
        slots=1,
        kv_dtype_bytes=Q8,
    )
    assert plan["effective_context"] < 131072
    assert plan["warnings"]


def test_gemma4_12b_keeps_the_26b_calibration(tmp_path):
    arch = vp.arch_from_gguf(_write_gguf(tmp_path / "12b.gguf", GEMMA4_12B_KV))
    assert arch is not None
    assert arch.kv_elements_per_token_override == 8 * 1 * 1024 + 13396
    assert arch.fixed_load_overhead_mb == 1266.0
    assert arch.cpu_only_weights_mb == 0.0


def test_per_layer_table_of_other_architectures_still_counts_as_vram(tmp_path):
    """Only gemma4 E2B/E4B take the per-layer table off the weights."""
    kv = {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 4,
        "qwen4exp.attention.head_count": 8,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 128,
        "qwen4exp.embedding_length": 1024,
    }
    tensors = {"blk.0.attn_q.weight": 10, "per_layer_token_embd.weight": 30}
    arch = vp.arch_from_gguf(_write_gguf(tmp_path / "q.gguf", kv, tensors))
    assert arch is not None
    assert arch.cpu_only_weights_mb == 0.0


def test_partial_offload_scales_the_cpu_only_share(e4b):
    arch, weights_mb = e4b
    full = vp.plan_llama_cpp_vram_mb(arch, weights_mb, 32768, kv_dtype_bytes=Q8)
    half = vp.plan_llama_cpp_vram_mb(
        arch, weights_mb, 32768, gpu_layers=arch.layers // 2, kv_dtype_bytes=Q8
    )
    assert full == vp.estimate_total_vram_mb(weights_mb, arch, 32768, kv_dtype_bytes=Q8)
    assert 0 < half < full


# -- when a measurement describes the load ---------------------------------


def _preset(**overrides):
    values = {
        "preset_key": "3060-128k",
        "context_mode": "fixed",
        "context_tokens": 131072,
        "parallelism": 1,
        "kv_cache_dtype": "q8",
        "placement": {"auto": True, "ubatch_size": 512},
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _policy(preset, gpus=(0,), *, config: bool = True):
    record = {"context_tokens": 131072, "pool_tokens": 131072, "gpu_indices": list(gpus)}
    if config:
        record["config"] = preset_measurement_config(preset, gpus)
    return {"context_probe": {preset.preset_key: record}}


def test_a_measurement_is_trusted_for_the_configuration_it_was_taken_with():
    preset = _preset()
    assert trusted_measured_context(_policy(preset), preset, [0]) == 131072


@pytest.mark.parametrize(
    "change",
    [
        {"parallelism": 2},
        {"kv_cache_dtype": "fp16"},
        {"placement": {"auto": True, "ubatch_size": 512, "n_cpu_moe": 4}},
    ],
)
def test_a_measurement_stops_counting_when_the_preset_changes(change):
    policy = _policy(_preset())
    assert trusted_measured_context(policy, _preset(**change), [0]) is None


def test_a_measurement_on_other_gpus_does_not_count():
    preset = _preset()
    assert trusted_measured_context(_policy(preset, gpus=(1,)), preset, [0]) is None


def test_a_record_without_configuration_is_not_trusted_at_load():
    """Records written before the fingerprint existed: the formula decides."""
    preset = _preset()
    assert trusted_measured_context(_policy(preset, config=False), preset, [0]) is None


def test_a_preset_whose_context_was_changed_by_hand_is_not_trusted():
    policy = _policy(_preset())
    assert trusted_measured_context(policy, _preset(context_tokens=65536), [0]) is None


def test_kv_aliases_give_the_same_fingerprint():
    common = {"gpu_indices": [0], "parallelism": 1, "placement": {}}
    assert measurement_config(kv_cache_dtype="q8", **common) == measurement_config(
        kv_cache_dtype="q8_0", **common
    )


def _state(use_case: dict) -> SimpleNamespace:
    return SimpleNamespace(backend_type="llamacpp_mks", extra_config={"use_case": use_case})


@pytest.fixture
def pessimistic_formula(monkeypatch):
    """The 0.218.2 estimate: 26B constants, whole file as VRAM (max 15572)."""
    arch = vp.ModelArch(
        layers=42,
        n_kv_heads=2,
        key_length=512,
        value_length=512,
        context_length=131072,
        kv_elements_per_token_override=27732,
        fixed_load_overhead_mb=1266.0,
    )

    async def fake_resolution(_state):
        return ArchResolution(arch, 4020.4, "test")

    monkeypatch.setattr("ocabra.core.vram_capacity.resolve_arch_and_weights", fake_resolution)


@pytest.mark.asyncio
async def test_the_load_keeps_a_context_measured_on_the_same_gpu(pessimistic_formula):
    use_case = {
        "context": 131072,
        "slots": 1,
        "kv_dtype": "q8",
        "measured_context": 131072,
        "measured_gpu_indices": [0],
    }
    plan = await resolve_use_case(_state(use_case), RTX_3060_6GB_MB, gpu_indices=[0])
    assert plan["effective_context"] == 131072
    assert plan["measured_context"] == 131072
    assert not [w for w in plan["warnings"] if "no cabe" in w]


@pytest.mark.asyncio
async def test_without_measurement_the_formula_still_cuts(pessimistic_formula):
    use_case = {"context": 131072, "slots": 1, "kv_dtype": "q8"}
    plan = await resolve_use_case(_state(use_case), RTX_3060_6GB_MB, gpu_indices=[0])
    assert plan["effective_context"] == 15572


@pytest.mark.asyncio
@pytest.mark.parametrize("load_gpus", [[1], None])
async def test_a_load_on_other_gpus_does_not_use_the_measurement(pessimistic_formula, load_gpus):
    use_case = {
        "context": 131072,
        "slots": 1,
        "kv_dtype": "q8",
        "measured_context": 131072,
        "measured_gpu_indices": [0],
    }
    plan = await resolve_use_case(_state(use_case), RTX_3060_6GB_MB, gpu_indices=load_gpus)
    assert plan["effective_context"] == 15572


@pytest.mark.asyncio
async def test_the_measurement_never_raises_above_the_requested_context(pessimistic_formula):
    use_case = {
        "context": 65536,
        "slots": 1,
        "kv_dtype": "q8",
        "measured_context": 131072,
        "measured_gpu_indices": [0],
    }
    plan = await resolve_use_case(_state(use_case), RTX_3060_6GB_MB, gpu_indices=[0])
    assert plan["effective_context"] == 65536


# -- the coordinator hands the measurement to the load ---------------------


async def _plan_for(monkeypatch, policy, preset):
    from ocabra.core.runtime_coordinator import plan_profile_runtime

    profile = SimpleNamespace(
        profile_id="gemma4:e4b",
        base_model_id="llamacpp_mks/gemma4:e4b",
        load_overrides=None,
        runtime_policy={"selection": "prefer_loaded", **policy},
        runtime_presets=[preset],
    )
    state = SimpleNamespace(
        model_id=profile.base_model_id,
        backend_type="llamacpp_mks",
        status=SimpleNamespace(value="configured"),
        load_policy=SimpleNamespace(value="warm"),
        extra_config={"llama_cpp": {"ctx_size": 131072, "disabled_gpus": []}},
    )
    manager = SimpleNamespace(
        get_state=AsyncMock(return_value=state),
        gpu_manager=SimpleNamespace(
            get_all_states=AsyncMock(
                return_value=[SimpleNamespace(index=0, total_vram_mb=RTX_3060_6GB_MB)]
            )
        ),
        list_states=AsyncMock(return_value=[state]),
    )
    monkeypatch.setattr(
        "ocabra.core.runtime_coordinator.runtime_capacity_cache.resolve",
        AsyncMock(
            return_value=[
                {
                    "preset_key": preset.preset_key,
                    "resolved": True,
                    "fits": True,
                    "effective_context": 131072,
                    "effective_parallelism": 1,
                    "target_gpus": [0],
                    "runtime_key": "runtime:3060",
                }
            ]
        ),
    )
    plan = await plan_profile_runtime(
        profile, manager, {"messages": [{"role": "user", "content": "hola"}], "max_tokens": 1}
    )
    return plan.load_overrides["use_case"]


def _coordinator_preset(**overrides):
    return _preset(
        placement_policy="forced",
        preferred_gpus=[0],
        load_policy="warm",
        enabled=True,
        is_default=True,
        priority=10,
        **overrides,
    )


@pytest.mark.asyncio
async def test_coordinator_passes_a_valid_measurement_to_the_load(monkeypatch):
    preset = _coordinator_preset()
    use_case = await _plan_for(monkeypatch, _policy(preset), preset)
    assert use_case["measured_context"] == 131072
    assert use_case["measured_gpu_indices"] == [0]


@pytest.mark.asyncio
async def test_coordinator_drops_a_measurement_of_another_configuration(monkeypatch):
    measured = _coordinator_preset()
    current = _coordinator_preset(kv_cache_dtype="fp16")
    use_case = await _plan_for(monkeypatch, _policy(measured), current)
    assert "measured_context" not in use_case
