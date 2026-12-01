from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ocabra.backends.llama_cpp_backend import LlamaCppBackend, _compose_visible_devices
from tests._helpers import make_fake_proc


def _fake_proc(returncode: int | None = None) -> MagicMock:
    return make_fake_proc(pid=5151, returncode=returncode, with_stderr=True)


def _stub_settings(mock_settings: MagicMock, models_dir: str) -> None:
    """Apply the standard llama_cpp settings stub used across tests."""
    mock_settings.models_dir = models_dir
    mock_settings.llama_cpp_server_bin = "/usr/local/bin/llama-server"
    mock_settings.llama_cpp_gpu_layers = 16
    mock_settings.llama_cpp_ctx_size = 8192
    mock_settings.llama_cpp_threads = 8
    mock_settings.llama_cpp_batch_size = 256
    mock_settings.llama_cpp_ubatch_size = 64
    mock_settings.llama_cpp_flash_attn = True
    mock_settings.llama_cpp_mlock = True
    mock_settings.llama_cpp_embeddings = False
    mock_settings.llama_cpp_startup_timeout_s = 30
    mock_settings.cuda_device_order = "PCI_BUS_ID"


def test_resolve_model_file_ignores_derived_worker_suffix(tmp_path: Path) -> None:
    gguf = tmp_path / "qwen-embed.gguf"
    gguf.write_bytes(b"GGUF")
    backend = LlamaCppBackend()

    with patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings:
        mock_settings.models_dir = str(tmp_path)
        resolved = backend._resolve_model_file("qwen-embed::0123456789ab", {})

    assert resolved == gguf


async def _capture_load_cmd(
    tmp_path: Path,
    extra_config: dict[str, Any],
) -> list[str]:
    """Run ``LlamaCppBackend.load`` with mocks and return the worker argv."""
    gguf = tmp_path / "demo.gguf"
    if not gguf.exists():
        gguf.write_bytes(b"GGUF" * 1024)

    proc = _fake_proc()
    backend = LlamaCppBackend()
    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings,
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as create_proc,
        patch.object(LlamaCppBackend, "_wait_for_startup", new=AsyncMock()),
    ):
        _stub_settings(mock_settings, str(tmp_path))
        await backend.load("demo", [1], port=18099, extra_config=extra_config)

    return list(create_proc.await_args.args)


@pytest.mark.asyncio
async def test_load_success(tmp_path: Path) -> None:
    gguf = tmp_path / "demo.gguf"
    gguf.write_bytes(b"GGUF" * 1024)

    proc = _fake_proc()
    backend = LlamaCppBackend()
    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings,
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as create_proc,
        patch.object(LlamaCppBackend, "_wait_for_startup", new=AsyncMock()),
    ):
        _stub_settings(mock_settings, str(tmp_path))
        info = await backend.load("demo", [1], port=18031, extra_config={})

    assert info.backend_type == "llama_cpp"
    assert info.port == 18031
    assert info.pid == 5151
    args = create_proc.await_args.args
    assert "llama_cpp_worker.py" in str(args[1])
    assert "--gpu-layers" in args
    assert "--flash-attn" in args
    assert info.vram_used_mb > 0
    # By default no Tier 1 flag is emitted.
    assert "--no-mmap" not in args
    assert "--seed" not in args
    assert "--no-kv-offload" not in args
    assert "--rope-freq-base" not in args
    assert "--rope-freq-scale" not in args


@pytest.mark.asyncio
async def test_cancelled_startup_kills_partial_worker(tmp_path: Path) -> None:
    gguf = tmp_path / "demo.gguf"
    gguf.write_bytes(b"GGUF" * 1024)

    proc = _fake_proc()
    backend = LlamaCppBackend()
    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings,
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)),
        patch.object(
            LlamaCppBackend,
            "_wait_for_startup",
            new=AsyncMock(side_effect=asyncio.CancelledError),
        ),
        patch.object(backend, "_kill_process", new=AsyncMock()) as kill_process,
    ):
        _stub_settings(mock_settings, str(tmp_path))
        with pytest.raises(asyncio.CancelledError):
            await backend.load("demo", [1], port=18031, extra_config={})

    kill_process.assert_awaited_once_with("demo")


@pytest.mark.asyncio
async def test_capabilities_use_embedding_flag_and_context() -> None:
    backend = LlamaCppBackend()
    backend._model_configs["demo-embed"] = {"embedding": True, "ctx_size": 16384}

    caps = await backend.get_capabilities("demo-embed")

    assert caps.embeddings is True
    assert caps.chat is False
    assert caps.context_length == 16384


@pytest.mark.asyncio
async def test_worker_hash_suffix_does_not_trigger_name_heuristics() -> None:
    """Un hash de worker con «e5» no convierte un modelo de chat en embeddings."""
    backend = LlamaCppBackend()
    worker = "bonsai-2:9b::84739778e57b"
    backend._model_configs[worker] = {"ctx_size": 8192}

    caps = await backend.get_capabilities(worker)

    assert caps.embeddings is False
    assert caps.chat is True
    # Un modelo de embeddings de verdad sigue detectándose por su nombre.
    backend._model_configs["e5-large::0123456789ab"] = {"ctx_size": 512}
    assert (await backend.get_capabilities("e5-large::0123456789ab")).chat is False


# --- Sprint 17.1 — Tier 1 flag wiring ---


@pytest.mark.asyncio
async def test_mmap_false_emits_no_mmap_flag(tmp_path: Path) -> None:
    args = await _capture_load_cmd(tmp_path, {"llama_cpp": {"mmap": False}})
    assert "--no-mmap" in args


@pytest.mark.asyncio
async def test_mmap_true_does_not_emit_no_mmap_flag(tmp_path: Path) -> None:
    args = await _capture_load_cmd(tmp_path, {"llama_cpp": {"mmap": True}})
    assert "--no-mmap" not in args


@pytest.mark.asyncio
async def test_mmap_unset_does_not_emit_no_mmap_flag(tmp_path: Path) -> None:
    args = await _capture_load_cmd(tmp_path, {})
    assert "--no-mmap" not in args


@pytest.mark.asyncio
async def test_seed_emits_seed_flag(tmp_path: Path) -> None:
    args = await _capture_load_cmd(tmp_path, {"llama_cpp": {"seed": 1234}})
    assert "--seed" in args
    idx = args.index("--seed")
    assert args[idx + 1] == "1234"


@pytest.mark.asyncio
async def test_seed_unset_does_not_emit_seed_flag(tmp_path: Path) -> None:
    args = await _capture_load_cmd(tmp_path, {})
    assert "--seed" not in args


@pytest.mark.asyncio
async def test_no_kv_offload_emits_flag(tmp_path: Path) -> None:
    args = await _capture_load_cmd(tmp_path, {"llama_cpp": {"no_kv_offload": True}})
    assert "--no-kv-offload" in args


@pytest.mark.asyncio
async def test_no_kv_offload_false_does_not_emit_flag(tmp_path: Path) -> None:
    args = await _capture_load_cmd(tmp_path, {"llama_cpp": {"no_kv_offload": False}})
    assert "--no-kv-offload" not in args


@pytest.mark.asyncio
async def test_rope_freq_base_emits_flag_with_value(tmp_path: Path) -> None:
    args = await _capture_load_cmd(tmp_path, {"llama_cpp": {"rope_freq_base": 10000.0}})
    assert "--rope-freq-base" in args
    idx = args.index("--rope-freq-base")
    assert float(args[idx + 1]) == pytest.approx(10000.0)


@pytest.mark.asyncio
async def test_rope_freq_scale_emits_flag_with_value(tmp_path: Path) -> None:
    args = await _capture_load_cmd(tmp_path, {"llama_cpp": {"rope_freq_scale": 0.5}})
    assert "--rope-freq-scale" in args
    idx = args.index("--rope-freq-scale")
    assert float(args[idx + 1]) == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_rope_freq_unset_does_not_emit_flag(tmp_path: Path) -> None:
    args = await _capture_load_cmd(tmp_path, {})
    assert "--rope-freq-base" not in args
    assert "--rope-freq-scale" not in args


@pytest.mark.asyncio
async def test_camel_case_keys_resolve_in_nested_section(tmp_path: Path) -> None:
    """Frontend persists camelCase keys; backend must accept both spellings."""
    args = await _capture_load_cmd(
        tmp_path,
        {"llama_cpp": {"noKvOffload": True, "ropeFreqBase": 8000.0}},
    )
    assert "--no-kv-offload" in args
    assert "--rope-freq-base" in args


@pytest.mark.asyncio
async def test_all_tier1_flags_combined(tmp_path: Path) -> None:
    args = await _capture_load_cmd(
        tmp_path,
        {
            "llama_cpp": {
                "mmap": False,
                "seed": 42,
                "no_kv_offload": True,
                "rope_freq_base": 12345.6,
                "rope_freq_scale": 0.25,
            }
        },
    )
    for flag in ("--no-mmap", "--seed", "--no-kv-offload", "--rope-freq-base", "--rope-freq-scale"):
        assert flag in args, f"missing {flag} in {args}"


# --- Sprint 17.2 — KV cache quantization ---


@pytest.mark.asyncio
async def test_load_passes_cache_type_flags(tmp_path: Path) -> None:
    gguf = tmp_path / "demo.gguf"
    gguf.write_bytes(b"GGUF" * 1024)

    proc = _fake_proc()
    backend = LlamaCppBackend()
    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings,
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as create_proc,
        patch.object(LlamaCppBackend, "_wait_for_startup", new=AsyncMock()),
    ):
        mock_settings.models_dir = str(tmp_path)
        mock_settings.llama_cpp_server_bin = "/usr/local/bin/llama-server"
        mock_settings.llama_cpp_gpu_layers = 16
        mock_settings.llama_cpp_ctx_size = 8192
        mock_settings.llama_cpp_threads = 8
        mock_settings.llama_cpp_batch_size = 256
        mock_settings.llama_cpp_ubatch_size = 64
        mock_settings.llama_cpp_flash_attn = True  # required for cache_type_v != f16
        mock_settings.llama_cpp_mlock = False
        mock_settings.llama_cpp_embeddings = False
        mock_settings.llama_cpp_startup_timeout_s = 30
        mock_settings.cuda_device_order = "PCI_BUS_ID"

        extra_config = {
            "llama_cpp": {
                "cache_type_k": "q8_0",
                "cache_type_v": "q4_0",
            }
        }
        await backend.load("demo", [0], port=18032, extra_config=extra_config)

    args = list(create_proc.await_args.args)
    assert "--cache-type-k" in args
    assert "q8_0" in args
    assert "--cache-type-v" in args
    assert "q4_0" in args


@pytest.mark.asyncio
async def test_load_passes_elastic_kv_flags(tmp_path: Path) -> None:
    args = await _capture_load_cmd(
        tmp_path,
        {
            "llama_cpp": {
                "kv_unified": True,
                "kv_unified_per_slot": 32768,
                "cache_ram_mib": 0,
                "cache_idle_slots": False,
            }
        },
    )

    assert "--kv-unified" in args
    assert args[args.index("--kv-unified-per-slot") + 1] == "32768"
    assert args[args.index("--cache-ram") + 1] == "0"
    assert "--no-cache-idle-slots" in args


@pytest.mark.asyncio
async def test_load_accepts_camel_case_elastic_kv_flags(tmp_path: Path) -> None:
    args = await _capture_load_cmd(
        tmp_path,
        {
            "llama_cpp": {
                "kvUnified": False,
                "kvUnifiedPerSlot": 16384,
                "cacheRamMib": -1,
                "cacheIdleSlots": True,
            }
        },
    )

    assert "--no-kv-unified" in args
    assert args[args.index("--kv-unified-per-slot") + 1] == "16384"
    assert args[args.index("--cache-ram") + 1] == "-1"
    assert "--cache-idle-slots" in args


def test_load_config_validates_elastic_kv_ranges() -> None:
    from ocabra.schemas.backend_load import LlamaCppLoadConfig

    config = LlamaCppLoadConfig(
        kv_unified=True,
        kv_unified_per_slot=32768,
        cache_ram_mib=0,
        cache_idle_slots=False,
    )
    assert config.kv_unified_per_slot == 32768
    assert config.cache_ram_mib == 0

    with pytest.raises(ValueError):
        LlamaCppLoadConfig(kv_unified_per_slot=0)
    with pytest.raises(ValueError):
        LlamaCppLoadConfig(cache_ram_mib=-2)


def test_load_config_validates_vision_mode() -> None:
    from ocabra.schemas.backend_load import LlamaCppLoadConfig

    config = LlamaCppLoadConfig(
        mmproj_model_id="/data/mmproj.gguf",
        vision_mode="on_demand",
    )
    assert config.vision_mode == "on_demand"

    with pytest.raises(ValueError, match="requires mmproj_model_id"):
        LlamaCppLoadConfig(vision_mode="enabled")
    with pytest.raises(ValueError, match="requires mmproj_model_id"):
        LlamaCppLoadConfig(vision_mode="on_demand")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra_config", "message"),
    [
        ({"llama_cpp": {"kv_unified_per_slot": 0}}, "kv_unified_per_slot"),
        ({"llama_cpp": {"cache_ram_mib": -2}}, "cache_ram_mib"),
    ],
)
async def test_load_rejects_invalid_elastic_kv_ranges(
    tmp_path: Path,
    extra_config: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        await _capture_load_cmd(tmp_path, extra_config)


@pytest.mark.asyncio
async def test_load_rejects_quantized_v_without_flash_attn(tmp_path: Path) -> None:
    gguf = tmp_path / "demo.gguf"
    gguf.write_bytes(b"GGUF" * 1024)

    backend = LlamaCppBackend()
    with patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings:
        mock_settings.models_dir = str(tmp_path)
        mock_settings.llama_cpp_server_bin = "/usr/local/bin/llama-server"
        mock_settings.llama_cpp_gpu_layers = 16
        mock_settings.llama_cpp_ctx_size = 8192
        mock_settings.llama_cpp_threads = 8
        mock_settings.llama_cpp_batch_size = 256
        mock_settings.llama_cpp_ubatch_size = 64
        mock_settings.llama_cpp_flash_attn = False  # <-- the gating bit
        mock_settings.llama_cpp_mlock = False
        mock_settings.llama_cpp_embeddings = False
        mock_settings.llama_cpp_startup_timeout_s = 30
        mock_settings.cuda_device_order = "PCI_BUS_ID"

        extra_config = {"llama_cpp": {"cache_type_v": "q4_0"}}
        with pytest.raises(ValueError, match="flash_attn"):
            await backend.load("demo", [0], port=18033, extra_config=extra_config)


def test_load_config_validator_rejects_quantized_v_without_flash_attn() -> None:
    """Pydantic-level validation mirrors the backend gating."""
    from ocabra.schemas.backend_load import LlamaCppLoadConfig

    with pytest.raises(ValueError, match="flash_attn"):
        LlamaCppLoadConfig(cache_type_v="q4_0")

    # f16 V cache is fine without flash_attn.
    cfg = LlamaCppLoadConfig(cache_type_v="f16")
    assert cfg.cache_type_v == "f16"

    # Quantized V cache works when flash_attn is on.
    cfg = LlamaCppLoadConfig(cache_type_v="q4_0", flash_attn=True)
    assert cfg.cache_type_v == "q4_0"


def test_speculative_config_accepts_self_speculative_mtp_without_draft_model_id() -> None:
    """2026-10-27 bug: the schema required draft_model_id and forbade
    spec_type as an unknown field, so qwen3.8:27b's real production config
    (`{"spec_type": "draft-mtp"}`, self-speculative — no external draft
    GGUF, the backend has read spec_type correctly since Sprint 17.4, see
    llama_cpp_backend.py) failed Pydantic validation on every single
    memory-estimate/preset-preview call for this model, silently falling
    back to a 'config inválida' warning + the crude heuristic estimate."""
    from ocabra.schemas.backend_load import LlamaCppLoadConfig, SpeculativeConfig

    cfg = LlamaCppLoadConfig(speculative={"spec_type": "draft-mtp"})
    assert cfg.speculative is not None
    assert cfg.speculative.spec_type == "draft-mtp"
    assert cfg.speculative.draft_model_id is None

    # External draft model (no self-speculation) still works too.
    cfg2 = SpeculativeConfig(draft_model_id="some/draft-model")
    assert cfg2.spec_type is None


def test_speculative_config_rejects_neither_spec_type_nor_draft_model_id() -> None:
    from ocabra.schemas.backend_load import SpeculativeConfig

    with pytest.raises(ValueError, match="spec_type"):
        SpeculativeConfig()


# ---------------------------------------------------------------------------
# Sprint 17.3 — Multi-GPU + MoE CPU offload
# Sprint 17.4 — Speculative decoding + runtime alterno + concurrent slots
# ---------------------------------------------------------------------------


def _patch_settings(mock_settings: MagicMock, models_dir: str) -> None:
    """Apply the baseline llama_cpp settings used by load() tests."""

    mock_settings.models_dir = models_dir
    mock_settings.llama_cpp_server_bin = "/usr/local/bin/llama-server"
    mock_settings.llama_cpp_gpu_layers = 16
    mock_settings.llama_cpp_ctx_size = 8192
    mock_settings.llama_cpp_threads = 8
    mock_settings.llama_cpp_batch_size = 256
    mock_settings.llama_cpp_ubatch_size = 64
    mock_settings.llama_cpp_flash_attn = False
    mock_settings.llama_cpp_mlock = False
    mock_settings.llama_cpp_embeddings = False
    mock_settings.llama_cpp_startup_timeout_s = 30
    mock_settings.cuda_device_order = "PCI_BUS_ID"
    mock_settings.backends_dir = str(Path(models_dir) / "backends")


def test_compose_visible_devices_excludes_disabled() -> None:
    assert _compose_visible_devices([0, 1, 2], [1]) == [0, 2]
    assert _compose_visible_devices([0, 1], None) == [0, 1]
    assert _compose_visible_devices([0, 1], []) == [0, 1]
    # Order is preserved (matters for --main-gpu semantics).
    assert _compose_visible_devices([2, 0, 1], [0]) == [2, 1]


def test_compose_visible_devices_with_gpu_manager_validates() -> None:
    manager = SimpleNamespace(_states={0: object(), 1: object()})
    # Index 5 is unknown to the manager; it must not be silently filtered out
    # of preferred_gpu, but it also should not raise.
    assert _compose_visible_devices([0, 1], [5], gpu_manager=manager) == [0, 1]
    assert _compose_visible_devices([0, 1], [1], gpu_manager=manager) == [0]


@pytest.mark.asyncio
async def test_load_forwards_multi_gpu_and_moe_flags(tmp_path: Path) -> None:
    gguf = tmp_path / "moe.gguf"
    gguf.write_bytes(b"GGUF" * 1024)

    proc = _fake_proc()
    backend = LlamaCppBackend()
    extra = {
        "llama_cpp": {
            "main_gpu": 1,
            "tensor_split": [3, 1],
            "split_mode": "row",
            "n_cpu_moe": 4,
            "override_tensor": "exps=CPU",
        }
    }
    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings,
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as create_proc,
        patch.object(LlamaCppBackend, "_wait_for_startup", new=AsyncMock()),
    ):
        _patch_settings(mock_settings, str(tmp_path))
        await backend.load("moe", [0, 1], port=18032, extra_config=extra)

    args = list(create_proc.await_args.args)
    assert "--main-gpu" in args and args[args.index("--main-gpu") + 1] == "1"
    assert "--tensor-split" in args and args[args.index("--tensor-split") + 1] == "3,1"
    assert "--split-mode" in args and args[args.index("--split-mode") + 1] == "row"
    assert "--n-cpu-moe" in args and args[args.index("--n-cpu-moe") + 1] == "4"
    assert "--override-tensor" in args
    assert args[args.index("--override-tensor") + 1] == "exps=CPU"


@pytest.mark.asyncio
async def test_load_disabled_gpus_filters_cuda_visible_devices(tmp_path: Path) -> None:
    gguf = tmp_path / "demo.gguf"
    gguf.write_bytes(b"GGUF" * 1024)

    proc = _fake_proc()
    backend = LlamaCppBackend()
    extra = {"llama_cpp": {"disabled_gpus": [0]}}
    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings,
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as create_proc,
        patch.object(LlamaCppBackend, "_wait_for_startup", new=AsyncMock()),
    ):
        _patch_settings(mock_settings, str(tmp_path))
        info = await backend.load("demo", [0, 1], port=18033, extra_config=extra)

    env = create_proc.await_args.kwargs["env"]
    # GPU 0 was disabled; only GPU 1 should be visible to the worker.
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert info.gpu_indices == [1]


@pytest.mark.asyncio
async def test_load_evenly_strategy_autocomputes_tensor_split(tmp_path: Path) -> None:
    gguf = tmp_path / "demo.gguf"
    gguf.write_bytes(b"GGUF" * 1024)

    proc = _fake_proc()
    # Mock GPU manager: GPU 0 = 12 GB, GPU 1 = 24 GB.
    manager = MagicMock()
    manager._states = {0: object(), 1: object()}
    manager.get_state = AsyncMock(
        side_effect=lambda idx: SimpleNamespace(total_vram_mb={0: 12 * 1024, 1: 24 * 1024}[idx])
    )

    backend = LlamaCppBackend(gpu_manager=manager)
    extra = {"llama_cpp": {"split_strategy": "evenly"}}
    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings,
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as create_proc,
        patch.object(LlamaCppBackend, "_wait_for_startup", new=AsyncMock()),
    ):
        _patch_settings(mock_settings, str(tmp_path))
        await backend.load("demo", [0, 1], port=18034, extra_config=extra)

    args = list(create_proc.await_args.args)
    # Smallest GPU is normalised to 1 → ratios become 1,2.
    assert "--tensor-split" in args
    csv = args[args.index("--tensor-split") + 1]
    assert csv == "1,2"
    manager.get_state.assert_awaited()


def test_compute_evenly_tensor_split_returns_none_without_manager() -> None:
    backend = LlamaCppBackend()
    # No event loop required because we exercise the helper directly through
    # the public surface used by load(): asyncio.run is fine for one call.
    import asyncio

    result = asyncio.run(backend._compute_evenly_tensor_split([0, 1]))
    assert result is None


# --- Sprint 17.4 — Speculative decoding + runtime alterno ---


@pytest.mark.asyncio
async def test_load_passes_speculative_flags(tmp_path: Path) -> None:
    """Speculative draft + draft_n/min/p_min should reach llama-server cmd.

    ``spec_type`` is part of the fixture on purpose: a draft whose type is
    neither configured nor readable from the file is dropped instead of being
    passed on, because llama-server aborts on that combination (see
    ``tests/core/test_draft_spec_type.py``).
    """
    target = tmp_path / "target.gguf"
    target.write_bytes(b"GGUF" * 1024)
    draft = tmp_path / "draft.gguf"
    draft.write_bytes(b"GGUF" * 256)

    proc = _fake_proc()
    backend = LlamaCppBackend()
    extra_config = {
        "llama_cpp": {
            "speculative": {
                "spec_type": "draft-eagle3",
                "draft_model_id": str(draft),
                "draft_n": 8,
                "draft_min": 2,
                "draft_p_min": 0.4,
            },
            "parallel_slots": 4,
            "cont_batching": True,
        }
    }
    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings,
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as create_proc,
        patch.object(LlamaCppBackend, "_wait_for_startup", new=AsyncMock()),
    ):
        _patch_settings(mock_settings, str(tmp_path))
        await backend.load("target", [1], port=18045, extra_config=extra_config)

    args = list(create_proc.await_args.args)
    assert "--model-draft" in args
    assert str(draft) in args
    assert "--spec-type" in args and args[args.index("--spec-type") + 1] == "draft-eagle3"
    assert "--spec-draft-n-max" in args and args[args.index("--spec-draft-n-max") + 1] == "8"
    assert "--spec-draft-n-min" in args and args[args.index("--spec-draft-n-min") + 1] == "2"
    assert "--spec-draft-p-min" in args
    assert "--parallel" in args and args[args.index("--parallel") + 1] == "4"
    assert "--cont-batching" in args


@pytest.mark.asyncio
async def test_load_passes_draft_placement_flags(tmp_path: Path) -> None:
    """Expertos del borrador en RAM o en un dispositivo concreto (2026-11-13)."""
    target = tmp_path / "target.gguf"
    target.write_bytes(b"GGUF" * 1024)
    draft = tmp_path / "mtp.gguf"
    draft.write_bytes(b"GGUF" * 256)
    proc = _fake_proc()
    backend = LlamaCppBackend()
    extra_config = {
        "llama_cpp": {
            "speculative": {
                "spec_type": "draft-mtp",
                "draft_model_id": str(draft),
                "draft_cpu_moe": True,
                "draft_device": "CUDA1",
            }
        }
    }
    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings,
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as create_proc,
        patch.object(LlamaCppBackend, "_wait_for_startup", new=AsyncMock()),
    ):
        _patch_settings(mock_settings, str(tmp_path))
        await backend.load("target", [1], port=18046, extra_config=extra_config)

    args = list(create_proc.await_args.args)
    assert "--cpu-moe-draft" in args
    assert args[args.index("--device-draft") + 1] == "CUDA1"


@pytest.mark.asyncio
async def test_load_passes_self_contained_mtp_spec_type(tmp_path: Path) -> None:
    """spec_type alone (no draft_model_id) self-speculates from a nextn block
    baked into the main GGUF — no --model-draft should be added."""
    target = tmp_path / "target.gguf"
    target.write_bytes(b"GGUF" * 1024)

    proc = _fake_proc()
    backend = LlamaCppBackend()
    extra_config = {
        "llama_cpp": {
            "speculative": {
                "spec_type": "draft-mtp",
                "draft_n": 4,
            },
        }
    }
    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings,
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as create_proc,
        patch.object(LlamaCppBackend, "_wait_for_startup", new=AsyncMock()),
    ):
        _patch_settings(mock_settings, str(tmp_path))
        await backend.load("target", [1], port=18046, extra_config=extra_config)

    args = list(create_proc.await_args.args)
    assert "--model-draft" not in args
    assert "--spec-type" in args and args[args.index("--spec-type") + 1] == "draft-mtp"
    assert "--spec-draft-n-max" in args and args[args.index("--spec-draft-n-max") + 1] == "4"


@pytest.mark.asyncio
async def test_load_passes_mmproj_flag(tmp_path: Path) -> None:
    """2026-10-27: vision support (gemma4:26b's clip/gemma4v projector) was
    entirely unimplemented — extra_config had nowhere to put a --mmproj
    path. Validated live against the real gemma4:26b GGUFs (external
    draft-mtp model + mmproj together) before adding this."""
    target = tmp_path / "target.gguf"
    target.write_bytes(b"GGUF" * 1024)
    draft = tmp_path / "draft.gguf"
    draft.write_bytes(b"GGUF" * 256)
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"GGUF" * 512)

    proc = _fake_proc()
    backend = LlamaCppBackend()
    extra_config = {
        "llama_cpp": {
            "speculative": {
                "spec_type": "draft-mtp",
                "draft_model_id": str(draft),
            },
            "mmproj_model_id": str(mmproj),
        }
    }
    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings,
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as create_proc,
        patch.object(LlamaCppBackend, "_wait_for_startup", new=AsyncMock()),
    ):
        _patch_settings(mock_settings, str(tmp_path))
        await backend.load("target", [1], port=18047, extra_config=extra_config)

    args = list(create_proc.await_args.args)
    assert "--mmproj" in args and args[args.index("--mmproj") + 1] == str(mmproj)
    assert "--model-draft" in args and args[args.index("--model-draft") + 1] == str(draft)
    assert "--spec-type" in args and args[args.index("--spec-type") + 1] == "draft-mtp"


@pytest.mark.asyncio
async def test_load_on_demand_vision_enables_props_without_loading_mmproj(
    tmp_path: Path,
) -> None:
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"GGUF" * 512)

    args = await _capture_load_cmd(
        tmp_path,
        {
            "llama_cpp": {
                "mmproj_model_id": str(mmproj),
                "vision_mode": "on_demand",
            }
        },
    )

    assert "--props" in args
    assert "--mmproj" not in args


@pytest.mark.asyncio
async def test_load_disabled_vision_does_not_load_mmproj(tmp_path: Path) -> None:
    mmproj = tmp_path / "missing-is-allowed-while-disabled.gguf"

    args = await _capture_load_cmd(
        tmp_path,
        {
            "llama_cpp": {
                "mmproj_model_id": str(mmproj),
                "vision_mode": "disabled",
            }
        },
    )

    assert "--props" not in args
    assert "--mmproj" not in args


@pytest.mark.asyncio
async def test_get_capabilities_reports_vision_when_mmproj_configured() -> None:
    backend = LlamaCppBackend()
    backend._model_configs["gemma4-26b"] = {"mmproj_model_id": "/data/mmproj.gguf"}

    caps = await backend.get_capabilities("gemma4-26b")

    assert caps.vision is True


@pytest.mark.asyncio
async def test_get_capabilities_respects_disabled_and_on_demand_vision() -> None:
    backend = LlamaCppBackend()
    backend._model_configs["disabled"] = {
        "mmproj_model_id": "/data/mmproj.gguf",
        "vision_mode": "disabled",
    }
    backend._model_configs["on-demand"] = {
        "mmproj_model_id": "/data/mmproj.gguf",
        "vision_mode": "on_demand",
    }

    assert (await backend.get_capabilities("disabled")).vision is False
    assert (await backend.get_capabilities("on-demand")).vision is True


@pytest.mark.asyncio
async def test_prepare_request_activates_on_demand_vision_only_once() -> None:
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "success": True,
        "vision": {"enabled": True, "active": True},
    }
    client = AsyncMock()
    client.post.return_value = response
    client_context = AsyncMock()
    client_context.__aenter__.return_value = client

    backend = LlamaCppBackend()
    backend._model_configs["demo"] = {
        "vision_mode": "on_demand",
        "mmproj_path": "/data/mmproj.gguf",
    }
    backend._processes["demo"] = SimpleNamespace(port=18047)
    body = {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "data:..."}}],
            }
        ]
    }

    with patch("ocabra.backends.llama_cpp_backend.httpx.AsyncClient", return_value=client_context):
        await backend.prepare_request("demo", "/v1/chat/completions", body)
        await backend.prepare_request("demo", "/v1/chat/completions", body)

    client.post.assert_awaited_once_with(
        "http://127.0.0.1:18047/props",
        json={"vision": {"enabled": True, "mmproj": "/data/mmproj.gguf"}},
    )
    assert "demo" in backend._vision_active


@pytest.mark.asyncio
async def test_prepare_request_retries_vision_activation_while_slots_are_active() -> None:
    busy = MagicMock(status_code=503)
    ready = MagicMock(status_code=200)
    ready.raise_for_status.return_value = None
    ready.json.return_value = {
        "success": True,
        "vision": {"enabled": True, "active": True},
    }
    client = AsyncMock()
    client.post.side_effect = [busy, ready]
    client_context = AsyncMock()
    client_context.__aenter__.return_value = client
    backend = LlamaCppBackend()
    backend._model_configs["demo"] = {
        "vision_mode": "on_demand",
        "mmproj_path": "/data/mmproj.gguf",
    }
    backend._processes["demo"] = SimpleNamespace(port=18047)

    with (
        patch("ocabra.backends.llama_cpp_backend.httpx.AsyncClient", return_value=client_context),
        patch("ocabra.backends.llama_cpp_backend.asyncio.sleep", new_callable=AsyncMock) as sleep,
    ):
        await backend.prepare_request(
            "demo",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "images": ["base64"]}]},
        )

    assert client.post.await_count == 2
    sleep.assert_awaited_once_with(0.1)
    assert "demo" in backend._vision_active


@pytest.mark.asyncio
async def test_text_request_waits_for_in_progress_vision_activation() -> None:
    backend = LlamaCppBackend()
    backend._model_configs["demo"] = {"vision_mode": "on_demand"}
    lock = backend._vision_locks.setdefault("demo", asyncio.Lock())
    await lock.acquire()

    pending = asyncio.create_task(
        backend.prepare_request(
            "demo",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hello"}]},
        )
    )
    await asyncio.sleep(0)
    assert not pending.done()

    lock.release()
    await pending


@pytest.mark.asyncio
async def test_prepare_request_rejects_upstream_props_noop() -> None:
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"success": True}
    client = AsyncMock()
    client.post.return_value = response
    client_context = AsyncMock()
    client_context.__aenter__.return_value = client
    backend = LlamaCppBackend()
    backend._model_configs["demo"] = {
        "vision_mode": "on_demand",
        "mmproj_path": "/data/mmproj.gguf",
    }
    backend._processes["demo"] = SimpleNamespace(port=18047)

    with (
        patch(
            "ocabra.backends.llama_cpp_backend.httpx.AsyncClient",
            return_value=client_context,
        ),
        pytest.raises(RuntimeError, match="rejected vision activation"),
    ):
        await backend.prepare_request(
            "demo",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "images": ["base64"]}]},
        )

    assert "demo" not in backend._vision_active


@pytest.mark.asyncio
async def test_prepare_request_rejects_image_when_vision_disabled() -> None:
    backend = LlamaCppBackend()
    backend._model_configs["demo"] = {"vision_mode": "disabled"}

    with pytest.raises(ValueError, match="Vision is disabled"):
        await backend.prepare_request(
            "demo",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "images": ["base64"]}]},
        )


def _write_minimal_gguf(path: Path, context_length: int) -> None:
    import struct

    kv = {
        "general.architecture": "testarch",
        "testarch.block_count": 1,
        "testarch.attention.head_count": 1,
        "testarch.embedding_length": 1,
        "testarch.context_length": context_length,
    }
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", 0)
    out += struct.pack("<Q", len(kv))
    for key, value in kv.items():
        key_bytes = key.encode("utf-8")
        out += struct.pack("<Q", len(key_bytes)) + key_bytes
        if isinstance(value, str):
            out += struct.pack("<I", 8)
            val_bytes = value.encode("utf-8")
            out += struct.pack("<Q", len(val_bytes)) + val_bytes
        else:
            out += struct.pack("<I", 4) + struct.pack("<I", int(value))
    path.write_bytes(bytes(out))


@pytest.mark.asyncio
async def test_get_capabilities_reports_native_context_from_gguf(tmp_path: Path) -> None:
    """native_context_length is the GGUF's architectural ceiling, independent
    of whatever --ctx-size preset happens to be configured right now — it
    must NOT collapse to the (much smaller) currently-configured ctx_size."""
    model_file = tmp_path / "model.gguf"
    _write_minimal_gguf(model_file, context_length=262144)
    backend = LlamaCppBackend()
    backend._model_configs["gemma4-26b"] = {
        "ctx_size": 32768,
        "model_file": str(model_file),
    }

    caps = await backend.get_capabilities("gemma4-26b")

    assert caps.context_length == 32768
    assert caps.native_context_length == 262144


@pytest.mark.asyncio
async def test_get_capabilities_native_context_falls_back_to_zero_when_unresolvable() -> None:
    backend = LlamaCppBackend()
    backend._model_configs["never-loaded"] = {"ctx_size": 8192}

    caps = await backend.get_capabilities("never-loaded")

    assert caps.native_context_length == 0


@pytest.mark.asyncio
async def test_load_passes_chat_template_override(tmp_path: Path) -> None:
    args = await _capture_load_cmd(
        tmp_path,
        {"llama_cpp": {"chat_template": "llama3"}},
    )

    assert "--chat-template" in args
    assert args[args.index("--chat-template") + 1] == "llama3"


@pytest.mark.asyncio
async def test_load_passes_reasoning_controls(tmp_path: Path) -> None:
    args = await _capture_load_cmd(
        tmp_path,
        {
            "llama_cpp": {
                "jinja": True,
                "reasoning": "off",
                "reasoning_format": "none",
                "reasoning_budget": 0,
            }
        },
    )

    assert "--jinja" in args
    assert args[args.index("--reasoning") + 1] == "off"
    assert args[args.index("--reasoning-format") + 1] == "none"
    assert args[args.index("--reasoning-budget") + 1] == "0"


def test_get_binary_path_default_uses_resolve_server_bin(tmp_path: Path) -> None:
    backend = LlamaCppBackend()
    with patch.object(backend, "_resolve_server_bin", return_value="/opt/cuda/llama-server"):
        assert backend._get_binary_path(None) == "/opt/cuda/llama-server"
        assert backend._get_binary_path("cuda") == "/opt/cuda/llama-server"


def test_get_binary_path_alternate_runtime(tmp_path: Path) -> None:
    backend = LlamaCppBackend()
    bin_path = tmp_path / "backends" / "llama_cpp_cpu" / "bin" / "llama-server"
    bin_path.parent.mkdir(parents=True)
    bin_path.write_text("#!/bin/sh\n")

    with patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings:
        mock_settings.backends_dir = str(tmp_path / "backends")
        with patch(
            "ocabra.backends.llama_cpp_backend.read_backend_metadata",
            return_value=None,
        ):
            assert backend._get_binary_path("cpu") == str(bin_path)


def test_get_binary_path_missing_runtime_raises(tmp_path: Path) -> None:
    backend = LlamaCppBackend()
    with patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings:
        mock_settings.backends_dir = str(tmp_path / "backends")
        with patch(
            "ocabra.backends.llama_cpp_backend.read_backend_metadata",
            return_value=None,
        ):
            with pytest.raises(FileNotFoundError, match="rocm"):
                backend._get_binary_path("rocm")


def test_contains_image_detects_image_url_content_part() -> None:
    body = {
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}
        ]
    }
    assert LlamaCppBackend._contains_image(body) is True


def test_contains_image_false_for_plain_text_body() -> None:
    body = {"messages": [{"role": "user", "content": "hi"}]}
    assert LlamaCppBackend._contains_image(body) is False


def test_contains_image_ignores_non_string_type_values() -> None:
    """2026-11-04 production incident: a tool JSON schema with a union-typed
    parameter (``"type": {"anyOf": [...]}}``, valid JSON Schema for nullable
    fields) made ``value.get("type") in {"image_url", "input_image"}`` raise
    ``TypeError: unhashable type: 'dict'`` for every llama.cpp chat request,
    since ``_contains_image`` recurses through the *entire* request body
    (tools included), not just message content parts."""
    body = {
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": {"anyOf": [{"const": "a"}]}}},
                    },
                },
            }
        ],
    }
    assert LlamaCppBackend._contains_image(body) is False


@pytest.mark.asyncio
async def test_capabilities_dicen_si_la_cache_es_compartida() -> None:
    """Un cliente no puede adivinar si la ventana es por slot o un pool.

    Con llama.cpp de serie la ventana se reparte entre los slots; con el fork
    de Makespace y ``--kv-unified`` es un pool y una sola peticion puede usarlo
    entero. Sin publicarlo, un panel escrito cuando solo existia el primero
    divide por los slots y ensena un contexto que no es el que se sirve.
    """
    backend = LlamaCppBackend()

    backend._model_configs["compartida"] = {
        "ctx_size": 262144,
        "parallel_slots": 4,
        "kv_unified": True,
    }
    caps = await backend.get_capabilities("compartida")
    assert caps.parallel_slots == 4
    assert caps.kv_cache_shared is True
    assert caps.context_length == 262144
    assert caps.context_per_request == 262144

    backend._model_configs["repartida"] = {
        "ctx_size": 262144,
        "parallel_slots": 4,
        "kv_unified": False,
    }
    caps = await backend.get_capabilities("repartida")
    assert caps.kv_cache_shared is False
    assert caps.context_per_request == 65536


@pytest.mark.asyncio
async def test_el_tope_por_slot_acota_lo_que_ve_una_peticion() -> None:
    """``--kv-unified-per-slot`` limita cada peticion dentro del pool."""
    backend = LlamaCppBackend()
    backend._model_configs["m"] = {
        "ctx_size": 262144,
        "parallel_slots": 4,
        "kv_unified": True,
        "kv_unified_per_slot": 98304,
    }
    caps = await backend.get_capabilities("m")
    assert caps.context_length == 262144
    assert caps.context_per_request == 98304


@pytest.mark.asyncio
async def test_worker_does_not_borrow_another_backends_cuda_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Until v0.67.5 every llama.cpp worker ran on vLLM's cuBLAS/cudart,
    prepended to LD_LIBRARY_PATH, instead of the CUDA toolkit it is built with."""
    (tmp_path / "vllm/venv/lib/python3.11/site-packages/nvidia/cu13/lib").mkdir(parents=True)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/lib/llama_cpp")
    gguf = tmp_path / "demo.gguf"
    gguf.write_bytes(b"GGUF" * 1024)

    proc = _fake_proc()
    backend = LlamaCppBackend()
    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings,
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as create_proc,
        patch.object(LlamaCppBackend, "_wait_for_startup", new=AsyncMock()),
    ):
        _stub_settings(mock_settings, str(tmp_path))
        mock_settings.backends_dir = str(tmp_path)
        await backend.load("demo", [1], port=18032, extra_config={})

    assert create_proc.await_args.kwargs["env"]["LD_LIBRARY_PATH"] == "/usr/local/lib/llama_cpp"


async def _capture_two_gpu_load(tmp_path: Path, extra_config: dict[str, Any]) -> tuple:
    gguf = tmp_path / "demo.gguf"
    if not gguf.exists():
        gguf.write_bytes(b"GGUF" * 1024)
    totals = {0: 12288, 1: 24576}  # 3060, 3090

    async def _state(idx):
        return SimpleNamespace(total_vram_mb=totals[idx])

    backend = LlamaCppBackend(gpu_manager=SimpleNamespace(get_state=_state))
    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings,
        patch(
            "asyncio.create_subprocess_exec", new=AsyncMock(return_value=_fake_proc())
        ) as create_proc,
        patch.object(LlamaCppBackend, "_wait_for_startup", new=AsyncMock()),
    ):
        _stub_settings(mock_settings, str(tmp_path))
        await backend.load("demo", [0, 1], port=18098, extra_config=extra_config)
    return list(create_proc.await_args.args), backend


@pytest.mark.asyncio
async def test_two_gpu_vision_goes_on_the_largest_card(tmp_path: Path) -> None:
    """Left to llama-server the projector lands on the first visible card, the
    3060 whisper shares: qwen3.8 extended spent 1.1 GB of whisper's reserve on
    it and a diarization had no room (2026-11-11)."""
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"GGUF" * 512)
    args, backend = await _capture_two_gpu_load(
        tmp_path, {"llama_cpp": {"mmproj_model_id": str(mmproj), "vision_mode": "on_demand"}}
    )
    assert args[args.index("--mmproj-device") + 1] == "CUDA1"
    assert backend.vision_projector_gpu("demo") == 1


@pytest.mark.asyncio
async def test_the_preset_can_pin_the_projector_card(tmp_path: Path) -> None:
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"GGUF" * 512)
    args, _ = await _capture_two_gpu_load(
        tmp_path,
        {
            "llama_cpp": {
                "mmproj_model_id": str(mmproj),
                "vision_mode": "on_demand",
                "mmproj_gpu": 0,
            }
        },
    )
    assert args[args.index("--mmproj-device") + 1] == "CUDA0"


@pytest.mark.asyncio
async def test_one_gpu_leaves_the_projector_to_llama_server(tmp_path: Path) -> None:
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"GGUF" * 512)
    args = await _capture_load_cmd(
        tmp_path, {"llama_cpp": {"mmproj_model_id": str(mmproj), "vision_mode": "on_demand"}}
    )
    assert "--mmproj-device" not in args


@pytest.mark.asyncio
async def test_the_worker_wrapper_accepts_and_forwards_what_the_backend_emits(
    tmp_path: Path,
) -> None:
    """The backend passes llama-server flags through llama_cpp_worker.py, whose
    argparse rejects anything it does not declare. 0.70.7 added --mmproj-device
    to the backend only: every two-GPU vision preset died at load with rc=2."""
    import sys

    from ocabra.workers.llama_cpp_worker import build_command, parse_args

    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"GGUF" * 512)
    argv, _ = await _capture_two_gpu_load(
        tmp_path, {"llama_cpp": {"mmproj_model_id": str(mmproj), "vision_mode": "on_demand"}}
    )
    worker_argv = argv[2:]  # drop the interpreter and the worker script
    old = sys.argv
    sys.argv = ["llama_cpp_worker.py", *worker_argv]
    try:
        cmd = build_command(parse_args())
    finally:
        sys.argv = old
    assert cmd[cmd.index("--mmproj-device") + 1] == "CUDA1"


@pytest.mark.asyncio
async def test_the_worker_wrapper_forwards_the_draft_placement_flags(tmp_path: Path) -> None:
    """Mismo invariante para --cpu-moe-draft/--n-cpu-moe-draft/--device-draft
    (2026-11-13): si el wrapper no los declara, la carga muere con rc=2."""
    import sys

    from ocabra.workers.llama_cpp_worker import build_command, parse_args

    draft = tmp_path / "mtp.gguf"
    draft.write_bytes(b"GGUF" * 256)
    argv, _ = await _capture_two_gpu_load(
        tmp_path,
        {
            "llama_cpp": {
                "speculative": {
                    "spec_type": "draft-mtp,ngram-mod",
                    "draft_model_id": str(draft),
                    "draft_cpu_moe": True,
                    "draft_n_cpu_moe": 1,
                    "draft_device": "CUDA1",
                }
            }
        },
    )
    old = sys.argv
    sys.argv = ["llama_cpp_worker.py", *argv[2:]]
    try:
        cmd = build_command(parse_args())
    finally:
        sys.argv = old
    assert "--cpu-moe-draft" in cmd
    assert cmd[cmd.index("--n-cpu-moe-draft") + 1] == "1"
    assert cmd[cmd.index("--device-draft") + 1] == "CUDA1"
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp,ngram-mod"


async def _capture_mks_load_cmd(tmp_path: Path, extra_config: dict, *, live: bool) -> list[str]:
    from ocabra.backends.llamacpp_mks_backend import LlamaCppMksBackend

    gguf = tmp_path / "demo.gguf"
    if not gguf.exists():
        gguf.write_bytes(b"GGUF" * 1024)
    proc = _fake_proc()
    backend = LlamaCppMksBackend()
    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings,
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as create_proc,
        patch.object(LlamaCppMksBackend, "_wait_for_startup", new=AsyncMock()),
        patch.object(LlamaCppMksBackend, "_resolve_server_bin", return_value="/bin/llama-server"),
    ):
        _stub_settings(mock_settings, str(tmp_path))
        mock_settings.llama_cpp_live_context_enabled = live
        await backend.load("demo", [1], port=18099, extra_config=extra_config)
    return list(create_proc.await_args.args)


@pytest.mark.asyncio
async def test_fork_sin_vision_arranca_con_props_para_el_contexto_en_caliente(tmp_path: Path):
    """flint:40b (2026-11-15): sin visión no se pasaba --props y el contexto
    en caliente (sonda, encoger antes de desalojar) daba 501."""
    args = await _capture_mks_load_cmd(
        tmp_path, {"llama_cpp": {"vision_mode": "disabled"}}, live=True
    )
    assert args.count("--props") == 1


@pytest.mark.asyncio
async def test_fork_con_vision_bajo_demanda_no_duplica_props(tmp_path: Path):
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"GGUF" * 512)
    args = await _capture_mks_load_cmd(
        tmp_path,
        {"llama_cpp": {"mmproj_model_id": str(mmproj), "vision_mode": "on_demand"}},
        live=True,
    )
    assert args.count("--props") == 1


@pytest.mark.asyncio
async def test_fork_con_contexto_en_caliente_apagado_no_pasa_props(tmp_path: Path):
    args = await _capture_mks_load_cmd(
        tmp_path, {"llama_cpp": {"vision_mode": "disabled"}}, live=False
    )
    assert "--props" not in args
