"""--moe-cache-mib: GPU cache for the MoE experts kept in RAM (2026-12-16).

Qwen4-35B-A3B with every expert in RAM on one RTX 3090: 30 t/s without the
cache, 47 t/s with 3.3 GB of it (84 % hits, ~20 % of the 17.3 GB of experts).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from ocabra.backends.llama_cpp_backend import moe_cache_split_mb
from ocabra.core import auto_setup as au

EXPERT_MB = 450.0
LAYERS = 30


class _Backend:
    """Weights + KV per 1k, split by tensor_split; each layer of experts in
    RAM takes EXPERT_MB off the GPU; the expert cache adds to the GPU."""

    def __init__(self, weights=15000, kv_per_1k=20.0, compute=500):
        self.w, self.kv, self.c = weights, kv_per_1k, compute

    async def project_memory(self, model_id, gpus, extra):
        sec = extra.get("llama_cpp", {})
        ctx = int(sec.get("ctx_size", 4096))
        n = int(sec.get("n_cpu_moe") or 0)
        total = max(0, self.w - n * EXPERT_MB) + self.kv * ctx / 1024
        split = sec.get("tensor_split") or [1.0] * len(gpus)
        per = {g: int(total * s / sum(split)) + self.c for g, s in zip(gpus, split, strict=True)}
        for g, mb in moe_cache_split_mb(sec, list(gpus)).items():
            per[g] += mb
        return {
            "vram_by_gpu": per,
            "estimated_vram_mb": sum(per.values()),
            "host_mb": int(n * EXPERT_MB),
        }


def _arch():
    return SimpleNamespace(
        layers=LAYERS, expert_mb_by_layer=(EXPERT_MB,) * LAYERS, context_length=262144
    )


def _ram(mb):
    return patch(
        "ocabra.core.host_memory.read_host_memory",
        return_value={"total_mb": 128000, "available_mb": mb},
    )


def _placement(budget, context=32768, ram=64000):
    state = SimpleNamespace(
        backend_model_id="m", extra_config={"llama_cpp": {"model_path": "/m.gguf"}}
    )
    blist = [au.GpuBudget(0, "GTX 1660", budget, budget)]
    with (
        patch.object(au, "gpu_budgets", return_value=blist),
        patch("ocabra.core.vram_planner.arch_from_gguf", return_value=_arch()),
        _ram(ram),
    ):
        return asyncio.get_event_loop().run_until_complete(
            au.plan_placement(
                None, _Backend(), state, gpus=[0], allow_cpu=True, context=context, slots=4, kv="q8"
            )
        )


def test_split_follows_the_layers():
    opts = {"moe_cache_mib": 3000, "n_cpu_moe": 40}
    assert moe_cache_split_mb(opts, [1]) == {1: 3000}
    assert moe_cache_split_mb({**opts, "tensor_split": [1, 3]}, [0, 1]) == {0: 750, 1: 2250}
    assert moe_cache_split_mb(opts, [0, 1]) == {0: 1500, 1: 1500}
    assert moe_cache_split_mb({**opts, "split_mode": "none"}, [1, 0]) == {1: 3000}


def test_no_cache_without_experts_in_ram():
    assert moe_cache_split_mb({"moe_cache_mib": 3000}, [0]) == {}
    assert moe_cache_split_mb(
        {"moe_cache_mib": 3000, "override_tensor": "blk\\.[0-9]+\\.ffn_.*_exps\\.=CPU"}, [0]
    ) == {0: 3000}


def test_a_moe_that_does_not_fit_keeps_all_its_experts_in_ram_with_a_cache():
    out = _placement(budget=9000)
    pl = out["placement"]
    assert out["fits"] and pl["n_cpu_moe"] == LAYERS
    cache = pl["moe_cache_mib"]
    assert (
        au.MOE_CACHE_MIN_MB <= cache <= au.MOE_CACHE_SHARE * LAYERS * EXPERT_MB and cache % 256 == 0
    )
    assert out["vram_by_gpu"][0] <= 9000 and out["max_context"] >= 32768


def test_pinned_when_the_ram_has_room():
    assert _placement(budget=9000, ram=64000)["placement"]["mmap"] is False
    # 13.5 GB of experts pinned is too much of 16 GB free: stays mapped.
    assert "mmap" not in _placement(budget=9000, ram=16000)["placement"]


def test_too_little_vram_for_a_cache_still_moves_every_expert():
    # 15000 - 30*450 = 1500 of non-expert weights + 640 KV + 500: no room left.
    out = _placement(budget=2700)
    assert out["fits"] and out["placement"]["n_cpu_moe"] == LAYERS
    assert "moe_cache_mib" not in out["placement"]


def test_ram_that_cannot_hold_every_expert_keeps_only_the_rest_in_ram():
    # Every expert in RAM (13.5 GB) does not fit 10 GB free: the fallback
    # leaves on the GPU what fits there and only the rest in RAM. It used to
    # start from «every layer in RAM» and give up (Mistral Small 4, 12-17).
    out = _placement(budget=9000, ram=10000)
    assert out["fits"] and 0 < out["placement"]["n_cpu_moe"] < LAYERS
    assert out["host_mb"] <= 10000
    assert not _placement(budget=2700, ram=10000)["fits"]


def test_the_formula_projection_counts_the_cache():
    sec = {"model_path": "/m.gguf", "n_cpu_moe": 30, "moe_cache_mib": 2000, "ctx_size": 4096}
    with (
        patch("ocabra.core.vram_planner.arch_from_gguf", return_value=_arch()),
        patch("ocabra.core.vram_planner.plan_llama_cpp_vram_mb", return_value=8000),
        patch("ocabra.core.vram_planner.moe_cpu_weights_mb", return_value=0.0),
        patch("ocabra.core.host_memory.file_mb", return_value=15000),
    ):
        with_cache = au.formula_projection([0], sec)
        without = au.formula_projection([0], {**sec, "moe_cache_mib": None})
    assert with_cache["vram_by_gpu"][0] - without["vram_by_gpu"][0] == 2000


def test_the_cache_reaches_the_worker_flags(tmp_path):
    """Backend argv -> llama_cpp_worker.py parser -> llama-server argv."""
    import sys
    from pathlib import Path
    from unittest.mock import AsyncMock, MagicMock

    from ocabra.backends.llama_cpp_backend import LlamaCppBackend
    from ocabra.workers.llama_cpp_worker import build_command, parse_args

    gguf = tmp_path / "demo.gguf"
    gguf.write_bytes(b"GGUF" * 1024)
    proc = MagicMock()
    proc.returncode = None
    proc.pid = 4242
    backend = LlamaCppBackend()
    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as s,
        patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as create,
        patch.object(LlamaCppBackend, "_wait_for_startup", new=AsyncMock()),
    ):
        from tests.test_llama_cpp_backend import _stub_settings

        _stub_settings(s, str(tmp_path))
        asyncio.get_event_loop().run_until_complete(
            backend.load(
                "demo",
                [1],
                port=18097,
                extra_config={
                    "llama_cpp": {"n_cpu_moe": 40, "moe_cache_mib": 3328, "moe_cache_cpu_share": 0}
                },
            )
        )
    argv = list(create.await_args.args)[2:]
    old = sys.argv
    sys.argv = ["llama_cpp_worker.py", *argv]
    try:
        cmd = build_command(parse_args())
    finally:
        sys.argv = old
    assert cmd[cmd.index("--moe-cache-mib") + 1] == "3328"
    assert cmd[cmd.index("--moe-cache-cpu-share") + 1] == "0.0"
    assert Path(cmd[0]).name  # the server binary comes first


def test_a_preset_placement_sets_the_cache_only_with_experts_in_ram():
    from ocabra.core.runtime_coordinator import _apply_preset_placement_options

    state = SimpleNamespace(backend_type="llamacpp_mks")
    preset = SimpleNamespace(gpu_indices=[1])
    over: dict = {}
    _apply_preset_placement_options(over, state, preset, {"n_cpu_moe": 40, "moe_cache_mib": 3328})
    assert over["llama_cpp"]["moe_cache_mib"] == 3328
    over = {}
    _apply_preset_placement_options(over, state, preset, {"n_cpu_moe": None, "moe_cache_mib": 3328})
    assert over["llama_cpp"].get("moe_cache_mib") is None
