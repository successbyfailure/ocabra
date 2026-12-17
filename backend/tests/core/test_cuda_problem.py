"""GPUs visible to NVML while CUDA compute fails (Mapache, 2026-12-17).

``cuInit`` returned error 100 in the api container for weeks: every llama.cpp
model loaded "on GPU 0" and ran on the CPU, and the automatic setup said a
20B model did not fit a 6 GB card plus 32 GB of RAM.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from ocabra.core import auto_setup as au
from ocabra.core import cuda_probe

BROKEN = {"ok": False, "devices": 0, "error": "cuInit failed with CUDA error 100", "driver_cuda": "13.2"}


def test_message_only_when_cuda_is_broken():
    with patch.object(cuda_probe, "probe_cuda", return_value=BROKEN):
        msg = cuda_probe.cuda_problem()
    assert "error 100" in msg and "force-recreate api" in msg
    with patch.object(cuda_probe, "probe_cuda", return_value={"ok": True, "devices": 1, "error": None}):
        assert cuda_probe.cuda_problem() is None
    # No NVIDIA driver at all: a CPU-only node, nothing is broken.
    with patch.object(cuda_probe, "probe_cuda", return_value={"ok": None, "devices": 0, "error": "libcuda.so.1 not found"}):
        assert cuda_probe.cuda_problem() is None


class _Backend:
    def __init__(self):
        self.calls = []

    async def project_memory(self, model_id, gpus, extra):
        self.calls.append(list(gpus))
        return {"vram_by_gpu": {}, "estimated_vram_mb": 0, "host_mb": 9000}


def test_auto_setup_plans_for_the_cpu_and_says_why():
    backend = _Backend()
    state = SimpleNamespace(backend_model_id="m", extra_config={"llama_cpp": {"model_path": "/m.gguf"}})
    arch = SimpleNamespace(layers=24, expert_mb_by_layer=(400.0,) * 24, context_length=131072)
    with (
        patch.object(cuda_probe, "probe_cuda", return_value=BROKEN),
        patch("ocabra.core.vram_planner.arch_from_gguf", return_value=arch),
        patch("ocabra.core.host_memory.read_host_memory", return_value={"total_mb": 32000, "available_mb": 26000}),
        patch.object(au, "gpu_budgets", return_value=[]),
    ):
        plan = asyncio.get_event_loop().run_until_complete(
            au.plan_setup(None, backend, state, gpus=[0], allow_cpu=True)
        )
    assert "CUDA no funciona" in plan.warnings[0]
    assert all(call == [] for call in backend.calls)  # nothing projected on the GPU


def test_auto_placement_carries_the_warning():
    backend = _Backend()
    state = SimpleNamespace(backend_model_id="m", extra_config={"llama_cpp": {"model_path": "/m.gguf"}})
    arch = SimpleNamespace(layers=24, expert_mb_by_layer=(400.0,) * 24, context_length=131072)
    with (
        patch.object(cuda_probe, "probe_cuda", return_value=BROKEN),
        patch("ocabra.core.vram_planner.arch_from_gguf", return_value=arch),
        patch("ocabra.core.host_memory.read_host_memory", return_value={"total_mb": 32000, "available_mb": 26000}),
        patch.object(au, "gpu_budgets", return_value=[]),
    ):
        out = asyncio.get_event_loop().run_until_complete(
            au.plan_placement(None, backend, state, gpus=[0], allow_cpu=True, context=32768, slots=1, kv="q8")
        )
    assert out["warning"] and "CUDA" in out["warning"]


def test_the_answer_expires_and_is_checked_again_in_a_new_process(monkeypatch):
    """Mapache, 2026-12-17 (0.211.1): healthy at the start, the container lost
    its GPU half an hour later; the cached ``ok`` kept the warning hidden while
    every llama.cpp worker said "no CUDA-capable device is detected"."""
    healthy = {"ok": True, "devices": 1, "error": None, "driver_cuda": "13.2"}
    clock = [1000.0]
    fresh_calls = []
    monkeypatch.setattr(cuda_probe, "_RESULT", None)
    monkeypatch.setattr(cuda_probe, "_CHECKED_AT", 0.0)
    monkeypatch.setattr(cuda_probe.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(cuda_probe, "_probe", lambda: healthy)
    monkeypatch.setattr(cuda_probe, "_probe_in_new_process", lambda: fresh_calls.append(1) or BROKEN)

    assert cuda_probe.probe_cuda() is healthy  # the start-up: in this process
    clock[0] += cuda_probe.REFRESH_S / 2
    assert cuda_probe.probe_cuda() is healthy and not fresh_calls  # still fresh
    clock[0] += cuda_probe.REFRESH_S
    assert cuda_probe.probe_cuda() is BROKEN and fresh_calls == [1]
    assert "force-recreate api" in cuda_probe.cuda_problem()

    # A worker that saw no GPU makes the next call check at once.
    monkeypatch.setattr(cuda_probe, "_probe_in_new_process", lambda: healthy)
    cuda_probe.invalidate()
    assert cuda_probe.probe_cuda() is healthy


def test_a_failed_new_process_keeps_the_last_answer(monkeypatch):
    monkeypatch.setattr(cuda_probe, "_RESULT", BROKEN)
    monkeypatch.setattr(cuda_probe, "_CHECKED_AT", 0.0)
    monkeypatch.setattr(cuda_probe, "_probe_in_new_process", lambda: None)
    assert cuda_probe.probe_cuda() is BROKEN


def test_probe_in_new_process_runs_for_real():
    result = cuda_probe._probe_in_new_process()
    assert result is not None and result["ok"] in (True, False, None)


def test_llama_worker_without_gpu_says_what_to_do(tmp_path, monkeypatch):
    from ocabra.backends import llama_cpp_backend as lb

    log = tmp_path / "w.log"
    log.write_text(
        "0.00.002.800 E ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device is detected\n"
        + "W model has unused tensor\n" * 5000
        + "E srv  server_run_i: exiting due to model loading error\n"
    )
    monkeypatch.setattr(lb, "_worker_log_path", lambda _m: log)
    invalidated = []
    monkeypatch.setattr(cuda_probe, "invalidate", lambda: invalidated.append(1))
    backend = lb.LlamaCppBackend()
    with patch.object(cuda_probe, "probe_cuda", return_value=BROKEN):
        hint = backend._cuda_hint("m")
    assert invalidated == [1] and "force-recreate api" in hint
    log.write_text("E srv  load_model: failed to open GGUF\n")
    assert backend._cuda_hint("m") == ""
