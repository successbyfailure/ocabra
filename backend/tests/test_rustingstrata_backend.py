from __future__ import annotations

import signal
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from ocabra.backends.rustingstrata_backend import RustingStrataBackend
from ocabra.core import artifacts
from ocabra.core.config_schema import _BACKEND_FIELDS
from ocabra.core.model_manager import ModelState, ModelStatus, declared_capabilities
from ocabra.core.model_ref import KNOWN_BACKEND_TYPES


class _Process:
    pid = 4321
    returncode = None

    async def wait(self):
        self.returncode = -signal.SIGTERM
        return self.returncode


class _Gpus:
    def __init__(self, vendor: str | None, free: int | None) -> None:
        self._vendor, self._free = vendor, free

    @property
    def vendor(self) -> str | None:  # a property on GPUManager, not a method
        return self._vendor

    def live_free_vram_mb(self, idx: int) -> int | None:
        return self._free


def _install(tmp_path: Path) -> tuple[Path, Path]:
    binary = tmp_path / "bin" / "rustingstrata"
    binary.parent.mkdir()
    binary.touch()
    (binary.parent / "libnvrtc.so.12").touch()
    (binary.parent / "libnvrtc.so").symlink_to("libnvrtc.so.12")
    model = tmp_path / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
    model.touch()
    return binary, model


def _arg(cmd: list[str], flag: str) -> str | None:
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


_REPORT = (
    "[16:45:19] GPU memory: 4312 MB for weights and state (KV 340 MB for 32768 tokens, "
    "prefill 1214 MB); plus 860 of 10240 experts on the GPU in 1451 MB\n"
)


@pytest.mark.asyncio
async def test_a_budget_sizes_the_expert_pool_not_a_vram_floor(tmp_path, monkeypatch) -> None:
    """--vram-margin is a floor for every later allocation: another model on
    the same card cut into it and every request failed with "out of memory"
    (hub, 2026-12-21). The budget sizes the expert slots instead, first from
    the GGUF and then from what the engine reported on the previous load."""
    binary, model = _install(tmp_path)
    spawn = AsyncMock(return_value=_Process())
    monkeypatch.setattr("asyncio.create_subprocess_exec", spawn)
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    backend = RustingStrataBackend(gpu_manager=_Gpus("nvidia", free=22_000))

    async def started(model_id, timeout_s):  # the engine logs its report while loading
        backend._processes[model_id].log_path.write_text(_REPORT)

    monkeypatch.setattr(backend, "_wait_for_startup", started)
    monkeypatch.setattr("os.getpgid", lambda pid: pid)
    monkeypatch.setattr("os.killpg", lambda pgid, sig: None)
    extra = {
        "rustingstrata": {
            "binary": str(binary),
            "state_dir": str(tmp_path / "state"),
            "model_path": str(model),
            "ctx_size": 65536,
            "vram_budget_mb": 14_000,
            "mtp": 2,
        }
    }

    info = await backend.load("org/Qwen4:Q4", [1], port=18123, extra_config=extra)

    cmd = list(spawn.await_args.args)
    env = spawn.await_args.kwargs["env"]
    assert cmd[:2] == [str(binary), "serve"]
    assert "--vram-margin" not in cmd
    # Empty GGUF: no dense weights, so the first-load allowance and the driver context.
    assert env["STRATA_EXPERT_MB"] == str(14_000 - 1600 - 256)
    assert _arg(cmd, "--backend") == "cuda" and _arg(cmd, "--device") == "0"
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["STRATA_NVRTC"].endswith("libnvrtc.so.12")
    assert env["XDG_CACHE_HOME"] == str(tmp_path / "state" / "cache")
    assert _arg(cmd, "--ctx") == "65536" and _arg(cmd, "--kv") == "q8"
    assert _arg(cmd, "--mtp") == "2"
    assert _arg(cmd, "--addr") == "127.0.0.1:18123"
    # What the engine says it took, plus the driver context.
    assert info.vram_used_mb == 4312 + 1451 + 256
    assert await backend.get_vram_estimate_mb("org/Qwen4:Q4") == 4312 + 1451 + 256

    key = _arg(cmd, "--api-key")
    # A key starting with "-" is read as a flag by the CLI (Mapache, 2026-12-21).
    assert int(key, 16) >= 0 and not key.startswith("-")
    assert backend.request_headers("org/Qwen4:Q4") == {"Authorization": f"Bearer {key}"}
    # An unknown model name makes the engine swap models: always its alias.
    body = backend.transform_request("org/Qwen4:Q4", "/v1/chat/completions", {"model": "x"})
    assert body["model"] == _arg(cmd, "--alias") == "org__Qwen4_Q4"
    assert key not in backend.describe("org/Qwen4:Q4")["command"]

    await backend.unload("org/Qwen4:Q4")
    assert backend.describe("org/Qwen4:Q4") is None

    # The next load knows the fixed part exactly.
    await backend.load("org/Qwen4:Q4", [1], port=18123, extra_config=extra)
    assert spawn.await_args.kwargs["env"]["STRATA_EXPERT_MB"] == str(14_000 - 4312 - 256)


def test_without_a_budget_the_engine_sizes_itself_and_a_margin_is_only_by_hand(tmp_path) -> None:
    binary, model = _install(tmp_path)
    backend = RustingStrataBackend(gpu_manager=_Gpus("nvidia", free=10_000))
    assert backend._expert_budget_mb({"model_path": str(model)}, tmp_path) is None
    # A budget below the fixed part still asks for a small pool, never "unset".
    assert (
        backend._expert_budget_mb({"model_path": str(model), "vram_budget_mb": 600}, tmp_path) == 64
    )
    options = {"model_path": str(model), "vram_margin_mb": 100}
    cmd = backend.build_command("m", options, port=1, api_key="k", runtime="cuda", binary=binary)
    assert _arg(cmd, "--vram-margin") == "256"


def test_mtp_is_left_out_with_parallel_requests_and_amd_gets_vulkan(tmp_path) -> None:
    binary, model = _install(tmp_path)
    backend = RustingStrataBackend(gpu_manager=_Gpus("amd", free=8000))
    options = {"model_path": str(model), "parallel_slots": 2, "mtp": 2, "_vulkan_device": 1}
    runtime = backend._gpu_runtime(options, [1])
    cmd = backend.build_command("m", options, port=1, api_key="k", runtime=runtime, binary=binary)
    assert runtime == "vulkan"
    assert _arg(cmd, "--device") == "1"
    assert "--mtp" not in cmd
    assert _arg(cmd, "--parallel") == "2"


def test_no_gpu_runs_on_the_cpu(tmp_path) -> None:
    binary, model = _install(tmp_path)
    backend = RustingStrataBackend()
    cmd = backend.build_command(
        "m",
        {"model_path": str(model)},
        port=1,
        api_key="k",
        runtime="cpu",
        binary=binary,
    )
    assert "--fast-cpu" in cmd and "--gpu" not in cmd


@pytest.mark.asyncio
async def test_load_needs_an_absolute_gguf(tmp_path) -> None:
    backend = RustingStrataBackend()
    with pytest.raises(FileNotFoundError):
        await backend.load(
            "m", [0], port=1, extra_config={"rustingstrata": {"model_path": "x.gguf"}}
        )


def test_registered_like_any_gguf_backend(tmp_path) -> None:
    assert "rustingstrata" in KNOWN_BACKEND_TYPES
    assert "rustingstrata" in _BACKEND_FIELDS
    model = tmp_path / "m.gguf"
    model.touch()
    extra = artifacts.materialize(
        "rustingstrata", {"kind": "gguf", "source": "local", "path": str(model)}, {}
    )
    assert extra["rustingstrata"]["model_path"] == str(model)
    legacy = artifacts.artifact_from_legacy_extra(
        "rustingstrata", "m", {"rustingstrata": {"model_path": str(model)}}
    )
    assert legacy["kind"] == "gguf" and legacy["path"] == str(model)


def test_cold_capabilities_are_a_chat_model() -> None:
    state = ModelState(
        model_id="rustingstrata/qwen4",
        display_name="qwen4",
        backend_type="rustingstrata",
        backend_model_id="qwen4",
        status=ModelStatus.CONFIGURED,
        extra_config={"rustingstrata": {"ctx_size": 65536, "mmproj_path": "/m/mmproj.gguf"}},
    )
    caps = declared_capabilities(state)
    assert caps.chat and caps.tools and caps.reasoning and caps.vision
    assert not caps.completion
    assert caps.context_length == 65536


def test_the_report_is_read_across_lines_and_without_an_expert_line(tmp_path) -> None:
    from ocabra.backends.rustingstrata_backend import _Worker

    log = tmp_path / "w.log"
    log.write_text(
        "old: GPU memory: 9999 MB for weights and state; experts on the GPU in 9 MB\n"
        "GPU memory: 2900 MB for weights and state (KV 340 MB)\n"
        "plus 300 of 10240 experts on the GPU in 500 MB\n"
    )
    worker = _Worker(
        process=None,
        port=1,
        log_file=None,
        log_path=log,
        api_key="k",
        alias="m",
        options={"model_path": "/m.gguf", "_expert_mb": 700},
    )
    backend = RustingStrataBackend()
    assert backend._learn_from_report(worker, tmp_path) == 2900 + 500 + 256
    log.write_text("GPU memory: 2900 MB for weights and state\n")
    assert backend._learn_from_report(worker, tmp_path) == 2900 + 700 + 256
