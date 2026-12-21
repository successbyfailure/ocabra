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


@pytest.mark.asyncio
async def test_a_budget_becomes_the_margin_the_engine_leaves_free(tmp_path, monkeypatch) -> None:
    """The engine takes all free VRAM minus --vram-margin: the budget the
    scheduler admitted is what it may take, so the margin is free − budget."""
    binary, model = _install(tmp_path)
    spawn = AsyncMock(return_value=_Process())
    monkeypatch.setattr("asyncio.create_subprocess_exec", spawn)
    backend = RustingStrataBackend(gpu_manager=_Gpus("nvidia", free=22_000))
    monkeypatch.setattr(backend, "_wait_for_startup", AsyncMock())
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
    assert _arg(cmd, "--vram-margin") == "8000"
    assert _arg(cmd, "--backend") == "cuda" and _arg(cmd, "--device") == "0"
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["STRATA_NVRTC"].endswith("libnvrtc.so.12")
    assert env["XDG_CACHE_HOME"] == str(tmp_path / "state" / "cache")
    assert _arg(cmd, "--ctx") == "65536" and _arg(cmd, "--kv") == "q8"
    assert _arg(cmd, "--mtp") == "2"
    assert _arg(cmd, "--addr") == "127.0.0.1:18123"
    assert info.vram_used_mb == 14_000
    assert await backend.get_vram_estimate_mb("org/Qwen4:Q4") == 14_000

    key = _arg(cmd, "--api-key")
    assert backend.request_headers("org/Qwen4:Q4") == {"Authorization": f"Bearer {key}"}
    # An unknown model name makes the engine swap models: always its alias.
    body = backend.transform_request("org/Qwen4:Q4", "/v1/chat/completions", {"model": "x"})
    assert body["model"] == _arg(cmd, "--alias") == "org__Qwen4_Q4"
    assert key not in backend.describe("org/Qwen4:Q4")["command"]

    monkeypatch.setattr("os.getpgid", lambda pid: pid)
    monkeypatch.setattr("os.killpg", lambda pgid, sig: None)
    await backend.unload("org/Qwen4:Q4")
    assert backend.describe("org/Qwen4:Q4") is None


def test_mtp_is_left_out_with_parallel_requests_and_amd_gets_vulkan(tmp_path) -> None:
    binary, model = _install(tmp_path)
    backend = RustingStrataBackend(gpu_manager=_Gpus("amd", free=8000))
    options = {"model_path": str(model), "parallel_slots": 2, "mtp": 2, "_vulkan_device": 1}
    runtime = backend._gpu_runtime(options, [1])
    cmd = backend.build_command(
        "m", options, port=1, api_key="k", runtime=runtime, margin_mb=512, binary=binary
    )
    assert runtime == "vulkan"
    assert _arg(cmd, "--device") == "1"
    assert "--mtp" not in cmd
    assert _arg(cmd, "--parallel") == "2"


def test_without_a_budget_it_keeps_the_engine_default_margin() -> None:
    backend = RustingStrataBackend(gpu_manager=_Gpus("nvidia", free=10_000))
    assert backend._margin_mb({}, 0) == (512, 9488)
    # A budget larger than what is free cannot push the margin under the floor.
    assert backend._margin_mb({"vram_budget_mb": 12_000}, 0) == (256, 9744)
    assert backend._margin_mb({"vram_margin_mb": 3000}, 0) == (3000, None)


def test_no_gpu_runs_on_the_cpu(tmp_path) -> None:
    binary, model = _install(tmp_path)
    backend = RustingStrataBackend()
    cmd = backend.build_command(
        "m",
        {"model_path": str(model)},
        port=1,
        api_key="k",
        runtime="cpu",
        margin_mb=None,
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
