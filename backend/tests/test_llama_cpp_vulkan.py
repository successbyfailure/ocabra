"""llama.cpp built with Vulkan (AMD nodes): devices go by --device, not by
CUDA_VISIBLE_DEVICES, and the memory projection reads Vulkan device names."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from ocabra.backends.llama_cpp_backend import LlamaCppBackend
from ocabra.core import llama_fit

from .test_llama_cpp_backend import _capture_two_gpu_load


def _bin_dir(tmp_path: Path, lib: str | None, icd: bool = False) -> Path:
    folder = tmp_path / f"bin-{lib or 'none'}"
    folder.mkdir()
    server = folder / "llama-server"
    server.write_text("#!/bin/sh\n")
    server.chmod(0o755)
    if lib:
        (folder / f"libggml-{lib}.so").write_text("")
    if icd:
        (folder / "radeon_icd.x86_64.json").write_text("{}")
        (folder / "drirc.d").mkdir()
    return server


def test_binary_gpu_runtime_reads_the_ggml_library(tmp_path: Path) -> None:
    assert llama_fit.binary_gpu_runtime(_bin_dir(tmp_path, "vulkan")) == "vulkan"
    assert llama_fit.binary_gpu_runtime(_bin_dir(tmp_path, "hip")) == "rocm"
    assert llama_fit.binary_gpu_runtime(_bin_dir(tmp_path, "cuda")) == "cuda"
    assert llama_fit.binary_gpu_runtime(_bin_dir(tmp_path, "cpu")) == "cpu"
    # Static or unknown builds: CUDA, the only kind there used to be.
    assert llama_fit.binary_gpu_runtime(_bin_dir(tmp_path, None)) == "cuda"
    assert llama_fit.binary_gpu_runtime(None) == "cuda"


def test_device_selection_per_runtime() -> None:
    assert llama_fit.device_args("vulkan", [0, 1], 99) == ["--device", "Vulkan0,Vulkan1"]
    assert llama_fit.device_args("vulkan", [1], 0) == ["--device", "none"]
    assert llama_fit.device_args("vulkan", [], None) == ["--device", "none"]
    assert llama_fit.device_args("cuda", [0], 99) == []
    assert llama_fit.visibility_env("vulkan", [0], 99) == {"CUDA_VISIBLE_DEVICES": ""}
    assert llama_fit.visibility_env("rocm", [1], 99)["HIP_VISIBLE_DEVICES"] == "1"
    assert llama_fit.visibility_env("cuda", [1, 0], 99) == {"CUDA_VISIBLE_DEVICES": "1,0"}
    assert llama_fit.visibility_env("cuda", [1], 0) == {"CUDA_VISIBLE_DEVICES": ""}
    # Vulkan keeps the global numbering; CUDA/ROCm count the visible ones.
    assert llama_fit.device_name("vulkan", 1, [1]) == "Vulkan1"
    assert llama_fit.device_name("cuda", 1, [1]) == "CUDA0"
    assert llama_fit.device_name("rocm", 1, [0, 1]) == "ROCm1"


def test_parse_output_maps_vulkan_devices_to_their_gpu() -> None:
    out = "Vulkan1   4000   500   300\nHost   200   0   20\n"
    projection = llama_fit.parse_output(out, [1])
    assert projection is not None
    assert projection.gpus == {1: {"model": 4000, "context": 500, "compute": 300}}
    assert projection.host_mb == 220
    # A device the load does not use is not attributed.
    assert llama_fit.parse_output("Vulkan0 1 1 1\n", [1]) is None


def test_bundled_mesa_is_added_to_the_vulkan_loader(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("VK_ADD_DRIVER_FILES", raising=False)
    server = _bin_dir(tmp_path, "vulkan", icd=True)
    env = llama_fit.vulkan_driver_env(server)
    assert env["VK_ADD_DRIVER_FILES"] == str(server.parent / "radeon_icd.x86_64.json")
    assert env["DRIRC_CONFIGDIR"] == str(server.parent / "drirc.d")
    assert llama_fit.vulkan_driver_env(_bin_dir(tmp_path, "cuda")) == {}


@pytest.mark.asyncio
async def test_a_vulkan_build_gets_device_flags_instead_of_cuda_env(tmp_path: Path) -> None:
    server = _bin_dir(tmp_path, "vulkan", icd=True)
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"GGUF" * 512)
    extra = {
        "llama_cpp": {
            "mmproj_model_id": str(mmproj),
            "vision_mode": "on_demand",
            "speculative": {"spec_type": "draft-mtp", "draft_device": "CUDA1"},
        }
    }
    with patch.object(LlamaCppBackend, "_get_binary_path", return_value=str(server)):
        argv, _ = await _capture_two_gpu_load(tmp_path, extra)
    assert argv[argv.index("--server-bin") + 1] == str(server)
    assert argv[argv.index("--device") + 1] == "Vulkan0,Vulkan1"
    # The projector goes to the big card, named the Vulkan way.
    assert argv[argv.index("--mmproj-device") + 1] == "Vulkan1"

    # And the worker wrapper accepts and forwards --device.
    from ocabra.workers.llama_cpp_worker import build_command, parse_args

    old = sys.argv
    sys.argv = ["llama_cpp_worker.py", *argv[2:]]
    try:
        cmd = build_command(parse_args())
    finally:
        sys.argv = old
    assert cmd[cmd.index("--device") + 1] == "Vulkan0,Vulkan1"


@pytest.mark.asyncio
async def test_vulkan_launch_environment(tmp_path: Path) -> None:
    server = _bin_dir(tmp_path, "vulkan", icd=True)
    backend = LlamaCppBackend()
    gguf = tmp_path / "demo.gguf"
    gguf.write_bytes(b"GGUF" * 1024)
    from .test_llama_cpp_backend import _stub_settings

    with (
        patch("ocabra.backends.llama_cpp_backend.settings") as mock_settings,
        patch.object(LlamaCppBackend, "_get_binary_path", return_value=str(server)),
    ):
        _stub_settings(mock_settings, str(tmp_path))
        cmd, env, _, visible, _ = await backend._build_launch("demo", [0], 0, {})
    assert visible == [0]
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["VK_ADD_DRIVER_FILES"].endswith("radeon_icd.x86_64.json")
    assert cmd[cmd.index("--device") + 1] == "Vulkan0"


def test_rocm_visibility_uses_the_card_uuid_and_hides_cuda(monkeypatch) -> None:
    from ocabra.core import amd_gpu

    card = amd_gpu.AmdCard(
        index=0,
        card="card1",
        pci_slot="0000:03:00.0",
        device_id="0x73ef",
        name="RX 6650 XT",
        device_dir=Path("/x"),
        hwmon_dir=None,
        total_vram_mb=8192,
        gfx_target="gfx1032",
        rocm_uuid="GPU-00000000000000aa",
    )
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising=False)
    with patch.object(amd_gpu, "discover", return_value=[card]):
        env = llama_fit.visibility_env("rocm", [0], 99)
    assert env == {
        "ROCR_VISIBLE_DEVICES": "GPU-00000000000000aa",
        "HSA_OVERRIDE_GFX_VERSION": "10.3.0",
        "CUDA_VISIBLE_DEVICES": "",
    }
