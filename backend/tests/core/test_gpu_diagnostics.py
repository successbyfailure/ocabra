"""GPU diagnostics report: conclusions for AMD nodes, flavors of the
published llama.cpp builds and worker logs."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from ocabra.core import backend_installer, gpu_diagnostics, oci_registry


def _report(**over):
    base = {
        "vendor": "amd",
        "host": {
            "renderNodes": [{"path": "/dev/dri/renderD128", "gid": 992, "accessible": True}],
            "groups": [1000, 992],
        },
        "llamaBuilds": [
            {
                "backend": "llamacpp_mks",
                "installed": True,
                "gpuRuntime": "vulkan",
                "listDevices": {"devices": [{"name": "Vulkan0", "description": "RX 6650 XT"}]},
            }
        ],
        "amdCards": [{"index": 0}],
    }
    base.update(over)
    return base


def test_a_healthy_amd_node_has_no_problems() -> None:
    assert gpu_diagnostics.problems(_report()) == []


def test_amd_without_dev_dri_or_group_or_vulkan_build() -> None:
    no_dri = gpu_diagnostics.problems(_report(host={"renderNodes": [], "groups": [1000]}))
    assert any("docker-compose.amd.yml" in p for p in no_dri)
    no_group = gpu_diagnostics.problems(
        _report(
            host={
                "renderNodes": [{"path": "/dev/dri/renderD128", "gid": 992, "accessible": False}],
                "groups": [1000],
            }
        )
    )
    assert any("OCABRA_RENDER_GID" in p for p in no_group)
    cuda_build = gpu_diagnostics.problems(
        _report(llamaBuilds=[{"backend": "llama_cpp", "installed": True, "gpuRuntime": "cuda"}])
    )
    assert any("reinstálalo" in p for p in cuda_build)
    blind = gpu_diagnostics.problems(
        _report(
            llamaBuilds=[
                {
                    "backend": "llamacpp_mks",
                    "installed": True,
                    "gpuRuntime": "vulkan",
                    "listDevices": {"devices": []},
                }
            ]
        )
    )
    assert any("no ve ninguna GPU" in p for p in blind)


def test_no_gpu_at_all_is_said() -> None:
    assert gpu_diagnostics.problems(_report(vendor=None, amdCards=[]))
    assert any("force-recreate" in p for p in gpu_diagnostics.problems(_report(vendor=None)))


def test_worker_logs_only_serves_worker_log_names(tmp_path: Path) -> None:
    (tmp_path / "llama-cpp-worker-demo.log").write_text("x" * 5000 + "END")
    (tmp_path / "secret.txt").write_text("no")
    assert [e["name"] for e in gpu_diagnostics.worker_logs(tmp_path)] == [
        "llama-cpp-worker-demo.log"
    ]
    tail = gpu_diagnostics.read_worker_log("llama-cpp-worker-demo.log", 1024, tmp_path)
    assert tail is not None and tail.endswith("END") and len(tail) == 1024
    assert gpu_diagnostics.read_worker_log("secret.txt", 1024, tmp_path) is None
    assert gpu_diagnostics.read_worker_log("../secret.txt", 1024, tmp_path) is None


def test_list_devices_parsing() -> None:
    import re

    line = "  Vulkan0: AMD Radeon RX 6650 XT (RADV NAVI23) (8176 MiB, 7800 MiB free)"
    match = gpu_diagnostics._DEVICE_LINE_RE.match(line)
    assert match and match["name"] == "Vulkan0" and "RX 6650 XT" in match["desc"]
    assert not re.match(gpu_diagnostics._DEVICE_LINE_RE, "Available devices:")


def test_flavored_tags() -> None:
    assert oci_registry.flavor_tag("llamacpp_mks") == "llamacpp_mks"
    assert oci_registry.flavor_tag("llamacpp_mks", "vulkan") == "llamacpp_mks-vulkan"


def test_amd_hosts_take_the_vulkan_build_of_llama_cpp_only() -> None:
    with (
        patch.object(backend_installer, "cuda_driver_available", return_value=False),
        patch("ocabra.core.amd_gpu.discover", return_value=[object()]),
    ):
        assert backend_installer.prebuilt_flavor("llamacpp_mks") == "vulkan"
        assert backend_installer.prebuilt_flavor("llama_cpp") == "vulkan"
        assert backend_installer.prebuilt_flavor("whisper_cpp") is None
    with (
        patch.object(backend_installer, "cuda_driver_available", return_value=True),
        patch("ocabra.core.amd_gpu.discover", return_value=[object()]),
    ):
        assert backend_installer.prebuilt_flavor("llamacpp_mks") is None
    with (
        patch.object(backend_installer, "cuda_driver_available", return_value=False),
        patch("ocabra.core.amd_gpu.discover", return_value=[]),
    ):
        assert backend_installer.prebuilt_flavor("llamacpp_mks") is None


def test_requested_and_installed_flavors() -> None:
    with (
        patch.object(backend_installer, "cuda_driver_available", return_value=True),
        patch("ocabra.core.amd_gpu.discover", return_value=[]),
    ):
        assert backend_installer.prebuilt_flavor("llama_cpp", "rocm") == "rocm"
        assert backend_installer.prebuilt_flavor("llama_cpp", "auto", "rocm") == "rocm"
        assert backend_installer.prebuilt_flavor("llama_cpp", None, "cuda") is None
        assert backend_installer.prebuilt_flavor("llama_cpp", "cuda", "vulkan") is None
        assert backend_installer.prebuilt_flavor("whisper_cpp", "rocm") is None


def _rocm_build(devices: list[dict] | None = None) -> dict:
    return {
        "backend": "llama_cpp",
        "installed": True,
        "gpuRuntime": "rocm",
        "hipTargets": "gfx1030;gfx1100",
        "listDevices": {"devices": devices if devices is not None else [{"name": "ROCm0"}]},
    }


def test_rocm_build_needs_dev_kfd() -> None:
    host = {
        "renderNodes": [{"path": "/dev/dri/renderD128", "gid": 992, "accessible": True}],
        "groups": [1000, 992],
    }
    no_kfd = gpu_diagnostics.problems(_report(host=host, llamaBuilds=[_rocm_build()]))
    assert any("/dev/kfd" in p and "setup.sh --amd" in p for p in no_kfd)
    closed = gpu_diagnostics.problems(
        _report(host={**host, "kfd": True, "kfdAccessible": False}, llamaBuilds=[_rocm_build()])
    )
    assert any("OCABRA_VIDEO_GID" in p for p in closed)
    fine = {**host, "kfd": True, "kfdAccessible": True}
    assert gpu_diagnostics.problems(_report(host=fine, llamaBuilds=[_rocm_build()])) == []
    blind = gpu_diagnostics.problems(_report(host=fine, llamaBuilds=[_rocm_build([])]))
    assert any("(ROCm) no ve ninguna GPU" in p and "Vulkan" in p for p in blind)


def test_rustingstrata_worker_logs_are_listed_too(tmp_path) -> None:
    """Remote diagnosis of a peer's RustingStrata load (Mapache, 2026-12-21)."""
    (tmp_path / "rustingstrata-worker-qwen.log").write_text("GPU memory: 1 MB")
    (tmp_path / "other.log").write_text("no")
    names = [item["name"] for item in gpu_diagnostics.worker_logs(tmp_path)]
    assert names == ["rustingstrata-worker-qwen.log"]
    assert gpu_diagnostics.read_worker_log("rustingstrata-worker-qwen.log", 100, tmp_path)
