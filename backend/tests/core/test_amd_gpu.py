"""AMD GPUs from sysfs: discovery, live reading, per-process VRAM, and the
hw-monitor copy of the module staying identical."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from ocabra.core import amd_gpu

GIB = 1024**3


def _card(
    drm: Path,
    devices: Path,
    card: str,
    slot: str,
    vram_bytes: int,
    *,
    used_bytes: int = 0,
    device_id: str = "0x73ef",
    vendor: str = "0x1002",
    hwmon: dict[str, str] | None = None,
) -> Path:
    dev = devices / slot
    dev.mkdir(parents=True)
    (dev / "vendor").write_text(vendor + "\n")
    (dev / "device").write_text(device_id + "\n")
    (dev / "mem_info_vram_total").write_text(f"{vram_bytes}\n")
    (dev / "mem_info_vram_used").write_text(f"{used_bytes}\n")
    (dev / "gpu_busy_percent").write_text("37\n")
    if hwmon is not None:
        h = dev / "hwmon" / "hwmon3"
        h.mkdir(parents=True)
        for name, value in hwmon.items():
            (h / name).write_text(value + "\n")
    (drm / card).mkdir(parents=True)
    (drm / card / "device").symlink_to(dev)
    # A connector of the same card, which must be skipped.
    (drm / f"{card}-DP-1").mkdir()
    return dev


@pytest.fixture
def sysfs(tmp_path: Path) -> dict[str, Path]:
    drm = tmp_path / "drm"
    devices = tmp_path / "devices"
    drm.mkdir()
    # An APU's carve-out (512 MB) on card0, the RX 6650 XT (8 GB) on card1.
    _card(drm, devices, "card0", "0000:0c:00.0", GIB // 2, device_id="0x164e")
    _card(
        drm,
        devices,
        "card1",
        "0000:03:00.0",
        8 * GIB,
        used_bytes=2 * GIB,
        hwmon={
            "temp1_input": "54000",
            "power1_average": "121000000",
            "power1_cap": "164000000",
            "power1_cap_default": "164000000",
            "power1_cap_max": "180000000",
        },
    )
    kfd = tmp_path / "kfd"
    node = kfd / "1"
    node.mkdir(parents=True)
    # 0000:03:00.0 → location_id = 3 << 8 = 768
    (node / "properties").write_text(
        "gfx_target_version 100302\nlocation_id 768\ndomain 0\nunique_id 1311768467463790320\n"
    )
    return {"drm": drm, "kfd": kfd, "root": tmp_path}


def test_discover_keeps_the_discrete_card_and_drops_the_apu(sysfs) -> None:
    cards = amd_gpu.discover(sysfs["drm"], sysfs["kfd"])
    assert [(c.index, c.card, c.pci_slot, c.total_vram_mb) for c in cards] == [
        (0, "card1", "0000:03:00.0", 8192)
    ]
    assert cards[0].gfx_target == "gfx1032"
    assert cards[0].rocm_uuid == "GPU-123456789abcdef0"
    assert cards[0].device_id == "0x73ef"
    assert cards[0].name.startswith("AMD")


def test_an_apu_alone_is_kept(tmp_path: Path) -> None:
    drm = tmp_path / "drm"
    drm.mkdir()
    _card(drm, tmp_path / "devices", "card0", "0000:0c:00.0", GIB // 2)
    assert [c.total_vram_mb for c in amd_gpu.discover(drm, tmp_path / "nokfd")] == [512]


def test_nvidia_cards_are_not_amd(tmp_path: Path) -> None:
    drm = tmp_path / "drm"
    drm.mkdir()
    _card(drm, tmp_path / "devices", "card0", "0000:01:00.0", 24 * GIB, vendor="0x10de")
    assert amd_gpu.discover(drm) == []


def test_read_state_matches_gpu_state_fields(sysfs) -> None:
    card = amd_gpu.discover(sysfs["drm"], sysfs["kfd"])[0]
    state = amd_gpu.read_state(card)
    assert state == {
        "index": 0,
        "name": card.name,
        "total_vram_mb": 8192,
        "free_vram_mb": 6144,
        "used_vram_mb": 2048,
        "utilization_pct": 37.0,
        "temperature_c": 54.0,
        "power_draw_w": 121.0,
        "power_limit_w": 164.0,
    }
    assert amd_gpu.read_free_vram_mb(card) == 6144
    info = amd_gpu.hardware_info([card])
    assert info["vendor"] == "amd" and info["gpus"][0]["gfxTarget"] == "gfx1032"
    assert info["gpus"][0]["powerMaxLimitW"] == 180.0


def test_process_vram_counts_each_drm_client_once(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    fdinfo = proc / "4242" / "fdinfo"
    fdinfo.mkdir(parents=True)
    client = (
        "pos:\t0\nflags:\t02100002\ndrm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\n"
        "drm-client-id:\t17\ndrm-memory-vram:\t4194304 KiB\n"
    )
    (fdinfo / "5").write_text(client)
    (fdinfo / "6").write_text(client)  # same client through another fd
    (fdinfo / "7").write_text(client.replace("17", "18").replace("4194304", "1048576"))
    (fdinfo / "8").write_text(client.replace("0000:03:00.0", "0000:0c:00.0"))  # the APU
    (fdinfo / "9").write_text("pos:\t0\nflags:\t0\n")  # not a DRM fd
    other = proc / "99" / "fdinfo"
    other.mkdir(parents=True)
    (other / "3").write_text(client.replace("drm-memory-vram", "drm-resident-vram"))
    (proc / "self").mkdir()
    assert amd_gpu.process_vram_mb("0000:03:00.0", proc) == {4242: 5120, 99: 4096}


def test_hw_monitor_carries_the_same_module() -> None:
    """hw-monitor is its own image and copies this file: keep them identical
    (cp backend/ocabra/core/amd_gpu.py hw-monitor/amd_gpu.py)."""
    here = Path(amd_gpu.__file__).read_bytes()
    copy = Path(__file__).resolve().parents[3] / "hw-monitor" / "amd_gpu.py"
    assert copy.read_bytes() == here


@pytest.mark.asyncio
async def test_gpu_manager_uses_amd_cards_without_nvml(sysfs, tmp_path: Path) -> None:
    import pynvml

    from ocabra.core.gpu_manager import GPUManager

    cards = amd_gpu.discover(sysfs["drm"], sysfs["kfd"])
    gm = GPUManager()
    with (
        patch("pynvml.nvmlInit", side_effect=pynvml.NVMLError(pynvml.NVML_ERROR_LIBRARY_NOT_FOUND)),
        patch("ocabra.core.gpu_manager.amd_gpu.discover", return_value=cards),
        patch(
            "ocabra.core.gpu_manager.amd_gpu.process_vram_mb",
            return_value={4242: 1500},
        ),
        patch("ocabra.core.gpu_manager.get_key", new=AsyncMock(return_value=None)),
        patch("ocabra.core.gpu_manager.set_key", new=AsyncMock()),
        patch("ocabra.core.gpu_manager.publish", new=AsyncMock()),
    ):
        await gm.start()
        try:
            assert gm.vendor == "amd"
            state = await gm.get_state(0)
            assert (state.total_vram_mb, state.free_vram_mb) == (8192, 6144)
            assert [(p.pid, p.used_vram_mb) for p in state.processes] == [(4242, 1500)]
            assert gm.live_free_vram_mb(0) == 6144
            assert gm.get_process_vram_mb(0) == {4242: 1500}
            assert gm.raw_compute_pids([0]) == {4242}
            assert (await gm.hardware_info())["vendor"] == "amd"
            assert await gm.get_free_vram(0) > 0
            # used 2048 - ours 1500 = 548 held outside: ceiling = 8192 - 548 - slack
            assert gm.admission_ceiling_mb(0, physical=True) == 8192 - 548 - 64
        finally:
            await gm.stop()


def test_rocm_env_selects_by_uuid_and_overrides_rdna2_siblings(sysfs, monkeypatch) -> None:
    cards = amd_gpu.discover(sysfs["drm"], sysfs["kfd"])
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising=False)
    assert amd_gpu.rocm_env([0], cards) == {
        "ROCR_VISIBLE_DEVICES": "GPU-123456789abcdef0",
        "HSA_OVERRIDE_GFX_VERSION": "10.3.0",
    }
    # What the operator set wins.
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "10.3.1")
    assert "HSA_OVERRIDE_GFX_VERSION" not in amd_gpu.rocm_env([0], cards)
    assert amd_gpu.rocm_env([], cards)["ROCR_VISIBLE_DEVICES"] == "-1"
    # Cards ROCm has kernels for, or that disagree, get no override.
    assert amd_gpu.hsa_override(["gfx1030"]) is None
    assert amd_gpu.hsa_override(["gfx1032", "gfx1103"]) is None
    assert amd_gpu.hardware_info(cards)["gpus"][0]["hsaOverride"] == "10.3.0"
