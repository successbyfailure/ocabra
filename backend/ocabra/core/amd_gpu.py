"""AMD GPUs read from sysfs (``amdgpu`` driver), for hosts without NVIDIA.

NVML only knows NVIDIA cards, so on a Radeon box oCabra used to see no GPU
at all and ran everything on the CPU. The kernel driver already publishes
what the scheduler needs under ``/sys/class/drm/card<N>/device``, readable
by any user and visible inside a container without passing any device:

* ``mem_info_vram_total`` / ``mem_info_vram_used`` (bytes),
* ``gpu_busy_percent``,
* ``hwmon/hwmon*/temp1_input`` (edge, m°C), ``power1_average`` or
  ``power1_input`` and ``power1_cap`` (µW).

Per-process VRAM comes from ``/proc/<pid>/fdinfo/<fd>`` (``drm-memory-vram``,
DRM client usage stats), which only lists processes of this PID namespace —
the same PIDs ``WorkerInfo`` records, like NVML inside the api container.

Index order. GPUs are numbered by PCI address. ggml's Vulkan backend lists
discrete GPUs in the order the Vulkan loader enumerates them, which for
Mesa's RADV follows the DRM devices and in practice matches the PCI order;
with a single card (the common case) there is nothing to match. Integrated
GPUs are left out whenever a discrete one exists, as ggml does: an APU's
small carve-out next to a real card would only receive work it cannot hold.

This module is self-contained on purpose: hw-monitor carries a copy of the
reading part (it is its own image) and ``tests/core/test_amd_gpu.py`` checks
both agree on the same fake sysfs tree.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

AMD_VENDOR_ID = "0x1002"
SYSFS_DRM = Path("/sys/class/drm")
SYSFS_KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")
PROC = Path("/proc")

#: Below this much VRAM an AMD device is taken for an APU's carve-out and
#: dropped when a bigger (discrete) one exists. A Strix Halo alone keeps its
#: large carve-out: it is the only device.
DISCRETE_MIN_VRAM_MB = 2048

_CARD_RE = re.compile(r"^card\d+$")
_PCI_IDS_PATHS = (
    Path("/usr/share/hwdata/pci.ids"),
    Path("/usr/share/misc/pci.ids"),
    Path("/usr/share/pci.ids"),
)


@dataclass
class AmdCard:
    """One AMD GPU as found in sysfs."""

    index: int
    card: str  # "card1"
    pci_slot: str  # "0000:03:00.0"
    device_id: str  # "0x73ef"
    name: str
    device_dir: Path
    hwmon_dir: Path | None
    total_vram_mb: int
    #: ``gfx1032``-style target from the KFD topology (None without it). Tells
    #: whether a ROCm build would need ``HSA_OVERRIDE_GFX_VERSION``.
    gfx_target: str | None = None
    #: ROCm's id for the card (``GPU-<unique_id>``, ``ROCR_VISIBLE_DEVICES``).
    rocm_uuid: str | None = None
    extra: dict = field(default_factory=dict)


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    value = _read(path)
    if value is None:
        return None
    try:
        return int(value, 0) if value.startswith("0x") else int(value)
    except ValueError:
        return None


def _mb(value: int | None) -> int:
    return int(value) // (1024 * 1024) if value else 0


def _pci_name(vendor: str, device: str) -> str | None:
    """Marketing name from pci.ids when the image has it."""
    vendor = vendor.removeprefix("0x").lower()
    device = device.removeprefix("0x").lower()
    for path in _PCI_IDS_PATHS:
        try:
            handle = path.open(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        with handle:
            in_vendor = False
            for line in handle:
                if not line or line.startswith("#"):
                    continue
                if not line.startswith("\t"):
                    in_vendor = line[:4].lower() == vendor
                    continue
                if in_vendor and not line.startswith("\t\t") and line[1:5].lower() == device:
                    return line[5:].strip()
    return None


def _card_name(device_dir: Path, device_id: str) -> str:
    product = _read(device_dir / "product_name")
    if product:
        return product
    from_ids = _pci_name(AMD_VENDOR_ID, device_id)
    if from_ids:
        # "Navi 23 [Radeon RX 6600/6600 XT/6600M]" → keep the bracketed part.
        match = re.search(r"\[(.+)\]", from_ids)
        return f"AMD {match.group(1)}" if match else f"AMD {from_ids}"
    return f"AMD Radeon ({AMD_VENDOR_ID[2:]}:{device_id.removeprefix('0x')})"


def _hwmon_dir(device_dir: Path) -> Path | None:
    for candidate in sorted((device_dir / "hwmon").glob("hwmon*")):
        if candidate.is_dir():
            return candidate
    return None


def _kfd_node(pci_slot: str, kfd_nodes: Path = SYSFS_KFD_NODES) -> dict[str, int]:
    """Properties of the KFD node at this PCI address (empty without KFD)."""
    try:
        domain, bus, devfn = pci_slot.split(":")
        dev, fn = devfn.split(".")
        location = (int(bus, 16) << 8) | (int(dev, 16) << 3) | int(fn, 16)
        domain_id = int(domain, 16)
    except ValueError:
        return {}
    try:
        nodes = sorted(kfd_nodes.iterdir())
    except OSError:
        return {}
    for node in nodes:
        props: dict[str, int] = {}
        for line in (_read(node / "properties") or "").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                props[parts[0]] = int(parts[1])
        if props.get("location_id") == location and props.get("domain", 0) == domain_id:
            return props
    return {}


def _gfx_target(props: dict[str, int]) -> str | None:
    version = props.get("gfx_target_version")
    if not version:
        return None
    # 100302 → gfx1032; 90010 → gfx90a (minor/stepping in hex).
    major, minor, step = version // 10000, (version // 100) % 100, version % 100
    return f"gfx{major}{minor:x}{step:x}"


def _rocm_uuid(props: dict[str, int]) -> str | None:
    unique = props.get("unique_id")
    return f"GPU-{unique:016x}" if unique else None


#: Cards ROCm has no kernels for that run those of a close relative. The RDNA2
#: siblings of the RX 6800 (gfx1030: RX 6700/6600/6500, gfx1031/1032/1034)
#: are the classic case; the 780M APU (gfx1103) runs gfx1100's.
_HSA_OVERRIDES = {
    "gfx1031": "10.3.0",
    "gfx1032": "10.3.0",
    "gfx1033": "10.3.0",
    "gfx1034": "10.3.0",
    "gfx1035": "10.3.0",
    "gfx1036": "10.3.0",
    "gfx1103": "11.0.0",
}


def hsa_override(gfx_targets: list[str | None]) -> str | None:
    """``HSA_OVERRIDE_GFX_VERSION`` for these cards, if they need one (and
    agree on it: it applies to the whole process)."""
    wanted = {_HSA_OVERRIDES.get(g or "") for g in gfx_targets}
    wanted.discard(None)
    return wanted.pop() if len(wanted) == 1 else None


def rocm_env(visible: list[int], cards: list[AmdCard] | None = None) -> dict[str, str]:
    """Environment for a ROCm worker restricted to oCabra's GPUs ``visible``.

    ``ROCR_VISIBLE_DEVICES`` by card UUID, so an APU that ROCm also lists
    cannot shift the numbering; the HIP devices are then ``0..n-1`` in the
    order given (what ``llama_fit.device_name`` assumes). Plus the
    ``HSA_OVERRIDE_GFX_VERSION`` a card outside ROCm's list needs, unless the
    operator already set one.
    """
    if not visible:
        return {"ROCR_VISIBLE_DEVICES": "-1", "HIP_VISIBLE_DEVICES": "-1"}
    by_index = {c.index: c for c in (cards if cards is not None else discover())}
    chosen = [by_index.get(i) for i in visible]
    env: dict[str, str] = {}
    if chosen and all(c is not None and c.rocm_uuid for c in chosen):
        env["ROCR_VISIBLE_DEVICES"] = ",".join(c.rocm_uuid for c in chosen)  # type: ignore[union-attr]
    else:
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in visible)
    override = hsa_override([c.gfx_target for c in chosen if c is not None])
    if override and not os.environ.get("HSA_OVERRIDE_GFX_VERSION"):
        env["HSA_OVERRIDE_GFX_VERSION"] = override
    return env


def discover(root: Path = SYSFS_DRM, kfd_nodes: Path = SYSFS_KFD_NODES) -> list[AmdCard]:
    """The AMD GPUs of this host, numbered by PCI address (see module doc)."""
    found: dict[str, tuple[str, Path, str]] = {}
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return []
    for entry in entries:
        if not _CARD_RE.match(entry.name):
            continue
        device_link = entry / "device"
        if (_read(device_link / "vendor") or "").lower() != AMD_VENDOR_ID:
            continue
        if _read_int(device_link / "mem_info_vram_total") is None:
            continue
        try:
            device_dir = device_link.resolve()
        except OSError:
            device_dir = device_link
        slot = device_dir.name if ":" in device_dir.name else entry.name
        found.setdefault(slot, (entry.name, device_link, _read(device_link / "device") or "0x0"))

    cards: list[AmdCard] = []
    for slot in sorted(found):
        card, device_dir, device_id = found[slot]
        props = _kfd_node(slot, kfd_nodes)
        cards.append(
            AmdCard(
                index=0,
                card=card,
                pci_slot=slot,
                device_id=device_id.lower(),
                name=_card_name(device_dir, device_id),
                device_dir=device_dir,
                hwmon_dir=_hwmon_dir(device_dir),
                total_vram_mb=_mb(_read_int(device_dir / "mem_info_vram_total")),
                gfx_target=_gfx_target(props),
                rocm_uuid=_rocm_uuid(props),
            )
        )
    if any(c.total_vram_mb >= DISCRETE_MIN_VRAM_MB for c in cards):
        cards = [c for c in cards if c.total_vram_mb >= DISCRETE_MIN_VRAM_MB]
    for index, card in enumerate(cards):
        card.index = index
    return cards


def read_state(card: AmdCard) -> dict:
    """Live reading of one card, in the fields of ``GPUState``."""
    total = _mb(_read_int(card.device_dir / "mem_info_vram_total")) or card.total_vram_mb
    used = min(total, _mb(_read_int(card.device_dir / "mem_info_vram_used")))
    busy = _read_int(card.device_dir / "gpu_busy_percent")
    temperature = power = power_limit = None
    if card.hwmon_dir is not None:
        temperature = _read_int(card.hwmon_dir / "temp1_input")
        power = _read_int(card.hwmon_dir / "power1_average")
        if power is None:
            power = _read_int(card.hwmon_dir / "power1_input")
        power_limit = _read_int(card.hwmon_dir / "power1_cap")
    return {
        "index": card.index,
        "name": card.name,
        "total_vram_mb": total,
        "free_vram_mb": max(0, total - used),
        "used_vram_mb": used,
        "utilization_pct": float(busy or 0),
        "temperature_c": (temperature or 0) / 1000.0,
        "power_draw_w": (power or 0) / 1_000_000.0,
        "power_limit_w": (power_limit or 0) / 1_000_000.0,
    }


def read_free_vram_mb(card: AmdCard) -> int | None:
    """Free VRAM right now (the cheap path of ``live_free_vram_mb``)."""
    total = _read_int(card.device_dir / "mem_info_vram_total")
    used = _read_int(card.device_dir / "mem_info_vram_used")
    if total is None or used is None:
        return None
    return max(0, _mb(total) - _mb(used))


def _kib(value: str) -> int:
    parts = value.split()
    try:
        amount = int(parts[0])
    except (IndexError, ValueError):
        return 0
    unit = parts[1].lower() if len(parts) > 1 else ""
    return {"": amount // 1024, "kib": amount, "mib": amount * 1024, "gib": amount * 1048576}.get(
        unit, 0
    )


def process_vram_mb(pci_slot: str, proc: Path = PROC) -> dict[int, int]:
    """VRAM per PID on the card at ``pci_slot``, from DRM fdinfo.

    One process can hold several file descriptors on the same DRM client
    (same ``drm-client-id``): each client is counted once.
    """
    usage_kib: dict[int, int] = {}
    try:
        pids = [p for p in proc.iterdir() if p.name.isdigit()]
    except OSError:
        return {}
    for pid_dir in pids:
        pid = int(pid_dir.name)
        seen: set[str] = set()
        try:
            fds = list((pid_dir / "fdinfo").iterdir())
        except OSError:
            continue
        for fd in fds:
            text = _read(fd)
            if not text or "drm-driver" not in text:
                continue
            fields: dict[str, str] = {}
            for line in text.splitlines():
                key, _, value = line.partition(":")
                fields[key.strip()] = value.strip()
            if fields.get("drm-driver") != "amdgpu" or fields.get("drm-pdev") != pci_slot:
                continue
            client = fields.get("drm-client-id", f"fd{fd.name}")
            if client in seen:
                continue
            seen.add(client)
            # drm-memory-vram (older kernels) or drm-resident-vram (6.x).
            vram = fields.get("drm-memory-vram") or fields.get("drm-resident-vram") or "0"
            usage_kib[pid] = usage_kib.get(pid, 0) + _kib(vram)
    return {pid: kib // 1024 for pid, kib in usage_kib.items() if kib > 0}


def hardware_info(cards: list[AmdCard]) -> dict:
    """The AMD counterpart of ``gpu_manager._read_hardware_info``."""
    gpus = []
    for card in cards:
        hwmon = card.hwmon_dir
        cap = _read_int(hwmon / "power1_cap") if hwmon else None
        cap_default = _read_int(hwmon / "power1_cap_default") if hwmon else None
        cap_max = _read_int(hwmon / "power1_cap_max") if hwmon else None
        gpus.append(
            {
                "index": card.index,
                "name": card.name,
                "vendor": "amd",
                "pciSlot": card.pci_slot,
                "deviceId": card.device_id,
                "gfxTarget": card.gfx_target,
                "hsaOverride": _HSA_OVERRIDES.get(card.gfx_target or ""),
                "vramTotalMb": card.total_vram_mb,
                "powerLimitW": round(cap / 1e6, 1) if cap else None,
                "powerDefaultLimitW": round(cap_default / 1e6, 1) if cap_default else None,
                "powerMaxLimitW": round(cap_max / 1e6, 1) if cap_max else None,
                "pcieMaxWidth": _read_int(card.device_dir / "max_link_width"),
                "pcieWidth": _read_int(card.device_dir / "current_link_width"),
                "pcieMaxSpeed": _read(card.device_dir / "max_link_speed"),
            }
        )
    return {
        "available": bool(cards),
        "vendor": "amd",
        "kernel": _read(Path("/proc/sys/kernel/osrelease")),
        "renderNodes": render_nodes(),
        "kfd": os.path.exists("/dev/kfd"),
        "gpus": gpus,
    }


def render_nodes(dev_dri: Path = Path("/dev/dri")) -> list[dict]:
    """The render nodes this process can see and whether it may open them.

    The usual reason a Vulkan build sees no GPU in a container: ``/dev/dri``
    not passed, or passed without the ``render`` group of the host.
    """
    out = []
    try:
        nodes = sorted(p for p in dev_dri.iterdir() if p.name.startswith("renderD"))
    except OSError:
        return out
    for node in nodes:
        try:
            gid = node.stat().st_gid
        except OSError:
            gid = None
        out.append(
            {
                "path": str(node),
                "gid": gid,
                "accessible": os.access(node, os.R_OK | os.W_OK),
            }
        )
    return out
