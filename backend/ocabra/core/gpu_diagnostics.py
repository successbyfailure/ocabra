"""Why a node does (or does not) run its models on the GPU, in one report.

Built for nodes we cannot log into: a federated tester's machine is looked at
from the hub through the remote panel (GET only), so everything needed to
tell "the card is fine but the container cannot open it" from "the package is
the CUDA build" or "the Vulkan build sees no device" has to come out of the
api itself:

* who the GPUs are (vendor, sysfs/NVML state, static hardware info),
* what the api container can reach (render nodes and whether it may open
  them, ``/dev/kfd``, its uid and groups, the compose files of the install),
* each installed llama.cpp build: version, origin, GPU stack, bundled Mesa,
  and what it actually sees (``llama-server --list-devices``),
* ``problems``: the conclusions in words, with what to do.

Also the llama.cpp worker logs (the model's ``error_message`` only keeps a
short tail).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ocabra.core import amd_gpu, llama_fit

_LLAMA_BACKENDS = ("llamacpp_mks", "llama_cpp")
_LIST_DEVICES_TIMEOUT_S = 30.0
WORKER_LOG_DIR = Path("/tmp")
# llama.cpp and RustingStrata workers (both log to /tmp; neither logs prompt text).
_WORKER_LOG_RE = re.compile(r"^(?:llama-cpp|rustingstrata)-worker-[A-Za-z0-9._-]+\.log$")
_DEVICE_LINE_RE = re.compile(r"^\s*(?P<name>(?:CUDA|Vulkan|ROCm|Metal|SYCL)\d+):\s*(?P<desc>.+)$")


def _llama_dirs(backends_dir: Path) -> list[Path]:
    names = list(_LLAMA_BACKENDS)
    try:
        names += sorted(
            p.name
            for p in backends_dir.iterdir()
            if p.is_dir() and p.name.startswith("llama_cpp_") and p.name not in names
        )
    except OSError:
        pass
    return [backends_dir / n for n in names if (backends_dir / n).is_dir()]


def _server_bin(folder: Path, meta: dict[str, Any]) -> Path | None:
    extra = meta.get("extra_bins") if isinstance(meta.get("extra_bins"), dict) else {}
    for candidate in (extra.get("server"), folder / "bin" / "llama-server"):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


async def list_devices(server_bin: Path, runtime: str | None = None) -> dict[str, Any]:
    """``llama-server --list-devices``: the GPUs this build can use right now.

    A ROCm build gets the environment a worker on every AMD card would get
    (``ROCR_VISIBLE_DEVICES``, ``HSA_OVERRIDE_GFX_VERSION``), so it reports
    what a model would see.
    """
    env = dict(os.environ)
    env.update(llama_fit.vulkan_driver_env(server_bin))
    if runtime == "rocm":
        cards = await asyncio.to_thread(amd_gpu.discover)
        if cards:
            env.update(amd_gpu.rocm_env([c.index for c in cards], cards))
    env["LD_LIBRARY_PATH"] = str(server_bin.parent) + (
        f":{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else ""
    )
    try:
        proc = await asyncio.create_subprocess_exec(
            str(server_bin),
            "--list-devices",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=_LIST_DEVICES_TIMEOUT_S)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return {"ok": False, "devices": [], "output": "timeout", "returncode": None}
    except OSError as exc:
        return {"ok": False, "devices": [], "output": str(exc), "returncode": None}
    text = out.decode(errors="replace")
    devices = []
    for line in text.splitlines():
        match = _DEVICE_LINE_RE.match(line)
        if match:
            devices.append({"name": match["name"], "description": match["desc"].strip()})
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "devices": devices,
        "output": text[-4000:],
    }


async def _llama_build(folder: Path) -> dict[str, Any]:
    try:
        meta = json.loads((folder / "metadata.json").read_text())  # noqa: ASYNC240
    except (OSError, ValueError):
        meta = {}
    server = _server_bin(folder, meta)
    runtime = llama_fit.binary_gpu_runtime(server) if server else None
    info: dict[str, Any] = {
        "backend": folder.name,
        "installed": server is not None,
        "version": meta.get("version"),
        "installSource": meta.get("install_source"),
        "ociRef": meta.get("oci_ref"),
        "installedAt": meta.get("installed_at"),
        "gpuRuntime": runtime,
        "mesa": meta.get("mesa"),
        "rocm": meta.get("rocm"),
        "hipTargets": meta.get("hip_targets"),
        "cuda": meta.get("cuda"),
        "server": str(server) if server else None,
        "listDevices": None,
    }
    if server is not None:
        info["listDevices"] = await list_devices(server, runtime)
    return info


def _host() -> dict[str, Any]:
    return {
        "kernel": amd_gpu._read(Path("/proc/sys/kernel/osrelease")),
        "uid": os.getuid(),
        "gid": os.getgid(),
        "groups": sorted(os.getgroups()),
        "renderNodes": amd_gpu.render_nodes(),
        "kfd": os.path.exists("/dev/kfd"),
        "kfdAccessible": os.access("/dev/kfd", os.R_OK | os.W_OK),
        "hsaOverrideEnv": os.environ.get("HSA_OVERRIDE_GFX_VERSION") or None,
        "nvidiaDevices": sorted(p.name for p in Path("/dev").glob("nvidia[0-9]*")),
        "composeFile": os.environ.get("COMPOSE_FILE") or None,
        "python": sys.version.split()[0],
    }


def problems(report: dict[str, Any]) -> list[str]:
    """What is wrong, in words, with what to do about it."""
    out: list[str] = []
    vendor = report.get("vendor")
    host = report.get("host") or {}
    nodes = host.get("renderNodes") or []
    builds = [b for b in report.get("llamaBuilds") or [] if b.get("installed")]
    if vendor == "amd":
        if not nodes:
            out.append(
                "Hay GPU AMD pero la api no tiene /dev/dri: falta docker-compose.amd.yml. "
                "Vuelve a ejecutar setup.sh (detecta la tarjeta, o usa --amd)."
            )
        elif not any(n.get("accessible") for n in nodes):
            gids = sorted({n.get("gid") for n in nodes if n.get("gid") is not None})
            out.append(
                f"La api ve /dev/dri pero no puede abrirlo (grupo {gids} del host, la api "
                f"tiene {host.get('groups')}): pon OCABRA_RENDER_GID en .env y recrea la api."
            )
        for build in builds:
            runtime = build.get("gpuRuntime")
            sees_nothing = build.get("listDevices") and not build["listDevices"].get("devices")
            if runtime not in ("vulkan", "rocm"):
                out.append(
                    f"{build['backend']} es el build {runtime} en un nodo AMD: reinstálalo "
                    "desde Backends (Vulkan o ROCm) para usar la GPU."
                )
            elif runtime == "rocm" and not host.get("kfd"):
                out.append(
                    f"{build['backend']} es el build ROCm pero la api no tiene /dev/kfd: "
                    "vuelve a ejecutar setup.sh --amd (añade docker-compose.rocm.yml si el "
                    "host tiene /dev/kfd) o reinstálalo como Vulkan."
                )
            elif runtime == "rocm" and not host.get("kfdAccessible"):
                out.append(
                    f"La api ve /dev/kfd pero no puede abrirlo (la api tiene "
                    f"{host.get('groups')}): pon en OCABRA_VIDEO_GID el grupo de /dev/kfd "
                    "del host y recrea la api."
                )
            elif runtime == "rocm" and sees_nothing:
                out.append(
                    f"{build['backend']} (ROCm) no ve ninguna GPU: mira su salida de "
                    "--list-devices; si la tarjeta no está entre sus objetivos "
                    f"({build.get('hipTargets') or '?'}) y no hay HSA_OVERRIDE_GFX_VERSION "
                    "que la cubra, usa el build Vulkan."
                )
            elif sees_nothing:
                out.append(
                    f"{build['backend']} (Vulkan) no ve ninguna GPU: mira su salida de "
                    "--list-devices (driver RADV, permisos de /dev/dri)."
                )
    elif vendor is None and report.get("amdCards"):
        out.append(
            "Hay GPU AMD (sysfs) pero oCabra arrancó sin verla: recrea la api "
            "(docker compose up -d --force-recreate api)."
        )
    if vendor is None and not out:
        out.append(
            "oCabra no ve ninguna GPU (ni NVIDIA por NVML ni AMD por sysfs): los modelos van en CPU."
        )
    return out


async def collect(gpu_manager: Any, backends_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """The full report (see module doc)."""
    states = await gpu_manager.get_all_states()
    builds = await asyncio.gather(*(_llama_build(f) for f in _llama_dirs(Path(backends_dir))))
    report: dict[str, Any] = {
        "vendor": getattr(gpu_manager, "vendor", None),
        "gpus": [
            {k: v for k, v in asdict(s).items() if k not in ("processes", "reservations")}
            for s in states
        ],
        "hardware": await gpu_manager.hardware_info(),
        "amdCards": [
            {
                "index": c.index,
                "name": c.name,
                "pciSlot": c.pci_slot,
                "deviceId": c.device_id,
                "gfxTarget": c.gfx_target,
                "hsaOverride": amd_gpu.hsa_override([c.gfx_target]),
                "rocmUuid": c.rocm_uuid,
                "vramTotalMb": c.total_vram_mb,
            }
            for c in await asyncio.to_thread(amd_gpu.discover)
        ],
        "host": await asyncio.to_thread(_host),
        "llamaBuilds": list(builds),
    }
    report["problems"] = problems(report)
    return report


def worker_logs(log_dir: Path = WORKER_LOG_DIR) -> list[dict[str, Any]]:
    """llama.cpp and RustingStrata worker logs on this node, newest first."""
    out = []
    try:
        entries = list(log_dir.iterdir())
    except OSError:
        return out
    for path in entries:
        if not _WORKER_LOG_RE.match(path.name):
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        out.append({"name": path.name, "sizeBytes": stat.st_size, "modified": stat.st_mtime})
    out.sort(key=lambda item: -item["modified"])
    return out


def read_worker_log(name: str, max_bytes: int, log_dir: Path = WORKER_LOG_DIR) -> str | None:
    """Tail of one worker log, or ``None`` if there is no such log."""
    if not _WORKER_LOG_RE.match(name):
        return None
    path = log_dir / name
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
            data = handle.read()
    except OSError:
        return None
    return data.decode(errors="replace")
