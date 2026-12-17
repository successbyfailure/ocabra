"""Does CUDA actually work on this machine? (not just "is a GPU visible")

NVML (what reports GPU names and memory) can work while CUDA compute doesn't:
a rented host whose GPU needs a reboot ("GPU Recovery Action: Reboot") or a
container without the driver's compute libraries shows the GPU fine, and every
llama.cpp model then loads "successfully" and runs on the CPU. ``cuInit`` is
the call that actually fails in those cases, so that is what we check.
"""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from typing import Any

_RESULT: dict[str, Any] | None = None
_CHECKED_AT = 0.0
#: How long one answer holds. CUDA can break under a running container (a
#: ``systemctl daemon-reload`` on the host revokes its device access: Mapache,
#: 2026-12-17, half an hour after a healthy start), so the answer from the
#: start-up must not stand for ever.
REFRESH_S = 60.0
_SUBPROCESS_TIMEOUT_S = 30.0


def probe_cuda() -> dict[str, Any]:
    """``{"ok", "devices", "error", "driver_cuda"}`` (cached for ``REFRESH_S``).

    ``driver_cuda`` is the newest CUDA the driver supports (``"13.0"``): a
    backend built for a newer CUDA than that does not start here.

    ``ok`` is ``None`` when there is no NVIDIA driver at all (CPU-only node):
    nothing is broken, there is just no GPU to use.

    The first answer comes from this process. Later ones from a new process:
    ``cuInit`` that once worked here keeps saying so after the container
    lost its GPU, while every new worker (llama.cpp…) finds no device.
    """
    global _RESULT, _CHECKED_AT
    now = time.monotonic()
    if _RESULT is None:
        _RESULT = _probe()
    elif now - _CHECKED_AT >= REFRESH_S:
        fresh = _probe_in_new_process()
        if fresh is not None:
            _RESULT = fresh
    else:
        return _RESULT
    _CHECKED_AT = now
    return _RESULT


def invalidate() -> None:
    """Check again on the next call (a worker just said it saw no GPU)."""
    global _CHECKED_AT
    _CHECKED_AT = 0.0


def _probe_in_new_process() -> dict[str, Any] | None:
    """``_probe`` in a fresh interpreter; None when that cannot run."""
    code = "import json; from ocabra.core.cuda_probe import _probe; print(json.dumps(_probe()))"
    try:
        done = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT_S,
            check=False,
        )
        result = json.loads(done.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return result if isinstance(result, dict) and "ok" in result else None


def _probe() -> dict[str, Any]:
    """One ``cuInit`` + device count in this process."""
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return {"ok": None, "devices": 0, "error": "libcuda.so.1 not found"}
    version = ctypes.c_int(0)
    driver_cuda = None
    if lib.cuDriverGetVersion(ctypes.byref(version)) == 0 and version.value:
        driver_cuda = f"{version.value // 1000}.{(version.value % 1000) // 10}"
    rc = lib.cuInit(0)
    if rc != 0:
        return {
            "ok": False,
            "devices": 0,
            "error": f"cuInit failed with CUDA error {rc}",
            "driver_cuda": driver_cuda,
        }
    count = ctypes.c_int(0)
    rc = lib.cuDeviceGetCount(ctypes.byref(count))
    if rc != 0 or count.value == 0:
        return {
            "ok": False,
            "devices": count.value,
            "error": f"no CUDA devices (error {rc})",
            "driver_cuda": driver_cuda,
        }
    return {"ok": True, "devices": count.value, "error": None, "driver_cuda": driver_cuda}


#: What to do about it, in the user's words: the usual cause is a container
#: started before the driver created /dev/nvidia* (boot, driver update), and
#: recreating it brings the GPU back.
CUDA_BROKEN_HINT = (
    "Recrea el contenedor del api (docker compose up -d --force-recreate api); "
    "si sigue igual, reinicia la máquina o revisa el driver de NVIDIA."
)


def cuda_problem() -> str | None:
    """A message when the driver is there but CUDA does not work (``ok`` is
    False); None when CUDA works or there is no NVIDIA driver at all.

    Mapache, 2026-12-17: ``cuInit`` returned error 100 (no device) for weeks
    while NVML showed the GTX 1660; every llama.cpp model loaded "on GPU 0"
    and ran on the CPU, and the automatic setup said models did not fit.
    """
    result = probe_cuda()
    if result.get("ok") is not False:
        return None
    return (
        f"La GPU se ve pero CUDA no funciona en este nodo ({result.get('error')}): "
        f"los modelos de llama.cpp corren en la CPU. {CUDA_BROKEN_HINT}"
    )
