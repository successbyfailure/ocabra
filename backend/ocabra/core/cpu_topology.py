"""Physical CPU cores this process may run on.

llama.cpp sizes its thread pool from the machine's physical cores, not from
the CPUs the container may use. On asimov the api container is limited to 30
of the Threadripper's 48 logical CPUs (15 physical cores) and llama.cpp
started 24 threads: two of them shared a core and the rest waited on each
other. Mistral Small 4 with experts in RAM decoded at 16-18 t/s with 24
threads and 28-30 t/s with 15 (2026-12-17).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

_SYS_CPU = Path("/sys/devices/system/cpu")


@lru_cache(maxsize=1)
def available_physical_cores() -> int | None:
    """Distinct physical cores in this process's CPU affinity, or None."""
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None
    if not cpus:
        return None
    cores: set[tuple[str, str]] = set()
    for cpu in cpus:
        topo = _SYS_CPU / f"cpu{cpu}" / "topology"
        try:
            package = (topo / "physical_package_id").read_text().strip()
            core = (topo / "core_id").read_text().strip()
        except OSError:
            # No topology (some VMs): assume two threads per core.
            return max(1, len(cpus) // 2)
        cores.add((package, core))
    return len(cores) or None
