import asyncio
import os
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import pynvml
import structlog

from ocabra.config import settings
from ocabra.core import amd_gpu
from ocabra.redis_client import get_key, publish, publish_system_alert, set_key

logger = structlog.get_logger(__name__)


@dataclass
class GPUProcessInfo:
    pid: int
    process_name: str | None
    process_type: str
    used_vram_mb: int


@dataclass
class GPUState:
    index: int
    name: str
    total_vram_mb: int
    free_vram_mb: int
    used_vram_mb: int
    utilization_pct: float
    temperature_c: float
    power_draw_w: float
    power_limit_w: float
    locked_vram_mb: int = 0
    processes: list[GPUProcessInfo] = field(default_factory=list)
    #: Reservas de servicios y trabajos (``service:*``) en esta GPU, con nombre
    #: legible: ``[{key, label, vram_mb}]``. El panel las pinta como consumidores
    #: (antes solo salía «VRAM bloqueada: 8 GB» sin decir de quién).
    reservations: list[dict] = field(default_factory=list)


#: Kept below the computed ceiling of a GPU: CUDA contexts and allocator
#: rounding mean an empty card reads a little less free than total - reserved.
_CEILING_SLACK_MB = 64

#: Lock keys that are reservations made *ahead* of an allocation, as opposed
#: to model locks (taken once the worker already holds the memory). Free-VRAM
#: figures always subtract them. ``service:`` = an external service's
#: generation (ServiceManager.reserve_gpu_vram); ``reserve:`` = growth a
#: request is about to allocate inside a running worker (whisper's diarizer,
#: ModelManager.make_room_for_whisper). Only ``service:`` makes a GPU
#: off-limits to the scheduler (has_service_lock).
RESERVATION_PREFIXES = ("service:", "reserve:")


def is_reservation(key: str) -> bool:
    return key.startswith(RESERVATION_PREFIXES)


class GPUManager:
    def __init__(self) -> None:
        self._states: dict[int, GPUState] = {}
        # NVML PID → worker PID, for hosts whose driver reports PIDs of the
        # host's namespace inside the container (Mapache's GTX 1660): the
        # worker's own PID never matched, so its real VRAM was unknown and
        # every figure fell back to the estimate. See adopt_new_processes().
        self._pid_alias: dict[int, int] = {}
        self._locks: dict[int, dict[str, int]] = {}  # gpu_index → {model_id: vram_mb}
        self._lock_labels: dict[str, str] = {}  # lock key → nombre para el panel
        self._poll_task: asyncio.Task | None = None
        self._running: bool = False
        self._hw_monitor_active: bool = False
        self._nvml_available: bool = False
        #: AMD cards read from sysfs when NVML has none (see core/amd_gpu.py).
        self._amd_cards: dict[int, amd_gpu.AmdCard] = {}

        # Thermal throttle — attributes are mutated live by the /ocabra/config
        # PATCH handler (same pattern as max_temperature_c below), not just
        # read once at startup.
        self.max_temperature_c: int = settings.max_temperature_c
        self.gpu_throttle_enabled: bool = settings.gpu_throttle_enabled
        self.gpu_throttle_power_reduction_pct: int = settings.gpu_throttle_power_reduction_pct
        self.gpu_throttle_cooldown_s: int = settings.gpu_throttle_cooldown_s
        self.gpu_throttle_recovery_margin_c: int = settings.gpu_throttle_recovery_margin_c
        # gpu_index -> {"triggered_at": monotonic, "original_limit_w": float}
        # Presence of a key means that GPU is currently throttled. Runtime-only
        # — never written to gpu_power_settings, so a restart restores the
        # user's configured cap, not whatever reduced value was live.
        self._throttled: dict[int, dict] = {}

    @property
    def vendor(self) -> str | None:
        """``"nvidia"``, ``"amd"`` or ``None`` (no GPU): decides how a
        llama.cpp worker is told which devices to use."""
        if self._amd_cards:
            return "amd"
        if self._nvml_available and self._states:
            return "nvidia"
        return None

    async def start(self) -> None:
        try:
            pynvml.nvmlInit()
            self._nvml_available = True
            count = pynvml.nvmlDeviceGetCount()
        except pynvml.NVMLError as e:
            self._nvml_available = False
            count = 0
            nvml_error = str(e)
        else:
            nvml_error = None
        if count == 0:
            # No NVIDIA card: a Radeon box still has GPUs the scheduler can
            # use (llama.cpp built with Vulkan). Mixed NVIDIA + AMD hosts keep
            # using only the NVIDIA ones.
            cards = await asyncio.to_thread(amd_gpu.discover)
            if cards:
                self._amd_cards = {c.index: c for c in cards}
                for card in cards:
                    self._locks[card.index] = {}
                    self._states[card.index] = self._read_gpu(card.index)
                self._poll_task = asyncio.create_task(self._poll_loop())
                self._running = True
                logger.info(
                    "gpu_manager_started",
                    gpu_count=len(cards),
                    vendor="amd",
                    gpus=[f"{c.name} ({c.pci_slot}, {c.total_vram_mb} MB)" for c in cards],
                )
                return
        if nvml_error is not None:
            logger.warning(
                "nvml_unavailable",
                error=nvml_error,
                detail="GPU monitoring disabled; relying on hw-monitor",
            )
            self._running = True
            return
        for i in range(count):
            self._locks[i] = {}
            self._states[i] = self._read_gpu(i)
        self._poll_task = asyncio.create_task(self._poll_loop())
        self._running = True
        logger.info(
            "gpu_manager_started",
            gpu_count=count,
            detail="pynvml available as fallback; hw-monitor preferred for polling",
        )

    def fix_default_gpu_index(self) -> None:
        """Point ``settings.default_gpu_index`` at a GPU that exists.

        The shipped default is 1 (the big card of the reference host); on a
        one-GPU machine only index 0 exists and every model without a GPU
        preference asked for a missing card (memory previews and estimates
        ran with no GPU state). An index this host lacks falls back to the
        GPU with the most VRAM, for this process only (nothing is persisted).
        """
        chosen = pick_default_gpu_index(
            settings.default_gpu_index,
            {i: int(getattr(s, "total_vram_mb", 0) or 0) for i, s in self._states.items()},
        )
        if chosen is not None and chosen != settings.default_gpu_index:
            logger.warning(
                "default_gpu_index_missing",
                configured=settings.default_gpu_index,
                using=chosen,
                detail="DEFAULT_GPU_INDEX names a GPU this host does not have",
            )
            settings.default_gpu_index = chosen

    async def stop(self) -> None:
        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        if self._nvml_available:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass

    def _read_amd_gpu(self, index: int) -> GPUState:
        card = self._amd_cards[index]
        data = amd_gpu.read_state(card)
        return GPUState(
            **data,
            locked_vram_mb=sum(self._locks.get(index, {}).values()),
            processes=self._amd_processes(index) or [],
            reservations=self.reservations(index),
        )

    def _amd_processes(self, index: int) -> list[GPUProcessInfo] | None:
        card = self._amd_cards.get(index)
        if card is None:
            return None
        usage = amd_gpu.process_vram_mb(card.pci_slot)
        processes = [
            GPUProcessInfo(
                pid=pid,
                process_name=self._read_process_name(pid),
                process_type="compute",
                used_vram_mb=mb,
            )
            for pid, mb in usage.items()
        ]
        processes.sort(key=lambda item: (-item.used_vram_mb, item.pid))
        return processes

    def _read_gpu(self, index: int) -> GPUState:
        if index in self._amd_cards:
            return self._read_amd_gpu(index)
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        # WSL2 exposes the VRAM counters needed by the scheduler, but some
        # driver builds omit optional utilization and temperature queries.
        try:
            utilization_pct = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        except pynvml.NVMLError:
            utilization_pct = 0.0
        try:
            temperature_c = float(
                pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            )
        except pynvml.NVMLError:
            temperature_c = 0.0
        try:
            power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
            power_limit_mw = pynvml.nvmlDeviceGetPowerManagementLimit(handle)
            power_w = power_mw / 1000.0
            power_limit_w = power_limit_mw / 1000.0
        except pynvml.NVMLError:
            power_w = 0.0
            power_limit_w = 0.0
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode()
        locked = sum(self._locks.get(index, {}).values())
        reservations = self.reservations(index)
        processes = self._read_gpu_processes(handle)
        return GPUState(
            index=index,
            name=name,
            total_vram_mb=mem.total // (1024 * 1024),
            free_vram_mb=mem.free // (1024 * 1024),
            used_vram_mb=mem.used // (1024 * 1024),
            utilization_pct=utilization_pct,
            temperature_c=temperature_c,
            power_draw_w=power_w,
            power_limit_w=power_limit_w,
            locked_vram_mb=locked,
            processes=processes,
            reservations=reservations,
        )

    def _read_gpu_processes(self, handle) -> list[GPUProcessInfo]:
        process_map: dict[tuple[str, int], GPUProcessInfo] = {}

        for process in self._query_nvml_processes(
            handle,
            query_names=(
                "nvmlDeviceGetComputeRunningProcesses_v3",
                "nvmlDeviceGetComputeRunningProcesses_v2",
                "nvmlDeviceGetComputeRunningProcesses",
            ),
            process_type="compute",
        ):
            process_map[(process.process_type, process.pid)] = process

        for process in self._query_nvml_processes(
            handle,
            query_names=(
                "nvmlDeviceGetGraphicsRunningProcesses_v3",
                "nvmlDeviceGetGraphicsRunningProcesses_v2",
                "nvmlDeviceGetGraphicsRunningProcesses",
            ),
            process_type="graphics",
        ):
            process_map[(process.process_type, process.pid)] = process

        processes = list(process_map.values())
        processes.sort(key=lambda item: (-item.used_vram_mb, item.pid))
        return processes

    def _read_reserved_mb(self, index: int) -> int | None:
        """Memory the driver keeps on a GPU, which no process can be given.

        Only NVML's v2 memory query reports it; hw-monitor's v1 reading folds it
        into "used". Measured 2026-11-10: 330 MiB on the RTX 3060 and 399 MiB
        on the RTX 3090. ``None`` when it cannot be read here.

        AMD has no such figure: what the card holds outside the processes of
        this namespace (the desktop's framebuffer, the kernel, other
        containers) plays the same part, and is what is taken.
        """
        card = self._amd_cards.get(index)
        if card is not None:
            used = amd_gpu.read_state(card)["used_vram_mb"]
            ours = sum(amd_gpu.process_vram_mb(card.pci_slot).values())
            return max(0, int(used) - int(ours))
        if not self._nvml_available:
            return None
        version = getattr(pynvml, "nvmlMemory_v2", None)
        if version is None:
            return None
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle, version=version)
        except (pynvml.NVMLError, TypeError):
            return None
        reserved = getattr(info, "reserved", None)
        if reserved is None:
            return None
        return int(reserved) // (1024 * 1024)

    def admission_ceiling_mb(self, gpu_index: int, *, physical: bool) -> int | None:
        """The most an admission can ever find free on this GPU.

        That is the card with every process gone: its total minus the driver's
        reservation and a small slack for CUDA contexts (an empty RTX 3090 reads
        24,159 MiB free against 24,177 by this figure). With ``physical=False``
        it matches ``get_free_vram``, which also keeps the scheduler buffer and
        service reservations aside. ``None`` when the reservation is unknown, so
        a caller can avoid asking for memory it cannot prove exists.
        """
        state = self._states.get(gpu_index)
        reserved = self._read_reserved_mb(gpu_index)
        if state is None or reserved is None:
            return None
        ceiling = state.total_vram_mb - reserved - _CEILING_SLACK_MB
        if not physical:
            locks = self._locks.get(gpu_index, {})
            service_locked = sum(mb for key, mb in locks.items() if is_reservation(key))
            ceiling -= service_locked + settings.vram_buffer_mb
        return max(0, ceiling)

    def _read_local_processes(self, index: int) -> list[GPUProcessInfo] | None:
        """Processes on this GPU as seen from this process's PID namespace.

        ``None`` when NVML is not usable here, so callers can tell "no reading"
        apart from "no processes".
        """
        if index in self._amd_cards:
            return self._amd_processes(index)
        if not self._nvml_available:
            return None
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            return self._read_gpu_processes(handle)
        except pynvml.NVMLError:
            return None

    def live_free_vram_mb(self, gpu_index: int) -> int | None:
        """Free VRAM read from NVML right now, not from the last poll.

        The polled figure (hw-monitor) can trail a model that finished
        allocating a moment ago; an admission trusting it gave that memory
        away twice — nemotron got 6 GB on a card the embedding model had just
        filled, and died with CUDA OOM (2026-11-16). ``None`` without NVML.
        """
        card = self._amd_cards.get(gpu_index)
        if card is not None:
            return amd_gpu.read_free_vram_mb(card)
        if not self._nvml_available:
            return None
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            return int(pynvml.nvmlDeviceGetMemoryInfo(handle).free) // (1024 * 1024)
        except pynvml.NVMLError:
            return None

    def refresh_from_live(self, gpu_index: int) -> int | None:
        """Bring one GPU's polled free/used figures up to NVML's reading now.

        For the VRAM-release waits (``vram_arbiter.wait_for_reading``): after
        an unload the polled figure (hw-monitor, ~2 s) still shows the memory
        taken, so a wait polling it lasted until the next publish even when
        the process had long gone, and a decision taken meanwhile judged a
        half-released card. NVML here is the same device read now, so it is
        never staler than the poll; the next poll overwrites it again (with
        an older sample at worst, which only shows less free). Processes are
        left alone (they come from this namespace already). Returns the free
        MB now, or ``None`` without NVML (nothing changes).
        """
        live = self.live_free_vram_mb(gpu_index)
        state = self._states.get(gpu_index)
        if live is None or state is None or state.total_vram_mb <= 0:
            return None
        live = max(0, min(int(live), int(state.total_vram_mb)))
        if live != state.free_vram_mb:
            self._states[gpu_index] = replace(
                state, free_vram_mb=live, used_vram_mb=int(state.total_vram_mb) - live
            )
        return live

    def get_process_vram_mb(self, gpu_index: int) -> dict[int, int]:
        """VRAM per PID on one GPU, read now rather than from the last poll.

        PIDs are those of this process's namespace, i.e. the ones in
        ``WorkerInfo.pid``. Falls back to the polled snapshot without NVML.
        """
        processes = self._read_local_processes(gpu_index)
        if processes is None:
            state = self._states.get(gpu_index)
            processes = state.processes if state is not None else []
        usage: dict[int, int] = {}
        for process in processes:
            if process.pid > 0:
                usage[process.pid] = usage.get(process.pid, 0) + process.used_vram_mb
        return usage

    async def get_free_vram_if_released(
        self, gpu_index: int, released: dict[str, int | None], *, measured: bool = False
    ) -> int:
        """What ``get_free_vram`` would return once these models are unloaded.

        ``released`` maps model_id to its worker PID. Each model gives back the
        larger of its lock and what its process really holds on this GPU. Using
        only the lock under-counted it whenever the estimate fell short of the
        real footprint, which is how a 3090 holding a single evictable model
        was declared impossible to free. The result is an optimistic bound,
        meant for rejecting plans that cannot work, not for admitting loads.

        ``measured``: a model gives back what its process holds when that is
        known (its lock otherwise). For sizing a plan that admission must
        then accept: whisper locks 3500 MB and holds ~390, and the upper bound
        let the automatic setup fill the 3060 with memory admission never
        found (Ornith-1.5-122B, 409 «GPU 1 shard», 2026-12-17).
        """
        state = self._states[gpu_index]
        locks = self._locks.get(gpu_index, {})
        per_pid = self.get_process_vram_mb(gpu_index)
        physical_gain = 0
        released_lock_mb = 0
        for model_id, pid in released.items():
            lock_mb = locks.get(model_id, 0)
            released_lock_mb += lock_mb
            # max, not "measured if known": this is an upper bound, and the
            # recorded PID can hold only part of a worker's memory (vLLM
            # allocates in an EngineCore child process).
            held = per_pid.get(pid, 0) if pid else 0
            physical_gain += (held or lock_mb) if measured else max(held, lock_mb)
        model_locked = sum(mb for key, mb in locks.items() if not is_reservation(key))
        service_locked = sum(mb for key, mb in locks.items() if is_reservation(key))
        free = (
            min(
                state.free_vram_mb + physical_gain,
                state.total_vram_mb - (model_locked - released_lock_mb),
            )
            - service_locked
        )
        return max(0, free - settings.vram_buffer_mb)

    def _query_nvml_processes(
        self,
        handle,
        query_names: tuple[str, ...],
        process_type: str,
    ) -> list[GPUProcessInfo]:
        for query_name in query_names:
            query = getattr(pynvml, query_name, None)
            if not callable(query):
                continue
            try:
                nvml_processes = query(handle)
            except pynvml.NVMLError:
                continue
            return [self._to_process_info(process, process_type) for process in nvml_processes]
        return []

    def raw_compute_pids(self, gpu_indices: list[int]) -> set[int]:
        """NVML compute PIDs on these GPUs, untranslated (for adopt_new_processes)."""
        out: set[int] = set()
        if self._amd_cards:
            for index in gpu_indices:
                out |= {p.pid for p in self._amd_processes(index) or [] if p.pid}
            return out
        if not self._nvml_available:
            # hw-monitor's polled list (already translated): undo the aliases.
            reverse = {v: k for k, v in self._pid_alias.items()}
            for index in gpu_indices:
                state = self._states.get(index)
                for proc in getattr(state, "processes", None) or []:
                    if proc.process_type == "compute" and proc.pid:
                        out.add(reverse.get(proc.pid, proc.pid))
            return out
        for index in gpu_indices:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            except pynvml.NVMLError:
                continue
            for name in (
                "nvmlDeviceGetComputeRunningProcesses_v3",
                "nvmlDeviceGetComputeRunningProcesses_v2",
                "nvmlDeviceGetComputeRunningProcesses",
            ):
                query = getattr(pynvml, name, None)
                if not callable(query):
                    continue
                try:
                    out |= {int(getattr(p, "pid", 0) or 0) for p in query(handle)}
                    break
                except pynvml.NVMLError:
                    continue
        out.discard(0)
        return out

    def adopt_new_processes(
        self,
        gpu_indices: list[int],
        before: set[int],
        worker_pid: int | None,
        expected_mb: int | None = None,
    ) -> int | None:
        """Map the NVML PID a load just created to its worker, if it needs it.

        Only when exactly one new compute PID appeared on the load's GPUs and
        it does not exist in this PID namespace (otherwise NVML already speaks
        our PIDs and nothing is needed). Returns the adopted NVML PID.
        """
        if not worker_pid or not gpu_indices:
            return None
        new = self.raw_compute_pids(gpu_indices) - set(before)
        if len(new) != 1:
            return None
        nvml_pid = next(iter(new))
        if nvml_pid == worker_pid or os.path.exists(f"/proc/{nvml_pid}/status"):
            return None
        if expected_mb and expected_mb > 0:
            # Another model that loaded at the same moment (an embedding
            # reloaded by a request) would be the only new PID too: only adopt
            # one whose VRAM looks like this load's.
            held = sum(
                int(p.used_vram_mb)
                for g in gpu_indices
                for p in (self._read_local_processes(g) or [])
                if p.pid == nvml_pid
            )
            if held and not (0.5 * expected_mb <= held <= 1.5 * expected_mb):
                logger.info(
                    "gpu_pid_alias_skipped",
                    nvml_pid=nvml_pid,
                    worker_pid=worker_pid,
                    held_mb=held,
                    expected_mb=expected_mb,
                )
                return None
        self._pid_alias[nvml_pid] = int(worker_pid)
        logger.info("gpu_pid_alias", nvml_pid=nvml_pid, worker_pid=worker_pid)
        return nvml_pid

    def forget_worker_pid(self, worker_pid: int | None) -> None:
        if worker_pid:
            for nvml_pid in [k for k, v in self._pid_alias.items() if v == worker_pid]:
                self._pid_alias.pop(nvml_pid, None)

    def _to_process_info(self, nvml_process, process_type: str) -> GPUProcessInfo:
        pid = int(getattr(nvml_process, "pid", 0) or 0)
        pid = self._pid_alias.get(pid, pid)
        used_vram_mb = self._normalize_vram_mb(getattr(nvml_process, "usedGpuMemory", 0))
        return GPUProcessInfo(
            pid=pid,
            process_name=self._read_process_name(pid),
            process_type=process_type,
            used_vram_mb=used_vram_mb,
        )

    def _normalize_vram_mb(self, used_gpu_memory: int | None) -> int:
        if used_gpu_memory in {None, 0}:
            return 0

        unavailable = getattr(pynvml, "NVML_VALUE_NOT_AVAILABLE", None)
        if unavailable is not None and used_gpu_memory == unavailable:
            return 0

        try:
            used = int(used_gpu_memory)
        except (TypeError, ValueError):
            return 0

        if used < 0:
            return 0
        return used // (1024 * 1024)

    def _read_process_name(self, pid: int) -> str | None:
        if pid <= 0:
            return None

        cmdline = Path(f"/proc/{pid}/cmdline")
        try:
            raw = cmdline.read_bytes()
            if raw:
                first = raw.split(b"\x00", 1)[0].decode(errors="ignore").strip()
                if first:
                    return Path(first).name
        except OSError:
            pass

        comm = Path(f"/proc/{pid}/comm")
        try:
            value = comm.read_text(encoding="utf-8", errors="ignore").strip()
            if value:
                return value
        except OSError:
            pass

        return None

    async def _poll_loop(self) -> None:
        while True:
            try:
                states = []
                redis_used = False
                for i in self._states:
                    state = await self._read_gpu_from_redis(i)
                    from_redis = state is not None
                    if from_redis:
                        redis_used = True
                    else:
                        # Fallback: read directly via pynvml
                        state = self._read_gpu(i)
                        # Publish to Redis so other consumers still get data
                        await set_key(f"gpu:state:{i}", asdict(state), ttl=5)
                    # hw-monitor runs in its own container, and NVML only lists
                    # the processes of the caller's PID namespace, so the list
                    # it publishes is always empty. Ours lists the workers we
                    # spawned, under the same PIDs WorkerInfo records.
                    processes = state.processes
                    if from_redis:
                        local = self._read_local_processes(i)
                        if local is not None:
                            processes = local
                    # Preserve locked_vram_mb from local lock state
                    locked = sum(self._locks.get(i, {}).values())
                    state = GPUState(
                        index=state.index,
                        name=state.name,
                        total_vram_mb=state.total_vram_mb,
                        free_vram_mb=state.free_vram_mb,
                        used_vram_mb=state.used_vram_mb,
                        utilization_pct=state.utilization_pct,
                        temperature_c=state.temperature_c,
                        power_draw_w=state.power_draw_w,
                        power_limit_w=state.power_limit_w,
                        locked_vram_mb=locked,
                        processes=processes,
                        reservations=self.reservations(i),
                    )
                    self._states[i] = state
                    states.append(asdict(state))
                    await self._check_thermal_throttle(i, state)

                if redis_used != self._hw_monitor_active:
                    self._hw_monitor_active = redis_used
                    if redis_used:
                        logger.info(
                            "hw_monitor_detected",
                            detail="Reading GPU state from Redis (hw-monitor)",
                        )
                    else:
                        logger.info("hw_monitor_lost", detail="Falling back to direct pynvml reads")

                if not redis_used:
                    # Only publish aggregated stats when we are the source of truth
                    await publish("gpu:stats", states)
            except Exception as e:
                logger.error("gpu_poll_error", error=str(e))
            await asyncio.sleep(2)

    async def _read_gpu_from_redis(self, index: int) -> GPUState | None:
        """Try to read GPU state published by hw-monitor from Redis."""
        try:
            data = await get_key(f"gpu:state:{index}")
        except Exception:
            return None
        if data is None:
            return None
        try:
            processes = [
                GPUProcessInfo(
                    pid=self._pid_alias.get(int(p.get("pid", 0) or 0), int(p.get("pid", 0) or 0)),
                    process_name=p.get("process_name"),
                    process_type=p.get("process_type", "compute"),
                    used_vram_mb=p.get("used_vram_mb", 0),
                )
                for p in data.get("processes", [])
            ]
            return GPUState(
                index=data["index"],
                name=data["name"],
                total_vram_mb=data["total_vram_mb"],
                free_vram_mb=data["free_vram_mb"],
                used_vram_mb=data["used_vram_mb"],
                utilization_pct=data["utilization_pct"],
                temperature_c=data["temperature_c"],
                power_draw_w=data["power_draw_w"],
                power_limit_w=data["power_limit_w"],
                locked_vram_mb=data.get("locked_vram_mb", 0),
                processes=processes,
            )
        except (KeyError, TypeError) as exc:
            logger.warning("redis_gpu_state_parse_error", index=index, error=str(exc))
            return None

    async def _check_thermal_throttle(self, index: int, state: GPUState) -> None:
        """Cut a GPU's power limit when it overheats, restore it once it cools.

        Trigger: ``temperature_c >= max_temperature_c`` and not already
        throttled → cut ``power_limit_w`` by ``gpu_throttle_power_reduction_pct``
        via the same ``gpu:set_power_limit`` pubsub the manual power-limit API
        uses (hw-monitor applies it — the api container itself can't).

        Recovery: only once *both* ``gpu_throttle_cooldown_s`` has elapsed
        *and* the GPU has cooled to at least ``gpu_throttle_recovery_margin_c``
        below the threshold. Cooldown alone would restore full power the
        instant the timer expires even if still hot, immediately re-triggering
        — a flip-flop loop instead of a stable reduced state.
        """
        if index in self._amd_cards:
            # amdgpu's power1_cap is root-only and the containers mount sysfs
            # read-only: no way to apply a cap. Reported, not enforced.
            return
        if not self.gpu_throttle_enabled:
            if index in self._throttled:
                # Feature disabled mid-throttle — don't leave a GPU stuck at a
                # reduced cap with no way back except a manual power-limit call.
                await self._restore_power_limit(index, reason="throttle_disabled")
            return

        throttle = self._throttled.get(index)

        if throttle is None:
            if state.temperature_c >= self.max_temperature_c and state.power_limit_w > 0:
                reduction = max(0, min(100, self.gpu_throttle_power_reduction_pct))
                reduced_w = state.power_limit_w * (1 - reduction / 100)
                self._throttled[index] = {
                    "triggered_at": time.monotonic(),
                    "original_limit_w": state.power_limit_w,
                }
                await publish(
                    "gpu:set_power_limit",
                    {"gpu_index": index, "limit_w": round(reduced_w)},
                )
                logger.warning(
                    "gpu_thermal_throttle_triggered",
                    gpu_index=index,
                    temperature_c=state.temperature_c,
                    threshold_c=self.max_temperature_c,
                    original_limit_w=state.power_limit_w,
                    reduced_limit_w=round(reduced_w),
                )
                await publish_system_alert(
                    "warning",
                    f"GPU {index} ({state.name}) alcanzó {state.temperature_c:.0f}°C "
                    f"(umbral {self.max_temperature_c}°C) — power limit recortado de "
                    f"{state.power_limit_w:.0f}W a {round(reduced_w)}W durante al menos "
                    f"{self.gpu_throttle_cooldown_s}s.",
                )
            return

        elapsed_s = time.monotonic() - throttle["triggered_at"]
        if elapsed_s < self.gpu_throttle_cooldown_s:
            return
        recovery_ceiling_c = self.max_temperature_c - self.gpu_throttle_recovery_margin_c
        if state.temperature_c <= recovery_ceiling_c:
            await self._restore_power_limit(index, reason="cooled_down")

    async def _restore_power_limit(self, index: int, *, reason: str) -> None:
        throttle = self._throttled.pop(index, None)
        if throttle is None:
            return
        original_w = throttle["original_limit_w"]
        await publish(
            "gpu:set_power_limit",
            {"gpu_index": index, "limit_w": round(original_w)},
        )
        logger.info(
            "gpu_thermal_throttle_recovered",
            gpu_index=index,
            reason=reason,
            restored_limit_w=round(original_w),
        )
        await publish_system_alert(
            "info",
            f"GPU {index} recuperado — power limit restaurado a {round(original_w)}W ({reason}).",
        )

    def get_state_nowait(self, index: int) -> GPUState | None:
        """Return the most recently cached GPU state without awaiting the poll loop."""
        return self._states.get(index)

    async def hardware_info(self) -> dict:
        """Lo que distingue una tarjeta de otra igual al medir velocidad.

        Driver y CUDA, el límite de potencia aplicado frente al de fábrica
        (la 3090 del hub va a 305 W y una de RunPod suele ir a 350), los
        relojes máximos y el enlace PCIe. No cambia entre peticiones: se pide
        al guardar un intento de benchmark, no en el bucle de sondeo.
        """
        if self._amd_cards:
            return await asyncio.to_thread(amd_gpu.hardware_info, list(self._amd_cards.values()))
        if not self._nvml_available:
            return {"available": False}
        return await asyncio.to_thread(_read_hardware_info)

    async def get_all_states(self) -> list[GPUState]:
        return list(self._states.values())

    async def get_state(self, index: int) -> GPUState:
        if index not in self._states:
            raise KeyError(f"GPU {index} not found")
        return self._states[index]

    async def lock_vram(
        self, gpu_index: int, amount_mb: int, model_id: str, label: str | None = None
    ) -> None:
        self._locks.setdefault(gpu_index, {})[model_id] = amount_mb
        if label:
            self._lock_labels[model_id] = label
        logger.debug("vram_locked", gpu=gpu_index, model=model_id, mb=amount_mb)

    async def unlock_vram(self, gpu_index: int, model_id: str) -> None:
        self._locks.get(gpu_index, {}).pop(model_id, None)
        if not any(model_id in locks for locks in self._locks.values()):
            self._lock_labels.pop(model_id, None)
        logger.debug("vram_unlocked", gpu=gpu_index, model=model_id)

    def reservations(self, gpu_index: int) -> list[dict]:
        """Reservas ``service:*`` de una GPU para el panel: ``[{key, label, vram_mb}]``.

        ``label`` es el nombre que dio quien reservó (``lock_vram(label=...)``)
        o, si no dio ninguno, la clave sin el prefijo.
        """
        return [
            {
                "key": key,
                "label": self._lock_labels.get(key) or key.removeprefix("service:"),
                "vram_mb": int(mb),
            }
            for key, mb in sorted(self._locks.get(gpu_index, {}).items())
            if key.startswith("service:")
        ]

    def locks_snapshot(self, gpu_index: int) -> dict[str, int]:
        """Copy of the VRAM reservations on one GPU, keyed by model or service."""
        return dict(self._locks.get(gpu_index, {}))

    def locked_gpu_indices(self, model_id: str) -> list[int]:
        """Return every GPU carrying a reservation for ``model_id``.

        Backend discovery can occasionally lose GPU attribution before an
        unload (Ollama may report an empty processor list while its runner is
        stopping).  The lock remains authoritative in that short window and
        must still be released.
        """
        return [gpu_index for gpu_index, locks in self._locks.items() if model_id in locks]

    async def get_free_vram(self, gpu_index: int) -> int:
        state = self._states[gpu_index]
        locks = self._locks.get(gpu_index, {})
        # Model locks are taken once the worker is up, so that memory is already
        # missing from NVML's free figure; subtracting it again counted every
        # resident model twice and made small models evict each other. They
        # still cap free VRAM when the estimate exceeds what NVML shows in use.
        # Service locks are reservations made ahead of the service allocating,
        # so they are always subtracted.
        model_locked = sum(mb for key, mb in locks.items() if not is_reservation(key))
        service_locked = sum(mb for key, mb in locks.items() if is_reservation(key))
        free = min(state.free_vram_mb, state.total_vram_mb - model_locked) - service_locked
        return max(0, free - settings.vram_buffer_mb)

    async def get_physical_free_vram(self, gpu_index: int) -> int:
        """Free VRAM as NVML sees it, minus service reservations and the buffer.

        Unlike ``get_free_vram`` it ignores model locks, which can be well above
        what a worker really uses (whisper locks 3500 MB and holds ~390). Only
        right when no model load is in flight, i.e. under the load gate.
        """
        state = self._states[gpu_index]
        locks = self._locks.get(gpu_index, {})
        service_locked = sum(mb for key, mb in locks.items() if is_reservation(key))
        return max(0, state.free_vram_mb - service_locked - settings.vram_buffer_mb)

    def has_service_lock(self, gpu_index: int) -> bool:
        """Whether an external service (Hunyuan, TRELLIS.2, ...) currently holds a
        VRAM reservation on this GPU via ServiceManager.reserve_gpu_vram. Cheap,
        synchronous check meant for the router's "is this GPU usable right now"
        fast path — see RouterResolver.pick().
        """
        return any(key.startswith("service:") for key in self._locks.get(gpu_index, {}))

    def service_locks(self, gpu_index: int) -> list[str]:
        """service_id(s) currently holding a VRAM reservation on this GPU (see
        has_service_lock) — used to explain *what* a queued request is waiting
        on, e.g. in the /ocabra/status badge.
        """
        return [
            key.removeprefix("service:")
            for key in self._locks.get(gpu_index, {})
            if key.startswith("service:")
        ]


def pick_default_gpu_index(configured: int | None, total_mb_by_index: dict[int, int]) -> int | None:
    """``configured`` if that GPU exists, else the one with the most VRAM
    (lowest index on a tie); ``None`` when no GPU is known."""
    if not total_mb_by_index:
        return None
    if configured in total_mb_by_index:
        return configured
    return max(sorted(total_mb_by_index), key=lambda i: total_mb_by_index[i])


def _nvml(call, *args):
    """Un valor de NVML, o ``None`` si la tarjeta o el driver no lo dan."""
    try:
        return call(*args)
    except (pynvml.NVMLError, AttributeError):
        return None


def _watts(milliwatts) -> float | None:
    return round(milliwatts / 1000, 1) if isinstance(milliwatts, (int, float)) else None


def _read_hardware_info() -> dict:
    driver = _nvml(pynvml.nvmlSystemGetDriverVersion)
    cuda = _nvml(pynvml.nvmlSystemGetCudaDriverVersion_v2)
    gpus = []
    for index in range(_nvml(pynvml.nvmlDeviceGetCount) or 0):
        handle = _nvml(pynvml.nvmlDeviceGetHandleByIndex, index)
        if handle is None:
            continue
        name = _nvml(pynvml.nvmlDeviceGetName, handle)
        capability = _nvml(pynvml.nvmlDeviceGetCudaComputeCapability, handle)
        constraints = _nvml(pynvml.nvmlDeviceGetPowerManagementLimitConstraints, handle)
        gpus.append(
            {
                "index": index,
                "name": name.decode() if isinstance(name, bytes) else name,
                "computeCapability": (f"{capability[0]}.{capability[1]}" if capability else None),
                "powerLimitW": _watts(_nvml(pynvml.nvmlDeviceGetEnforcedPowerLimit, handle)),
                "powerDefaultLimitW": _watts(
                    _nvml(pynvml.nvmlDeviceGetPowerManagementDefaultLimit, handle)
                ),
                "powerMaxLimitW": _watts(constraints[1]) if constraints else None,
                "maxSmClockMhz": _nvml(
                    pynvml.nvmlDeviceGetMaxClockInfo, handle, pynvml.NVML_CLOCK_SM
                ),
                "maxMemClockMhz": _nvml(
                    pynvml.nvmlDeviceGetMaxClockInfo, handle, pynvml.NVML_CLOCK_MEM
                ),
                # La generación actual baja en reposo (ahorro de energía): la
                # que cuenta para comparar es la máxima del enlace.
                "pcieMaxGen": _nvml(pynvml.nvmlDeviceGetMaxPcieLinkGeneration, handle),
                "pcieMaxWidth": _nvml(pynvml.nvmlDeviceGetMaxPcieLinkWidth, handle),
                "pcieWidth": _nvml(pynvml.nvmlDeviceGetCurrPcieLinkWidth, handle),
            }
        )
    return {
        "available": True,
        "vendor": "nvidia",
        "driverVersion": driver.decode() if isinstance(driver, bytes) else driver,
        "cudaDriverVersion": (
            f"{cuda // 1000}.{cuda % 1000 // 10}" if isinstance(cuda, int) else None
        ),
        "gpus": gpus,
    }
