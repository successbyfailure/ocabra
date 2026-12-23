"""hw-monitor — Standalone hardware monitoring service for oCabra.

Polls GPU (pynvml) and CPU (RAPL / hwmon) sensors, publishes live state
to Redis, and persists per-minute averages to PostgreSQL.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import signal
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import pynvml
import redis.asyncio as aioredis
import structlog
from sqlalchemy import DateTime, Float, Index, Integer
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# amd_gpu.py sits next to this file (same as backend/ocabra/core/amd_gpu.py,
# a test keeps them equal); found also when loaded by path from the tests.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amd_gpu  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379/0")


def _default_database_url() -> str:
    """URL built from POSTGRES_* like the postgres service (INF-11).

    Compose already passes DATABASE_URL built this way; this covers running the
    monitor outside compose with only the POSTGRES_* variables set.
    """
    user = quote(os.environ.get("POSTGRES_USER") or "ocabra", safe="")
    password = quote(os.environ.get("POSTGRES_PASSWORD") or "ocabra", safe="")
    db = os.environ.get("POSTGRES_DB") or "ocabra"
    return f"postgresql+asyncpg://{user}:{password}@postgres:5432/{db}"


DATABASE_URL = os.environ.get("DATABASE_URL") or _default_database_url()
POLL_INTERVAL_S = float(os.environ.get("POLL_INTERVAL_S", "2"))
PERSIST_INTERVAL_POLLS = int(os.environ.get("PERSIST_INTERVAL_POLLS", "30"))

# --- Thermal power-cap protection ---
# When a GPU reaches the warning temperature, temporarily drop its power limit
# to THERMAL_CAP_PCT of the current limit until it cools back below the restore
# temperature (hysteresis). Opt-out via THERMAL_CAP_ENABLED=false.
def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


THERMAL_CAP_ENABLED = _env_bool("THERMAL_CAP_ENABLED", True)
THERMAL_WARN_TEMP_C = float(os.environ.get("THERMAL_WARN_TEMP_C", "80"))
THERMAL_RESTORE_TEMP_C = float(os.environ.get("THERMAL_RESTORE_TEMP_C", "72"))
THERMAL_CAP_PCT = float(os.environ.get("THERMAL_CAP_PCT", "0.75"))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.BoundLogger,
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)
logger = structlog.get_logger("hw-monitor")

# ---------------------------------------------------------------------------
# SQLAlchemy models (standalone — mirrors backend ORM)
# ---------------------------------------------------------------------------


class Base(DeclarativeBase):
    pass


class GpuStat(Base):
    __tablename__ = "gpu_stats"

    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, primary_key=True)
    gpu_index: Mapped[int] = mapped_column(Integer, nullable=False, primary_key=True)
    utilization_pct: Mapped[float | None] = mapped_column(Float)
    vram_used_mb: Mapped[int | None] = mapped_column(Integer)
    power_draw_w: Mapped[float | None] = mapped_column(Float)
    temperature_c: Mapped[float | None] = mapped_column(Float)

    __table_args__ = (
        Index("ix_gpu_stats_recorded_at_gpu", "recorded_at", "gpu_index"),
    )


class ServerStat(Base):
    __tablename__ = "server_stats"

    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, primary_key=True)
    cpu_power_w: Mapped[float | None] = mapped_column(Float)
    cpu_temp_c: Mapped[float | None] = mapped_column(Float)
    total_gpu_power_w: Mapped[float | None] = mapped_column(Float)
    total_power_w: Mapped[float | None] = mapped_column(Float)

    __table_args__ = (
        Index("ix_server_stats_recorded_at", "recorded_at"),
    )


# ---------------------------------------------------------------------------
# DB engine (lazy init)
# ---------------------------------------------------------------------------

_engine = None
_session_factory = None


def _get_session_factory() -> async_sessionmaker[AsyncSession]:
    global _engine, _session_factory
    if _session_factory is None:
        _engine = create_async_engine(DATABASE_URL, pool_pre_ping=True, pool_size=2, max_overflow=2)
        _session_factory = async_sessionmaker(_engine, class_=AsyncSession, expire_on_commit=False)
    return _session_factory


# ---------------------------------------------------------------------------
# Redis client
# ---------------------------------------------------------------------------

_redis: aioredis.Redis | None = None


async def _get_redis() -> aioredis.Redis:
    global _redis
    if _redis is None:
        _redis = aioredis.from_url(REDIS_URL, encoding="utf-8", decode_responses=True)
    return _redis


# ---------------------------------------------------------------------------
# CPU sensor helpers
# ---------------------------------------------------------------------------

RAPL_ENERGY_PATH = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
RAPL_MAX_ENERGY_PATH = Path("/sys/class/powercap/intel-rapl:0/max_energy_range_uj")


def _rapl_available() -> bool:
    return RAPL_ENERGY_PATH.exists()


def _read_rapl_energy_uj() -> int | None:
    try:
        return int(RAPL_ENERGY_PATH.read_text().strip())
    except (OSError, ValueError):
        return None


def _read_rapl_max_energy_uj() -> int:
    try:
        return int(RAPL_MAX_ENERGY_PATH.read_text().strip())
    except (OSError, ValueError):
        return 2**63  # effectively no wrap-around


def _find_k10temp_dir() -> Path | None:
    """Locate the hwmon directory whose ``name`` file contains ``k10temp``."""
    hwmon_base = Path("/sys/class/hwmon")
    if not hwmon_base.exists():
        return None
    for entry in hwmon_base.iterdir():
        name_file = entry / "name"
        try:
            if name_file.read_text().strip() == "k10temp":
                return entry
        except OSError:
            continue
    return None


def _read_cpu_temp_c(hwmon_dir: Path | None) -> float | None:
    if hwmon_dir is None:
        return None
    try:
        raw = (hwmon_dir / "temp1_input").read_text().strip()
        return int(raw) / 1000.0
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------


def _read_process_name(pid: int) -> str | None:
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


def _normalize_vram_mb(used_gpu_memory: int | None) -> int:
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


def _query_nvml_processes(handle, query_names: tuple[str, ...], process_type: str) -> list[dict]:
    for query_name in query_names:
        query = getattr(pynvml, query_name, None)
        if not callable(query):
            continue
        try:
            nvml_processes = query(handle)
        except pynvml.NVMLError:
            continue
        results = []
        for p in nvml_processes:
            pid = int(getattr(p, "pid", 0) or 0)
            used_vram_mb = _normalize_vram_mb(getattr(p, "usedGpuMemory", 0))
            results.append({
                "pid": pid,
                "process_name": _read_process_name(pid),
                "process_type": process_type,
                "used_vram_mb": used_vram_mb,
            })
        return results
    return []


def _read_gpu_processes(handle) -> list[dict]:
    process_map: dict[tuple[str, int], dict] = {}

    for proc in _query_nvml_processes(
        handle,
        query_names=(
            "nvmlDeviceGetComputeRunningProcesses_v3",
            "nvmlDeviceGetComputeRunningProcesses_v2",
            "nvmlDeviceGetComputeRunningProcesses",
        ),
        process_type="compute",
    ):
        process_map[(proc["process_type"], proc["pid"])] = proc

    for proc in _query_nvml_processes(
        handle,
        query_names=(
            "nvmlDeviceGetGraphicsRunningProcesses_v3",
            "nvmlDeviceGetGraphicsRunningProcesses_v2",
            "nvmlDeviceGetGraphicsRunningProcesses",
        ),
        process_type="graphics",
    ):
        process_map[(proc["process_type"], proc["pid"])] = proc

    processes = list(process_map.values())
    processes.sort(key=lambda item: (-item["used_vram_mb"], item["pid"]))
    return processes


def _read_gpu(index: int) -> dict:
    """Read GPU state and return a dict matching GPUState dataclass fields."""
    handle = pynvml.nvmlDeviceGetHandleByIndex(index)
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    # WSL2 can omit optional NVML telemetry. Keep publishing VRAM and the
    # heartbeat so scheduling remains usable even when these fields are not.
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
    processes = _read_gpu_processes(handle)
    return {
        "index": index,
        "name": name,
        "total_vram_mb": mem.total // (1024 * 1024),
        "free_vram_mb": mem.free // (1024 * 1024),
        "used_vram_mb": mem.used // (1024 * 1024),
        "utilization_pct": utilization_pct,
        "temperature_c": temperature_c,
        "power_draw_w": power_w,
        "power_limit_w": power_limit_w,
        "locked_vram_mb": 0,
        "processes": processes,
    }


# ---------------------------------------------------------------------------
# Power limit management (Redis subscriber)
# ---------------------------------------------------------------------------


def _apply_power_limit_request(raw: str | bytes) -> int | None:
    """Apply one ``gpu:set_power_limit`` message, kept inside the GPU's range.

    Returns the limit applied in mW, or ``None`` when the request is refused.
    Anything that reaches the card has been checked against
    ``nvmlDeviceGetPowerManagementLimitConstraints``: an in-range request goes
    through untouched and a finite positive one outside the range is clamped to
    the nearest bound (the api does not check the range, and its thermal
    throttle can ask for less than the card's minimum: clamping still lowers
    the power as far as the card allows, like ``_apply_thermal_caps``). Values
    that are not a positive finite number, an unknown GPU index or a missing
    range are refused without touching the card. Never raises: a bad message
    must not take down the listener.
    """
    try:
        data = json.loads(raw)
        gpu_index_raw = data["gpu_index"]
        limit_raw = data["limit_w"]
    except Exception as exc:
        logger.warning("power_limit_rejected", reason="malformed_message", error=str(exc))
        return None

    # bool is an int subclass: ``True`` must not become GPU 1 or 1 W.
    if isinstance(gpu_index_raw, bool) or not isinstance(gpu_index_raw, int):
        logger.warning("power_limit_rejected", reason="invalid_gpu_index", gpu=repr(gpu_index_raw))
        return None
    if isinstance(limit_raw, bool) or not isinstance(limit_raw, int | float):
        logger.warning(
            "power_limit_rejected",
            reason="not_a_number",
            gpu=gpu_index_raw,
            requested_w=repr(limit_raw),
        )
        return None
    limit_w = float(limit_raw)
    if not math.isfinite(limit_w) or limit_w <= 0:
        logger.warning(
            "power_limit_rejected",
            reason="not_positive_finite",
            gpu=gpu_index_raw,
            requested_w=repr(limit_raw),
        )
        return None
    gpu_index = gpu_index_raw
    try:
        if gpu_index < 0 or gpu_index >= pynvml.nvmlDeviceGetCount():
            raise IndexError(gpu_index)
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
    except Exception as exc:
        logger.warning("power_limit_rejected", reason="unknown_gpu", gpu=gpu_index, error=str(exc))
        return None
    try:
        min_mw, max_mw = (
            int(v) for v in pynvml.nvmlDeviceGetPowerManagementLimitConstraints(handle)
        )
        if min_mw <= 0 or max_mw < min_mw:
            raise ValueError(f"bad constraints {min_mw}..{max_mw} mW")
    except Exception as exc:
        logger.warning(
            "power_limit_rejected",
            reason="range_unavailable",
            gpu=gpu_index,
            requested_w=limit_w,
            error=str(exc),
        )
        return None

    requested_mw = int(round(limit_w * 1000))
    limit_mw = min(max(requested_mw, min_mw), max_mw)
    if limit_mw != requested_mw:
        logger.warning(
            "power_limit_clamped",
            gpu=gpu_index,
            requested_w=limit_w,
            min_w=min_mw / 1000,
            max_w=max_mw / 1000,
            applied_w=limit_mw / 1000,
        )
    try:
        pynvml.nvmlDeviceSetPowerManagementLimit(handle, limit_mw)
    except Exception as exc:
        logger.error("power_limit_error", gpu=gpu_index, limit_w=limit_mw / 1000, error=str(exc))
        return None
    logger.info("power_limit_set", gpu=gpu_index, limit_w=limit_mw / 1000)
    return limit_mw


async def _power_limit_listener() -> None:
    """Subscribe to ``gpu:set_power_limit`` and apply power limits via NVML.

    Wrapped in a reconnect loop: if the Redis pub/sub connection drops (idle
    timeout, Redis restart, transient network blip) the subscription is
    silently lost and ``pubsub.listen()`` stops yielding. Without re-subscribing
    the listener would die permanently and power-cap changes would stop being
    applied until the service restarts (while the heartbeat keeps running, so
    callers wrongly assume hw-monitor is healthy). Re-subscribe with a capped
    exponential backoff so the listener self-heals.
    """
    backoff = 1.0
    while True:
        try:
            r = await _get_redis()
            pubsub = r.pubsub()
            await pubsub.subscribe("gpu:set_power_limit")
            logger.info("power_limit_listener_started")
            backoff = 1.0  # reset after a successful (re)subscribe
            try:
                # Poll with a timeout instead of ``listen()``: an idle pub/sub
                # connection with a socket read timeout makes ``listen()`` raise
                # ``Timeout reading from redis`` every few seconds. ``get_message``
                # with a timeout simply returns ``None`` when idle, so we don't
                # churn the subscription (and miss messages) on a quiet channel.
                while True:
                    message = await pubsub.get_message(
                        ignore_subscribe_messages=True, timeout=1.0
                    )
                    if message is None or message.get("type") != "message":
                        continue
                    try:
                        _apply_power_limit_request(message["data"])
                    except Exception as exc:
                        logger.error("power_limit_error", error=str(exc))
            finally:
                with contextlib.suppress(Exception):
                    await pubsub.unsubscribe("gpu:set_power_limit")
                    await pubsub.aclose()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(
                "power_limit_listener_reconnect", error=str(exc), backoff_s=backoff
            )
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 30.0)


async def _apply_thermal_caps(r, gpu_states: list[dict], throttled: dict[int, tuple[int, int]]) -> None:
    """Temporarily reduce a GPU's power limit while it runs hot.

    ``throttled`` maps gpu_index -> (pre_throttle_limit_mw, capped_limit_mw) for
    GPUs currently under a thermal cap. On warning temperature we drop to
    THERMAL_CAP_PCT of the live limit; once cooled below the restore temperature
    we put the original limit back. A short-TTL Redis flag (``gpu:thermal_throttle:{i}``)
    lets the UI surface that a thermal cap is active.
    """
    for i, state in enumerate(gpu_states):
        temp = state.get("temperature_c")
        if temp is None:
            continue
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            if i not in throttled:
                if temp >= THERMAL_WARN_TEMP_C:
                    cur_mw = pynvml.nvmlDeviceGetPowerManagementLimit(handle)
                    min_mw, _max_mw = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(handle)
                    target_mw = max(min_mw, int(cur_mw * THERMAL_CAP_PCT))
                    if target_mw < cur_mw:
                        pynvml.nvmlDeviceSetPowerManagementLimit(handle, target_mw)
                        throttled[i] = (cur_mw, target_mw)
                        logger.warning(
                            "thermal_powercap_applied",
                            gpu=i, temp_c=round(temp, 1),
                            from_w=cur_mw // 1000, to_w=target_mw // 1000,
                            warn_c=THERMAL_WARN_TEMP_C,
                        )
            elif temp <= THERMAL_RESTORE_TEMP_C:
                restore_mw, _capped_mw = throttled.pop(i)
                pynvml.nvmlDeviceSetPowerManagementLimit(handle, restore_mw)
                logger.info(
                    "thermal_powercap_restored",
                    gpu=i, temp_c=round(temp, 1), to_w=restore_mw // 1000,
                )
                await r.delete(f"gpu:thermal_throttle:{i}")
                continue

            if i in throttled:
                restore_mw, capped_mw = throttled[i]
                await r.setex(
                    f"gpu:thermal_throttle:{i}",
                    max(5, int(POLL_INTERVAL_S * 3)),
                    json.dumps({
                        "active": True,
                        "temp_c": round(temp, 1),
                        "capped_w": capped_mw // 1000,
                        "restore_w": restore_mw // 1000,
                    }),
                )
        except pynvml.NVMLError as exc:
            logger.error("thermal_powercap_error", gpu=i, error=str(exc))


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


async def main() -> None:
    # Init pynvml. Without an NVIDIA GPU (a CPU-only install) keep running
    # with no GPUs: CPU power/temperature and the heartbeat the api and the
    # compose healthcheck wait for still matter. It used to exit, and the
    # container restarted forever.
    try:
        pynvml.nvmlInit()
        gpu_count = pynvml.nvmlDeviceGetCount()
        logger.info("nvml_initialized", gpu_count=gpu_count)
    except pynvml.NVMLError as exc:
        gpu_count = 0
        logger.warning("nvml_unavailable_cpu_only", error=str(exc))

    # No NVIDIA card: AMD ones read from sysfs (the api does the same when
    # this container is not publishing). Same numbering as the api's.
    amd_cards: list = []
    if gpu_count == 0:
        amd_cards = amd_gpu.discover()
        gpu_count = len(amd_cards)
        if amd_cards:
            logger.info(
                "amd_gpus_found",
                gpus=[f"{c.name} ({c.pci_slot}, {c.total_vram_mb} MB)" for c in amd_cards],
            )

    def read_gpu(index: int) -> dict:
        if amd_cards:
            # Processes are listed by the api (its PID namespace has the workers).
            return {**amd_gpu.read_state(amd_cards[index]), "locked_vram_mb": 0, "processes": []}
        return _read_gpu(index)

    # CPU sensor probing
    rapl_ok = _rapl_available()
    if not rapl_ok:
        logger.warning("rapl_not_available", detail="CPU power will be None")

    k10temp_dir = _find_k10temp_dir()
    if k10temp_dir is None:
        logger.warning("k10temp_not_found", detail="CPU temperature will be None")
    else:
        logger.info("k10temp_found", path=str(k10temp_dir))

    rapl_max_uj = _read_rapl_max_energy_uj() if rapl_ok else 0

    r = await _get_redis()

    # Start power-limit listener as background task
    power_limit_task = asyncio.create_task(_power_limit_listener())

    # State for RAPL delta calculation
    prev_energy_uj: int | None = _read_rapl_energy_uj() if rapl_ok else None
    prev_energy_time: float = time.monotonic()

    # Accumulation buffers for persistence
    gpu_history: dict[int, list[dict]] = {i: [] for i in range(gpu_count)}
    server_history: list[dict] = []
    poll_count = 0

    # GPUs currently under a thermal power cap: index -> (restore_mw, capped_mw)
    thermal_throttled: dict[int, tuple[int, int]] = {}
    if THERMAL_CAP_ENABLED:
        logger.info(
            "thermal_powercap_enabled",
            warn_c=THERMAL_WARN_TEMP_C, restore_c=THERMAL_RESTORE_TEMP_C, cap_pct=THERMAL_CAP_PCT,
        )

    shutdown = asyncio.Event()

    def _signal_handler() -> None:
        shutdown.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _signal_handler)

    logger.info("poll_loop_starting", interval_s=POLL_INTERVAL_S, persist_every=PERSIST_INTERVAL_POLLS)

    while not shutdown.is_set():
        try:
            # --- GPU polling ---
            gpu_states: list[dict] = []
            total_gpu_power_w = 0.0
            for i in range(gpu_count):
                state = read_gpu(i)
                gpu_states.append(state)
                total_gpu_power_w += state["power_draw_w"]
                gpu_history[i].append(state)
                await r.setex(f"gpu:state:{i}", 5, json.dumps(state))
            await r.publish("gpu:stats", json.dumps(gpu_states))

            # --- Thermal power-cap protection ---
            if THERMAL_CAP_ENABLED and not amd_cards:
                # amdgpu's power cap is not settable from here (NVML only).
                await _apply_thermal_caps(r, gpu_states, thermal_throttled)

            # --- CPU polling ---
            cpu_power_w: float | None = None
            now_mono = time.monotonic()
            if rapl_ok and prev_energy_uj is not None:
                cur_energy_uj = _read_rapl_energy_uj()
                if cur_energy_uj is not None:
                    delta_uj = cur_energy_uj - prev_energy_uj
                    if delta_uj < 0:
                        # Counter wrapped
                        delta_uj += rapl_max_uj
                    delta_s = now_mono - prev_energy_time
                    if delta_s > 0:
                        cpu_power_w = delta_uj / (delta_s * 1_000_000)
                    prev_energy_uj = cur_energy_uj
                    prev_energy_time = now_mono
            elif rapl_ok:
                prev_energy_uj = _read_rapl_energy_uj()
                prev_energy_time = now_mono

            cpu_temp_c = _read_cpu_temp_c(k10temp_dir)

            total_power_w: float | None = None
            if cpu_power_w is not None:
                total_power_w = cpu_power_w + total_gpu_power_w
            elif total_gpu_power_w > 0:
                total_power_w = total_gpu_power_w

            server_power = {
                "cpu_power_w": cpu_power_w,
                "cpu_temp_c": cpu_temp_c,
                "total_gpu_power_w": total_gpu_power_w,
                "total_power_w": total_power_w,
            }
            await r.setex("server:power", 5, json.dumps(server_power))
            server_history.append(server_power)

            # --- Heartbeat ---
            await r.setex("hw-monitor:heartbeat", 10, "1")

            poll_count += 1

            # --- Persistence ---
            if poll_count >= PERSIST_INTERVAL_POLLS:
                await _persist(gpu_history, server_history)
                for i in range(gpu_count):
                    gpu_history[i] = []
                server_history = []
                poll_count = 0

        except Exception as exc:
            logger.error("poll_error", error=str(exc))

        try:
            await asyncio.wait_for(shutdown.wait(), timeout=POLL_INTERVAL_S)
            break  # shutdown signalled
        except TimeoutError:
            pass  # normal timeout, continue polling

    # Cleanup
    power_limit_task.cancel()
    try:
        await power_limit_task
    except asyncio.CancelledError:
        pass

    # Persist any remaining data
    if any(gpu_history[i] for i in range(gpu_count)) or server_history:
        await _persist(gpu_history, server_history)

    try:
        pynvml.nvmlShutdown()
    except pynvml.NVMLError:
        pass

    if _redis is not None:
        await _redis.aclose()
    if _engine is not None:
        await _engine.dispose()

    logger.info("hw_monitor_stopped")


async def _persist(gpu_history: dict[int, list[dict]], server_history: list[dict]) -> None:
    """Write averaged stats to the database."""
    now = datetime.now(UTC)
    factory = _get_session_factory()
    try:
        async with factory() as session:
            for i, history in gpu_history.items():
                if not history:
                    continue
                n = len(history)
                session.add(
                    GpuStat(
                        recorded_at=now,
                        gpu_index=i,
                        utilization_pct=sum(h["utilization_pct"] for h in history) / n,
                        vram_used_mb=int(sum(h["used_vram_mb"] for h in history) / n),
                        power_draw_w=sum(h["power_draw_w"] for h in history) / n,
                        temperature_c=sum(h["temperature_c"] for h in history) / n,
                    )
                )

            if server_history:
                n = len(server_history)

                def _avg(key: str) -> float | None:
                    vals = [h[key] for h in server_history if h[key] is not None]
                    return sum(vals) / len(vals) if vals else None

                session.add(
                    ServerStat(
                        recorded_at=now,
                        cpu_power_w=_avg("cpu_power_w"),
                        cpu_temp_c=_avg("cpu_temp_c"),
                        total_gpu_power_w=_avg("total_gpu_power_w"),
                        total_power_w=_avg("total_power_w"),
                    )
                )

            await session.commit()
            logger.info("stats_persisted", gpu_count=len(gpu_history), server_samples=len(server_history))
    except Exception as exc:
        logger.error("persist_error", error=str(exc))


if __name__ == "__main__":
    asyncio.run(main())
