from dataclasses import asdict
from datetime import UTC, datetime, timedelta

import sqlalchemy as sa
import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from ocabra.api._deps_auth import UserContext, require_role
from ocabra.db.stats import GpuStat

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["gpus"])

WINDOW_MAP = {
    "5m": timedelta(minutes=5),
    "1h": timedelta(hours=1),
    "24h": timedelta(hours=24),
}


@router.get(
    "/gpus",
    summary="List all GPUs",
    description="Return the live state of every GPU: VRAM usage, utilization, temperature, power draw, and running processes.",
)
async def list_gpus(
    request: Request,
    _user: UserContext = Depends(require_role("user")),
) -> list[dict]:
    """List current state of all GPUs."""
    gpu_manager = request.app.state.gpu_manager
    states = await gpu_manager.get_all_states()
    return [asdict(s) for s in states]


@router.get(
    "/gpus/cuda",
    summary="Whether CUDA works on this node",
    description=(
        "``ok`` false while the GPUs are visible means CUDA compute is broken "
        "here: llama.cpp models load but run on the CPU. ``message`` says what "
        "to do; null when everything is fine or there is no NVIDIA driver."
    ),
)
async def cuda_status(
    request: Request,
    _user: UserContext = Depends(require_role("user")),
) -> dict:
    """CUDA state of this node.

    Response: ``ok`` (true / false / null without driver), ``devices``,
    ``error``, ``driver_cuda`` (newest CUDA the driver supports), ``gpus_seen``
    (GPUs NVML reports) and ``message`` (the problem and its fix, or null).
    """
    import asyncio

    from ocabra.core.cuda_probe import cuda_problem, probe_cuda

    result = dict(await asyncio.to_thread(probe_cuda))
    states = await request.app.state.gpu_manager.get_all_states()
    result["gpus_seen"] = len(states)
    result["message"] = await asyncio.to_thread(cuda_problem) if states else None
    return result


@router.get(
    "/gpus/hardware",
    summary="GPU hardware details",
    description=(
        "Driver and CUDA versions plus, per GPU, the enforced and default power "
        "limits, maximum clocks, compute capability and PCIe link. Static data, "
        "read when needed: benchmarks store it to compare speed across machines."
    ),
)
async def get_gpu_hardware(
    request: Request,
    _user: UserContext = Depends(require_role("user")),
) -> dict:
    """Return static hardware details of this node's GPUs.

    Returns:
        ``{available, driverVersion, cudaDriverVersion, gpus: [...]}``; only
        ``{available: false}`` when NVML is not reachable from the API.
    """
    return await request.app.state.gpu_manager.hardware_info()


@router.get(
    "/gpus/{index}",
    summary="Get GPU state",
    description="Return the live state of a single GPU by its index.",
    responses={404: {"description": "GPU index not found"}},
)
async def get_gpu(
    index: int,
    request: Request,
    _user: UserContext = Depends(require_role("user")),
) -> dict:
    """Get current state of a single GPU."""
    gpu_manager = request.app.state.gpu_manager
    try:
        state = await gpu_manager.get_state(index)
        return asdict(state)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"GPU {index} not found") from exc


@router.get(
    "/gpus/{index}/stats",
    summary="Get GPU historical stats",
    description=(
        "Return time-series GPU statistics (utilization, VRAM, power, temperature) "
        "for the given window. Supported windows: 5m, 1h, 24h."
    ),
)
async def get_gpu_stats(
    index: int,
    request: Request,
    window: str = Query(default="1h", pattern="^(5m|1h|24h)$"),
    _user: UserContext = Depends(require_role("user")),
) -> list[dict]:
    """Get historical GPU stats for a given time window."""
    from ocabra.database import AsyncSessionLocal

    delta = WINDOW_MAP[window]
    since = datetime.now(UTC) - delta

    async with AsyncSessionLocal() as session:
        result = await session.execute(
            sa.select(GpuStat)
            .where(GpuStat.gpu_index == index)
            .where(GpuStat.recorded_at >= since)
            .order_by(GpuStat.recorded_at)
        )
        rows = result.scalars().all()

    return [
        {
            "recorded_at": r.recorded_at.isoformat(),
            "gpu_index": r.gpu_index,
            "utilization_pct": r.utilization_pct,
            "vram_used_mb": r.vram_used_mb,
            "power_draw_w": r.power_draw_w,
            "temperature_c": r.temperature_c,
        }
        for r in rows
    ]


# ── GPU Control Endpoints ────────────────────────────────────────────────


@router.get(
    "/gpus/{index}/power-limits",
    summary="Get GPU power limit constraints",
    description="Return the current, default, min, and max power limits for a GPU.",
)
async def get_gpu_power_limits(
    index: int,
    _user: UserContext = Depends(require_role("user")),
) -> dict:
    """Return power limit info for a single GPU.

    Adds ``saved_w`` / ``saved_persistence_mode`` so the UI can show whether
    the current values are pinned in the DB (and survive container restarts)
    vs. just-runtime.
    """
    import pynvml

    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        current = pynvml.nvmlDeviceGetPowerManagementLimit(handle)
        default = pynvml.nvmlDeviceGetPowerManagementDefaultLimit(handle)
        min_w, max_w = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(handle)
        persistence = pynvml.nvmlDeviceGetPersistenceMode(handle)

        saved_w: int | None = None
        saved_persistence_mode: bool | None = None
        from ocabra.database import AsyncSessionLocal
        from ocabra.db.gpu_power_settings import GpuPowerSetting, read_gpu_uuid

        gpu_uuid = read_gpu_uuid(index)
        if gpu_uuid:
            async with AsyncSessionLocal() as session:
                row = await session.get(GpuPowerSetting, gpu_uuid)
                if row is not None:
                    saved_w = row.power_limit_w
                    saved_persistence_mode = row.persistence_mode

        return {
            "gpu_index": index,
            "current_w": current // 1000,
            "default_w": default // 1000,
            "min_w": min_w // 1000,
            "max_w": max_w // 1000,
            "persistence_mode": bool(persistence),
            "saved_w": saved_w,
            "saved_persistence_mode": saved_persistence_mode,
        }
    except pynvml.NVMLError as exc:
        raise HTTPException(status_code=500, detail=f"NVML error: {exc}") from exc


class PowerLimitPatch(BaseModel):
    power_limit_w: int | None = Field(None, description="Power limit in watts (0 = reset to default)")
    persistence_mode: bool | None = Field(None, description="Enable/disable persistence mode")


@router.patch(
    "/gpus/{index}/power",
    summary="Set GPU power limit and persistence mode",
    description="Adjust the power limit (TDP) and/or persistence mode for a GPU. Requires system_admin role.",
)
async def set_gpu_power(
    index: int,
    body: PowerLimitPatch,
    _user: UserContext = Depends(require_role("system_admin")),
) -> dict:
    """Set power limit and/or persistence mode for a GPU."""
    import pynvml

    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)

        if body.persistence_mode is not None:
            mode = pynvml.NVML_FEATURE_ENABLED if body.persistence_mode else pynvml.NVML_FEATURE_DISABLED
            pynvml.nvmlDeviceSetPersistenceMode(handle, mode)
            logger.info("gpu_persistence_mode_set", gpu=index, enabled=body.persistence_mode)

        applied_ok = True
        verify_target_w: int | None = None
        if body.power_limit_w is not None:
            target_w = body.power_limit_w
            if target_w == 0:
                # Reset to default
                default = pynvml.nvmlDeviceGetPowerManagementDefaultLimit(handle)
                target_w = default // 1000
            verify_target_w = target_w

            # Try via hw-monitor (privileged) first, fall back to direct pynvml
            from ocabra.redis_client import publish as redis_publish

            try:
                # ``redis_publish`` already json.dumps the payload; passing a
                # pre-serialised string here would double-encode it and the
                # hw-monitor's ``json.loads`` would get a string instead of a
                # dict ("string indices must be integers" in its error log).
                await redis_publish(
                    "gpu:set_power_limit",
                    {"gpu_index": index, "limit_w": target_w},
                )
                logger.info("gpu_power_limit_requested_via_hw_monitor", gpu=index, watts=target_w)
            except Exception:
                # Fallback: try direct pynvml (will fail if not privileged)
                try:
                    pynvml.nvmlDeviceSetPowerManagementLimit(handle, target_w * 1000)
                    logger.info("gpu_power_limit_set_direct", gpu=index, watts=target_w)
                except pynvml.NVMLError as nvml_exc:
                    raise HTTPException(
                        status_code=503,
                        detail=f"Cannot set power limit: {nvml_exc}. Ensure hw-monitor is running.",
                        headers={"Retry-After": "10"},
                    ) from nvml_exc

            # hw-monitor applies asynchronously over Redis. Poll the live NVML
            # value so we report real success/failure instead of a phantom 200
            # when the listener is down and silently drops the change.
            import asyncio

            applied_ok = False
            for _ in range(20):  # up to ~2s
                await asyncio.sleep(0.1)
                applied_now = pynvml.nvmlDeviceGetPowerManagementLimit(handle) // 1000
                if abs(applied_now - target_w) <= 2:
                    applied_ok = True
                    break

        # Return updated state
        current = pynvml.nvmlDeviceGetPowerManagementLimit(handle)
        default = pynvml.nvmlDeviceGetPowerManagementDefaultLimit(handle)
        min_w, max_w = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(handle)
        persistence = pynvml.nvmlDeviceGetPersistenceMode(handle)

        # Persist so the cap survives container restarts / host reboots.
        # ``power_limit_w == 0`` (reset-to-default) clears the row's value so
        # we don't keep re-applying the manufacturer default forever; if both
        # fields end up NULL the row is removed.
        from ocabra.database import AsyncSessionLocal
        from ocabra.db.gpu_power_settings import (
            GpuPowerSetting,
            read_gpu_name,
            read_gpu_uuid,
            upsert_setting,
        )

        gpu_uuid = read_gpu_uuid(index)
        if gpu_uuid:
            persist_power_w: int | None
            if body.power_limit_w is None:
                persist_power_w = None  # don't touch
            elif body.power_limit_w == 0:
                persist_power_w = 0  # sentinel: reset-to-default → clear row
            else:
                persist_power_w = body.power_limit_w
            async with AsyncSessionLocal() as session:
                if persist_power_w == 0 and body.persistence_mode is None:
                    # Delete the row entirely so we don't keep re-applying it.
                    existing = await session.get(GpuPowerSetting, gpu_uuid)
                    if existing is not None:
                        await session.delete(existing)
                else:
                    await upsert_setting(
                        session,
                        gpu_uuid=gpu_uuid,
                        power_limit_w=persist_power_w if persist_power_w != 0 else None,
                        persistence_mode=body.persistence_mode,
                        last_known_index=index,
                        last_known_name=read_gpu_name(index),
                    )
                await session.commit()
            logger.info(
                "gpu_power_setting_persisted",
                gpu_uuid=gpu_uuid,
                gpu_index=index,
                power_limit_w=body.power_limit_w,
                persistence_mode=body.persistence_mode,
            )

        # The intent is now persisted (so the next reapply can retry), but if
        # the cap never landed surface a real error instead of a phantom 200 —
        # the UI shows this detail to the operator.
        if not applied_ok:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Power limit requested ({verify_target_w} W) was not applied "
                    f"(GPU {index} still at {current // 1000} W). The hw-monitor "
                    "service may be down or not subscribed to Redis. The setting "
                    "was saved and will be retried on the next reapply."
                ),
                headers={"Retry-After": "15"},
            )

        return {
            "gpu_index": index,
            "current_w": current // 1000,
            "default_w": default // 1000,
            "min_w": min_w // 1000,
            "max_w": max_w // 1000,
            "persistence_mode": bool(persistence),
        }
    except pynvml.NVMLError as exc:
        raise HTTPException(status_code=500, detail=f"NVML error: {exc}") from exc
