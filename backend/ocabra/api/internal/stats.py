"""
GET /ocabra/stats/* — Statistics API endpoints.
"""
from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, Request

from ocabra.api._deps_auth import UserContext, require_role

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["stats"])


@router.get(
    "/stats/requests",
    summary="Request statistics",
    description="Return aggregated request counts, error rates, and latency percentiles for the given time window.",
)
async def request_stats(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    model_id: str | None = Query(None, alias="model_id"),
    model_id_camel: str | None = Query(None, alias="modelId"),
    # Agregado global, sin datos por usuario: lo ve el dashboard de todos.
    _user: UserContext = Depends(require_role("user")),
) -> dict:
    """Return aggregated request statistics for the given time window."""
    from ocabra.stats.aggregator import get_request_stats

    return await get_request_stats(from_dt, to_dt, model_id or model_id_camel)


@router.get(
    "/stats/model-churn",
    summary="Model loads and evictions",
    description=(
        "Loads (ok, failed, rejected for lack of VRAM), time spent loading, GB of "
        "weights loaded and read from disk, unloads by reason, evictions, swaps "
        "(evicted and reloaded within 10 min), requests served per load, who "
        "evicts whom, and an hourly (daily beyond 72 h) series."
    ),
)
async def model_churn_stats(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    _user: UserContext = Depends(require_role("user")),
) -> dict:
    """Return model load/eviction statistics for the window (default: last 24 h).

    Any authenticated user (role ``user``); global data, nothing per user.

    Args:
        from_dt: Window start (query ``from``, ISO 8601).
        to_dt: Window end (query ``to``, ISO 8601).

    Returns:
        ``totals``, ``unloadReasons``, ``pairs`` (``by`` evicted ``victim``),
        ``models`` (per model) and ``series``.
    """
    from ocabra.stats.model_churn import get_model_churn_stats

    return await get_model_churn_stats(from_dt, to_dt)


@router.get(
    "/stats/gpu",
    summary="GPU usage statistics",
    description=(
        "Return per-GPU usage over the time window: total hours covered, "
        "hours above an activity threshold (default 5% utilization), "
        "average/peak VRAM, average temperature and estimated kWh, plus a "
        "bucketed time series (hourly for windows ≤ 72 h, daily beyond)."
    ),
)
async def gpu_usage_stats(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    active_threshold_pct: float = Query(5.0, alias="activeThresholdPct", ge=0.0, le=100.0),
    _user: UserContext = Depends(require_role("user")),
) -> dict:
    """Return per-GPU usage aggregated over a time window.

    Any authenticated user (role ``user``); global data, nothing per user.

    Args:
        from_dt: Window start (query ``from``, ISO 8601).
        to_dt: Window end (query ``to``, ISO 8601).
        active_threshold_pct: Utilisation above which an hour counts as active
            (query ``activeThresholdPct``, 0-100, default 5).

    Returns:
        Per GPU: hours covered, active hours, average/peak VRAM, average
        temperature, estimated kWh, and a time series (hourly up to 72 h,
        daily beyond).
    """
    from ocabra.stats.aggregator import get_gpu_usage_stats

    return await get_gpu_usage_stats(from_dt, to_dt, active_threshold_pct)


@router.get(
    "/stats/energy",
    summary="Energy statistics",
    description="Return total kWh consumption and estimated cost, broken down per GPU.",
)
async def energy_stats(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    _user: UserContext = Depends(require_role("user")),
) -> dict:
    """Return energy consumption statistics per GPU."""
    from ocabra.stats.aggregator import get_energy_stats

    return await get_energy_stats(from_dt, to_dt)


@router.get(
    "/stats/performance",
    summary="Performance statistics",
    description="Return per-model performance metrics: latency, throughput, tokens/s, load times, and uptime.",
)
async def performance_stats(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    model_id: str | None = Query(None, alias="model_id"),
    model_id_camel: str | None = Query(None, alias="modelId"),
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict:
    """Return per-model performance statistics."""
    from ocabra.stats.aggregator import get_performance_stats

    return await get_performance_stats(model_id or model_id_camel, from_dt, to_dt)


@router.get(
    "/stats/tokens",
    summary="Token statistics",
    description="Return total input/output token counts with a time-series breakdown, optionally filtered by model.",
)
async def token_stats(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    model_id: str | None = Query(None, alias="model_id"),
    model_id_camel: str | None = Query(None, alias="modelId"),
    all_time: Annotated[bool | None, Query(alias="all_time")] = None,
    all_time_camel: Annotated[bool | None, Query(alias="allTime")] = None,
    include_series: Annotated[bool | None, Query(alias="include_series")] = None,
    include_series_camel: Annotated[bool | None, Query(alias="includeSeries")] = None,
    # Agregado global, sin datos por usuario: lo ve el dashboard de todos.
    _user: UserContext = Depends(require_role("user")),
) -> dict:
    """Return token usage totals and timeline."""
    from ocabra.stats.aggregator import get_token_stats

    all_time_value = all_time if all_time is not None else bool(all_time_camel)
    if include_series is not None:
        include_series_value = include_series
    elif include_series_camel is not None:
        include_series_value = include_series_camel
    else:
        include_series_value = True
    return await get_token_stats(
        from_dt,
        to_dt,
        model_id or model_id_camel,
        all_time=all_time_value,
        include_series=include_series_value,
    )


@router.get(
    "/stats/overview",
    summary="Overview statistics",
    description="Return high-level stats (requests, errors, tokens) segmented by backend type and request kind.",
)
async def overview_stats(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    model_id: str | None = Query(None, alias="model_id"),
    model_id_camel: str | None = Query(None, alias="modelId"),
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict:
    """Return high-level statistics segmented by backend and request kind."""
    from ocabra.stats.aggregator import get_overview_stats

    return await get_overview_stats(from_dt, to_dt, model_id or model_id_camel)


@router.get(
    "/stats/recent",
    summary="Recent requests log",
    description=(
        "Return the most recent inference requests with user, group, and timing details. "
        "On a «0 data» node only the last 10, kept in memory without who asked or the "
        "error text, plus `zeroData` with a summary of them."
    ),
)
async def recent_requests(
    request: Request,
    limit: int = Query(20, ge=1, le=200),
    user: UserContext = Depends(require_role("user")),
) -> dict:
    """Return the most recent N inference requests with user and group info,
    with any currently in-flight requests prepended.

    Any authenticated user can read it (the dashboard shows everything to
    everyone, 2026-11-09), but ``clientAddr`` and ``userAgent`` are only
    filled in for admins: for everyone else they are always ``null``.

    Args:
        limit: Max number of records to return (default 20, max 200).

    Returns:
        { requests: [{ id, modelId, backendType, requestKind, statusCode, startedAt,
                       durationMs, inputTokens, outputTokens, error,
                       userId, username, groupId, groupName, inFlight,
                       elapsedMs, estimatedRemainingMs }] }
        In-flight rows have statusCode/durationMs/error = null and inFlight = true;
        completed rows have inFlight = false and no elapsed/estimate fields.
    """
    from ocabra.core import privacy

    if privacy.zero_data():
        # Nothing reaches the database: the last 10, from memory, without
        # who asked (stats/recent_memory.py).
        from ocabra.stats import recent_memory

        result = {"requests": recent_memory.recent(limit), "zeroData": recent_memory.summary()}
    else:
        from ocabra.stats.aggregator import get_recent_requests

        result = await get_recent_requests(limit)

    mm = getattr(request.app.state, "model_manager", None)
    estimator = getattr(request.app.state, "duration_estimator", None)
    wp = getattr(request.app.state, "worker_pool", None)
    in_flight_rows: list[dict] = []
    if mm is not None:
        now = time.time()
        for req in mm.active_requests_snapshot():
            remaining_s = None
            if estimator is not None:
                try:
                    remaining_s = estimator.in_flight_remaining(req.model_id, model_id=req.model_id)
                except Exception:  # noqa: BLE001 — never break this endpoint
                    remaining_s = None
            # ``profile_id`` carries the friendly name the client sent
            # (e.g. "qwen3.8:27b"); ``model_id`` is the resolved worker key
            # used internally (``ollama/qwen3.8:27b::<hash>``). The UI shows
            # the friendly one when present, so a running request looks the
            # same as a completed one in the recent-requests table.
            in_flight_rows.append({
                "id": req.request_id,
                "modelId": req.profile_id or req.model_id,
                "workerKey": req.model_id,
                "backendType": None,
                # El tipo (chat, embedding, transcripción…) ya se conoce al
                # admitir la petición: sin él, Logs no sabía qué estaba en curso.
                "requestKind": getattr(req, "request_kind", None),
                "endpointPath": None,
                "statusCode": None,
                "startedAt": datetime.fromtimestamp(req.started_at, tz=UTC).isoformat(),
                "durationMs": None,
                "inputTokens": None,
                "outputTokens": None,
                "error": None,
                "userId": str(req.user_id) if req.user_id else None,
                "username": req.username,
                "groupId": None,
                "groupName": None,
                "apiKeyName": req.api_key_name,
                "clientAddr": None,
                "userAgent": None,
                "inFlight": True,
                "elapsedMs": int((now - req.started_at) * 1000),
                "estimatedRemainingMs": int(remaining_s * 1000) if remaining_s is not None else None,
            })
        in_flight_rows.sort(key=lambda r: r["elapsedMs"], reverse=True)

        # Grupo por canonical model id (sin el ``::<hash>`` del derivado).
        # Dentro del grupo, las más viejas están procesándose (FIFO), las
        # últimas esperan en la cola interna del llama-server. Posición y
        # estimación de espera se calculan aquí para que el UI pueda pintar
        # "procesando" vs "N en cola · ~Xs" sin reimplementar la lógica.
        # Slots: the same resolve_worker_slots() admission and the fair-share
        # gate use. Reading only ``_runtime.parallelism`` (written only by
        # presets) showed every llama.cpp model without presets as 1 slot:
        # 3 of 4 requests being processed appeared as "queued".
        from ocabra.core.model_manager_helpers import resolve_worker_slots

        all_states = await mm.list_states(include_derived=True)
        slots_by_canonical: dict[str, int] = {}
        for state in all_states:
            canonical = mm._canonical_runtime_model_id(state.model_id)
            p = resolve_worker_slots(state) or 0
            if p > 0:
                slots_by_canonical[canonical] = max(slots_by_canonical.get(canonical, 0), p)
        # Agrupa índices por canonical (los más viejos primero → procesando).
        grouped: dict[str, list[int]] = {}
        for idx, row in enumerate(in_flight_rows):
            canonical = mm._canonical_runtime_model_id(
                row.get("workerKey") or row["modelId"]
            )
            grouped.setdefault(canonical, []).append(idx)
        p50_cache: dict[str, float | None] = {}

        def _queue_sort_key(idx: int) -> tuple[int, tuple[int, int, int], int]:
            # 2026-10-30 — this used to be pure "oldest elapsed = processing
            # first", which is only an approximation of what FairSlotGate
            # actually does (least-recently-served-first across distinct
            # users, not arrival order) — under real multi-user contention
            # it could show the wrong row as "processing". Peek the gate's
            # REAL priority key for this row's user when one exists; fall
            # back to the old elapsed-time heuristic (tagged so it still
            # sorts consistently) when there's no live gate for this
            # worker — e.g. a backend that never threads user_key/slots.
            row = in_flight_rows[idx]
            worker_key = row.get("workerKey") or row["modelId"]
            user_key = row.get("userId") or row.get("username") or "anonymous"
            prio = wp.peek_gate_priority(worker_key, user_key) if wp is not None else None
            if prio is not None:
                return (0, prio, -row["elapsedMs"])
            return (1, (0, 0, 0), -row["elapsedMs"])

        for canonical, indices in grouped.items():
            indices.sort(key=_queue_sort_key)
            slots = slots_by_canonical.get(canonical) or 1
            processing_slice = indices[:slots]
            max_remaining_ms = 0
            for i in processing_slice:
                rem = in_flight_rows[i].get("estimatedRemainingMs")
                if rem is not None and rem > max_remaining_ms:
                    max_remaining_ms = rem
            # Solo pide p50 si realmente hay cola (ahorra una llamada por grupo).
            p50_ms: int | None = None
            if estimator is not None and len(indices) > slots:
                if canonical not in p50_cache:
                    try:
                        est = await estimator.estimate(canonical)
                        p50_cache[canonical] = est.p50_s
                    except Exception:  # noqa: BLE001
                        p50_cache[canonical] = None
                p50_s = p50_cache[canonical]
                if p50_s is not None and p50_s > 0:
                    p50_ms = int(p50_s * 1000)
            for pos, idx in enumerate(indices):
                row = in_flight_rows[idx]
                row["queuePosition"] = pos
                row["slots"] = slots
                if pos < slots:
                    row["queued"] = False
                else:
                    row["queued"] = True
                    if p50_ms is not None:
                        # Cada vez que un slot libera, procesa la siguiente de la cola.
                        # Posición K ≥ slots espera ⌈(K-slots+1)/slots⌉ turnos.
                        turns_ahead = (pos - slots) // slots + 1
                        wait_ms = max_remaining_ms + turns_ahead * p50_ms
                        row["queueWaitEstimateMs"] = wait_ms

    for row in result.get("requests", []):
        row["inFlight"] = False
    result["requests"] = in_flight_rows + result.get("requests", [])
    if not user.is_admin:
        for row in result["requests"]:
            row["clientAddr"] = None
            row["userAgent"] = None
    return result


@router.post(
    "/stats/requests/{request_id}/cancel",
    summary="Cancel an in-flight request",
    description=(
        "Abort an in-flight inference by its request id. Admin cancels any "
        "request; non-admin callers can only cancel their own. Cancels the "
        "underlying asyncio task, which closes the backend connection and "
        "aborts the generation. If the id is unknown (already finished or "
        "never existed) returns 404."
    ),
)
async def cancel_inflight_request(
    request: Request,
    request_id: str,
    user: UserContext = Depends(require_role("user")),
) -> dict:
    """Abort an in-flight inference by its request id.

    Role ``user``: admins cancel any request, everyone else only their own.
    Cancels the request's asyncio task, which closes the backend connection and
    stops the generation.

    Args:
        request_id: Id of the in-flight request (as shown by the live feed).

    Returns:
        ``{"cancelled": True, "requestId": str, "hadTask": bool}``.

    Raises:
        HTTPException 403: the caller does not own the request.
        HTTPException 404: unknown or already finished.
        HTTPException 503: the model manager is not available (``Retry-After``).
    """
    mm = getattr(request.app.state, "model_manager", None)
    if mm is None:
        raise HTTPException(
            status_code=503,
            detail="model_manager unavailable",
            headers={"Retry-After": "5"},
        )
    # Peek first to enforce ownership without side effects.
    active = None
    with mm._in_flight_lock:  # noqa: SLF001 — intentional, keeps lookup atomic
        active = mm._active_requests.get(request_id)
    if active is None:
        raise HTTPException(status_code=404, detail="request not found or already finished")
    if not user.is_admin:
        owner_id = str(active.user_id) if active.user_id else None
        caller_id = str(user.user_id) if user.user_id else None
        if not caller_id or caller_id != owner_id:
            raise HTTPException(status_code=403, detail="not the owner of this request")
    audit = mm.cancel_request(request_id)
    if audit is None:
        raise HTTPException(status_code=404, detail="request not found or already finished")
    logger.info(
        "request_cancelled",
        request_id=request_id,
        model_id=audit.get("model_id"),
        cancelled_by=user.username,
        owner=audit.get("username"),
        had_task=audit.get("had_task"),
    )
    return {"cancelled": True, "requestId": request_id, "hadTask": audit.get("had_task")}


@router.get(
    "/stats/my-recent",
    summary="Own recent requests log",
    description="Return the current user's most recent inference requests.",
)
async def my_recent_requests(
    limit: int = Query(20, ge=1, le=200),
    user: UserContext = Depends(require_role("user")),
) -> dict:
    """Return the current user's most recent requests.

    In «0 data» nothing records who asked, so there is no «mine»: empty, with
    the summary of the last requests kept in memory.
    """
    from ocabra.core import privacy

    if privacy.zero_data():
        from ocabra.stats import recent_memory

        return {"requests": [], "zeroData": recent_memory.summary()}
    if user.is_anonymous or not user.user_id:
        return {"requests": []}
    from ocabra.stats.aggregator import get_recent_requests_for_user
    return await get_recent_requests_for_user(user.user_id, limit)


@router.get(
    "/stats/by-user",
    summary="Stats aggregated by user",
    description="Return request totals, error counts, and token usage grouped by user.",
)
async def stats_by_user(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict:
    """Return request statistics grouped by user.

    Returns:
        { byUser: [{ userId, username, totalRequests, totalErrors,
                     avgDurationMs, totalInputTokens, totalOutputTokens }] }
    """
    from ocabra.stats.aggregator import get_stats_by_user
    return await get_stats_by_user(from_dt, to_dt)


@router.get(
    "/stats/by-group",
    summary="Stats aggregated by group",
    description="Return request totals, error counts, and token usage grouped by group.",
)
async def stats_by_group(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict:
    """Return request statistics grouped by group.

    Returns:
        { byGroup: [{ groupId, groupName, totalRequests, totalErrors,
                      avgDurationMs, totalInputTokens, totalOutputTokens }] }
    """
    from ocabra.stats.aggregator import get_stats_by_group
    return await get_stats_by_group(from_dt, to_dt)


@router.get(
    "/stats/batch-vs-interactive",
    summary="Batches API vs. direct request volume",
    description="Request totals, errors, tokens and cost split between Batches "
    "API traffic and direct (interactive) calls, plus a daily series — "
    "validates whether the batch-vs-interactive priority mechanism and the "
    "'move non-interactive workloads to batches' recommendation are actually "
    "being adopted.",
)
async def stats_batch_vs_interactive(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict:
    """Return batch-vs-interactive request stats.

    Returns:
        { batch: {...summary...}, interactive: {...summary...},
          dailySeries: [{ date, batch, interactive }] }
    """
    from ocabra.stats.aggregator import get_batch_vs_interactive_stats
    return await get_batch_vs_interactive_stats(from_dt, to_dt)


@router.get(
    "/stats/batch-priority-status",
    summary="Batch preemption/cooldown live status",
    description="Snapshot of the batch-vs-interactive priority coordinator: "
    "total preemptions so far, workers currently in a resume cooldown, and "
    "the most recent preemption events — lets the UI show whether the "
    "mechanism is actually doing anything, not just that it's configured.",
)
async def stats_batch_priority_status(
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict:
    """Return the current BatchPriorityCoordinator snapshot.

    Returns:
        { totalPreemptions, activeCooldowns: [{ workerKey, kind,
          remainingSeconds }], recentEvents: [{ type, workerKey, batchId,
          lineIdx, elapsedSeconds, mode, secondsAgo }] }
    """
    coordinator = getattr(request.app.state, "batch_priority", None)
    if coordinator is None:
        return {"totalPreemptions": 0, "activeCooldowns": [], "recentEvents": []}
    return coordinator.status()


@router.get(
    "/stats/my",
    summary="Own user stats",
    description="Return overview statistics filtered to the currently authenticated user's requests.",
)
async def my_stats(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    model_id: str | None = Query(None, alias="modelId"),
    user: UserContext = Depends(require_role("user")),
) -> dict:
    """Return overview statistics for the currently authenticated user.

    Returns:
        OverviewStats shape filtered to the current user's requests.
    """
    from ocabra.stats.aggregator import get_my_stats
    return await get_my_stats(user.user_id, from_dt, to_dt, model_id)


@router.get(
    "/stats/my-group",
    summary="Own group stats",
    description="Return overview statistics for the groups the current user belongs to.",
)
async def my_group_stats(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    user: UserContext = Depends(require_role("user")),
) -> dict:
    """Return overview statistics for the groups the current user belongs to.

    Returns:
        { groupId, groupName, stats: OverviewStats }
    """
    from ocabra.stats.aggregator import get_my_group_stats
    return await get_my_group_stats(user.group_ids, from_dt, to_dt)


@router.get(
    "/stats/by-api-key",
    summary="Stats aggregated by API key",
    description="Return request totals, error counts, and token usage grouped by API key name.",
)
async def stats_by_api_key(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict:
    """Return request statistics grouped by API key.

    Returns:
        { byApiKey: [{ apiKeyName, userId, username, totalRequests, totalErrors,
                       avgDurationMs, totalInputTokens, totalOutputTokens,
                       totalEnergyWh, estimatedCostUsd }] }
    """
    from ocabra.stats.aggregator import get_stats_by_api_key
    return await get_stats_by_api_key(from_dt, to_dt)


@router.get(
    "/stats/user/{identifier}/detail",
    summary="Detailed stats for a user",
    description=(
        "Return detailed request stats, top models, and token time series for a "
        "specific user. `identifier` accepts a UUID, username, or email."
    ),
)
async def user_detail_stats(
    identifier: str,
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict:
    """Return detailed statistics for a specific user.

    Args:
        identifier: UUID, username, or email of the user to query.

    Returns:
        { userId, username, totalRequests, totalErrors, totalInputTokens,
          totalOutputTokens, totalEnergyWh, estimatedCostUsd,
          topModels, byRequestKind, tokenSeries }
    """
    from ocabra.stats.aggregator import get_user_detail
    return await get_user_detail(identifier, from_dt, to_dt)


@router.get(
    "/stats/federation",
    summary="Federation statistics",
    description="Return request distribution between local and remote federated nodes.",
)
async def federation_stats(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict:
    """Return federation request distribution: local vs. remote nodes.

    Returns:
        { localCount, remoteCount, byNode: [{ nodeId, count, avgDurationMs }] }
    """
    from ocabra.stats.aggregator import get_federation_stats
    return await get_federation_stats(from_dt, to_dt)


@router.get(
    "/stats/routing",
    summary="Router redirect distribution",
    description=(
        "For every router profile that fired in the window, break down the "
        "requests it served by the target profile that actually handled them. "
        "Used by the Stats/Routing UI card and by operators tuning "
        "``routing_targets`` orders."
    ),
)
async def routing_stats(
    from_dt: datetime | None = Query(None, alias="from"),
    to_dt: datetime | None = Query(None, alias="to"),
    _user: UserContext = Depends(require_role("user")),
) -> dict:
    """Bloque 20 — Etapa 8: routing decisions view.

    Returns:
        ``{"routers": [{"router_profile_id": ..., "total": N,
                        "targets": [{"model_id": ..., "count": M,
                                     "avg_duration_ms": ..., "share": 0.42}]}]}``

    Empty ``targets`` means the router hasn't served anything in the
    window — still returns the router row so the UI can show it as
    "idle". Rows without ``via_router_profile_id`` are ignored (they
    went through the plain profile path).
    """
    import sqlalchemy as sa

    from ocabra.database import AsyncSessionLocal

    where_clauses = ["via_router_profile_id IS NOT NULL"]
    params: dict = {}
    if from_dt is not None:
        where_clauses.append("started_at >= :from_dt")
        params["from_dt"] = from_dt
    if to_dt is not None:
        where_clauses.append("started_at <= :to_dt")
        params["to_dt"] = to_dt
    where_sql = " AND ".join(where_clauses)

    async with AsyncSessionLocal() as session:
        rows = (await session.execute(
            sa.text(
                f"""
                SELECT via_router_profile_id AS router,
                       model_id             AS target_model_id,
                       COUNT(*)             AS n,
                       AVG(duration_ms)     AS avg_duration_ms,
                       SUM(CASE WHEN status_code < 400 THEN 1 ELSE 0 END) AS ok_count
                FROM request_stats
                WHERE {where_sql}
                GROUP BY via_router_profile_id, model_id
                ORDER BY via_router_profile_id, n DESC
                """
            ),
            params,
        )).all()

    # Group by router. Total per router is the sum of its target counts, so
    # ``share`` sums to 1.0 within each router (used by the UI to draw
    # proportion bars).
    by_router: dict[str, dict] = {}
    for row in rows:
        entry = by_router.setdefault(
            row.router,
            {"router_profile_id": row.router, "total": 0, "targets": []},
        )
        entry["total"] += int(row.n)
        entry["targets"].append(
            {
                "model_id": row.target_model_id,
                "count": int(row.n),
                "ok_count": int(row.ok_count or 0),
                "avg_duration_ms": float(row.avg_duration_ms or 0),
            }
        )
    for entry in by_router.values():
        total = max(1, entry["total"])
        for t in entry["targets"]:
            t["share"] = t["count"] / total
    return {"routers": list(by_router.values())}


@router.get(
    "/stats/server-power",
    summary="Current server power readings",
    description="Return the latest server power snapshot from Redis.",
)
async def server_power(
    _user: UserContext = Depends(require_role("user")),
) -> dict:
    """Return current server power readings from Redis.

    Returns:
        The ``server:power`` Redis key contents, or an empty dict if unavailable.
    """
    from ocabra.redis_client import get_key
    data = await get_key("server:power")
    return data if isinstance(data, dict) else {}
