"""Estadísticas de cargas y expulsiones de modelos (``GET /ocabra/stats/model-churn``).

Sale de ``model_load_stats`` (cada carga, con su resultado, tamaño de los
pesos, bytes leídos de disco y qué la disparó) y de ``model_unload_stats``
(cada descarga, con su motivo, para quién se expulsó, cuánto estuvo cargado y
cuántas peticiones sirvió).

Lo que responde:

* **totales**: cargas (correctas, fallidas, rechazadas por falta de sitio),
  tiempo cargando, GB de pesos cargados y GB leídos de disco, descargas,
  expulsiones (descargas para hacer sitio a otro), **intercambios** (un modelo
  expulsado que se vuelve a cargar en menos de ``SWAP_WINDOW_MIN`` minutos),
  peticiones servidas por carga y estancias cortas.
* **por modelo**: lo mismo desglosado.
* **parejas**: quién expulsa a quién y cuántas veces.
* **serie temporal**: cargas y expulsiones por hora (por día en más de 72 h).

Los workers de un preset (``modelo::hash``) se agrupan con su modelo.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import sqlalchemy as sa

from ocabra import database

#: Una descarga para hacer sitio a otro modelo.
EVICTION_REASONS = (
    "vram_pressure",
    "pressure",
    "background_make_room",
    "preferred_gpu_replacement",
    "vram_arbiter_busy",
)
#: Expulsado y vuelto a cargar antes de esto = un intercambio.
SWAP_WINDOW_MIN = 10
#: Estancias más cortas que esto: casi no compensó cargarlo.
SHORT_RESIDENCY_S = 120

_STRIP = "regexp_replace({col}, '::[0-9a-f]{{12}}$', '')"
_GB = 1024**3


def _window(from_dt: datetime | None, to_dt: datetime | None) -> tuple[datetime, datetime]:
    to_dt = to_dt or datetime.now(UTC)
    from_dt = from_dt or (to_dt - timedelta(hours=24))
    return from_dt, to_dt


def _round(value: Any, digits: int = 1) -> float | None:
    return None if value is None else round(float(value), digits)


async def get_model_churn_stats(
    from_dt: datetime | None = None, to_dt: datetime | None = None
) -> dict[str, Any]:
    from_dt, to_dt = _window(from_dt, to_dt)
    params = {
        "from_dt": from_dt,
        "to_dt": to_dt,
        "evict": list(EVICTION_REASONS),
        "swap_s": SWAP_WINDOW_MIN * 60,
        "short_s": SHORT_RESIDENCY_S,
    }
    load_model = _STRIP.format(col="model_id")
    loads_sql = sa.text(
        f"""
        SELECT {load_model} AS model,
               count(*) FILTER (WHERE status = 'ok') AS ok,
               count(*) FILTER (WHERE status = 'failed') AS failed,
               count(*) FILTER (WHERE status = 'rejected') AS rejected,
               coalesce(sum(duration_ms) FILTER (WHERE status = 'ok'), 0) AS load_ms,
               avg(duration_ms) FILTER (WHERE status = 'ok') AS avg_load_ms,
               coalesce(sum(weights_bytes) FILTER (WHERE status = 'ok'), 0) AS weights,
               coalesce(sum(disk_read_bytes) FILTER (WHERE status = 'ok'), 0) AS disk,
               count(*) FILTER (WHERE status = 'ok' AND trigger = 'request') AS by_request,
               count(*) FILTER (WHERE status = 'ok' AND trigger = 'background') AS by_background,
               count(*) FILTER (WHERE status = 'ok' AND trigger = 'system') AS by_system
        FROM model_load_stats
        WHERE started_at BETWEEN :from_dt AND :to_dt
        GROUP BY 1
        """
    )
    unload_model = _STRIP.format(col="u.model_id")
    unloads_sql = sa.text(
        f"""
        SELECT {unload_model} AS model,
               count(*) AS unloads,
               count(*) FILTER (WHERE u.reason = ANY(:evict) OR u.evicted_for IS NOT NULL)
                 AS evicted,
               count(*) FILTER (WHERE u.reason = 'idle') AS idle,
               avg(u.residency_s) AS avg_residency_s,
               avg(u.requests_served) AS avg_served,
               percentile_cont(0.5) WITHIN GROUP (ORDER BY u.requests_served) AS median_served,
               count(*) FILTER (WHERE u.residency_s < :short_s) AS short_stays,
               count(*) FILTER (
                 WHERE (u.reason = ANY(:evict) OR u.evicted_for IS NOT NULL)
                 AND EXISTS (
                   SELECT 1 FROM model_load_stats l
                   WHERE {_STRIP.format(col="l.model_id")} = {unload_model}
                     AND l.status = 'ok'
                     AND l.started_at > u.unloaded_at
                     AND l.started_at <= u.unloaded_at + make_interval(secs => :swap_s)
                 )
               ) AS swaps
        FROM model_unload_stats u
        WHERE u.unloaded_at BETWEEN :from_dt AND :to_dt
        GROUP BY 1
        """
    )
    reasons_sql = sa.text(
        """
        SELECT reason, count(*) AS n FROM model_unload_stats
        WHERE unloaded_at BETWEEN :from_dt AND :to_dt
        GROUP BY 1 ORDER BY 2 DESC
        """
    )
    pairs_sql = sa.text(
        f"""
        SELECT {_STRIP.format(col="evicted_for")} AS by_model,
               {_STRIP.format(col="model_id")} AS victim,
               count(*) AS n
        FROM model_unload_stats
        WHERE unloaded_at BETWEEN :from_dt AND :to_dt AND evicted_for IS NOT NULL
        GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 20
        """
    )
    hours = (to_dt - from_dt).total_seconds() / 3600
    bucket = "hour" if hours <= 72 else "day"
    series_sql = sa.text(
        f"""
        WITH l AS (
          SELECT date_trunc('{bucket}', started_at) AS t,
                 count(*) FILTER (WHERE status = 'ok') AS loads,
                 count(*) FILTER (WHERE status <> 'ok') AS failed_loads,
                 coalesce(sum(duration_ms) FILTER (WHERE status = 'ok'), 0) AS load_ms
          FROM model_load_stats WHERE started_at BETWEEN :from_dt AND :to_dt GROUP BY 1
        ), u AS (
          SELECT date_trunc('{bucket}', unloaded_at) AS t,
                 count(*) FILTER (WHERE reason = ANY(:evict) OR evicted_for IS NOT NULL)
                   AS evictions
          FROM model_unload_stats WHERE unloaded_at BETWEEN :from_dt AND :to_dt GROUP BY 1
        )
        SELECT coalesce(l.t, u.t) AS t, coalesce(l.loads, 0) AS loads,
               coalesce(l.failed_loads, 0) AS failed_loads,
               coalesce(l.load_ms, 0) AS load_ms, coalesce(u.evictions, 0) AS evictions
        FROM l FULL OUTER JOIN u ON l.t = u.t ORDER BY 1
        """
    )
    async with database.AsyncSessionLocal() as session:
        loads = (await session.execute(loads_sql, params)).mappings().all()
        unloads = (await session.execute(unloads_sql, params)).mappings().all()
        reasons = (await session.execute(reasons_sql, params)).mappings().all()
        pairs = (await session.execute(pairs_sql, params)).mappings().all()
        series = (await session.execute(series_sql, params)).mappings().all()

    per: dict[str, dict[str, Any]] = {}

    def row(model: str) -> dict[str, Any]:
        return per.setdefault(
            model,
            {
                "model": model,
                "loads": 0,
                "failedLoads": 0,
                "rejectedLoads": 0,
                "loadSeconds": 0.0,
                "avgLoadSeconds": None,
                "weightsGb": 0.0,
                "diskReadGb": 0.0,
                "unloads": 0,
                "evicted": 0,
                "evictedOthers": 0,
                "swaps": 0,
                "avgResidencyMin": None,
                "avgRequestsPerLoad": None,
                "medianRequestsPerLoad": None,
                "shortStays": 0,
            },
        )

    for r in loads:
        item = row(r["model"])
        item.update(
            loads=int(r["ok"]),
            failedLoads=int(r["failed"]),
            rejectedLoads=int(r["rejected"]),
            loadSeconds=_round(float(r["load_ms"]) / 1000.0),
            avgLoadSeconds=_round(float(r["avg_load_ms"]) / 1000.0 if r["avg_load_ms"] else None),
            weightsGb=_round(float(r["weights"]) / _GB, 2),
            diskReadGb=_round(float(r["disk"]) / _GB, 2),
            byTrigger={
                "request": int(r["by_request"]),
                "background": int(r["by_background"]),
                "system": int(r["by_system"]),
            },
        )
    for r in unloads:
        item = row(r["model"])
        item.update(
            unloads=int(r["unloads"]),
            evicted=int(r["evicted"]),
            swaps=int(r["swaps"]),
            avgResidencyMin=_round(
                float(r["avg_residency_s"]) / 60.0 if r["avg_residency_s"] is not None else None
            ),
            avgRequestsPerLoad=_round(r["avg_served"]),
            medianRequestsPerLoad=_round(r["median_served"]),
            shortStays=int(r["short_stays"]),
        )
    for p in pairs:
        row(p["by_model"])["evictedOthers"] += int(p["n"])

    models = sorted(
        per.values(), key=lambda m: (m["loads"] + m["evicted"], m["loadSeconds"] or 0), reverse=True
    )
    served = [
        (m["avgRequestsPerLoad"], m["unloads"])
        for m in models
        if m["avgRequestsPerLoad"] is not None and m["unloads"]
    ]
    weighted_served = sum(v * n for v, n in served) / sum(n for _, n in served) if served else None
    totals = {
        "loads": sum(m["loads"] for m in models),
        "failedLoads": sum(m["failedLoads"] for m in models),
        "rejectedLoads": sum(m["rejectedLoads"] for m in models),
        "loadSeconds": _round(sum(m["loadSeconds"] or 0 for m in models)),
        "weightsGb": _round(sum(m["weightsGb"] or 0 for m in models), 2),
        "diskReadGb": _round(sum(m["diskReadGb"] or 0 for m in models), 2),
        "unloads": sum(m["unloads"] for m in models),
        "evictions": sum(m["evicted"] for m in models),
        "swaps": sum(m["swaps"] for m in models),
        "shortStays": sum(m["shortStays"] for m in models),
        "avgRequestsPerLoad": _round(weighted_served),
    }
    return {
        "from": from_dt.isoformat(),
        "to": to_dt.isoformat(),
        "bucket": bucket,
        "swapWindowMin": SWAP_WINDOW_MIN,
        "shortResidencyS": SHORT_RESIDENCY_S,
        "totals": totals,
        "unloadReasons": [{"reason": r["reason"], "count": int(r["n"])} for r in reasons],
        "pairs": [
            {"by": p["by_model"], "victim": p["victim"], "count": int(p["n"])} for p in pairs
        ],
        "models": models,
        "series": [
            {
                "t": s["t"].isoformat() if s["t"] else None,
                "loads": int(s["loads"]),
                "failedLoads": int(s["failed_loads"]),
                "loadSeconds": _round(float(s["load_ms"]) / 1000.0),
                "evictions": int(s["evictions"]),
            }
            for s in series
        ],
    }
