"""Cuánto tardan de verdad los turnos de voz en decir su primera palabra.

La regla de ``thinking_min_wait_s`` (sin música si la respuesta va a empezar
enseguida) necesita prever eso, y el estimador general no sirve. Aprende la
duración total de todo el tráfico de un modelo, sobre todo chats largos de
los coder, y se le pasaba el presupuesto de razonamiento entero: predecía
4,5 s para turnos que empezaban en 0,5–1 s (2026-12-09).

Cada turno Realtime con el modelo ya cargado guarda en ``request_stats``
(``request_kind='realtime_chat'``) ``work_size_meta.ttft_ms`` y
``reasoning_effort``, y ``reasoning_tokens``. :func:`voice_first_word_s`
devuelve el percentil 75 de los últimos turnos de ese modelo y nivel. Lo
cachea unos minutos para no consultar la base en cada turno.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

import structlog

logger = structlog.get_logger(__name__)

#: Turnos necesarios para fiarse; con menos se usa el estimador general.
MIN_SAMPLES = 5
#: Últimos turnos que se miran (y no más viejos que ``WINDOW_DAYS``).
MAX_SAMPLES = 200
WINDOW_DAYS = 7
PERCENTILE = 0.75
CACHE_TTL_S = 300.0

_cache: dict[tuple[str, str], tuple[float, float | None]] = {}


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


async def _load(model_id: str, effort: str) -> list[float]:
    import sqlalchemy as sa

    from ocabra.database import AsyncSessionLocal
    from ocabra.db.stats import RequestStat

    since = datetime.now(UTC) - timedelta(days=WINDOW_DAYS)
    meta = RequestStat.work_size_meta
    query = (
        sa.select(meta["ttft_ms"].as_float())
        .where(
            RequestStat.request_kind == "realtime_chat",
            RequestStat.model_id == model_id,
            RequestStat.started_at >= since,
            RequestStat.status_code == 200,
            meta["reasoning_effort"].as_string() == effort,
            meta["ttft_ms"].isnot(None),
        )
        .order_by(RequestStat.started_at.desc())
        .limit(MAX_SAMPLES)
    )
    async with AsyncSessionLocal() as session:
        rows = (await session.execute(query)).scalars().all()
    return [float(v) / 1000.0 for v in rows if v is not None]


async def voice_first_word_s(model_id: str, effort: str) -> float | None:
    """p75 seconds to the first word of this model's recent voice turns at
    this reasoning level, or None with fewer than ``MIN_SAMPLES``."""
    key = (model_id, effort)
    now = time.monotonic()
    cached = _cache.get(key)
    if cached is not None and now - cached[0] < CACHE_TTL_S:
        return cached[1]
    try:
        values = await _load(model_id, effort)
    except Exception as exc:  # noqa: BLE001 - no history just means fallback
        logger.debug("realtime_wait_stats_failed", error=str(exc)[:200])
        values = []
    result = percentile(values, PERCENTILE) if len(values) >= MIN_SAMPLES else None
    _cache[key] = (now, result)
    return result
