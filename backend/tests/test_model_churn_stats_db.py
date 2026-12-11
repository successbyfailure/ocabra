"""Estadísticas de cargas y expulsiones contra Postgres real (migración 0071)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest

from tests.conftest import requires_db

pytestmark = requires_db


@pytest.mark.asyncio
async def test_swaps_pairs_and_requests_per_load_from_real_rows():
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.stats import ModelLoadStat, ModelUnloadStat
    from ocabra.stats.model_churn import get_model_churn_stats

    tag = uuid.uuid4().hex[:6]
    gemma = f"llamacpp_mks/gemma-{tag}::0b2a99a4d66f"
    ornith = f"llamacpp_mks/ornith-{tag}::436fcdebfa73"
    t0 = datetime.now(UTC) - timedelta(hours=1)

    def load(model, minute, *, status="ok", seconds=40.0):
        start = t0 + timedelta(minutes=minute)
        return ModelLoadStat(
            model_id=model,
            backend_type="llama_cpp",
            started_at=start,
            finished_at=start + timedelta(seconds=seconds),
            duration_ms=int(seconds * 1000),
            status=status,
            weights_bytes=16 * 1024**3 if status == "ok" else None,
            disk_read_bytes=2 * 1024**3 if status == "ok" else None,
            trigger="request",
        )

    def unload(model, minute, *, reason, for_model=None, served=3, stayed_min=5):
        at = t0 + timedelta(minutes=minute)
        return ModelUnloadStat(
            model_id=model,
            backend_type="llama_cpp",
            unloaded_at=at,
            loaded_at=at - timedelta(minutes=stayed_min),
            residency_s=stayed_min * 60,
            requests_served=served,
            reason=reason,
            evicted_for=for_model,
        )

    async with AsyncSessionLocal() as session:
        session.add_all(
            [
                load(gemma, 0),
                unload(gemma, 5, reason="vram_pressure", for_model=ornith, served=4, stayed_min=1),
                load(ornith, 5),
                unload(ornith, 8, reason="vram_pressure", for_model=gemma, served=2),
                load(gemma, 8),  # back within 10 min: a swap
                load(ornith, 20, status="rejected", seconds=25),
                unload(gemma, 50, reason="idle", served=10, stayed_min=42),
            ]
        )
        await session.commit()

    stats = await get_model_churn_stats(t0 - timedelta(minutes=1), datetime.now(UTC))
    by_model = {m["model"]: m for m in stats["models"]}
    g = by_model[gemma.split("::")[0]]
    o = by_model[ornith.split("::")[0]]
    assert g["loads"] == 2 and g["evicted"] == 1 and g["swaps"] == 1 and g["unloads"] == 2
    assert g["weightsGb"] == 32.0 and g["diskReadGb"] == 4.0
    assert g["shortStays"] == 1  # the 1-minute stay
    assert g["avgRequestsPerLoad"] == 7.0  # (4 + 10) / 2
    assert o["rejectedLoads"] == 1 and o["evicted"] == 1 and o["swaps"] == 0
    assert o["evictedOthers"] == 1 and g["evictedOthers"] == 1
    pairs = {(p["by"], p["victim"]): p["count"] for p in stats["pairs"]}
    assert pairs[(ornith.split("::")[0], gemma.split("::")[0])] == 1
    assert stats["totals"]["swaps"] >= 1
    assert any(s["evictions"] for s in stats["series"])
