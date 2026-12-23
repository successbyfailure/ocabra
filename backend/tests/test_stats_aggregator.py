from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa

from ocabra.config import settings
from ocabra.database import AsyncSessionLocal
from ocabra.db.stats import GpuStat
from ocabra.stats import aggregator
from tests.conftest import requires_db


def test_percentile_uses_nearest_rank() -> None:
    data = list(range(1, 101))

    assert aggregator._percentile(data, 95) == 95


@pytest.mark.asyncio
@requires_db
async def test_gpu_usage_coverage_matches_real_window_at_normal_cadence() -> None:
    """Regression: the gap cap used to be hardcoded at 30s while
    hw-monitor's real persist interval is ~60s, so EVERY normal inter-sample
    gap got truncated in half — hoursTotal/hoursActive/kwh were silently
    halved, always, independent of window size (reported by the user
    2026-10-26 as 'horas cubiertas' showing ~50% of the requested 24h/7d
    window). Use an unused gpu_index (999) and clean up unconditionally so
    this doesn't pollute the real dashboard — AsyncSessionLocal here points
    at the same Postgres the live stats pages read from."""
    gpu_index = 999
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    # 5 samples, 60s apart — a real 4-minute window at hw-monitor's actual
    # cadence, no genuine gaps.
    samples = [
        GpuStat(
            recorded_at=t0 + timedelta(seconds=60 * i),
            gpu_index=gpu_index,
            utilization_pct=50.0,
            vram_used_mb=1000,
            power_draw_w=100.0,
            temperature_c=60.0,
        )
        for i in range(5)
    ]
    try:
        async with AsyncSessionLocal() as session:
            for row in samples:
                session.add(row)
            await session.commit()

        payload = await aggregator.get_gpu_usage_stats(
            t0, t0 + timedelta(seconds=60 * 4)
        )
        totals = {row["gpuIndex"]: row for row in payload["totals"]}

        # 4 real minutes of coverage, not 2 (half) — the old hardcoded 30s
        # cap would have reported ~0.0333h (2 min) instead of ~0.0667h.
        assert totals[gpu_index]["hoursTotal"] == pytest.approx(4 / 60, abs=1e-3)
        assert totals[gpu_index]["hoursActive"] == pytest.approx(4 / 60, abs=1e-3)
    finally:
        async with AsyncSessionLocal() as session:
            await session.execute(
                sa.delete(GpuStat).where(GpuStat.gpu_index == gpu_index)
            )
            await session.commit()


@pytest.mark.asyncio
@requires_db
async def test_gpu_usage_coverage_still_caps_a_genuine_outage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real multi-hour monitor outage must still be capped, not counted
    as if it were covered — the fix for the 30s-vs-60s mismatch must not
    remove this protection entirely."""
    monkeypatch.setattr(settings, "gpu_stats_expected_interval_s", 90)
    gpu_index = 998
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    samples = [
        GpuStat(
            recorded_at=t0, gpu_index=gpu_index, utilization_pct=50.0,
            vram_used_mb=1000, power_draw_w=100.0, temperature_c=60.0,
        ),
        # 3-hour gap simulating a monitor outage.
        GpuStat(
            recorded_at=t0 + timedelta(hours=3), gpu_index=gpu_index,
            utilization_pct=50.0, vram_used_mb=1000, power_draw_w=100.0,
            temperature_c=60.0,
        ),
    ]
    try:
        async with AsyncSessionLocal() as session:
            for row in samples:
                session.add(row)
            await session.commit()

        payload = await aggregator.get_gpu_usage_stats(
            t0, t0 + timedelta(hours=3)
        )
        totals = {row["gpuIndex"]: row for row in payload["totals"]}

        # El hueco de 3 h del primer sample se capa a 90 s. El segundo sample
        # es el ultimo y cae exactamente en el final de la ventana, asi que su
        # intervalo de cola es CERO (`COALESCE(next_at, :to_dt) - recorded_at`),
        # no 90 s: el total correcto son 90 s, no 180. El test esperaba 180
        # dando por hecho que el ultimo sample suma un intervalo completo.
        assert totals[gpu_index]["hoursTotal"] == pytest.approx(90 / 3600, abs=1e-3)
        # Lo que de verdad protege este test: el apagon no se cuenta como
        # cubierto. Sin el cap serian las 3 h enteras.
        assert totals[gpu_index]["hoursTotal"] < 0.1
    finally:
        async with AsyncSessionLocal() as session:
            await session.execute(
                sa.delete(GpuStat).where(GpuStat.gpu_index == gpu_index)
            )
            await session.commit()


@pytest.mark.asyncio
@requires_db
async def test_energy_stats_use_sample_intervals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Energy integrates power over each sample's interval (now in SQL via a
    LEAD window, no per-sample gap cap). Three GPU samples 100/200/300 W at
    0/20/60 min over a 1 h window: 100 W * 20 min + 200 W * 40 min = 166.67 Wh
    (the last sample sits on the window end, so its tail interval is zero)."""
    from ocabra.db.stats import GpuStat

    monkeypatch.setattr(settings, "energy_cost_eur_kwh", 0.2)
    gpu_index = 991
    t0 = datetime(2026, 4, 2, 12, 0, tzinfo=UTC)
    samples = [
        GpuStat(recorded_at=t0, gpu_index=gpu_index, power_draw_w=100.0),
        GpuStat(recorded_at=t0 + timedelta(minutes=20), gpu_index=gpu_index, power_draw_w=200.0),
        GpuStat(recorded_at=t0 + timedelta(minutes=60), gpu_index=gpu_index, power_draw_w=300.0),
    ]
    try:
        async with AsyncSessionLocal() as session:
            for row in samples:
                session.add(row)
            await session.commit()

        payload = await aggregator.get_energy_stats(t0, t0 + timedelta(hours=1))
        by_gpu = {row["gpuIndex"]: row for row in payload["byGpu"]}

        assert by_gpu[gpu_index]["totalKwh"] == pytest.approx(0.1667, rel=1e-4)
        assert by_gpu[gpu_index]["powerDrawW"] == pytest.approx(166.7, rel=1e-3)
        assert payload["totalKwh"] == pytest.approx(0.1667, rel=1e-4)
        assert payload["estimatedCostEur"] == pytest.approx(0.0333, rel=1e-4)
    finally:
        async with AsyncSessionLocal() as session:
            await session.execute(sa.delete(GpuStat).where(GpuStat.gpu_index == gpu_index))
            await session.commit()


async def _seed_requests(rows: list) -> None:
    from ocabra.db.stats import RequestStat

    async with AsyncSessionLocal() as session:
        for kw in rows:
            session.add(RequestStat(**kw))
        await session.commit()


async def _clear_model(model_id: str) -> None:
    from ocabra.db.stats import RequestStat

    async with AsyncSessionLocal() as session:
        await session.execute(sa.delete(RequestStat).where(RequestStat.model_id == model_id))
        await session.commit()


@pytest.mark.asyncio
@requires_db
async def test_performance_stats_tokens_per_second_prefers_generation_ms() -> None:
    """duration_ms is wall clock (queue + cold start included); tokensPerSecond
    must use generation_ms when present and fall back to duration_ms only when
    it is missing. (60+20) tokens / (1000+2000) ms * 1000 = 26.67 tok/s, not
    the 6.67 you get dividing by the 10s+2s wall clock."""
    mid = "llama_cpp/qwen3.8-27b-testperf-tps"
    t0 = datetime(2026, 4, 3, 9, 0, tzinfo=UTC)
    try:
        await _seed_requests(
            [
                dict(
                    model_id=mid, backend_type="llama_cpp", request_kind="chat",
                    started_at=t0, status_code=200, duration_ms=10000, generation_ms=1000,
                    input_tokens=10, output_tokens=60,
                ),
                dict(
                    model_id=mid, backend_type="llama_cpp", request_kind="chat",
                    started_at=t0, status_code=200, duration_ms=2000, generation_ms=None,
                    input_tokens=5, output_tokens=20,
                ),
            ]
        )
        payload = await aggregator.get_performance_stats(
            model_id=mid, from_dt=t0 - timedelta(hours=1), to_dt=t0 + timedelta(hours=1)
        )
        summary = payload["byModel"][0]
        assert summary["tokensPerSecond"] == pytest.approx(26.67, abs=0.01)
    finally:
        await _clear_model(mid)


@pytest.mark.asyncio
@requires_db
async def test_performance_stats_exposes_draft_acceptance_and_engine_speed() -> None:
    """draftAcceptanceRate = sum(accepted)/sum(drafted) across rows; a
    non-speculative row (no draft_n) must not pollute the denominator with a
    phantom 0/0, and the tok/s averages ignore rows that don't report them."""
    mid = "llama_cpp/qwen3.8-27b-testperf-draft"
    t0 = datetime(2026, 4, 3, 10, 0, tzinfo=UTC)
    try:
        await _seed_requests(
            [
                dict(
                    model_id=mid, backend_type="llama_cpp", request_kind="chat",
                    started_at=t0, status_code=200, duration_ms=1000, generation_ms=1000,
                    input_tokens=10, output_tokens=60, draft_n=16, draft_n_accepted=13,
                    predicted_tokens_per_second=80.0, prompt_tokens_per_second=400.0,
                ),
                dict(
                    model_id=mid, backend_type="llama_cpp", request_kind="chat",
                    started_at=t0, status_code=200, duration_ms=1000, generation_ms=1000,
                    input_tokens=10, output_tokens=40, draft_n=20, draft_n_accepted=7,
                    predicted_tokens_per_second=34.0, prompt_tokens_per_second=380.0,
                ),
                dict(
                    model_id=mid, backend_type="llama_cpp", request_kind="chat",
                    started_at=t0, status_code=200, duration_ms=1000, generation_ms=1000,
                    input_tokens=10, output_tokens=20, draft_n=None, draft_n_accepted=None,
                    predicted_tokens_per_second=None, prompt_tokens_per_second=None,
                ),
            ]
        )
        payload = await aggregator.get_performance_stats(
            model_id=mid, from_dt=t0 - timedelta(hours=1), to_dt=t0 + timedelta(hours=1)
        )
        summary = payload["byModel"][0]
        assert summary["draftAcceptanceRate"] == pytest.approx(0.556, abs=0.001)
        assert summary["avgPredictedTokensPerSecond"] == pytest.approx(57.0, abs=0.01)
        assert summary["avgPromptTokensPerSecond"] == pytest.approx(390.0, abs=0.01)
    finally:
        await _clear_model(mid)


@pytest.mark.asyncio
@requires_db
async def test_performance_stats_speculative_fields_are_none_without_data() -> None:
    """A non-llama.cpp model (no draft/tps data) shows None, not 0 — 0 would
    misleadingly read as '0% acceptance'."""
    mid = "ollama/mistral-7b-testperf-none"
    t0 = datetime(2026, 4, 3, 11, 0, tzinfo=UTC)
    try:
        await _seed_requests(
            [
                dict(
                    model_id=mid, backend_type="ollama", request_kind="chat",
                    started_at=t0, status_code=200, duration_ms=1000, generation_ms=None,
                    input_tokens=10, output_tokens=20,
                ),
            ]
        )
        payload = await aggregator.get_performance_stats(
            model_id=mid, from_dt=t0 - timedelta(hours=1), to_dt=t0 + timedelta(hours=1)
        )
        summary = payload["byModel"][0]
        assert summary["draftAcceptanceRate"] is None
        assert summary["avgPredictedTokensPerSecond"] is None
        assert summary["avgPromptTokensPerSecond"] is None
    finally:
        await _clear_model(mid)


@pytest.mark.asyncio
@requires_db
async def test_performance_stats_work_speeds_in_sql() -> None:
    """workSpeeds (x_realtime for transcription) is now computed in SQL from
    work_size_meta. Two 10s-audio transcriptions at 5s wall clock each:
    20 s audio / 10 s wall = 2.0x realtime over 2 samples."""
    mid = "whisper/large-v3-testperf-ws"
    t0 = datetime(2026, 4, 3, 12, 0, tzinfo=UTC)
    try:
        await _seed_requests(
            [
                dict(
                    model_id=mid, backend_type="whisper",
                    request_kind="audio_transcription", started_at=t0, status_code=200,
                    duration_ms=5000, work_size_meta={"audio_seconds": 10.0},
                ),
                dict(
                    model_id=mid, backend_type="whisper",
                    request_kind="audio_transcription", started_at=t0, status_code=200,
                    duration_ms=5000, work_size_meta={"audio_seconds": 10.0},
                ),
            ]
        )
        payload = await aggregator.get_performance_stats(
            model_id=mid, from_dt=t0 - timedelta(hours=1), to_dt=t0 + timedelta(hours=1)
        )
        summary = payload["byModel"][0]
        speeds = {(tuple(s["kinds"]), s["unit"]): s for s in summary["workSpeeds"]}
        key = (("audio_transcription",), "x_realtime")
        assert key in speeds
        assert speeds[key]["value"] == pytest.approx(2.0, abs=0.01)
        assert speeds[key]["samples"] == 2
    finally:
        await _clear_model(mid)


@pytest.mark.asyncio
@requires_db
async def test_request_stats_aggregated_in_sql() -> None:
    """get_request_stats counts, error rate (429 excluded as rejections),
    percentiles and the per-minute series, all in SQL."""
    mid = "llama_cpp/testreq"
    t0 = datetime(2026, 4, 4, 8, 0, tzinfo=UTC)
    try:
        await _seed_requests(
            [
                dict(model_id=mid, started_at=t0, status_code=200, duration_ms=100),
                dict(model_id=mid, started_at=t0, status_code=200, duration_ms=200),
                dict(model_id=mid, started_at=t0, status_code=500, duration_ms=300),
                dict(model_id=mid, started_at=t0, status_code=429, duration_ms=50),
            ]
        )
        payload = await aggregator.get_request_stats(
            t0 - timedelta(hours=1), t0 + timedelta(hours=1), mid
        )
        assert payload["totalRequests"] == 4
        assert payload["rejections"] == 1
        assert payload["errorRate"] == pytest.approx(round(1 / 4, 4))
        assert payload["p95DurationMs"] == 300
        # Nearest-rank p50 of [50, 100, 200, 300] is the 2nd value (ceil(0.5*4)=2).
        assert payload["p50DurationMs"] == 100
        assert sum(pt["count"] for pt in payload["series"]) == 4
    finally:
        await _clear_model(mid)


@pytest.mark.asyncio
@requires_db
async def test_overview_stats_aggregated_in_sql() -> None:
    """get_overview_stats totals, by-backend summaries and the reference cost
    are computed in SQL; cost groups by the tier triple."""
    mid = "llama_cpp/testoverview-7b"
    t0 = datetime(2026, 4, 4, 9, 0, tzinfo=UTC)
    try:
        await _seed_requests(
            [
                dict(
                    model_id=mid, backend_type="llama_cpp", request_kind="chat",
                    started_at=t0, status_code=200, duration_ms=100,
                    input_tokens=1000, output_tokens=2000,
                ),
                dict(
                    model_id=mid, backend_type="llama_cpp", request_kind="chat",
                    started_at=t0, status_code=500, duration_ms=300,
                    input_tokens=0, output_tokens=0,
                ),
            ]
        )
        payload = await aggregator.get_overview_stats(
            t0 - timedelta(hours=1), t0 + timedelta(hours=1), mid
        )
        assert payload["totalRequests"] == 2
        assert payload["totalErrors"] == 1
        assert payload["totalInputTokens"] == 1000
        assert payload["totalOutputTokens"] == 2000
        assert payload["tokenizedRequests"] == 1
        assert payload["byBackend"][0]["backendType"] == "llama_cpp"
        assert payload["byBackend"][0]["totalRequests"] == 2
        # small tier (7b): input 1000 * small_input/1M + output 2000 * small_output/1M
        from ocabra.stats.cost_calculator import estimate_request_cost
        expected = round(estimate_request_cost(1000, 2000, "small"), 4)
        assert payload["estimatedCostUsd"] == pytest.approx(expected)
    finally:
        await _clear_model(mid)


# --- Agregados por usuario / grupo / key y vistas por peticion -------------
# Cada test siembra unas pocas filas con un model_id propio, usuarios y grupos
# con nombre unico, y una ventana que no pisa a los demas; lo borra al final.


async def _make_user(prefix: str):
    import uuid

    from ocabra.db.auth import User

    user = User(
        username=f"{prefix}-{uuid.uuid4().hex[:8]}",
        hashed_password="x",
    )
    async with AsyncSessionLocal() as session:
        session.add(user)
        await session.commit()
        return user.id, user.username


async def _make_group(prefix: str):
    import uuid

    from ocabra.db.auth import Group

    group = Group(name=f"{prefix}-{uuid.uuid4().hex[:8]}")
    async with AsyncSessionLocal() as session:
        session.add(group)
        await session.commit()
        return group.id, group.name


async def _clear_users_groups(user_ids=(), group_ids=()) -> None:
    from ocabra.db.auth import Group, User

    async with AsyncSessionLocal() as session:
        if user_ids:
            await session.execute(sa.delete(User).where(User.id.in_(list(user_ids))))
        if group_ids:
            await session.execute(sa.delete(Group).where(Group.id.in_(list(group_ids))))
        await session.commit()


@pytest.mark.asyncio
@requires_db
async def test_stats_by_api_key_with_and_without_user() -> None:
    """Regresion: ``min(user_id)`` no existe en Postgres para uuid, asi que
    /ocabra/stats/by-api-key daba 500 siempre desde REF-12."""
    import uuid

    mid = "llama_cpp/testbykey"
    sfx = uuid.uuid4().hex[:8]
    key_a, key_b = f"key-a-{sfx}", f"key-b-{sfx}"
    t0 = datetime(2026, 5, 5, 10, 0, tzinfo=UTC)
    uid, username = await _make_user("bykey")
    try:
        await _seed_requests(
            [
                dict(
                    model_id=mid, api_key_name=key_a, user_id=uid, started_at=t0,
                    status_code=200, duration_ms=100, input_tokens=10, output_tokens=20,
                ),
                dict(
                    model_id=mid, api_key_name=key_a, user_id=uid, started_at=t0,
                    status_code=500, duration_ms=300, input_tokens=5, output_tokens=0,
                ),
                # Fila de la misma key sin usuario: no debe tapar al usuario.
                dict(
                    model_id=mid, api_key_name=key_a, user_id=None, started_at=t0,
                    status_code=200, duration_ms=200,
                ),
                dict(
                    model_id=mid, api_key_name=key_b, user_id=None, started_at=t0,
                    status_code=200, duration_ms=50, input_tokens=1, output_tokens=2,
                ),
            ]
        )
        payload = await aggregator.get_stats_by_api_key(
            t0 - timedelta(hours=1), t0 + timedelta(hours=1)
        )
        by_key = {row["apiKeyName"]: row for row in payload["byApiKey"]}

        a = by_key[key_a]
        assert a["userId"] == str(uid)
        assert a["username"] == username
        assert a["totalRequests"] == 3
        assert a["totalErrors"] == 1
        assert a["avgDurationMs"] == 200
        assert a["totalInputTokens"] == 15
        assert a["totalOutputTokens"] == 20

        b = by_key[key_b]
        assert b["userId"] is None
        assert b["username"] is None
        assert b["totalRequests"] == 1
        assert b["totalErrors"] == 0
        assert b["totalInputTokens"] == 1
        assert b["totalOutputTokens"] == 2
    finally:
        await _clear_model(mid)
        await _clear_users_groups([uid])


@pytest.mark.asyncio
@requires_db
async def test_stats_by_user_totals_and_usernames() -> None:
    mid = "llama_cpp/testbyuser"
    t0 = datetime(2026, 5, 6, 10, 0, tzinfo=UTC)
    u1, name1 = await _make_user("byuser1")
    u2, name2 = await _make_user("byuser2")
    try:
        await _seed_requests(
            [
                dict(model_id=mid, user_id=u1, started_at=t0, status_code=200,
                     duration_ms=100, input_tokens=10, output_tokens=1),
                dict(model_id=mid, user_id=u1, started_at=t0, status_code=200,
                     duration_ms=300, input_tokens=20, output_tokens=2, error="boom"),
                dict(model_id=mid, user_id=u2, started_at=t0, status_code=200,
                     duration_ms=50, input_tokens=7, output_tokens=3),
            ]
        )
        payload = await aggregator.get_stats_by_user(
            t0 - timedelta(hours=1), t0 + timedelta(hours=1)
        )
        by_uid = {row["userId"]: row for row in payload["byUser"]}
        assert by_uid[str(u1)]["username"] == name1
        assert by_uid[str(u1)]["totalRequests"] == 2
        assert by_uid[str(u1)]["totalErrors"] == 1
        assert by_uid[str(u1)]["avgDurationMs"] == 200
        assert by_uid[str(u1)]["totalInputTokens"] == 30
        assert by_uid[str(u1)]["totalOutputTokens"] == 3
        assert by_uid[str(u2)]["username"] == name2
        assert by_uid[str(u2)]["totalRequests"] == 1
        assert by_uid[str(u2)]["totalErrors"] == 0
    finally:
        await _clear_model(mid)
        await _clear_users_groups([u1, u2])


@pytest.mark.asyncio
@requires_db
async def test_stats_by_group_totals_and_names() -> None:
    mid = "llama_cpp/testbygroup"
    t0 = datetime(2026, 5, 7, 10, 0, tzinfo=UTC)
    gid, gname = await _make_group("bygroup")
    try:
        await _seed_requests(
            [
                dict(model_id=mid, group_id=gid, started_at=t0, status_code=200,
                     duration_ms=100, input_tokens=4, output_tokens=6),
                dict(model_id=mid, group_id=gid, started_at=t0, status_code=503,
                     duration_ms=100, input_tokens=0, output_tokens=0),
            ]
        )
        payload = await aggregator.get_stats_by_group(
            t0 - timedelta(hours=1), t0 + timedelta(hours=1)
        )
        by_gid = {row["groupId"]: row for row in payload["byGroup"]}
        row = by_gid[str(gid)]
        assert row["groupName"] == gname
        assert row["totalRequests"] == 2
        assert row["totalErrors"] == 1
        assert row["avgDurationMs"] == 100
        assert row["totalInputTokens"] == 4
        assert row["totalOutputTokens"] == 6
    finally:
        await _clear_model(mid)
        await _clear_users_groups(group_ids=[gid])


@pytest.mark.asyncio
@requires_db
async def test_batch_vs_interactive_split_and_daily_series() -> None:
    # Ventana propia (2031) porque esta funcion no filtra por modelo.
    mid = "llama_cpp/testbatchsplit"
    t0 = datetime(2031, 3, 3, 10, 0, tzinfo=UTC)
    try:
        await _seed_requests(
            [
                dict(model_id=mid, is_batch=True, started_at=t0, status_code=200,
                     duration_ms=100, input_tokens=10, output_tokens=10),
                dict(model_id=mid, is_batch=True, started_at=t0, status_code=500,
                     duration_ms=300, input_tokens=5, output_tokens=0),
                dict(model_id=mid, is_batch=False, started_at=t0, status_code=200,
                     duration_ms=40, input_tokens=1, output_tokens=2),
            ]
        )
        payload = await aggregator.get_batch_vs_interactive_stats(
            t0 - timedelta(hours=1), t0 + timedelta(hours=1)
        )
        assert payload["batch"]["totalRequests"] == 2
        assert payload["batch"]["totalErrors"] == 1
        assert payload["batch"]["avgDurationMs"] == 200
        assert payload["batch"]["totalTokens"] == 25
        assert payload["interactive"]["totalRequests"] == 1
        assert payload["interactive"]["totalTokens"] == 3
        assert payload["dailySeries"] == [
            {"date": "2031-03-03", "batch": 2, "interactive": 1}
        ]
    finally:
        await _clear_model(mid)


@pytest.mark.asyncio
@requires_db
async def test_recent_requests_resolves_user_and_group() -> None:
    # Filas en 2099 para que sean las mas recientes de la base de test.
    mid = "llama_cpp/testrecent"
    t0 = datetime(2099, 1, 1, 10, 0, tzinfo=UTC)
    uid, username = await _make_user("recent")
    gid, gname = await _make_group("recent")
    try:
        await _seed_requests(
            [
                dict(model_id=mid, user_id=uid, group_id=gid, api_key_name="k-recent",
                     started_at=t0 + timedelta(minutes=1), status_code=200,
                     duration_ms=10, input_tokens=3, output_tokens=4),
                dict(model_id=mid, started_at=t0, status_code=500, duration_ms=20,
                     error="boom"),
            ]
        )
        payload = await aggregator.get_recent_requests(limit=2)
        reqs = payload["requests"]
        assert [r["modelId"] for r in reqs] == [mid, mid]
        newest, older = reqs
        assert newest["userId"] == str(uid)
        assert newest["username"] == username
        assert newest["groupId"] == str(gid)
        assert newest["groupName"] == gname
        assert newest["apiKeyName"] == "k-recent"
        assert newest["inputTokens"] == 3
        assert older["userId"] is None
        assert older["username"] is None
        assert older["error"] == "boom"
    finally:
        await _clear_model(mid)
        await _clear_users_groups([uid], [gid])


@pytest.mark.asyncio
@requires_db
async def test_recent_requests_for_user_only_theirs_newest_first() -> None:
    mid = "llama_cpp/testrecentuser"
    t0 = datetime(2026, 5, 8, 10, 0, tzinfo=UTC)
    uid, _ = await _make_user("recentuser")
    other, _ = await _make_user("recentother")
    try:
        await _seed_requests(
            [
                dict(model_id=mid, user_id=uid, started_at=t0, status_code=200,
                     duration_ms=1),
                dict(model_id=mid, user_id=uid, started_at=t0 + timedelta(minutes=1),
                     status_code=200, duration_ms=2),
                dict(model_id=mid, user_id=uid, started_at=t0 + timedelta(minutes=2),
                     status_code=200, duration_ms=3),
                dict(model_id=mid, user_id=other, started_at=t0 + timedelta(minutes=3),
                     status_code=200, duration_ms=4),
            ]
        )
        payload = await aggregator.get_recent_requests_for_user(str(uid), limit=2)
        assert [r["durationMs"] for r in payload["requests"]] == [3, 2]
    finally:
        await _clear_model(mid)
        await _clear_users_groups([uid, other])


@pytest.mark.asyncio
@requires_db
async def test_my_stats_totals_and_model_filter() -> None:
    mid = "llama_cpp/testmystats"
    mid2 = "vllm/testmystats-other"
    t0 = datetime(2026, 5, 9, 10, 0, tzinfo=UTC)
    uid, _ = await _make_user("mystats")
    try:
        await _seed_requests(
            [
                dict(model_id=mid, backend_type="llama_cpp", request_kind="chat",
                     user_id=uid, started_at=t0, status_code=200, duration_ms=100,
                     input_tokens=10, output_tokens=20),
                dict(model_id=mid, backend_type="llama_cpp", request_kind="chat",
                     user_id=uid, started_at=t0, status_code=500, duration_ms=300),
                dict(model_id=mid2, backend_type="vllm", request_kind="embeddings",
                     user_id=uid, started_at=t0, status_code=200, duration_ms=200,
                     input_tokens=5),
            ]
        )
        window = (t0 - timedelta(hours=1), t0 + timedelta(hours=1))
        payload = await aggregator.get_my_stats(str(uid), *window)
        assert payload["totalRequests"] == 3
        assert payload["totalErrors"] == 1
        assert payload["avgDurationMs"] == 200
        assert payload["tokenizedRequests"] == 2
        assert payload["totalInputTokens"] == 15
        assert payload["totalOutputTokens"] == 20
        assert [b["backendType"] for b in payload["byBackend"]] == ["llama_cpp", "vllm"]
        assert [k["requestKind"] for k in payload["byRequestKind"]] == ["chat", "embeddings"]

        only = await aggregator.get_my_stats(str(uid), *window, model_id=mid)
        assert only["totalRequests"] == 2
        assert only["totalInputTokens"] == 10

        bad = await aggregator.get_my_stats("not-a-uuid", *window)
        assert bad["totalRequests"] == 0
    finally:
        await _clear_model(mid)
        await _clear_model(mid2)
        await _clear_users_groups([uid])


@pytest.mark.asyncio
@requires_db
async def test_my_group_stats_totals_and_name() -> None:
    mid = "llama_cpp/testmygroup"
    t0 = datetime(2026, 5, 10, 10, 0, tzinfo=UTC)
    gid, gname = await _make_group("mygroup")
    try:
        await _seed_requests(
            [
                dict(model_id=mid, group_id=gid, started_at=t0, status_code=200,
                     duration_ms=100, input_tokens=8, output_tokens=2),
                dict(model_id=mid, group_id=gid, started_at=t0, status_code=429,
                     duration_ms=0),
            ]
        )
        window = (t0 - timedelta(hours=1), t0 + timedelta(hours=1))
        payload = await aggregator.get_my_group_stats([str(gid)], *window)
        assert payload["groupId"] == str(gid)
        assert payload["groupName"] == gname
        stats = payload["stats"]
        assert stats["totalRequests"] == 2
        assert stats["totalErrors"] == 1
        assert stats["tokenizedRequests"] == 1
        assert stats["avgDurationMs"] == 50
        assert stats["totalInputTokens"] == 8
        assert stats["totalOutputTokens"] == 2

        empty = await aggregator.get_my_group_stats([], *window)
        assert empty["groupId"] is None
        assert empty["stats"]["totalRequests"] == 0
    finally:
        await _clear_model(mid)
        await _clear_users_groups(group_ids=[gid])


@pytest.mark.asyncio
@requires_db
async def test_token_stats_totals_by_backend_gpu_and_series() -> None:
    mid = "llama_cpp/testtokens"
    t0 = datetime(2026, 5, 11, 10, 0, tzinfo=UTC)
    try:
        await _seed_requests(
            [
                dict(model_id=mid, backend_type="llama_cpp", gpu_index=0,
                     started_at=t0, status_code=200, input_tokens=10, output_tokens=1),
                dict(model_id=mid, backend_type="llama_cpp", gpu_index=1,
                     started_at=t0 + timedelta(minutes=1), status_code=200,
                     input_tokens=20, output_tokens=2),
                dict(model_id=mid, backend_type=None, gpu_index=None,
                     started_at=t0 + timedelta(minutes=1), status_code=200,
                     input_tokens=5, output_tokens=0),
            ]
        )
        payload = await aggregator.get_token_stats(
            t0 - timedelta(hours=1), t0 + timedelta(hours=1), mid
        )
        assert payload["totalInputTokens"] == 35
        assert payload["totalOutputTokens"] == 3
        assert payload["byBackend"] == [
            {"backendType": "llama_cpp", "inputTokens": 30, "outputTokens": 3},
            {"backendType": "unknown", "inputTokens": 5, "outputTokens": 0},
        ]
        assert [g["gpuIndex"] for g in payload["byGpu"]] == [0, 1, None]
        assert [(s["inputTokens"], s["outputTokens"]) for s in payload["series"]] == [
            (10, 1),
            (25, 2),
        ]

        no_series = await aggregator.get_token_stats(
            t0 - timedelta(hours=1), t0 + timedelta(hours=1), mid, include_series=False
        )
        assert no_series["series"] == []
        assert no_series["totalInputTokens"] == 35
    finally:
        await _clear_model(mid)


@pytest.mark.asyncio
@requires_db
async def test_user_detail_by_uuid_and_username() -> None:
    mid = "llama_cpp/testuserdetail"
    mid2 = "llama_cpp/testuserdetail-b"
    t0 = datetime(2026, 5, 12, 10, 0, tzinfo=UTC)
    uid, username = await _make_user("detail")
    try:
        await _seed_requests(
            [
                dict(model_id=mid, request_kind="chat", user_id=uid, started_at=t0,
                     status_code=200, input_tokens=10, output_tokens=5),
                dict(model_id=mid, request_kind="chat", user_id=uid, started_at=t0,
                     status_code=500, input_tokens=0, output_tokens=0),
                dict(model_id=mid2, request_kind=None, user_id=uid,
                     started_at=t0 + timedelta(minutes=1), status_code=200,
                     input_tokens=1, output_tokens=1),
            ]
        )
        window = (t0 - timedelta(hours=1), t0 + timedelta(hours=1))
        for ident in (str(uid), username):
            payload = await aggregator.get_user_detail(ident, *window)
            assert payload["userId"] == str(uid)
            assert payload["username"] == username
            assert payload["totalRequests"] == 3
            assert payload["totalErrors"] == 1
            assert payload["totalInputTokens"] == 11
            assert payload["totalOutputTokens"] == 6
            assert [(m["modelId"], m["requests"]) for m in payload["topModels"]] == [
                (mid, 2),
                (mid2, 1),
            ]
            assert payload["byRequestKind"] == [
                {"requestKind": "chat", "count": 2},
                {"requestKind": "other", "count": 1},
            ]
            assert len(payload["tokenSeries"]) == 2

        missing = await aggregator.get_user_detail("no-such-user-xyz", *window)
        assert missing["totalRequests"] == 0
    finally:
        await _clear_model(mid)
        await _clear_model(mid2)
        await _clear_users_groups([uid])


@pytest.mark.asyncio
@requires_db
async def test_federation_stats_counts_both_directions() -> None:
    # Ventana propia (2032): la funcion no filtra por modelo.
    mid = "llama_cpp/testfederation"
    t0 = datetime(2032, 6, 6, 10, 0, tzinfo=UTC)
    try:
        await _seed_requests(
            [
                dict(model_id=mid, started_at=t0, status_code=200, duration_ms=10),
                dict(model_id=mid, started_at=t0, status_code=200, duration_ms=10,
                     federation_route="fallback_local"),
                dict(model_id=mid, started_at=t0, status_code=200, duration_ms=100,
                     remote_node_id="peer-1", remote_node_name="peer-x",
                     federation_route="least_loaded", input_tokens=3, output_tokens=4),
                dict(model_id=mid, started_at=t0, status_code=502, duration_ms=300,
                     remote_node_id="peer-1", remote_node_name="peer-x",
                     federation_route="least_loaded"),
                dict(model_id=mid, started_at=t0, status_code=200, duration_ms=50,
                     federation_inbound_from="hub-y"),
            ]
        )
        payload = await aggregator.get_federation_stats(
            t0 - timedelta(hours=1), t0 + timedelta(hours=1)
        )
        assert payload["localCount"] == 3
        assert payload["remoteCount"] == 2
        assert payload["inboundCount"] == 1
        assert payload["fallbackCount"] == 1

        (out,) = payload["outbound"]
        assert out["node"] == "peer-x"
        assert out["nodeId"] == "peer-1"
        assert out["count"] == 2
        assert out["errors"] == 1
        assert out["inputTokens"] == 3
        assert out["outputTokens"] == 4
        assert out["avgDurationMs"] == 200
        assert out["topModels"] == [{"model": mid, "count": 2}]
        assert out["costUsd"] is None

        (inb,) = payload["inbound"]
        assert inb["node"] == "hub-y"
        assert inb["count"] == 1

        assert {r["route"]: r["count"] for r in payload["routes"]} == {
            "least_loaded": 2,
            "fallback_local": 1,
        }
        assert payload["fallbacksByModel"] == [{"model": mid, "count": 1}]
        assert payload["byNode"] == [
            {"nodeId": "peer-1", "nodeName": "peer-x", "count": 2, "avgDurationMs": 200}
        ]
    finally:
        await _clear_model(mid)
