"""Caché de audio TTS (core/tts_cache.py) y su uso en Realtime."""

from __future__ import annotations

import os
import time

import pytest

from ocabra.config import settings
from ocabra.core import tts_cache as tc


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "tts_cache_dir", str(tmp_path / "tts"))
    monkeypatch.setattr(settings, "tts_cache_ttl_hours", 1.0)
    monkeypatch.setattr(settings, "privacy_mode", "functional")
    return tc.TTSCache()


@pytest.mark.asyncio
async def test_put_then_get_from_memory_and_from_disk_after_a_restart(cache, tmp_path):
    key = tc.cache_key(model="piper/x", voice="fable", text="Voy a pensarlo")
    assert await cache.get(key) is None
    await cache.put(key, b"RIFFaudio", "audio/wav")
    assert await cache.get(key) == (b"RIFFaudio", "audio/wav")
    assert (tmp_path / "tts" / f"{key}.audio").exists()
    fresh = tc.TTSCache()  # a restart: memory gone, disk stays
    assert await fresh.get(key) == (b"RIFFaudio", "audio/wav")


@pytest.mark.asyncio
async def test_entries_expire_after_their_ttl_since_last_use(cache, tmp_path):
    key = tc.cache_key(text="viejo")
    await cache.put(key, b"a", "audio/wav")
    old = time.time() - 2 * 3600
    os.utime(tmp_path / "tts" / f"{key}.audio", (old, old))
    cache._memory[key].used_at = old  # noqa: SLF001
    result = await cache.cleanup()
    assert result == {"memory_expired": 1, "disk_removed": 1}
    assert await cache.get(key) is None


@pytest.mark.asyncio
async def test_zero_data_keeps_it_in_memory_only_and_empties_the_disk(cache, tmp_path, monkeypatch):
    kept = tc.cache_key(text="de antes")
    await cache.put(kept, b"a", "audio/wav")
    monkeypatch.setattr(settings, "privacy_mode", "zero_data")
    key = tc.cache_key(text="nuevo")
    await cache.put(key, b"b", "audio/wav")
    assert not (tmp_path / "tts" / f"{key}.audio").exists()
    assert await cache.get(key) == (b"b", "audio/wav")  # memory still works
    await cache.cleanup()
    assert not list((tmp_path / "tts").glob("*.audio"))  # disk emptied


@pytest.mark.asyncio
async def test_disk_is_trimmed_to_its_limit_oldest_use_first(cache, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "tts_cache_disk_mb", 1)
    big = b"x" * (600 * 1024)
    first, second = tc.cache_key(text="1"), tc.cache_key(text="2")
    await cache.put(first, big, "audio/wav")
    older = time.time() - 60
    os.utime(tmp_path / "tts" / f"{first}.audio", (older, older))
    await cache.put(second, big, "audio/wav")
    await cache.cleanup()
    assert not (tmp_path / "tts" / f"{first}.audio").exists()
    assert (tmp_path / "tts" / f"{second}.audio").exists()


# ── Realtime ──────────────────────────────────────────────────


def _session(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock, MagicMock

    from ocabra.core.realtime_session import RealtimeSession

    monkeypatch.setattr(settings, "tts_cache_dir", str(tmp_path / "tts"))
    monkeypatch.setattr(tc, "_CACHE", tc.TTSCache())
    ws = MagicMock()
    ws.send_text = AsyncMock()
    worker_pool = MagicMock()
    worker_pool.get_worker = MagicMock(return_value=MagicMock(port=1))
    session = RealtimeSession(
        ws=ws, model_id="llama_cpp/x", worker_pool=worker_pool, model_manager=MagicMock()
    )
    session.tts_model_id = "piper/voz"
    session._tts_ready.set()  # noqa: SLF001
    session._record_request = AsyncMock()  # noqa: SLF001
    return session


class _FakeClient:
    calls: list[str] = []

    def __init__(self, *a, **k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def post(self, url, json=None, **kwargs):
        from unittest.mock import MagicMock

        _FakeClient.calls.append(json["input"])
        resp = MagicMock()
        resp.content = _wav()
        resp.raise_for_status = lambda: None
        return resp


def _wav() -> bytes:
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(b"\x00\x00" * 2205)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_realtime_reuses_short_sentences_it_already_said(monkeypatch, tmp_path):
    session = _session(monkeypatch, tmp_path)
    session.tts_cache = True
    _FakeClient.calls = []
    monkeypatch.setattr("ocabra.core.realtime_session.httpx.AsyncClient", _FakeClient)
    await session._synthesize_and_send("Voy a pensarlo.", "r1", "i1")  # noqa: SLF001
    await session._synthesize_and_send("Voy a pensarlo.", "r2", "i2")  # noqa: SLF001
    assert _FakeClient.calls == ["Voy a pensarlo."]  # synthesized once
    long = "Esta frase es bastante más larga que el tope de palabras de la caché."
    await session._synthesize_and_send(long, "r3", "i3")  # noqa: SLF001
    await session._synthesize_and_send(long, "r4", "i4")  # noqa: SLF001
    assert _FakeClient.calls.count(long) == 2  # long ones are not kept


@pytest.mark.asyncio
async def test_realtime_without_tts_cache_never_reads_or_keeps(monkeypatch, tmp_path):
    session = _session(monkeypatch, tmp_path)
    session.tts_cache = False
    _FakeClient.calls = []
    monkeypatch.setattr("ocabra.core.realtime_session.httpx.AsyncClient", _FakeClient)
    await session._synthesize_and_send("Hecho.", "r1", "i1")  # noqa: SLF001
    await session._synthesize_and_send("Hecho.", "r2", "i2")  # noqa: SLF001
    assert _FakeClient.calls == ["Hecho.", "Hecho."]


@pytest.mark.asyncio
async def test_waiting_phrases_are_shared_between_sessions(monkeypatch, tmp_path):
    first = _session(monkeypatch, tmp_path)
    _FakeClient.calls = []
    monkeypatch.setattr("ocabra.core.realtime_session.httpx.AsyncClient", _FakeClient)
    assert await first._filler_audio("Déjame pensar…")  # noqa: SLF001
    from unittest.mock import AsyncMock, MagicMock

    from ocabra.core.realtime_session import RealtimeSession

    ws = MagicMock()
    ws.send_text = AsyncMock()
    second = RealtimeSession(
        ws=ws,
        model_id="llama_cpp/x",
        worker_pool=first._worker_pool,
        model_manager=MagicMock(),  # noqa: SLF001
    )
    second.tts_model_id = "piper/voz"
    second._tts_ready.set()  # noqa: SLF001
    assert await second._filler_audio("Déjame pensar…")  # noqa: SLF001
    assert _FakeClient.calls == ["Déjame pensar…"]  # the second session reused it


class _SpeedClient(_FakeClient):
    speeds: list[float | None] = []

    async def post(self, url, json=None, **kwargs):
        _SpeedClient.speeds.append(json.get("speed"))
        return await super().post(url, json=json, **kwargs)


@pytest.mark.asyncio
async def test_realtime_speed_session_then_profile_then_setting(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    session = _session(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "realtime_default_tts_speed", 1.1)
    assert await session._effective_speed() == 1.1  # noqa: SLF001

    registry = MagicMock()
    registry.list_by_model = AsyncMock(
        return_value=[SimpleNamespace(is_default=True, request_defaults={"speed": 0.9})]
    )
    session._profile_registry = registry  # noqa: SLF001
    session._profile_speed.clear()  # noqa: SLF001
    assert await session._effective_speed() == 0.9  # noqa: SLF001
    session.speed = 1.3
    assert await session._effective_speed() == 1.3  # noqa: SLF001
    assert await session._effective_speed(1.5) == 1.5  # noqa: SLF001  (response.create)

    _SpeedClient.speeds = []
    monkeypatch.setattr("ocabra.core.realtime_session.httpx.AsyncClient", _SpeedClient)
    await session._synthesize_and_send("Hola.", "r1", "i1")  # noqa: SLF001
    await session._filler_audio("Un momento…")  # noqa: SLF001
    assert _SpeedClient.speeds == [1.3, 1.3]


@pytest.mark.asyncio
async def test_cached_audio_is_not_reused_at_another_speed(monkeypatch, tmp_path):
    session = _session(monkeypatch, tmp_path)
    session.tts_cache = True
    _FakeClient.calls = []
    monkeypatch.setattr("ocabra.core.realtime_session.httpx.AsyncClient", _FakeClient)
    await session._synthesize_and_send("Hecho.", "r1", "i1", speed=1.0)  # noqa: SLF001
    await session._synthesize_and_send("Hecho.", "r2", "i2", speed=1.0)  # noqa: SLF001
    await session._synthesize_and_send("Hecho.", "r3", "i3", speed=1.4)  # noqa: SLF001
    assert _FakeClient.calls == ["Hecho.", "Hecho."]
    assert await session._filler_audio("Ya va.", 1.0)  # noqa: SLF001
    assert await session._filler_audio("Ya va.", 1.2)  # noqa: SLF001
    assert _FakeClient.calls.count("Ya va.") == 2


def test_realtime_agent_thinks_at_its_own_level_unless_the_client_sets_one(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from ocabra.core.realtime_session import RealtimeSession

    monkeypatch.setattr(settings, "realtime_default_reasoning_effort", "low")
    ws = MagicMock()
    ws.send_text = AsyncMock()

    def make(defaults):
        return RealtimeSession(
            ws=ws,
            model_id="llama_cpp/x",
            worker_pool=MagicMock(),
            model_manager=MagicMock(),
            agent_model="agent/a",
            agent_stream=MagicMock(),
            agent_request_defaults=defaults,
        )

    assert make({"reasoning_effort": "medium"}).reasoning_effort == "medium"
    assert make({}).reasoning_effort == "low"  # agent without a level: realtime default
    assert make(None).reasoning_effort == "low"
