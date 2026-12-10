"""Música de espera que cuenta el estado de la petición (0.194, ``adaptive``)."""

from __future__ import annotations

import asyncio
import contextvars
from unittest.mock import AsyncMock

import pytest

from ocabra.config import settings
from ocabra.core import realtime_thinking_sounds as sounds
from ocabra.core.realtime_session import _status_phrases
from tests.test_realtime_cold_start_streaming import _sent, _thinking_session


def test_every_stage_loop_has_the_same_length_so_they_crossfade_in_place():
    lengths = {len(sounds.adaptive_stage_pcm16(stage, 8000)) for stage in sounds.STAGES}
    assert lengths == {8000 * 8 * 2}
    a = sounds.adaptive_stage_pcm16("queued", 8000)[:400]
    b = sounds.adaptive_stage_pcm16("tool", 8000)[:400]
    assert len(sounds.crossfade_pcm16(a, b)) == 400
    assert sounds.error_cue_pcm16("descend", 8000)
    assert sounds.error_cue_pcm16("none", 8000) == b""


def test_status_phrases_off_on_and_overridden(monkeypatch):
    monkeypatch.setattr(
        settings, "realtime_status_phrases", {"loading": "Cargando.", "tool": "Miro."}
    )
    assert _status_phrases(False) is None
    assert _status_phrases(True) == {"loading": "Cargando.", "tool": "Miro."}
    assert _status_phrases({"tool": "", "queued": "En cola."}) == {
        "loading": "Cargando.",
        "queued": "En cola.",
    }


def _adaptive(session):
    session.thinking_sound = "adaptive"
    calls: list[str] = []

    async def loop(stage):
        calls.append(stage)
        return b"\x00\x00" * (session.output_audio_rate * 8)

    session._adaptive_loop_pcm = loop  # noqa: SLF001
    return calls


def _stages(session) -> list[str]:
    return [e["stage"] for e in _sent(session) if e["type"] == "response.stage"]


@pytest.mark.asyncio
async def test_the_music_and_the_stage_events_follow_the_request():
    session = _thinking_session("on")
    calls = _adaptive(session)
    session.thinking_phrases = []

    async def agent(messages, **kwargs):
        await asyncio.sleep(1.2)  # prompt being read
        for _ in range(8):
            await asyncio.sleep(0.1)
            yield {"type": "reasoning"}
        yield {"type": "tool_running"}
        await asyncio.sleep(0.6)
        yield {"type": "tool_done"}
        yield {"type": "content", "text": "Hecho."}
        yield {"type": "finish", "reason": "stop"}

    session._stream_llm = agent  # noqa: SLF001
    await asyncio.wait_for(session._run_pipeline(), timeout=8)  # noqa: SLF001
    await asyncio.sleep(0)
    assert _stages(session)[:4] == ["prefill", "reasoning", "tool", "prefill"]
    assert "prefill" in calls and "reasoning" in calls and "tool" in calls


@pytest.mark.asyncio
async def test_a_status_phrase_is_said_once_on_entering_its_stage():
    session = _thinking_session("on")
    _adaptive(session)
    session.thinking_phrases = []
    session.status_phrases = {"loading": "Dame un momento, estoy cargando."}
    session._llm_ready.clear()  # noqa: SLF001 - cold LLM

    async def loaded_later():
        await asyncio.sleep(1.8)
        session._llm_ready.set()  # noqa: SLF001

    async def answer(messages, **kwargs):
        yield {"type": "content", "text": "Hola."}
        yield {"type": "finish", "reason": "stop"}

    session._stream_llm = answer  # noqa: SLF001
    asyncio.create_task(loaded_later())
    await asyncio.wait_for(session._run_pipeline(), timeout=6)  # noqa: SLF001
    said = [c.args[0] for c in session._filler_audio.await_args_list]  # noqa: SLF001
    assert said == ["Dame un momento, estoy cargando."]
    assert "loading" in _stages(session)


@pytest.mark.asyncio
async def test_adaptive_opens_the_response_before_transcribing_and_closes_an_empty_turn():
    session = _thinking_session("on")
    _adaptive(session)
    session.audio_buffer.extend(b"\x00\x01" * 1600)

    async def transcribe(pcm):
        await asyncio.sleep(0.8)
        session._stt_outcome = ("no_speech", None)  # noqa: SLF001
        return ""

    session._transcribe = transcribe  # noqa: SLF001
    await asyncio.wait_for(session._commit_and_respond(), timeout=5)  # noqa: SLF001
    events = _sent(session)
    types = [e["type"] for e in events]
    assert types.index("response.created") < types.index(
        "conversation.item.input_audio_transcription.completed"
    )
    assert any(e.get("filler") for e in events)  # music during the STT
    done = [e for e in events if e["type"] == "response.done"][-1]["response"]
    assert done["status"] == "cancelled"
    assert done["status_details"]["reason"] == "turn_ignored"
    assert _stages(session)[0] == "transcribing"


@pytest.mark.asyncio
async def test_adaptive_continues_the_same_response_into_the_answer():
    session = _thinking_session("on")
    _adaptive(session)
    session.audio_buffer.extend(b"\x00\x01" * 1600)
    session._transcribe = AsyncMock(return_value="¿Qué tal?")  # noqa: SLF001

    async def answer(messages, **kwargs):
        yield {"type": "content", "text": "Bien."}
        yield {"type": "finish", "reason": "stop"}

    session._stream_llm = answer  # noqa: SLF001
    await asyncio.wait_for(session._commit_and_respond(), timeout=5)  # noqa: SLF001
    await asyncio.wait_for(session._response_task, timeout=5)  # noqa: SLF001
    events = _sent(session)
    created = [e for e in events if e["type"] == "response.created"]
    done = [e for e in events if e["type"] == "response.done"]
    assert len(created) == 1 and len(done) == 1
    assert done[0]["response"]["id"] == created[0]["response"]["id"]
    assert done[0]["response"]["status"] == "completed"


@pytest.mark.asyncio
async def test_a_failed_llm_request_ends_failed_with_the_error_sound():
    """Until 0.194 a 409 from the LLM closed the response as «completed» and
    empty: the person heard nothing (glados-box-3-2, 2026-12-09)."""
    session = _thinking_session("on")
    session.error_cue = "descend"

    async def failing(messages, **kwargs):
        session._last_llm_error = (409, "GPU 1: need 23448 MB")  # noqa: SLF001
        if False:
            yield {}

    session._stream_llm = failing  # noqa: SLF001
    await asyncio.wait_for(session._run_pipeline(), timeout=5)  # noqa: SLF001
    events = _sent(session)
    errors = [e for e in events if e["type"] == "error"]
    assert errors and errors[-1]["error"]["code"] == "llm_409"
    done = [e for e in events if e["type"] == "response.done"][-1]["response"]
    assert done["status"] == "failed"
    assert any(e.get("filler") for e in events if e["type"] == "response.audio.delta")


@pytest.mark.asyncio
async def test_the_gate_tells_the_request_it_is_queued_and_then_admitted():
    from ocabra.core.fair_slot_gate import FairSlotGate
    from ocabra.core.request_priority import current_admission_observer

    gate = FairSlotGate(slots=1)
    first = await gate.acquire("a")
    seen: list[str] = []
    ctx = contextvars.copy_context()
    ctx.run(current_admission_observer.set, seen.append)
    waiting = asyncio.create_task(gate.acquire("b"), context=ctx)
    await asyncio.sleep(0)
    assert seen == ["queued"]
    await gate.release(lease_id=first.lease_id)
    await waiting
    assert seen == ["queued", "admitted"]


# ── thinking_min_wait_s (0.195) ───────────────────────────────


class _Estimator:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    async def estimate(self, model_id, **kwargs):
        from types import SimpleNamespace

        return SimpleNamespace(expected_s=self.seconds)

    def in_flight_remaining(self, *a, **k):
        return None


def _quiet_session(estimate_s: float, min_wait: float = 2.0):
    from unittest.mock import MagicMock

    session = _thinking_session("on")
    session.thinking_min_wait_s = min_wait
    session._duration_estimator = _Estimator(estimate_s)  # noqa: SLF001
    session._worker_pool.peek_queue_state = MagicMock(return_value=None)  # noqa: SLF001
    return session


def _thinker(seconds: float):
    async def stream(messages, **kwargs):
        steps = int(seconds / 0.1)
        for _ in range(steps):
            await asyncio.sleep(0.1)
            yield {"type": "reasoning"}
        yield {"type": "content", "text": "Hola."}
        yield {"type": "finish", "reason": "stop"}

    return stream


@pytest.mark.asyncio
async def test_a_quick_expected_answer_gets_no_waiting_sounds():
    session = _quiet_session(estimate_s=0.5)
    session._stream_llm = _thinker(1.6)  # noqa: SLF001 - longer than the old 1 s delay
    await asyncio.wait_for(session._run_pipeline(), timeout=6)  # noqa: SLF001
    events = _sent(session)
    assert not any(e.get("filler") for e in events)
    assert [e["status"] for e in events if e["type"] == "response.thinking"] == [
        "started",
        "done",
    ]


@pytest.mark.asyncio
async def test_sounds_start_anyway_when_the_wait_turns_out_longer():
    session = _quiet_session(estimate_s=0.5)
    session._stream_llm = _thinker(3.2)  # noqa: SLF001
    await asyncio.wait_for(session._run_pipeline(), timeout=8)  # noqa: SLF001
    assert any(e.get("filler") for e in _sent(session))


@pytest.mark.asyncio
async def test_a_cold_model_plays_at_once_whatever_the_estimate():
    session = _quiet_session(estimate_s=0.5, min_wait=30.0)
    session._llm_ready.clear()  # noqa: SLF001

    async def loaded_later():
        await asyncio.sleep(1.8)
        session._llm_ready.set()  # noqa: SLF001

    session._stream_llm = _thinker(0.1)  # noqa: SLF001
    asyncio.create_task(loaded_later())
    await asyncio.wait_for(session._run_pipeline(), timeout=6)  # noqa: SLF001
    assert any(e.get("filler") for e in _sent(session))


@pytest.mark.asyncio
async def test_a_long_expected_answer_and_zero_threshold_play_as_before():
    for estimate_s, min_wait in ((8.0, 2.0), (0.5, 0.0)):
        session = _quiet_session(estimate_s=estimate_s, min_wait=min_wait)
        session._stream_llm = _thinker(1.6)  # noqa: SLF001
        await asyncio.wait_for(session._run_pipeline(), timeout=6)  # noqa: SLF001
        assert any(e.get("filler") for e in _sent(session)), (estimate_s, min_wait)


# ── espera estimada con los turnos de voz reales (0.200) ──────


@pytest.mark.asyncio
async def test_first_word_p75_needs_enough_turns_and_is_cached(monkeypatch):
    from ocabra.core import realtime_wait_stats as w

    monkeypatch.setattr(w, "_cache", {})
    calls = []

    async def load(model_id, effort):
        calls.append((model_id, effort))
        return [0.4, 0.5, 0.6, 0.9, 1.0, 2.8] if effort == "low" else [0.5, 0.6]

    monkeypatch.setattr(w, "_load", load)
    assert await w.voice_first_word_s("ornith", "low") == 1.0
    assert await w.voice_first_word_s("ornith", "low") == 1.0  # cached
    assert await w.voice_first_word_s("ornith", "off") is None  # too few turns
    assert calls == [("ornith", "low"), ("ornith", "off")]


@pytest.mark.asyncio
async def test_the_wait_uses_the_voice_history_before_the_generic_estimator(monkeypatch):
    from unittest.mock import MagicMock

    from ocabra.core import realtime_wait_stats as w

    async def first_word(model_id, effort):
        return 0.8

    monkeypatch.setattr(w, "voice_first_word_s", first_word)
    session = _thinking_session("on")
    session._duration_estimator = _Estimator(4.5)  # noqa: SLF001 - the old 4.5 s
    session._worker_pool.peek_queue_state = MagicMock(return_value=None)  # noqa: SLF001
    assert await session._estimate_wait_s([]) == 0.8  # noqa: SLF001
    session._worker_pool.peek_queue_state = MagicMock(return_value={"saturated": True})  # noqa: SLF001
    # queue full: what is running is added (estimator says nothing → 60 s)
    assert await session._estimate_wait_s([]) == 60.8  # noqa: SLF001
