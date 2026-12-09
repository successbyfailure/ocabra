"""Realtime con modelos en frío (0.186.14): la sesión contesta al momento,
guarda el audio mientras cargan los modelos e informa del estado de cada uno."""

from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ocabra.backends.base import BackendCapabilities
from ocabra.core.realtime_session import RealtimeSession


def _session() -> RealtimeSession:
    ws = MagicMock()
    ws.send_text = AsyncMock()
    state = SimpleNamespace(
        capabilities=BackendCapabilities(chat=True, audio_input=False),
        backend_model_id="m",
        status=SimpleNamespace(value="configured"),
        display_name="m",
    )
    model_manager = MagicMock()
    model_manager.get_state = AsyncMock(return_value=state)
    worker_pool = MagicMock()
    worker_pool.get_worker = MagicMock(return_value=None)
    session = RealtimeSession(
        ws=ws, model_id="llama_cpp/llm", worker_pool=worker_pool, model_manager=model_manager
    )
    session.stt_model_id = "whisper/stt"
    session.tts_model_id = None
    session._resolve_stt_tts_defaults = AsyncMock()  # noqa: SLF001
    session._register_workers = AsyncMock()  # noqa: SLF001
    return session


def _sent(session) -> list[dict]:
    return [json.loads(call.args[0]) for call in session.ws.send_text.await_args_list]


@pytest.mark.asyncio
async def test_session_created_and_audio_buffered_while_the_stt_loads():
    """Until 0.186.13 the STT cold load ran before session.created and before
    the socket was read: whatever the client streamed meanwhile sat unread."""
    session = _session()
    stt_loaded = asyncio.Event()
    llm_loaded = asyncio.Event()

    async def load(role, model_id, **kwargs):
        await session._set_model_status(role, model_id, "loading")  # noqa: SLF001
        await (stt_loaded if role == "stt" else llm_loaded).wait()
        await session._set_model_status(role, model_id, "ready")  # noqa: SLF001
        return True

    session._load_model_with_progress = load  # noqa: SLF001
    transcribed = []

    async def transcribe(pcm):
        transcribed.append(len(pcm))
        return ""

    session._transcribe = transcribe  # noqa: SLF001
    chunk = base64.b64encode(b"\x00\x01" * 1600).decode()
    inbox: asyncio.Queue[str] = asyncio.Queue()
    for msg in (
        {"type": "input_audio_buffer.append", "audio": chunk},
        {"type": "input_audio_buffer.append", "audio": chunk},
        {"type": "input_audio_buffer.commit"},
    ):
        inbox.put_nowait(json.dumps(msg))

    async def receive():
        return await inbox.get()

    session._receive_client_text = receive  # noqa: SLF001
    run = asyncio.create_task(session.run())
    for _ in range(100):
        await asyncio.sleep(0.01)
        if any(e["type"] == "input_audio_buffer.committed" for e in _sent(session)):
            break
    types = [e["type"] for e in _sent(session)]
    assert "session.created" in types  # without waiting for the STT
    assert "input_audio_buffer.committed" in types  # the socket was read
    assert transcribed == []  # the commit waits for the STT
    statuses = [
        (e["role"], e["status"]) for e in _sent(session) if e["type"] == "session.model_status"
    ]
    # Small models first (2026-12-09): the LLM waits until the STT is ready.
    assert ("stt", "loading") in statuses and ("llm", "loading") not in statuses

    stt_loaded.set()
    for _ in range(100):
        await asyncio.sleep(0.01)
        if transcribed:
            break
    assert transcribed and transcribed[0] > 0  # the buffered audio, not lost
    assert ("llm", "loading") in [
        (e["role"], e["status"]) for e in _sent(session) if e["type"] == "session.model_status"
    ]  # and then the LLM
    assert ("stt", "ready") in [
        (e["role"], e["status"]) for e in _sent(session) if e["type"] == "session.model_status"
    ]
    llm_loaded.set()
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run


@pytest.mark.asyncio
async def test_failed_llm_is_retried_by_the_turn_instead_of_waiting_300_s():
    session = _session()
    session._llm_failed.set()  # noqa: SLF001 - the background load failed
    attempts = []

    async def load_llm():
        attempts.append(1)
        session._llm_ready.set()  # noqa: SLF001
        return True

    session._load_llm_role = load_llm  # noqa: SLF001

    async def stream(messages, **kwargs):
        yield {"type": "content", "text": "hola."}
        yield {"type": "finish", "reason": "stop"}

    session._stream_llm = stream  # noqa: SLF001
    session.modalities = ["text"]
    await asyncio.wait_for(session._run_pipeline(), timeout=2)  # noqa: SLF001
    assert attempts == [1]
    assert any(e["type"] == "response.done" for e in _sent(session))


@pytest.mark.asyncio
async def test_failed_llm_that_fails_again_ends_the_turn_at_once():
    session = _session()
    session._llm_failed.set()  # noqa: SLF001

    async def load_llm():
        return False

    session._load_llm_role = load_llm  # noqa: SLF001
    await asyncio.wait_for(session._run_pipeline(), timeout=2)  # noqa: SLF001
    done = [e for e in _sent(session) if e["type"] == "response.done"]
    assert done and done[-1]["response"]["status"] == "failed"  # closed at once
    assert not any(e["type"] == "response.audio_transcript.delta" for e in _sent(session))


@pytest.mark.asyncio
async def test_model_status_is_sent_once_per_change():
    session = _session()
    await session._set_model_status("llm", "m", "loading")  # noqa: SLF001
    await session._set_model_status("llm", "m", "loading")  # noqa: SLF001
    await session._set_model_status("llm", "m", "failed", "no room")  # noqa: SLF001
    events = [e for e in _sent(session) if e["type"] == "session.model_status"]
    assert [(e["status"], e.get("error")) for e in events] == [
        ("loading", None),
        ("failed", "no room"),
    ]


@pytest.mark.asyncio
async def test_a_turn_with_nothing_to_answer_is_closed_for_the_client():
    """GLaDOS box, 2026-12-08 04:37: the transcript was dropped as noise and
    nothing followed «committed»; the client waited 60 s and hung up."""
    session = _session()
    session.audio_buffer.extend(b"\x00\x01" * 1600)

    async def transcribe(pcm):
        session._stt_outcome = ("hallucination", None)  # noqa: SLF001
        return ""

    session._transcribe = transcribe  # noqa: SLF001
    assert await session._commit_audio_only() is False  # noqa: SLF001
    closing = [e for e in _sent(session) if e["type"].startswith("conversation.item.input_audio")]
    assert closing == [
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "event_id": closing[0]["event_id"],
            "item_id": closing[0]["item_id"],
            "content_index": 0,
            "transcript": "",
            "ignored_reason": "hallucination",
        }
    ]


@pytest.mark.asyncio
async def test_an_stt_failure_is_reported_instead_of_silence():
    session = _session()
    session.audio_buffer.extend(b"\x00\x01" * 1600)

    async def transcribe(pcm):
        session._stt_outcome = ("error", "transcription timed out")  # noqa: SLF001
        return ""

    session._transcribe = transcribe  # noqa: SLF001
    await session._commit_audio_only()  # noqa: SLF001
    failed = [
        e
        for e in _sent(session)
        if e["type"] == "conversation.item.input_audio_transcription.failed"
    ]
    assert failed and failed[0]["error"]["code"] == "stt_error"
    assert "timed out" in failed[0]["error"]["message"]


@pytest.mark.asyncio
async def test_response_create_during_an_active_response_is_refused_not_restarted():
    """Our Playground committed itself on top of server_vad: its response.create
    ~0.3 s after the server's cancelled the good answer (2026-12-08)."""
    session = _session()
    running = asyncio.Event()

    async def pipeline(*args, **kwargs):
        running.set()
        await asyncio.sleep(10)

    session._run_pipeline = pipeline  # noqa: SLF001
    await session._generate_response()  # noqa: SLF001
    await running.wait()
    first = session._response_task  # noqa: SLF001
    await session._handle_response_create({"type": "response.create"})  # noqa: SLF001
    assert session._response_task is first and not first.done()  # noqa: SLF001
    errors = [e for e in _sent(session) if e["type"] == "error"]
    assert errors[-1]["error"]["code"] == "conversation_already_has_active_response"
    first.cancel()


# ── Balbuceo mientras piensa (thinking_audio) ─────────────────


def _thinking_session(thinking_audio: str):
    session = _session()
    session.tts_model_id = "piper/voz"
    session._tts_ready.set()  # noqa: SLF001
    session._llm_ready.set()  # noqa: SLF001
    session.modalities = ["text", "audio"]
    session.thinking_audio = thinking_audio
    session.thinking_phrases = ["Mmm…"]
    session.thinking_sound = "none"
    session._filler_audio = AsyncMock(return_value=b"\x00\x00" * 4800)  # noqa: SLF001

    async def synth(text, response_id, item_id, speed=None):
        await session._send_audio(b"\x01\x00" * 4800, response_id, item_id)  # noqa: SLF001

    session._synthesize_and_send = synth  # noqa: SLF001
    session._should_use_native_audio_output = AsyncMock(return_value=False)  # noqa: SLF001
    return session


async def _slow_thinker(messages, **kwargs):
    for _ in range(15):  # ~1.5 s thinking
        await asyncio.sleep(0.1)
        yield {"type": "reasoning"}
    yield {"type": "content", "text": "Hola. "}
    yield {"type": "content", "text": "Adiós."}
    yield {"type": "finish", "reason": "stop"}


@pytest.mark.asyncio
async def test_filler_plays_while_thinking_and_stops_at_the_answer():
    session = _thinking_session("filler")
    session._stream_llm = _slow_thinker  # noqa: SLF001
    await asyncio.wait_for(session._run_pipeline(), timeout=5)  # noqa: SLF001
    events = _sent(session)
    kinds = [
        (e["type"], e.get("status"), e.get("filler"))
        for e in events
        if e["type"] in ("response.thinking", "response.audio.delta")
    ]
    assert kinds[0] == ("response.thinking", "started", None)
    fillers = [i for i, k in enumerate(kinds) if k == ("response.audio.delta", None, True)]
    done = kinds.index(("response.thinking", "done", None))
    answer = [i for i, k in enumerate(kinds) if k == ("response.audio.delta", None, None)]
    assert fillers and max(fillers) < done < min(answer)
    # The filler never reaches the transcript.
    transcript = [e for e in events if e["type"] == "response.audio_transcript.done"][-1]
    assert transcript["transcript"] == "Hola. Adiós."
    assert any(e["type"] == "response.audio.done" for e in events)


@pytest.mark.asyncio
async def test_thinking_without_filler_only_sends_the_events():
    session = _thinking_session("off")
    session._stream_llm = _slow_thinker  # noqa: SLF001
    await asyncio.wait_for(session._run_pipeline(), timeout=5)  # noqa: SLF001
    events = _sent(session)
    assert not any(e.get("filler") for e in events)
    statuses = [e["status"] for e in events if e["type"] == "response.thinking"]
    assert statuses == ["started", "done"]
    session._filler_audio.assert_not_awaited()  # noqa: SLF001


@pytest.mark.asyncio
async def test_quick_answer_gets_no_filler():
    session = _thinking_session("filler")

    async def quick(messages, **kwargs):
        yield {"type": "content", "text": "Hola."}
        yield {"type": "finish", "reason": "stop"}

    session._stream_llm = quick  # noqa: SLF001
    await asyncio.wait_for(session._run_pipeline(), timeout=5)  # noqa: SLF001
    events = _sent(session)
    assert not any(e["type"] == "response.thinking" for e in events)
    assert not any(e.get("filler") for e in events)


def test_session_update_sets_thinking_audio():
    session = _session()
    snapshot = session._session_snapshot_beta()  # noqa: SLF001
    assert snapshot["thinking_audio"] == "off"


def _filler_seconds(session) -> list[float]:
    """Seconds of each filler chunk sent (PCM16 at the session's output rate)."""
    bps = session.output_audio_rate * 2
    return [len(base64.b64decode(e["delta"])) / bps for e in _sent(session) if e.get("filler")]


@pytest.mark.asyncio
async def test_thinking_says_the_phrase_once_then_loops_the_sound_at_playback_speed():
    """The 0.186.16 babble repeated phrases; now: «Déjame pensar…» once, then a
    soft loop sent at playback speed (never far ahead), cut by the answer."""
    session = _thinking_session("on")
    session.thinking_phrases = ["Déjame pensar…"]
    session.thinking_sound = "tone"
    session._filler_audio = AsyncMock(return_value=b"\x00\x00" * 4800)  # noqa: SLF001 - 0.2 s

    async def thinker(messages, **kwargs):
        for _ in range(30):  # ~3 s of thinking
            await asyncio.sleep(0.1)
            yield {"type": "reasoning"}
        yield {"type": "content", "text": "Listo."}
        yield {"type": "finish", "reason": "stop"}

    session._stream_llm = thinker  # noqa: SLF001
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    await asyncio.wait_for(session._run_pipeline(), timeout=8)  # noqa: SLF001
    elapsed = loop.time() - t0
    assert session._filler_audio.await_count == 1  # noqa: SLF001 - the phrase, once
    chunks = _filler_seconds(session)
    assert len(chunks) >= 4  # phrase + several loop chunks
    # Never queued much more than was played: the answer is not stuck behind
    # minutes of music.
    assert sum(chunks) <= (elapsed - 1.0) + 0.8


@pytest.mark.asyncio
async def test_thinking_sound_stops_at_its_time_limit(monkeypatch):
    from ocabra.config import settings

    monkeypatch.setattr(settings, "realtime_thinking_max_s", 1)
    session = _thinking_session("on")
    session.thinking_phrases = []
    session.thinking_sound = "tone"
    answer_started = asyncio.Event()
    await asyncio.wait_for(
        session._thinking_filler(  # noqa: SLF001
            "r1", "i1", answer_started, asyncio.Event(), mode="on", phrases=[], sound="tone"
        ),
        timeout=4,
    )
    assert 0 < sum(_filler_seconds(session)) <= 1.8


@pytest.mark.asyncio
async def test_response_create_can_turn_the_thinking_sound_off_for_one_response():
    session = _thinking_session("on")
    session._stream_llm = _slow_thinker  # noqa: SLF001
    await asyncio.wait_for(  # noqa: SLF001
        session._run_pipeline(response_overrides={"thinking_audio": "off"}), timeout=5
    )
    assert not _filler_seconds(session)


def test_realtime_reasons_low_by_default():
    session = _session()
    assert session.reasoning_effort == "low"
    assert session._session_snapshot_beta()["thinking_sound"] in ("music", "tone", "none")  # noqa: SLF001


@pytest.mark.asyncio
async def test_realtime_refuses_a_canonical_id_whose_profiles_are_all_disabled():
    from ocabra.api.openai.realtime import resolve_realtime_model_id

    registry = MagicMock()
    registry.get = AsyncMock(return_value=None)
    registry.list_by_model = AsyncMock(
        return_value=[SimpleNamespace(profile_id="gemma4:26b-ollama", enabled=False)]
    )
    assert (
        await resolve_realtime_model_id(
            "ollama/gemma4:26b", profile_registry=registry, model_manager=MagicMock()
        )
        is None
    )
    registry.list_by_model = AsyncMock(
        return_value=[SimpleNamespace(profile_id="gemma4:26b", enabled=True)]
    )
    assert (
        await resolve_realtime_model_id(
            "llamacpp_mks/gemma4:26b", profile_registry=registry, model_manager=MagicMock()
        )
        == "llamacpp_mks/gemma4:26b"
    )


# ── Latencia (0.186.20) ───────────────────────────────────────


def test_first_clause_goes_early_and_later_chunks_stay_sentences():
    from ocabra.core.realtime_session import _first_clause

    assert _first_clause("Sí, ") is None  # one word does not stand alone
    head, rest = _first_clause("Claro que sí, mañana lo miramos")
    assert head == "Claro que sí," and rest == "mañana lo miramos"
    long = "uno dos tres cuatro cinco seis siete ocho nueve diez once"
    head, rest = _first_clause(long)
    assert head.split() == long.split()[:10] and rest == "once"
    assert _first_clause("uno dos tres") is None


@pytest.mark.asyncio
async def test_first_audio_starts_at_the_first_clause_and_order_is_kept():
    session = _thinking_session("off")
    spoken: list[str] = []

    async def synth(text, response_id, item_id, speed=None):
        spoken.append(text)
        await session._send_audio(b"\x01\x00" * 480, response_id, item_id)  # noqa: SLF001

    session._synthesize_and_send = synth  # noqa: SLF001

    async def answer(messages, **kwargs):
        for piece in ["Pues mira, ", "la respuesta ", "es cuarenta y dos. ", "Y nada más."]:
            yield {"type": "content", "text": piece}
        yield {"type": "finish", "reason": "stop"}

    session._stream_llm = answer  # noqa: SLF001
    await asyncio.wait_for(session._run_pipeline(), timeout=5)  # noqa: SLF001
    assert spoken[0] == "Pues mira,"  # the first clause, not the whole sentence
    assert " ".join(spoken) == "Pues mira, la respuesta es cuarenta y dos. Y nada más."
    events = [e["type"] for e in _sent(session)]
    assert events.index("response.audio.done") > max(
        i for i, t in enumerate(events) if t == "response.audio.delta"
    )


@pytest.mark.asyncio
async def test_slow_tts_does_not_hold_the_transcript_of_the_answer():
    """Sentences are synthesized in their own task: the text keeps streaming."""
    session = _thinking_session("off")
    release = asyncio.Event()

    async def slow_synth(text, response_id, item_id, speed=None):
        await release.wait()

    session._synthesize_and_send = slow_synth  # noqa: SLF001

    async def answer(messages, **kwargs):
        for piece in ["Primera frase. ", "Segunda frase. ", "Tercera."]:
            yield {"type": "content", "text": piece}
        yield {"type": "finish", "reason": "stop"}

    session._stream_llm = answer  # noqa: SLF001
    run = asyncio.create_task(session._run_pipeline())  # noqa: SLF001
    for _ in range(50):
        await asyncio.sleep(0.01)
        deltas = [e for e in _sent(session) if e["type"] == "response.audio_transcript.delta"]
        if len(deltas) == 3:
            break
    assert len(deltas) == 3  # all the text went out while the voice was still busy
    release.set()
    await asyncio.wait_for(run, timeout=5)


def test_trim_silence_keeps_the_speech_and_leaves_silence_alone():
    import math
    import random
    from array import array

    from ocabra.core.realtime_session import _trim_silence

    rng = random.Random(1)
    sr = 16000
    quiet = [int(rng.gauss(0, 40)) for _ in range(sr * 3)]
    voice = [int(4000 * math.sin(2 * math.pi * 220 * i / sr)) for i in range(sr)]
    out = _trim_silence(array("h", quiet + voice + quiet).tobytes())
    assert 1.0 <= len(out) / 2 / sr <= 1.8
    only_quiet = array("h", quiet).tobytes()
    assert _trim_silence(only_quiet) == only_quiet


# ── Varias frases, intervalo y señal de respuesta (0.186.21) ──


@pytest.mark.asyncio
async def test_phrases_in_order_with_the_interval_and_music_in_between(monkeypatch):
    session = _thinking_session("on")
    said: list[str] = []

    async def phrase_audio(text, speed=None):
        said.append(text)
        return b"\x00\x00" * 2400  # 0.1 s

    session._filler_audio = phrase_audio  # noqa: SLF001
    answer_started = asyncio.Event()

    async def answer_later():
        await asyncio.sleep(3.2)
        answer_started.set()

    asyncio.create_task(answer_later())
    await asyncio.wait_for(
        session._thinking_filler(  # noqa: SLF001
            "r1",
            "i1",
            answer_started,
            asyncio.Event(),
            mode="on",
            phrases=["Uno", "Dos", "Tres"],
            interval_s=1.0,
            sound="tone",
        ),
        timeout=6,
    )
    # ~1 s wait, «Uno», 1 s of tone, «Dos», 1 s of tone, «Tres» (just in time).
    assert said[:2] == ["Uno", "Dos"]
    assert said == ["Uno", "Dos", "Tres"][: len(said)]
    loop_chunks = [s for s in _filler_seconds(session) if s == 0.25]
    assert len(loop_chunks) >= 4  # music between the phrases


@pytest.mark.asyncio
async def test_phrases_without_sound_leave_silence_between_them():
    session = _thinking_session("on")
    said: list[str] = []

    async def phrase_audio(text, speed=None):
        said.append(text)
        return b"\x00\x00" * 2400

    session._filler_audio = phrase_audio  # noqa: SLF001
    answer_started = asyncio.Event()

    async def answer_later():
        await asyncio.sleep(2.0)
        answer_started.set()

    asyncio.create_task(answer_later())
    await asyncio.wait_for(
        session._thinking_filler(  # noqa: SLF001
            "r1",
            "i1",
            answer_started,
            asyncio.Event(),
            mode="on",
            phrases=["Uno", "Dos"],
            interval_s=0.6,
            sound="none",
        ),
        timeout=5,
    )
    assert said == ["Uno", "Dos"]
    assert all(abs(s - 0.1) < 0.01 for s in _filler_seconds(session))  # only the phrases


@pytest.mark.asyncio
async def test_answer_cue_marks_the_answer_only_after_waiting_sounds():
    session = _thinking_session("on")
    session.answer_cue = "chime"
    session._stream_llm = _slow_thinker  # noqa: SLF001
    await asyncio.wait_for(session._run_pipeline(), timeout=5)  # noqa: SLF001
    audio = [e for e in _sent(session) if e["type"] == "response.audio.delta"]
    kinds = [
        "filler" if e.get("filler") else "cue" if e.get("answer_cue") else "answer" for e in audio
    ]
    first_answer = kinds.index("answer")
    assert "filler" in kinds[:first_answer]
    assert kinds[first_answer - 1] == "cue"

    quick = _thinking_session("on")
    quick.answer_cue = "chime"

    async def fast(messages, **kwargs):
        yield {"type": "content", "text": "Hola."}
        yield {"type": "finish", "reason": "stop"}

    quick._stream_llm = fast  # noqa: SLF001
    await asyncio.wait_for(quick._run_pipeline(), timeout=5)  # noqa: SLF001
    assert not any(e.get("answer_cue") for e in _sent(quick))  # no waiting, no cue


def test_session_update_takes_phrases_interval_and_cue():
    session = _session()
    session._dialect_ga = False  # noqa: SLF001
    snap = session._session_snapshot_beta()  # noqa: SLF001
    assert snap["thinking_phrases"] and snap["answer_cue"] in ("chime", "none")
    from ocabra.core.realtime_session import _phrase_interval, _thinking_phrases

    assert _thinking_phrases("Hola") == ["Hola"]
    assert _thinking_phrases(["A", " ", "B"]) == ["A", "B"]
    assert _thinking_phrases("") == []
    assert _phrase_interval("3") == 3.0 and _phrase_interval(0) == 0.5


# ── Espera durante la carga del LLM y durante las herramientas (0.190.4) ─


@pytest.mark.asyncio
async def test_waiting_sounds_play_while_the_llm_loads():
    session = _thinking_session("on")
    session._llm_ready.clear()  # noqa: SLF001 - cold LLM

    async def loaded_later():
        await asyncio.sleep(1.6)
        session._llm_ready.set()  # noqa: SLF001

    async def answer(messages, **kwargs):
        yield {"type": "content", "text": "Hola."}
        yield {"type": "finish", "reason": "stop"}

    session._stream_llm = answer  # noqa: SLF001
    asyncio.create_task(loaded_later())
    await asyncio.wait_for(session._run_pipeline(), timeout=6)  # noqa: SLF001
    events = _sent(session)
    types = [e["type"] for e in events]
    assert types.index("response.created") < types.index("session.loading")
    audio = [e for e in events if e["type"] == "response.audio.delta"]
    kinds = [
        "filler" if e.get("filler") else "cue" if e.get("answer_cue") else "answer" for e in audio
    ]
    assert kinds[0] == "filler"  # the load was not silence
    assert kinds[kinds.index("answer") - 1] == "cue"


@pytest.mark.asyncio
async def test_music_plays_during_an_agent_tool_after_it_already_spoke():
    session = _thinking_session("on")
    session.thinking_sound = "tone"
    spoken = []

    async def synth(text, response_id, item_id, speed=None):
        spoken.append(text)
        await session._send_audio(b"\x01\x00" * 480, response_id, item_id)  # noqa: SLF001

    session._synthesize_and_send = synth  # noqa: SLF001

    async def agent(messages, **kwargs):
        yield {"type": "content", "text": "Voy a mirarlo. "}
        yield {"type": "tool_running"}
        await asyncio.sleep(2.0)  # a slow MCP tool
        yield {"type": "tool_done"}
        yield {"type": "content", "text": "Hay diez propuestas."}
        yield {"type": "finish", "reason": "stop"}

    session._stream_llm = agent  # noqa: SLF001
    await asyncio.wait_for(session._run_pipeline(), timeout=8)  # noqa: SLF001
    audio = [e for e in _sent(session) if e["type"] == "response.audio.delta"]
    kinds = [
        "filler" if e.get("filler") else "cue" if e.get("answer_cue") else "answer" for e in audio
    ]
    first_filler = kinds.index("filler")
    assert "answer" in kinds[:first_filler]  # it spoke first
    after = kinds[first_filler:]
    resumed = after.index("answer")
    assert after[resumed - 1] == "cue"  # cue before it speaks again
    assert spoken == ["Voy a mirarlo.", "Hay diez propuestas."]
    statuses = [
        (e["status"], e.get("source")) for e in _sent(session) if e["type"] == "response.thinking"
    ]
    assert ("started", "tool") in statuses
