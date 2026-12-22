"""
RealtimeSession — Core session manager for the OpenAI Realtime API WebSocket.

Coordinates the pipeline: audio buffer -> Whisper STT -> LLM streaming -> TTS -> audio out.
Emits protocol-compliant server events over the WebSocket connection.

Tool/function calling is supported (2026-10-30): ``session.update``/
``response.create`` accept ``tools``/``tool_choice``, streamed tool-call
deltas are surfaced as ``response.function_call_arguments.delta``/``.done``,
and a client closes the loop with ``conversation.item.create``
(``type: "function_call_output"``) + a follow-up ``response.create``.
``conversation.item.create``/``.truncate``/``.delete`` are also handled —
the former is also the only way to inject a text-only user message (no
audio) into a session.
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import io
import json
import math
import re
import time
import uuid
import wave
from array import array
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx
import structlog
from starlette.websockets import WebSocketDisconnect, WebSocketState

from ocabra.core.background_tasks import spawn
from ocabra.core.vad import SimpleVAD, VadEvent

if TYPE_CHECKING:
    from fastapi import WebSocket

    from ocabra.api._deps_auth import UserContext
    from ocabra.core.model_manager import ModelManager
    from ocabra.core.worker_pool import WorkerPool

from ocabra.core.realtime_audio import (
    PCM16,
    InputAudioDecoder,
    OutputAudioEncoder,
    bytes_per_second,
    ga_format,
    openai_vad_threshold_to_rms,
    parse_audio_format,
    split_wav,
)

logger = structlog.get_logger(__name__)

# GA Realtime API event names, sent instead of the beta ones once the client
# has spoken the GA dialect (``session.type`` or ``session.audio``).
_GA_EVENT_NAMES = {
    "response.audio.delta": "response.output_audio.delta",
    "response.audio.done": "response.output_audio.done",
    "response.audio_transcript.delta": "response.output_audio_transcript.delta",
    "response.audio_transcript.done": "response.output_audio_transcript.done",
    "response.text.delta": "response.output_text.delta",
    "response.text.done": "response.output_text.done",
}

# OpenAI voice names; a voice in this set is looked up in the TTS
# compatibility map (``openai_tts_voice_map``) to pick the oCabra voice.


def _thinking_mode(value: Any) -> str:
    """``thinking_audio``: "on" or "off" ("filler", from 0.186.16, is "on")."""
    text = str(value or "off").strip().lower()
    return "on" if text in ("on", "filler", "true", "1", "yes") else "off"


# In the TTS queue of a response: play the answer cue here (after waiting
# sounds during an agent's tools).
_CUE = object()


def _tts_speed(value: Any) -> float | None:
    """A voice speed (``speed``, OpenAI's 0.25-4.0; 1.0 = normal) or None."""
    try:
        speed = float(value)
    except (TypeError, ValueError):
        return None
    if speed <= 0:
        return None
    return min(4.0, max(0.25, speed))


def _thinking_phrases(value: Any) -> list[str]:
    """``thinking_phrases``: a list, or one phrase as a string ("" = none)."""
    items = value if isinstance(value, list) else [value]
    phrases = [str(p).strip()[:200] for p in items if p is not None and str(p).strip()]
    return phrases[:12]


def _phrase_interval(value: Any) -> float:
    try:
        return min(120.0, max(0.5, float(value)))
    except (TypeError, ValueError):
        return 8.0


def _answer_cue(value: Any) -> str:
    from ocabra.core.realtime_thinking_sounds import CUES

    text = str(value or "none").strip().lower()
    return text if text in CUES else "none"


def _min_wait(value: Any) -> float:
    """``thinking_min_wait_s``: waits expected to be shorter get no sounds."""
    try:
        return max(0.0, min(120.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


#: States that mean a long wait whatever the estimate said: the waiting
#: sounds start at once even inside ``thinking_min_wait_s``.
_LONG_STAGES = frozenset({"stt_loading", "queued", "loading"})


def _error_cue(value: Any) -> str:
    from ocabra.core.realtime_thinking_sounds import ERROR_CUES

    text = str(value or "none").strip().lower()
    return text if text in ERROR_CUES else "none"


def _status_phrases(value: Any) -> dict[str, str] | None:
    """``status_phrases``: false/None = off; true = the server's texts; an
    object = the server's texts with these on top ("" = no phrase there)."""
    from ocabra.config import settings
    from ocabra.core.realtime_thinking_sounds import STAGES

    if value is None or value is False:
        return None
    base = {k: str(v or "") for k, v in dict(settings.realtime_status_phrases or {}).items()}
    if isinstance(value, dict):
        allowed = (*STAGES, "error")
        base.update({k: str(v or "").strip() for k, v in value.items() if k in allowed})
    elif not value:
        return None
    return {k: v for k, v in base.items() if v}


@dataclass
class _EarlyResponse:
    """A response opened at commit, before transcribing (adaptive waiting
    sounds): its sound covers the STT. ``_run_pipeline`` continues it."""

    response_id: str
    item_id: str
    stage: _WaitStage
    answer_started: asyncio.Event
    thinking: asyncio.Event
    thinking_done: list[bool]
    filler_task: asyncio.Task[None]


class _WaitStage:
    """What a response is waiting on right now (``thinking_sound="adaptive"``
    turns it into music; ``response.stage`` tells the client).

    ``transcribing`` → ``stt_loading`` → ``queued`` → ``loading`` →
    ``prefill`` → ``reasoning`` / ``tool``; the first words end it.
    """

    def __init__(self, session: RealtimeSession, response_id: str) -> None:
        self._session = session
        self.response_id = response_id
        self.value: str | None = None

    def set(self, stage: str) -> None:
        if stage == self.value:
            return
        self.value = stage
        spawn(
            self._session._send_event("response.stage", response_id=self.response_id, stage=stage),
            name="realtime-stage-event",
        )

    def on_admission(self, event: str) -> None:
        """``current_admission_observer``: the LLM request waits for a slot."""
        self.set("queued" if event == "queued" else "prefill")


def _thinking_sound(value: Any) -> str:
    """``music``/``tone``/``adaptive``/``none``, ``shuffle`` (the music
    library in a shuffled order) or ``file:<name>`` (one library track)."""
    from ocabra.core.realtime_thinking_sounds import SOUNDS

    raw = str(value or "none").strip()
    if raw.lower().startswith("file:"):
        name = raw[5:].strip()
        return f"file:{name}" if name else "none"
    text = raw.lower()
    return text if text in (*SOUNDS, "shuffle") else "none"


_OPENAI_TTS_MODELS_FOR_VOICES = ("gpt-4o-mini-tts", "tts-1", "tts-1-hd")

# Sentence-splitting regex: split on period, exclamation, question mark, or newline
# followed by whitespace or end-of-string.
_SENTENCE_RE = re.compile(r"(?<=[.!?\n])\s+")

# Default audio parameters
_SAMPLE_RATE = 24000  # TTS output sample rate
_INPUT_SAMPLE_RATE = 16000  # Input audio sample rate (PCM16 from client)
# Transcription-only streaming: how often to re-transcribe the growing buffer for
# partial hypotheses, and the minimum audio before we bother.
_PARTIAL_INTERVAL_S = 0.6
_PARTIAL_MIN_BYTES = int(_INPUT_SAMPLE_RATE * 2 * 0.5)  # 0.5 s of PCM16
# Max consecutive partial-loop ticks where the audio buffer did not grow. When
# the WebSocket client dies without a clean close (half-closed TCP, no FIN),
# the main ``receive_text()`` blocks forever and the partial task keeps
# re-transcribing the exact same bytes once per interval, pegging the Whisper
# worker. 100 ticks × 0.6 s ≈ 60 s of silence are enough to call it dead and
# bail. Observed in production (2026-10-14): one session kept the whisper
# worker at 259 % CPU for ~2 h after the client died.
_PARTIAL_STAGNANT_MAX = 100
# Max seconds the main ``run()`` loop will block on ``receive_text()`` without
# any client message before probing/giving up. 300 s is comfortable for a
# human conversation; a healthy client sends audio chunks every ~20 ms.
_RECEIVE_IDLE_TIMEOUT_S = 300.0
# WebSocket close code sent when an administrator ends the session
# (``POST /ocabra/sessions/{id}/kill``). 4000-4999 is the application range.
_ADMIN_CLOSE_CODE = 4001
# Upper bound for each best-effort step of ``close()`` (error event, close
# frame) so a half-dead socket cannot hold the admin request.
_CLOSE_STEP_TIMEOUT_S = 2.0


class RealtimeSessionClosed(WebSocketDisconnect):
    """Raised out of ``RealtimeSession.run()`` when the server closed the
    session itself (admin kill). Subclasses ``WebSocketDisconnect`` so the
    endpoint treats it as an ordinary disconnect: same teardown, same stats."""


def _common_prefix(a: list[str], b: list[str]) -> list[str]:
    """Longest common leading run of two word lists (LocalAgreement-2 stable prefix)."""
    out: list[str] = []
    # strict=False a proposito: las dos listas tienen longitudes distintas por
    # definicion y queremos parar en la mas corta.
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        out.append(x)
    return out


# Cosine similarity above which two speaker embeddings are treated as the same
# person across segments (wespeaker/pyannote embeddings: same-speaker ~0.5-0.9,
# different ~0.0-0.3). Lower than the first cut to reduce spurious new speakers.
_SPEAKER_SIM_THRESHOLD = 0.50
# Exemplar embeddings kept per speaker; matching uses the best of the exemplars
# (more robust to intra-speaker variation than a drifting running-mean centroid).
_MAX_EXEMPLARS = 12
# Cross-session speaker registries (keyed by conversation_id) so a reconnecting
# Realtime session resumes the same speaker namespace. Pruned by TTL.
_REGISTRY_STORE: dict[str, dict[str, Any]] = {}
_REGISTRY_TTL_S = 2 * 3600.0


def _cosine(a: list[float], b: list[float]) -> float:
    # Dimensiones distintas = vectores incomparables (p.ej. un registro de
    # hablantes persistido por otro modelo de diarizacion). Antes zip truncaba
    # al mas corto y devolvia una similitud calculada sobre parte del vector,
    # que podia superar el umbral y fusionar dos hablantes distintos.
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


# Whisper hallucinates "YouTube subtitle" fillers over silence/low noise; the
# streaming path (short VAD-committed clips) is especially prone. Drop a segment
# when the model itself flags it as likely non-speech, or when its whole text is a
# known filler on a short/low-confidence segment.
_NO_SPEECH_DROP = 0.6
_HALLUCINATION_PHRASES = {
    "gracias",
    "muchas gracias",
    "gracias por ver el video",
    "gracias por ver",
    "adios",
    "hasta luego",
    "hasta la proxima",
    "nos vemos",
    "chau",
    "subtitulos realizados por la comunidad de amara org",
    "subtitulos por la comunidad de amara org",
    "subtitulado por la comunidad de amara org",
    "amara org",
    "thanks for watching",
    "thank you",
    "thank you for watching",
    "bye",
    "goodbye",
    "you",
    "the",
    "si",
    "no",
    "a",
    "fue",
    "eh",
    "ah",
    "mmm",
}


def _normalize_phrase(text: str) -> str:
    return re.sub(r"[^\w\sáéíóúñü]", "", text.lower(), flags=re.UNICODE).strip()


def _is_hallucinated_segment(seg: dict[str, Any]) -> bool:
    text = str(seg.get("text") or "").strip()
    norm = _normalize_phrase(text)
    if not norm:
        return True
    nsp = float(seg.get("no_speech_prob") or 0.0)
    dur = float(seg.get("end") or 0.0) - float(seg.get("start") or 0.0)
    # The model itself thinks this is (mostly) non-speech.
    if nsp >= _NO_SPEECH_DROP:
        return True
    # A known filler as the *entire* segment, on a short or low-confidence clip.
    if norm in _HALLUCINATION_PHRASES and (dur < 2.0 or nsp >= 0.25):
        return True
    # A single very short token on a short clip with some non-speech signal.
    if len(norm) <= 3 and dur < 1.0 and nsp >= 0.2:
        return True
    return False


def _prune_registry_store(now: float) -> None:
    stale = [k for k, v in _REGISTRY_STORE.items() if now - v.get("ts", 0.0) > _REGISTRY_TTL_S]
    for k in stale:
        _REGISTRY_STORE.pop(k, None)


_CHANNELS = 1
_SAMPLE_WIDTH = 2  # 16-bit


def _new_event_id() -> str:
    return f"evt_{uuid.uuid4().hex[:24]}"


def _new_item_id() -> str:
    return f"item_{uuid.uuid4().hex[:24]}"


def _new_response_id() -> str:
    return f"resp_{uuid.uuid4().hex[:24]}"


def _realtime_tools_to_chat_format(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Realtime-API-shaped tool defs to the chat/completions shape.

    The two OpenAI API surfaces disagree on tool shape: Realtime's
    ``session.update.tools`` entries are FLAT —
    ``{"type": "function", "name", "description", "parameters"}`` — while
    ``/v1/chat/completions`` (what the LLM backend actually receives, via
    ``to_backend_body``) expects them NESTED —
    ``{"type": "function", "function": {"name", "description", "parameters"}}``.
    Forwarding the flat shape straight through silently breaks tool-calling
    (confirmed live 2026-10-30: curling the backend directly with the nested
    shape worked — ``finish_reason: "tool_calls"`` with a correct call — the
    exact same request with the flat Realtime shape instead got back empty
    content, no tool call, because the backend's tools param didn't parse).
    Tolerant of a client sending the nested shape anyway (passes through).
    """
    converted = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if isinstance(tool.get("function"), dict):
            converted.append(tool)  # already chat-completions shaped
            continue
        converted.append(
            {
                "type": tool.get("type", "function"),
                "function": {
                    "name": tool.get("name"),
                    "description": tool.get("description", ""),
                    "parameters": tool.get("parameters", {}),
                },
            }
        )
    return converted


def _pcm16_to_wav(pcm_bytes: bytes, sample_rate: int = _INPUT_SAMPLE_RATE) -> bytes:
    """Wrap raw PCM16LE bytes in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(_CHANNELS)
        wf.setsampwidth(_SAMPLE_WIDTH)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences for incremental TTS."""
    parts = _SENTENCE_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


_CLAUSE_RE = re.compile(r"[,;:—–]\s")
# First audio of a response: speak a clause as soon as it has this many words
# (at a comma/semicolon/colon/dash), or this many words without one.
_FIRST_CLAUSE_MIN_WORDS = 2
_FIRST_CHUNK_MAX_WORDS = 10


def _first_clause(text: str) -> tuple[str, str] | None:
    """Split off an early first chunk for TTS, or ``None`` to keep waiting.

    The voice used to wait for the first full sentence (a period): a long
    opening sentence held the first audio 1-3 s. The first chunk now goes at
    the first clause break with at least ``_FIRST_CLAUSE_MIN_WORDS`` words, or
    after ``_FIRST_CHUNK_MAX_WORDS`` words at a word boundary. Only for the
    first chunk: later ones stay whole sentences, which sound more natural.
    """
    for match in _CLAUSE_RE.finditer(text):
        head = text[: match.start() + 1]
        if len(head.split()) >= _FIRST_CLAUSE_MIN_WORDS:
            return head.strip(), text[match.end() :]
    words = text.split(" ")
    # Only cut at a boundary already followed by more text (the last word may
    # still be growing).
    if len(words) > _FIRST_CHUNK_MAX_WORDS:
        head = " ".join(words[:_FIRST_CHUNK_MAX_WORDS])
        return head.strip(), " ".join(words[_FIRST_CHUNK_MAX_WORDS:])
    return None


_TRIM_FRAME_MS = 30
_TRIM_PAD_MS = 300
_TRIM_MIN_RMS = 300  # PCM16; below this a frame is silence whatever the noise floor


def _trim_silence(pcm: bytes, rate: int = 16000) -> bytes:
    """Drop leading and trailing silence before Whisper (PCM16 mono).

    Turns arrived with 8-14 s of audio for 2-6 words (2026-12-08): Whisper
    spent its time on silence and invented text on it. Frames louder than
    the noise floor (3x the 20th percentile of frame RMS, at least
    ``_TRIM_MIN_RMS``) mark the speech; ``_TRIM_PAD_MS`` is kept around it.
    Audio with no frame above the threshold is returned unchanged, so a
    quiet speaker is never cut to nothing here.
    """
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) // 2 * 2])
    frame = max(1, rate * _TRIM_FRAME_MS // 1000)
    if len(samples) < frame * 4:
        return pcm
    rms = []
    for start in range(0, len(samples) - frame + 1, frame):
        chunk = samples[start : start + frame]
        rms.append(math.sqrt(sum(x * x for x in chunk) / frame))
    floor = sorted(rms)[len(rms) // 5]
    threshold = max(_TRIM_MIN_RMS, floor * 3)
    loud = [i for i, value in enumerate(rms) if value >= threshold]
    if not loud:
        return pcm
    pad = max(1, _TRIM_PAD_MS // _TRIM_FRAME_MS)
    first = max(0, loud[0] - pad) * frame
    last = min(len(samples), (loud[-1] + 1 + pad) * frame)
    if first == 0 and last >= len(samples):
        return pcm
    return samples[first:last].tobytes()


def _message_word_count(messages: list[dict[str, Any]]) -> int:
    """Approximate text input tokens without inspecting embedded audio payloads."""
    total = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            total += len(content.split())
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += len(part["text"].split())
    return total


class RealtimeSession:
    """Manages a single Realtime API WebSocket session.

    Attributes:
        ws: The WebSocket connection.
        llm_model_id: Canonical model ID for the LLM.
        stt_model_id: Canonical model ID for STT (Whisper).
        tts_model_id: Canonical model ID for TTS.
        voice: TTS voice name.
        instructions: System instructions for the LLM.
        audio_buffer: Accumulated input audio (PCM16).
        conversation: Conversation history for LLM context.
        vad_enabled: Whether server-side VAD is active.
    """

    def __init__(
        self,
        ws: WebSocket,
        model_id: str,
        worker_pool: WorkerPool,
        model_manager: ModelManager,
        user: UserContext | None = None,
        transcription_only: bool = False,
        request_recorder: Callable[..., Awaitable[None]] | None = None,
        llm_worker_key: str | None = None,
        llm_load_overrides: dict | None = None,
        llm_preferred_gpu: int | None = None,
        llm_load_policy: str | None = None,
        profile_registry: Any | None = None,
        router_resolver: Any | None = None,
        agent_model: str | None = None,
        agent_stream: Callable[[list[dict[str, Any]], dict[str, Any]], AsyncIterator[bytes]]
        | None = None,
        agent_request_defaults: dict[str, Any] | None = None,
        duration_estimator: Any | None = None,
    ) -> None:
        from ocabra.config import settings

        self.ws = ws
        self.llm_model_id = model_id
        # The actual worker instance to load/call for the LLM role. Profiles
        # with multiple runtime presets (most llama_cpp/vllm/sglang chat
        # models) are served under a preset-derived key like
        # "llama_cpp/gemma4-26b::<hash>" — REST endpoints resolve this via
        # plan_profile_runtime() before loading. Without it, every realtime
        # session loaded the bare base_model_id as its own separate,
        # untracked worker instance, orphaned from whatever preset instance
        # REST traffic was already using — on a single GPU that doesn't fit
        # both, so each new session evicted the other and cold-started again.
        # Reproduced live 2026-10-29: 3 consecutive realtime sessions for the
        # same model each spawned a brand new llama-server process. Defaults
        # to the bare model_id for profiles without presets (unchanged
        # behaviour) or if runtime-plan resolution fails for any reason.
        self.llm_worker_key = llm_worker_key or model_id
        self._llm_load_overrides = llm_load_overrides
        self._llm_preferred_gpu = llm_preferred_gpu
        self._llm_load_policy = llm_load_policy
        # Transcription-only mode (OpenAI Realtime transcription session,
        # ?intent=transcription): audio -> VAD -> Whisper -> transcript events,
        # no LLM/TTS and no response generation. ``model`` is the STT model.
        self.transcription_only = transcription_only
        # Streaming partial-hypothesis state (transcription-only mode).
        self._partial_task: asyncio.Task[None] | None = None
        self._partial_item_id: str | None = None
        self._partial_prev_words: list[str] = []
        self._partial_emitted: list[str] = []
        # Cumulative committed audio seconds, to make segment timestamps absolute.
        self._audio_offset_s: float = 0.0
        # Optional STT language/prompt hints (input_audio_transcription.language).
        self._stt_language: str | None = None
        self._stt_prompt: str | None = None
        # Diarization on the final transcript (input_audio_transcription.diarize).
        self._stt_diarize: bool = False
        # Drop Whisper hallucinations over silence in streaming (default on).
        self._suppress_hallucinations: bool = True
        # Session-wide speaker registry for consistent diarization across segments:
        # each entry {id, centroid, count, exemplars}. Local pyannote labels
        # (SPEAKER_00…) are matched to a global "speaker_N" by cosine similarity.
        self._speaker_registry: list[dict[str, Any]] = []
        # Cap on distinct speakers (session.update input_audio_transcription.
        # num_speakers). At the cap we never mint a new speaker — the strongest
        # guard against id drift in long sessions.
        self._max_speakers: int = 0
        # Optional id to persist/resume the speaker namespace across reconnections.
        self._conversation_id: str | None = None
        # Last assigned global speaker, used for short/embedding-less segments.
        self._last_speaker: str | None = None
        # Apply server-configured defaults for STT/TTS models. These may name a
        # router profile (e.g. "recomendado-stt") rather than a loadable model —
        # resolved once in ``_resolve_stt_tts_defaults()`` at the top of ``run()``
        # (not here: that resolution is async and ``__init__`` can't await it).
        self._profile_registry = profile_registry
        self._router_resolver = router_resolver
        # ``model=agent/<slug>``: the LLM turn runs the agent's tool loop
        # (``AgentExecutor.run_stream``) instead of a bare chat call. The
        # session still loads/holds the agent's base model (``model_id``);
        # ``agent_model`` is the name the client asked for.
        self.agent_model = agent_model
        self._agent_stream = agent_stream
        self.stt_model_id: str | None = (
            model_id if transcription_only else (settings.realtime_default_stt_model or None)
        )
        self.tts_model_id: str | None = (
            None if transcription_only else (settings.realtime_default_tts_model or None)
        )
        self.voice = "alloy"
        self.instructions = ""
        self.audio_buffer = bytearray()
        # Conversation entries may contain either plain text ``content`` or a
        # list of OpenAI-style content parts (e.g. ``input_audio``) when the
        # LLM supports native audio input.
        self.conversation: list[dict[str, Any]] = []
        self.vad_enabled = True
        self.modalities: list[str] = ["text", "audio"]
        self.input_audio_format = "pcm16"
        self.output_audio_format = "pcm16"
        # Client audio rates (2026-11-16). Input is decoded/resampled at
        # append time to the internal 16 kHz buffer; TTS audio is encoded to
        # the output format/rate. Beta pcm16 keeps oCabra's documented
        # 16 kHz input; the GA dialect defaults to 24 kHz (see realtime_audio).
        self.input_audio_rate = _INPUT_SAMPLE_RATE
        self.output_audio_rate = _SAMPLE_RATE
        self._input_decoder = InputAudioDecoder(PCM16, _INPUT_SAMPLE_RATE)
        # True once the client used the GA dialect: events and session
        # snapshots then use GA names/shapes.
        self._dialect_ga = False
        # server_vad options: answer automatically when speech stops, and cut
        # the current answer off when the user starts talking (barge-in).
        self._create_response = True
        self._interrupt_response = True
        self._stt_language_explicit = False

        # Generation params (2026-10-30) — session.update/response.create can
        # set these; previously the LLM call was a bare {model, messages,
        # stream} body that silently dropped every one of them. ``tools``
        # follows the standard OpenAI Realtime shape
        # ([{"type": "function", "name", "description", "parameters"}]);
        # empty list = no tool use, matching "tools" being omitted entirely
        # in a plain chat/completions request.
        self.tools: list[dict[str, Any]] = []
        self.tool_choice: str | dict[str, Any] = "auto"
        self.temperature: float | None = None
        self.max_response_output_tokens: int | None = None
        # oCabra extensions (not in the OpenAI Realtime spec, same pattern as
        # ``tts_model``/``input_audio_routing`` already are) — reasoning_budget
        # defaults ON (not None) specifically because an uncapped thinking
        # model is the single biggest latency lever in voice mode: the
        # documented 2026-10-29 truncation incident was caused by exactly
        # this (llama-server's reasoning has no limit, -1, unless told
        # otherwise) and a 2026-10-29 test on this same stack showed capping
        # it at 200 tokens cut a qwen3.8:27b turn from "several minutes" to
        # 29s. A client can still opt out by sending reasoning_budget: null
        # explicitly in session.update.
        # Voice waits while the model thinks: low unless the client says
        # otherwise (realtime_default_reasoning_effort, "" = model default).
        self.reasoning_effort: str | None = settings.realtime_default_reasoning_effort or None
        self.reasoning_budget: int | None = settings.realtime_default_reasoning_budget or None
        # An agent with its own level (request_defaults.reasoning_effort)
        # thinks at it in voice too, unless the client sets one; until 0.192
        # the realtime ``low`` always won over the agent's setting.
        agent_effort = (agent_request_defaults or {}).get("reasoning_effort")
        if agent_effort:
            self.reasoning_effort = str(agent_effort)
            self.reasoning_budget = (agent_request_defaults or {}).get("reasoning_budget")
        # «Babble» while the LLM thinks (oCabra extension, session.update
        # ``thinking_audio``): "filler" or "off".
        self.thinking_audio: str = _thinking_mode(settings.realtime_default_thinking_audio)
        self.thinking_phrases: list[str] = _thinking_phrases(settings.realtime_thinking_phrases)
        self.thinking_phrase_interval_s: float = _phrase_interval(
            settings.realtime_thinking_phrase_interval_s
        )
        self.thinking_sound: str = _thinking_sound(settings.realtime_thinking_sound)
        self.answer_cue: str = _answer_cue(settings.realtime_answer_cue)
        self.error_cue: str = _error_cue(settings.realtime_error_cue)
        # No waiting sounds when the answer is expected within this many
        # seconds (duration estimator); 0 = always (thinking_min_wait_s).
        self.thinking_min_wait_s: float = _min_wait(settings.realtime_thinking_min_wait_s)
        # Music under a waiting phrase: dB it drops (None = it pauses, as
        # before 0.202), and the phrases' own level against the answer.
        from ocabra.core.realtime_waiting_mix import parse_duck, parse_gain_db

        self.thinking_duck_db: float | None = parse_duck(settings.realtime_thinking_duck_db)
        self.thinking_phrase_gain_db: float = parse_gain_db(
            settings.realtime_thinking_phrase_gain_db
        )
        # ``thinking_sound="shuffle"``: tracks left in this session's order.
        self._shuffle_bag: list[str] = []
        self._shuffle_last: str | None = None
        self._duration_estimator = duration_estimator
        self.status_phrases: dict[str, str] | None = _status_phrases(
            bool(settings.realtime_status_phrases_enabled)
        )
        # Stage of the turn being transcribed before its response exists
        # (adaptive waiting sounds open the response at commit).
        self._turn_stage: _WaitStage | None = None
        self._early_response: _EarlyResponse | None = None
        # (status, message) of the last failed LLM request of the turn.
        self._last_llm_error: tuple[int, str] | None = None
        # Reuse cached audio of sentences already said and keep the short
        # ones (oCabra extension ``tts_cache``; core/tts_cache.py).
        self.tts_cache: bool = bool(settings.realtime_default_tts_cache)
        # Voice speed the client asked for (``speed``; None = the TTS
        # profile's ``request_defaults.speed``, else realtime_default_tts_speed).
        self.speed: float | None = None
        self._profile_speed: dict[str, float | None] = {}
        # Slot of the LLM's fair-share gate kept for the next answer
        # (core/request_priority, realtime_slot_reservation).
        self._slot_reservation: Any = None
        self._slot_reservation_timer: asyncio.Task | None = None
        self._tts_cache_max_words = int(settings.realtime_tts_cache_max_words)
        # Synthesized filler phrases, keyed by what changes their sound.
        self._filler_cache: dict[tuple, bytes] = {}
        # One sender of response audio at a time: a filler and the first
        # sentence of the answer must not interleave their chunks.
        self._audio_lock = asyncio.Lock()
        self._filler_played_for: str | None = None
        self._tool_filler_tasks: list[asyncio.Task[None]] = []

        self._worker_pool = worker_pool
        self._model_manager = model_manager
        self._user = user
        self._request_recorder = request_recorder
        self._vad = SimpleVAD()
        self._session_id = f"sess_{uuid.uuid4().hex[:24]}"
        # Bloque 20 — SessionRegistry. Injected lazily so this module doesn't
        # add a hard dependency on the registry for callers that don't need
        # it (tests, in-process embedding); ``ocabra.api.openai.realtime``
        # sets it right after construction.
        self._session_registry: Any | None = None
        self._cancel_event = asyncio.Event()
        # Set by ``close()`` once the socket has been shut; the receive loop
        # races it against the next client message so ``run()`` returns at
        # once instead of waiting for a client that may never answer.
        self._closed_event = asyncio.Event()
        self._close_reason: str | None = None
        self._response_task: asyncio.Task[None] | None = None
        self._background_load_task: asyncio.Task[None] | None = None
        self._llm_ready = asyncio.Event()
        self._tts_ready = asyncio.Event()
        # Set once the STT model is loaded (transcription-only mode loads it in the
        # background so live audio can be buffered from the first byte).
        self._stt_ready = asyncio.Event()
        # A load of that role ended in failure: a turn waiting for it stops
        # waiting (and retries once) instead of sitting out the whole timeout.
        self._llm_failed = asyncio.Event()
        self._tts_failed = asyncio.Event()
        # Last ``session.model_status`` sent per role (stt/llm/tts).
        self._model_status: dict[str, dict[str, Any]] = {}
        self._tts_retried_for: str | None = None
        # A background STT load is running: a commit waits for ``_stt_ready``.
        self._stt_loading = False
        # Cached capability flag — populated lazily on first turn from the
        # selected LLM's ``ModelState.capabilities.audio_input``.
        # ``None`` = not resolved yet; ``True``/``False`` = decision known.
        self._native_audio_input: bool | None = None
        # Explicit client override via ``session.update.input_audio_routing``:
        # one of ``"auto"`` (default), ``"native"`` (force native), ``"stt"``
        # (force Whisper path even if the LLM advertises audio_input).
        self._input_audio_routing: str = "auto"
        # When native-audio mode is active, also run Whisper in parallel just
        # to surface a user transcript via ``conversation.item.input_audio_
        # transcription.completed`` (OpenAI Realtime standard). Off-by-default
        # would force the UI to render "<audio>" placeholders — on by default
        # is the friendlier UX. Toggle via ``session.update.transcribe_user_audio``.
        self._transcribe_user_audio: bool = True
        # Cached capability flag for symmetric output bypass — populated lazily
        # from ``audio_output``. Currently no model in the registry declares
        # this true, but the hook is in place for Qwen2.5-Omni / GPT-4o-realtime
        # style models that emit audio directly without a separate TTS step.
        self._native_audio_output: bool | None = None

    def set_session_registry(self, registry: Any) -> None:
        """Late-bind the SessionRegistry so evict/router know this session's
        workers are held. Called by the WebSocket entrypoint before ``run``.
        """
        self._session_registry = registry

    async def _register_workers(self, *, only_llm: bool = False) -> None:
        """Notify the SessionRegistry which workers this session pins.

        Best-effort — a failure here must never break the WebSocket. The
        workers list depends on the routing decisions made during ``run``
        so we call this once STT/LLM/TTS ids are known.

        ``only_llm``: the early registration at the start of ``run``, before
        the STT is chosen and loaded. Without it the STT's cold load could
        evict this very session's LLM to make room (2026-12-08, Glados-box3:
        whisper-latam evicted ornith-1.5:35b, which then could not come back
        next to the whisper the session was holding: 409 insufficient_vram).
        """
        if self._session_registry is None:
            return
        workers: list[str] = []
        roles = (
            (self.llm_worker_key,)
            if only_llm
            else (self.stt_model_id, self.llm_worker_key, self.tts_model_id)
        )
        for worker_id in roles:
            if worker_id and worker_id not in workers:
                workers.append(worker_id)
        if not workers:
            return
        try:
            user_id = None
            api_key_name = None
            if self._user is not None and not self._user.is_anonymous:
                user_id = self._user.user_id
                api_key_name = getattr(self._user, "api_key_name", None)
            await self._session_registry.register(
                self._session_id,
                workers_held=workers,
                user_id=user_id,
                api_key_name=api_key_name,
                closer=self.close,
            )
        except Exception as exc:  # noqa: BLE001 — must not break Realtime
            logger.warning(
                "session_registry_register_failed",
                session_id=self._session_id,
                error=str(exc),
            )

    async def close(self, reason: str = "admin_kill") -> None:
        """End the session from the server side (admin kill). Idempotent.

        Same teardown a client disconnect gets: cancel the in-flight response
        and the partial-transcription loop, tell the client why, close the
        WebSocket and wake the receive loop so ``run()`` raises
        ``RealtimeSessionClosed``. Its ``finally`` unregisters the workers and
        the endpoint's ``finally`` cancels any background model load, exactly
        as when the client hangs up.
        """
        if self._close_reason is not None:
            return
        self._close_reason = reason
        logger.info("realtime_session_closing", session_id=self._session_id, reason=reason)
        try:
            await self._cancel_current_response()
            await self._stop_partial()
            if self.ws.client_state == WebSocketState.CONNECTED:
                with suppress(Exception):
                    await asyncio.wait_for(
                        self._send_event(
                            "error",
                            error={
                                "type": "server_error",
                                "code": "session_closed",
                                "message": "The session was closed by an administrator.",
                            },
                        ),
                        timeout=_CLOSE_STEP_TIMEOUT_S,
                    )
                with suppress(Exception):
                    await asyncio.wait_for(
                        self.ws.close(code=_ADMIN_CLOSE_CODE, reason="session closed"),
                        timeout=_CLOSE_STEP_TIMEOUT_S,
                    )
        finally:
            self._closed_event.set()

    async def _receive_client_text(self) -> str:
        """Next client message, or raise when the session ends without one.

        Raises ``RealtimeSessionClosed`` once ``close()`` ran and
        ``RuntimeError("WebSocket idle timeout")`` after
        ``_RECEIVE_IDLE_TIMEOUT_S`` without messages — a half-closed TCP leaves
        ``receive_text()`` blocked forever, and the caller's ``finally`` must
        still release the workers.
        """
        if self._closed_event.is_set():
            raise RealtimeSessionClosed(code=_ADMIN_CLOSE_CODE, reason=self._close_reason)
        receive = asyncio.ensure_future(self.ws.receive_text())
        closed = asyncio.ensure_future(self._closed_event.wait())
        try:
            done, _ = await asyncio.wait(
                {receive, closed},
                timeout=_RECEIVE_IDLE_TIMEOUT_S,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for task in (receive, closed):
                if not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await task
        if receive in done and not self._closed_event.is_set():
            return receive.result()
        if self._closed_event.is_set():
            raise RealtimeSessionClosed(code=_ADMIN_CLOSE_CODE, reason=self._close_reason)
        logger.info(
            "realtime_session_idle_timeout",
            session_id=self._session_id,
            timeout_s=_RECEIVE_IDLE_TIMEOUT_S,
        )
        raise RuntimeError("WebSocket idle timeout")

    async def _heartbeat_session(self) -> None:
        """Refresh the session's last_activity in the registry. Called from
        the dispatch loop on every meaningful event."""
        if self._session_registry is None:
            return
        try:
            await self._session_registry.heartbeat(self._session_id)
        except Exception:  # noqa: BLE001
            pass

    def _gate_args(self, state: Any) -> dict[str, Any]:
        """``forward_stream`` arguments that put a turn through the LLM's
        fair-share gate ({} = straight to the worker, as before 0.193)."""
        if self._user is None:
            return {}
        try:
            from ocabra.core.inference.admission import fairness_slots, fairness_user_key

            return {
                "user_key": fairness_user_key(self._user),
                "slots": fairness_slots(state),
                "reuse_gate": True,
            }
        except Exception as exc:  # noqa: BLE001 - never block a turn on bookkeeping
            logger.info("realtime_gate_args_failed", error=str(exc)[:200])
            return {}

    def _slot_reservation_mode(self) -> str:
        from ocabra.config import settings
        from ocabra.core.request_priority import RESERVATION_MODES

        mode = str(settings.realtime_slot_reservation or "off").strip().lower()
        if mode not in RESERVATION_MODES or not settings.realtime_priority_enabled:
            return "off"
        return mode

    async def _reserve_slot(self, reason: str) -> None:
        """Keep a slot of the LLM's gate for the next answer, per
        ``realtime_slot_reservation``: ``turn`` (called when the person starts
        speaking) or ``connected`` (when the LLM is ready and after each
        answer). The gate cannot interrupt a running generation: without
        this a voice turn waited for a long answer of another user to end.
        Never blocks: the reservation queues in the background."""
        mode = self._slot_reservation_mode()
        if mode == "off" or self.transcription_only or self._user is None:
            return
        if (mode == "turn") != (reason == "speech"):
            return  # turn: only when the person speaks; connected: ready/answered
        if not self.llm_worker_key or not self._llm_ready.is_set():
            return
        current = self._slot_reservation
        if current is not None and not current.consumed and not current.released:
            return
        try:
            from ocabra.core.inference.admission import fairness_slots, fairness_user_key

            state = await self._model_manager.get_state(self.llm_worker_key)
            if state is None:
                return
            slots = fairness_slots(state)
            if mode == "connected" and slots < 2:
                return  # holding the only slot would block everyone else
            self._slot_reservation = await self._worker_pool.reserve_slot(
                self.llm_worker_key, fairness_user_key(self._user), slots
            )
        except Exception as exc:  # noqa: BLE001 - priority must never break a turn
            logger.info("realtime_slot_reserve_failed", error=str(exc)[:200])
            return
        if mode == "turn":
            from ocabra.config import settings

            reservation = self._slot_reservation
            max_s = float(settings.realtime_turn_reservation_max_s)

            async def expire() -> None:
                await asyncio.sleep(max_s)
                if self._slot_reservation is reservation:
                    await self._release_slot()

            if self._slot_reservation_timer is not None:
                self._slot_reservation_timer.cancel()
            self._slot_reservation_timer = asyncio.create_task(
                expire(), name="realtime-slot-reservation-expiry"
            )

    async def _release_slot(self) -> None:
        if self._slot_reservation_timer is not None:
            self._slot_reservation_timer.cancel()
            self._slot_reservation_timer = None
        reservation, self._slot_reservation = self._slot_reservation, None
        if reservation is not None:
            with suppress(Exception):
                await reservation.release()

    async def _unregister_workers(self, *, reason: str = "closed") -> None:
        await self._release_slot()
        if self._session_registry is None:
            return
        try:
            await self._session_registry.unregister(self._session_id, reason=reason)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "session_registry_unregister_failed",
                session_id=self._session_id,
                error=str(exc),
            )

    async def _record_request(
        self,
        *,
        model_id: str,
        request_kind: str,
        started_at: datetime,
        started_monotonic: float,
        status_code: int,
        error_message: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        work_size_meta: dict | None = None,
        reasoning_tokens: int | None = None,
    ) -> None:
        """Record a Realtime backend operation without disrupting the session.

        ``work_size_meta``: the work done, in the unit of the operation
        (``audio_seconds`` heard or spoken, ``text_chars`` spoken), so the
        statistics can show a speed for it like for any other request.
        """
        if self._request_recorder is None:
            return
        try:
            await self._request_recorder(
                session_id=self._session_id,
                model_id=model_id,
                started_at=started_at,
                duration_ms=(time.monotonic() - started_monotonic) * 1000,
                request_kind=request_kind,
                status_code=status_code,
                error_message=error_message,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                work_size_meta=work_size_meta,
                **({"reasoning_tokens": reasoning_tokens} if reasoning_tokens is not None else {}),
            )
        except Exception as exc:  # noqa: BLE001 - stats must not break Realtime
            logger.warning(
                "realtime_stats_record_failed",
                session_id=self._session_id,
                model_id=model_id,
                request_kind=request_kind,
                error=str(exc),
            )

    async def _resolve_stt_tts_defaults(self) -> None:
        """Resolve the configured STT/TTS defaults to concrete, loadable model ids.

        ``settings.realtime_default_stt_model``/``realtime_default_tts_model`` may
        name a router profile (no ``base_model_id`` of its own) instead of a plain
        model id — mirrors how the LLM target is resolved once at connect via
        ``resolve_realtime_model_id()`` in ``ocabra.api.openai.realtime``: a known
        profile resolves to its base model, a router profile is resolved through
        the ``RouterResolver``, and anything else (a literal model/backend id, or
        an unknown string) passes through unchanged. Runs once here, not per-turn
        — same scope as the LLM path, which doesn't re-pick mid-session either.

        No-op when no ``profile_registry`` was injected (e.g. direct construction
        in tests) or when a default isn't configured, preserving prior behaviour.
        """
        if self._profile_registry is None:
            return
        from ocabra.api.openai.realtime import resolve_realtime_model_id

        if self.stt_model_id:
            self._stt_requested = self.stt_model_id
            resolved = await resolve_realtime_model_id(
                self.stt_model_id,
                profile_registry=self._profile_registry,
                model_manager=self._model_manager,
                router_resolver=self._router_resolver,
                exclude_session_id=self._session_id,
            )
            if resolved is not None:
                self.stt_model_id = resolved
        if self.tts_model_id:
            resolved = await resolve_realtime_model_id(
                self.tts_model_id,
                profile_registry=self._profile_registry,
                model_manager=self._model_manager,
                router_resolver=self._router_resolver,
                exclude_session_id=self._session_id,
            )
            if resolved is not None:
                self.tts_model_id = resolved

    async def _resolve_model_id_or_keep(self, raw: str) -> str:
        """Resolve a client-supplied model id the same way the connect-time
        defaults are resolved (``_resolve_stt_tts_defaults``) — a router
        profile id passes through ``RouterResolver``, a plain profile id
        resolves to its base model, anything else (or no profile_registry
        injected) passes through unchanged.

        Needed because ``session.update`` (``_handle_session_update``)
        assigns ``stt_model_id``/``tts_model_id`` directly from whatever the
        client sends — and the Playground resends the configured default on
        every ``ws.onopen``, which, before this fix, clobbered the already
        -resolved router target back to the raw unresolvable router profile
        id. Found live 2026-10-30: selecting a router as the Realtime
        STT/TTS default appeared to work (it resolved once in ``run()``) but
        every session actually tried to load a worker keyed by the router's
        profile id, which has no ``base_model_id``/backend and can't load.

        ``exclude_session_id`` passed down to the router pick matters MORE
        here than in ``_resolve_stt_tts_defaults`` — by the time
        ``session.update`` arrives, ``_register_workers()`` has already run,
        so this session now holds its own STT/TTS worker reservation. Without
        excluding it, the router's "prefer already loaded" scan vetoes the
        very model this session just warmed (sees it as "held by an active
        session" — itself) and falls through to picking a DIFFERENT,
        genuinely cold target instead. Reproduced live 2026-10-30: a router
        STT selection flashed a ~1s "loading" card on every session open —
        this self-veto, not a real reload — and, as a bonus, pointed
        ``self.stt_model_id`` at a different model than what Phase 1 already
        loaded, wasting that warm worker and keying a second one.
        """
        if self._profile_registry is None or not raw:
            return raw
        from ocabra.api.openai.realtime import resolve_realtime_model_id

        resolved = await resolve_realtime_model_id(
            raw,
            profile_registry=self._profile_registry,
            model_manager=self._model_manager,
            router_resolver=self._router_resolver,
            exclude_session_id=self._session_id,
        )
        return resolved if resolved is not None else raw

    # ── Public entry point ──────────────────────────────────────────────

    async def run(self) -> None:
        """Main session loop: receive client events and dispatch them.

        Cold-start strategy depends on the routing decision for the
        selected LLM:

        Classic (Whisper -> text -> LLM): STT is on the critical path, so
        Phase 1 blocks until Whisper is loaded.

        Native-audio LLM: Whisper is no longer critical — the LLM ingests
        audio directly. STT moves to Phase 3 (background) when
        ``transcribe_user_audio`` is true (so the parallel transcript is
        still available eventually), or is skipped entirely when it's
        false. The session is usable from the first byte.
        """
        # Transcription-only: only STT matters — load it, then serve. No LLM/TTS.
        if self.transcription_only:
            self._llm_ready.set()
            self._tts_ready.set()
            # Serve the session immediately so a LIVE source can start streaming
            # from the first byte; load STT in the background and buffer incoming
            # audio meanwhile. Commits/partials wait for ``_stt_ready`` so nothing
            # captured during the cold start is lost.
            await self._send_session_created()
            # Bloque 20 — register the worker (STT-only in this mode) so
            # the scheduler doesn't evict it mid-transcription.
            await self._register_workers()
            if self.stt_model_id:
                self._background_load_task = asyncio.create_task(
                    self._load_stt_then_ready(), name="realtime-transcription-stt-load"
                )
            else:
                self._stt_ready.set()
            try:
                while True:
                    # Idle timeout / admin close — see _receive_client_text:
                    # both end the loop so the outer finally clean-up runs.
                    raw = await self._receive_client_text()
                    try:
                        message = json.loads(raw)
                    except json.JSONDecodeError:
                        await self._send_error("Invalid JSON", "invalid_json")
                        continue
                    await self._heartbeat_session()
                    await self._dispatch(message.get("type", ""), message)
            except Exception:
                raise
            finally:
                await self._unregister_workers()
            return

        # Hold the LLM first: choosing and loading the STT/TTS below must not
        # evict the model this session is about to talk to.
        await self._register_workers(only_llm=True)

        # Resolve the configured STT/TTS defaults (profile id, router profile
        # id, or literal model id) before anything below reads them.
        await self._resolve_stt_tts_defaults()

        # Mark models that are already loaded as ready
        if self._worker_pool.get_worker(self.llm_worker_key):
            self._llm_ready.set()
        if not self.tts_model_id or self._worker_pool.get_worker(self.tts_model_id):
            self._tts_ready.set()

        # Phase 0: resolve routing so the cold-start strategy knows whether
        # STT belongs on the critical path or in the background.
        will_use_native = await self._should_use_native_audio()
        stt_needed = bool(self.stt_model_id) and (
            (not will_use_native) or self._transcribe_user_audio
        )

        # Phase 1 (until 0.186.13 the STT cold load ran here, before
        # session.created and before the socket was read: audio sent
        # meanwhile sat unread and the client got nothing for ~25 s). Now
        # the session answers at once and every model loads in the
        # background; appends are buffered and run through the VAD, and a
        # commit waits for the STT (``_stt_ready``).
        if not stt_needed:
            self._stt_ready.set()

        # Phase 2: Session is usable — send created, client can start talking
        await self._send_session_created()
        for role, model_id, ready in (
            ("llm", self.llm_model_id, self._llm_ready.is_set()),
            ("tts", self.tts_model_id, self._tts_ready.is_set()),
        ):
            if ready:
                await self._set_model_status(role, model_id, "ready")

        # Bloque 20 — with the routing decisions frozen (Phase 0) we know
        # which workers this session actually holds. Register them BEFORE
        # yielding to the client loop so the scheduler can't evict them
        # between now and the first heartbeat.
        await self._register_workers()

        # Phase 3: Load LLM + TTS + STT in background
        stt_bg = stt_needed
        if stt_bg and self.stt_model_id:
            # Before the first message is read, so a commit right away waits.
            self._stt_loading = True
        need_bg = not self._llm_ready.is_set() or not self._tts_ready.is_set() or stt_bg
        if need_bg:
            self._background_load_task = asyncio.create_task(
                self._load_remaining_models(include_stt=stt_bg),
                name="realtime-bg-load",
            )
        # First synthesis/transcription of a session ran 2-3.6 s against
        # ~0.5 s afterwards: warm both up now, before the first turn needs them.
        spawn(self._warm_up(stt_needed=stt_needed), name="realtime-warm-up")

        try:
            while True:
                # Idle timeout / admin close — see _receive_client_text.
                raw = await self._receive_client_text()
                try:
                    message = json.loads(raw)
                except json.JSONDecodeError:
                    await self._send_error("Invalid JSON", "invalid_json")
                    continue

                event_type = message.get("type", "")
                await self._heartbeat_session()
                await self._dispatch(event_type, message)
        except Exception:
            # WebSocketDisconnect or other connection errors — handled by caller
            raise
        finally:
            await self._unregister_workers()

    async def _set_model_status(
        self, role: str, model_id: str | None, status: str, error: str | None = None
    ) -> None:
        """Tell the client how each model of the session is doing.

        ``session.model_status`` (oCabra extension): ``loading`` / ``ready`` /
        ``failed`` per role (``stt``, ``llm``, ``tts``), sent on every change.
        Clients that do not know it ignore it, like ``session.loading``.
        """
        if not model_id:
            return
        current = {"model": model_id, "status": status}
        previous = self._model_status.get(role)
        if previous == {**current, **({"error": error} if error else {})}:
            return
        if error:
            current["error"] = error
        self._model_status[role] = current
        await self._send_event("session.model_status", role=role, **current)

    @staticmethod
    async def _wait_first(ready: asyncio.Event, failed: asyncio.Event, max_s: float) -> None:
        """Wait until ``ready`` or ``failed`` is set, at most ``max_s`` seconds."""
        waiters = [asyncio.ensure_future(ready.wait()), asyncio.ensure_future(failed.wait())]
        try:
            await asyncio.wait(waiters, timeout=max_s, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waiters:
                waiter.cancel()

    async def _load_llm_role(self) -> bool:
        """Load the session's LLM, setting ``_llm_ready`` or ``_llm_failed``."""
        ok = await self._load_model_with_progress(
            "llm",
            self.llm_model_id,
            worker_key=self.llm_worker_key,
            load_overrides=self._llm_load_overrides,
            preferred_gpu=self._llm_preferred_gpu,
            load_policy=self._llm_load_policy,
        )
        if ok:
            self._llm_failed.clear()
            self._llm_ready.set()
            await self._reserve_slot("ready")
        else:
            self._llm_failed.set()
        return ok

    async def _load_tts_role(self) -> bool:
        """Load the session's TTS, setting ``_tts_ready`` or ``_tts_failed``."""
        if not self.tts_model_id:
            self._tts_ready.set()
            return True
        ok = await self._load_model_with_progress("tts", self.tts_model_id)
        if ok:
            self._tts_failed.clear()
            self._tts_ready.set()
            # A new voice (session.update voice/tts_model): its waiting sounds.
            spawn(self._prepare_waiting_sounds(), name="realtime-waiting-sounds")
        else:
            self._tts_failed.set()
        return ok

    async def _load_model_with_progress(
        self,
        role: str,
        model_id: str | None,
        *,
        worker_key: str | None = None,
        load_overrides: dict | None = None,
        preferred_gpu: int | None = None,
        load_policy: str | None = None,
        report: bool = True,
    ) -> bool:
        """Load a single model, sending progress events. Returns True if ready.

        ``report=False``: a failure is not sent to the client (the caller
        has another model to try).

        Safe to call concurrently for the same model — model_manager.load()
        holds a per-model lock so the second caller waits for the first.

        ``worker_key`` lets a role resolve to a preset-derived worker instead
        of the bare ``model_id`` (see ``ensure_worker_loaded`` and the
        ``llm_worker_key`` docstring on ``__init__``) — today only the LLM
        role uses this; STT/TTS backends have no runtime-preset system to go
        through, so they default to ``worker_key == model_id``.
        """
        if not model_id:
            return False
        key = worker_key or model_id
        if self._worker_pool.get_worker(key):
            await self._set_model_status(role, model_id, "ready")
            return True
        try:
            state = await self._model_manager.get_state(key)
            if not state and key == model_id:
                await self._set_model_status(role, model_id, "failed", "not configured")
                await self._send_error(
                    f"Model '{model_id}' ({role}) not configured", "model_not_found"
                )
                return False
            if state and state.status.value == "loaded":
                await self._set_model_status(role, model_id, "ready")
                return True
            await self._set_model_status(role, model_id, "loading")

            logger.info("realtime_cold_start_loading", model_id=key, role=role)
            await self._send_event(
                "session.loading",
                model=model_id,
                role=role,
                message=f"Loading {role}: {(state.display_name if state else None) or model_id}",
            )
            if key != model_id:
                from ocabra.core.inference.loading import ensure_worker_loaded

                await ensure_worker_loaded(
                    self._model_manager,
                    model_id,
                    key,
                    load_overrides,
                    preferred_gpu=preferred_gpu,
                    load_policy=load_policy,
                )
            else:
                await self._model_manager.load(key)
            logger.info("realtime_cold_start_loaded", model_id=key, role=role)
            await self._set_model_status(role, model_id, "ready")
            return True
        except Exception as exc:
            logger.warning("realtime_auto_load_failed", model_id=key, role=role, error=str(exc))
            await self._set_model_status(role, model_id, "failed", str(exc)[:300])
            if report:
                await self._send_error(
                    f"Failed to load {role} model '{model_id}': {exc}", "model_load_error"
                )
            return False

    async def _load_stt(self) -> bool:
        """Load the session's STT; when it was picked by a router and does not
        load (no room next to what this session holds), try the router's next
        target — the CPU whisper.cpp in ``recomendado-stt`` — before giving up.
        """
        requested = getattr(self, "_stt_requested", None)
        router = None
        if requested and requested != self.stt_model_id and self._router_resolver is not None:
            profile = (
                await self._profile_registry.get(requested)
                if self._profile_registry is not None
                else None
            )
            if profile is not None and self._router_resolver.is_router(profile):
                router = profile
        if router is None:
            return await self._load_model_with_progress("stt", self.stt_model_id)
        tried: set[str] = set()
        for _ in range(4):
            if await self._load_model_with_progress("stt", self.stt_model_id, report=False):
                return True
            failed = self.stt_model_id
            tried.update(p.profile_id for p in await self._profile_registry.list_by_model(failed))
            try:
                picked = await self._router_resolver.pick(
                    router, exclude_session_id=self._session_id, exclude_targets=tried
                )
            except Exception as exc:  # noqa: BLE001 - nothing else to try
                logger.info("realtime_stt_no_fallback", router=requested, error=str(exc))
                break
            target = await self._profile_registry.get(picked.target_profile_id)
            next_id = getattr(target, "base_model_id", None)
            if not next_id or next_id == failed or picked.target_profile_id in tried:
                break
            logger.info(
                "realtime_stt_fallback", router=requested, failed=failed, next_model=next_id
            )
            self.stt_model_id = next_id
            await self._register_workers()
        return await self._load_model_with_progress("stt", self.stt_model_id)

    async def _load_remaining_models(self, include_stt: bool = False) -> None:
        """Background task: load LLM, TTS, optionally STT after session starts."""

        async def _load_llm():
            if not self._llm_ready.is_set():
                await self._load_llm_role()

        async def _load_tts():
            if not self._tts_ready.is_set():
                await self._load_tts_role()

        async def _load_stt():
            self._stt_loading = True
            try:
                await self._load_stt()
            finally:
                self._stt_loading = False
                # Commits waiting for it go on either way: a failed STT
                # answers the turn with nothing instead of hanging it.
                self._stt_ready.set()

        # Small ones first: loads go one at a time through the VRAM arbiter,
        # and with the LLM first the STT and TTS (seconds) waited for its
        # 20-80 s (2026-12-09). Ready ear and voice mean the session can take
        # the first turn and play its waiting sounds while the LLM loads.
        first = [_load_tts()]
        if include_stt and self.stt_model_id:
            first.append(_load_stt())
        await asyncio.gather(*first, return_exceptions=True)
        await asyncio.gather(_load_llm(), return_exceptions=True)

    # ── Event dispatch ──────────────────────────────────────────────────

    async def _dispatch(self, event_type: str, message: dict[str, Any]) -> None:
        """Route a client event to its handler."""
        handlers: dict[str, Any] = {
            "session.update": self._handle_session_update,
            "input_audio_buffer.append": self._handle_audio_append,
            "input_audio_buffer.commit": self._handle_audio_commit,
            "input_audio_buffer.clear": self._handle_audio_clear,
            "response.create": self._handle_response_create,
            "response.cancel": self._handle_response_cancel,
            "conversation.item.create": self._handle_conversation_item_create,
            "conversation.item.truncate": self._handle_conversation_item_truncate,
            "conversation.item.delete": self._handle_conversation_item_delete,
        }

        handler = handlers.get(event_type)
        if handler is None:
            await self._send_error(
                f"Unknown event type: {event_type}",
                "unknown_event",
            )
            return

        try:
            await handler(message)
        except Exception as exc:
            logger.exception("realtime_event_handler_error", event_type=event_type)
            await self._send_error(str(exc), "internal_error")

    # ── Client event handlers ───────────────────────────────────────────

    def _normalize_ga_session(self, session_cfg: dict[str, Any]) -> dict[str, Any]:
        """Map a GA ``session.update`` onto the beta keys handled below.

        GA nests audio settings under ``session.audio.input``/``.output`` and
        renames a few fields; the beta dialect keeps them at the root. Both
        are accepted (2026-11-16, OpenClaw speaks GA): the GA ones win when
        both are present.
        """
        cfg = dict(session_cfg)
        audio = cfg.get("audio")
        if isinstance(audio, dict) or cfg.get("type") in ("realtime", "transcription"):
            self._dialect_ga = True
        if isinstance(audio, dict):
            inp = audio.get("input") if isinstance(audio.get("input"), dict) else {}
            out = audio.get("output") if isinstance(audio.get("output"), dict) else {}
            if "format" in inp:
                cfg["input_audio_format"] = inp["format"]
            if "transcription" in inp:
                cfg["input_audio_transcription"] = inp["transcription"]
            if "turn_detection" in inp:
                cfg["turn_detection"] = inp["turn_detection"]
            if "format" in out:
                cfg["output_audio_format"] = out["format"]
            if "voice" in out:
                cfg["voice"] = out["voice"]
            if "speed" in out:
                cfg["speed"] = out["speed"]
        if "output_modalities" in cfg and isinstance(cfg["output_modalities"], list):
            # GA "audio" means audio plus its transcript; beta spells it out.
            om = [str(m) for m in cfg["output_modalities"]]
            cfg["modalities"] = ["text", "audio"] if "audio" in om else om
        if "max_output_tokens" in cfg and "max_response_output_tokens" not in cfg:
            cfg["max_response_output_tokens"] = cfg["max_output_tokens"]
        return cfg

    def _apply_audio_formats(self, session_cfg: dict[str, Any]) -> None:
        """Input/output format and rate, in either dialect."""
        if "input_audio_format" in session_cfg or "input_audio_sample_rate" in session_cfg:
            parsed = parse_audio_format(
                session_cfg.get("input_audio_format", self.input_audio_format),
                ga=self._dialect_ga,
                rate=session_cfg.get("input_audio_sample_rate"),
            )
            if parsed is not None:
                kind, rate = parsed
                if (kind, rate) != (self.input_audio_format, self.input_audio_rate):
                    self.input_audio_format, self.input_audio_rate = kind, rate
                    self._input_decoder = InputAudioDecoder(kind, rate)
            else:
                logger.info(
                    "realtime_unknown_input_format",
                    value=str(session_cfg.get("input_audio_format"))[:80],
                )
        if "output_audio_format" in session_cfg or "output_audio_sample_rate" in session_cfg:
            parsed = parse_audio_format(
                session_cfg.get("output_audio_format", self.output_audio_format),
                ga=True,  # oCabra always sent 24 kHz PCM16 out: same default
                rate=session_cfg.get("output_audio_sample_rate"),
            )
            if parsed is not None:
                self.output_audio_format, self.output_audio_rate = parsed

    def _voice_tts_target(self, voice: str) -> str | None:
        """oCabra TTS profile pinned for an OpenAI voice name, if any."""
        app = getattr(self.ws, "app", None)
        compat = getattr(getattr(app, "state", None), "openai_tts_compat", None)
        if compat is None:
            return None
        for openai_model in _OPENAI_TTS_MODELS_FOR_VOICES:
            target = compat.resolve(openai_model, voice)
            if target:
                return target
        return None

    async def _known_model_or_none(self, raw: str, *, check_access: bool = True) -> str | None:
        """Resolve a client model id and keep it only if oCabra knows it.

        GA clients send OpenAI's own names (``gpt-4o-transcribe``); switching
        the session's STT to a model that does not exist here broke every
        transcription after the update.

        ``check_access=False`` only for targets the operator configured (the
        OpenAI-voice map), not for a model the client named: REST grants those
        through the public alias too (``_authorize_openai_tts_compat``).
        """
        if check_access:
            resolved = await self._allowed_model_or_none(raw)
            if resolved is None:
                return None
        else:
            resolved = await self._resolve_model_id_or_keep(raw)
        try:
            state = await self._model_manager.get_state(resolved)
        except Exception:  # noqa: BLE001
            state = None
        if state is None:
            logger.info("realtime_unknown_model_ignored", model=str(raw)[:80])
            return None
        return resolved

    async def _allowed_model_or_none(self, raw: str) -> str | None:
        """Resolve a model the client picked, or ``None`` if its groups don't grant it.

        ``session.update`` lets the client switch STT and TTS; without this a
        key restricted to one group could use any model through Realtime. A
        denied model is ignored like an unknown one, without confirming it
        exists.
        """
        from ocabra.api.openai.realtime import user_may_use_realtime_model

        if not raw:
            return raw  # clearing the model is not a grant question
        resolved = await self._resolve_model_id_or_keep(raw)
        if not await user_may_use_realtime_model(
            self._user, raw, resolved, profile_registry=self._profile_registry
        ):
            logger.info("realtime_model_access_denied", model=str(raw)[:80])
            return None
        return resolved

    async def _handle_session_update(self, message: dict[str, Any]) -> None:
        """Handle session.update — configure VAD, voice, instructions, models.

        Accepts the beta dialect (audio settings at the root) and the GA one
        (``session.audio.input``/``.output``).
        """
        session_cfg = self._normalize_ga_session(message.get("session", {}) or {})
        voice_changed = "voice" in session_cfg and session_cfg["voice"] != self.voice

        if "instructions" in session_cfg:
            self.instructions = session_cfg["instructions"]
        if "voice" in session_cfg:
            self.voice = session_cfg["voice"]
        if "modalities" in session_cfg:
            self.modalities = session_cfg["modalities"]
        self._apply_audio_formats(session_cfg)

        # Generation params (2026-10-30). ``tools``/``tool_choice`` are
        # standard OpenAI Realtime fields; ``reasoning_effort``/
        # ``reasoning_budget`` are oCabra extensions living in the same
        # message (unknown fields are ignored by strict OpenAI clients, same
        # pattern as ``tts_model``/``input_audio_routing`` below). Presence
        # -checked (``in session_cfg``), not truthiness-checked, so a client
        # can explicitly send e.g. ``reasoning_budget: null`` to opt out of
        # the server default set in ``__init__``.
        if "tools" in session_cfg:
            self.tools = session_cfg["tools"] if isinstance(session_cfg["tools"], list) else []
        if "tool_choice" in session_cfg:
            self.tool_choice = session_cfg["tool_choice"]
        if "temperature" in session_cfg:
            self.temperature = session_cfg["temperature"]
        if "max_response_output_tokens" in session_cfg:
            value = session_cfg["max_response_output_tokens"]
            self.max_response_output_tokens = None if value == "inf" else value
        if "reasoning_effort" in session_cfg:
            self.reasoning_effort = session_cfg["reasoning_effort"]
        if "reasoning_budget" in session_cfg:
            self.reasoning_budget = session_cfg["reasoning_budget"]
        if "thinking_audio" in session_cfg:
            self.thinking_audio = _thinking_mode(session_cfg["thinking_audio"])
        if "thinking_phrases" in session_cfg:
            self.thinking_phrases = _thinking_phrases(session_cfg["thinking_phrases"])
        elif "thinking_phrase" in session_cfg:
            # 0.186.17 took a single phrase.
            self.thinking_phrases = _thinking_phrases(session_cfg["thinking_phrase"])
        if "thinking_phrase_interval_s" in session_cfg:
            self.thinking_phrase_interval_s = _phrase_interval(
                session_cfg["thinking_phrase_interval_s"]
            )
        if "thinking_sound" in session_cfg:
            self.thinking_sound = _thinking_sound(session_cfg["thinking_sound"])
        if "answer_cue" in session_cfg:
            self.answer_cue = _answer_cue(session_cfg["answer_cue"])
        if "error_cue" in session_cfg:
            self.error_cue = _error_cue(session_cfg["error_cue"])
        if "thinking_min_wait_s" in session_cfg:
            self.thinking_min_wait_s = _min_wait(session_cfg["thinking_min_wait_s"])
        if "thinking_duck_db" in session_cfg:
            from ocabra.core.realtime_waiting_mix import parse_duck

            self.thinking_duck_db = parse_duck(session_cfg["thinking_duck_db"])
        if "thinking_phrase_gain_db" in session_cfg:
            from ocabra.core.realtime_waiting_mix import parse_gain_db

            self.thinking_phrase_gain_db = parse_gain_db(session_cfg["thinking_phrase_gain_db"])
        if "status_phrases" in session_cfg:
            self.status_phrases = _status_phrases(session_cfg["status_phrases"])
        if "tts_cache" in session_cfg:
            self.tts_cache = bool(session_cfg["tts_cache"])
        if "speed" in session_cfg:
            self.speed = _tts_speed(session_cfg["speed"])
        if self._tts_ready.is_set() and any(
            key in session_cfg
            for key in (
                "thinking_audio",
                "thinking_phrases",
                "thinking_phrase",
                "thinking_sound",
                "answer_cue",
                "error_cue",
                "status_phrases",
                "voice",
                "tts_model",
                "speed",
            )
        ):
            spawn(self._prepare_waiting_sounds(), name="realtime-waiting-sounds")

        # STT model / language / prompt from input_audio_transcription (OpenAI standard)
        iat = session_cfg.get("input_audio_transcription")
        if isinstance(iat, dict):
            if iat.get("model"):
                known = await self._known_model_or_none(str(iat["model"]))
                if known:
                    self.stt_model_id = known
            if iat.get("language"):
                self._stt_language = str(iat["language"])
                self._stt_language_explicit = True
            if iat.get("prompt"):
                self._stt_prompt = str(iat["prompt"])
            if "diarize" in iat:
                self._stt_diarize = bool(iat["diarize"])
            if "suppress_hallucinations" in iat:
                self._suppress_hallucinations = bool(iat["suppress_hallucinations"])
            _nspk = iat.get("num_speakers", iat.get("max_speakers"))
            if _nspk is not None:
                try:
                    self._max_speakers = max(0, int(_nspk))
                except (TypeError, ValueError):
                    pass
            if iat.get("conversation_id"):
                self._conversation_id = str(iat["conversation_id"])
                self._load_registry()

        # TTS model (extension: not in official API, but useful for oCabra)
        tts_switched = False
        if "tts_model" in session_cfg:
            allowed = await self._allowed_model_or_none(session_cfg["tts_model"])
            if allowed is not None:
                self.tts_model_id = allowed
                tts_switched = True
        elif voice_changed and not self.transcription_only:
            # An OpenAI voice name ("alloy", "echo"…) picks the oCabra voice
            # pinned for it in the TTS compatibility map; the single-voice
            # TTS workers ignore the ``voice`` field, so without this every
            # voice sounded the same (2026-11-16).
            target = self._voice_tts_target(str(session_cfg["voice"]))
            if target:
                resolved = await self._known_model_or_none(target, check_access=False)
                if resolved and resolved != self.tts_model_id:
                    self.tts_model_id = resolved
                    tts_switched = True

        # oCabra extension: explicit input-audio routing override. Auto by
        # default — picks native when the LLM advertises ``audio_input``.
        if "input_audio_routing" in session_cfg:
            routing = str(session_cfg["input_audio_routing"]).lower()
            if routing in ("auto", "native", "stt"):
                self._input_audio_routing = routing
                # Invalidate cached decisions so the next turn re-evaluates.
                self._native_audio_input = None
                self._native_audio_output = None

        # oCabra extension: when native-audio routing is active, optionally
        # still run Whisper in parallel to populate the user's transcript on
        # the UI (default true). Set to false to save the STT compute.
        if "transcribe_user_audio" in session_cfg:
            self._transcribe_user_audio = bool(session_cfg["transcribe_user_audio"])

        # What the client asked for (settings only, never content): enough to
        # tell why a session spoke with another voice than expected.
        logger.info(
            "realtime_session_configured",
            session_id=self._session_id,
            keys=sorted(k for k in session_cfg if k not in ("instructions", "tools")),
            voice=self.voice,
            tts_model=self.tts_model_id,
            stt_model=self.stt_model_id,
            reasoning_effort=self.reasoning_effort,
            thinking_audio=self.thinking_audio,
            thinking_sound=self.thinking_sound,
        )

        # Auto-load changed models. Mirror the cold-start strategy from
        # ``run()``: STT is only on the critical path for the classic
        # Whisper -> text -> LLM flow. With a native-audio LLM, STT (when
        # needed for the parallel transcript) is loaded in the background
        # so the dispatch loop never blocks here.
        if iat:
            will_use_native = await self._should_use_native_audio()
            stt_needed = bool(self.stt_model_id) and (
                (not will_use_native) or self._transcribe_user_audio
            )
            if stt_needed and not will_use_native:
                await self._load_model_with_progress("stt", self.stt_model_id)
            elif stt_needed and will_use_native:
                spawn(
                    self._load_model_with_progress("stt", self.stt_model_id),
                    name="realtime-session-update-stt",
                )
        if tts_switched and self.tts_model_id:
            self._tts_ready.clear()
            spawn(self._load_remaining_models())

        # VAD configuration
        turn_detection = session_cfg.get("turn_detection")
        if turn_detection is not None:
            if turn_detection is False or (
                isinstance(turn_detection, dict) and turn_detection.get("type") == "none"
            ):
                self.vad_enabled = False
                self._vad.reset()
            elif isinstance(turn_detection, dict):
                # server_vad and GA's semantic_vad both run oCabra's energy
                # VAD; OpenAI's probability threshold is mapped to its scale.
                self.vad_enabled = True
                self._vad = SimpleVAD(
                    threshold=openai_vad_threshold_to_rms(
                        turn_detection.get("threshold"), SimpleVAD.SPEECH_THRESHOLD
                    ),
                    silence_duration_ms=turn_detection.get("silence_duration_ms"),
                    prefix_padding_ms=turn_detection.get("prefix_padding_ms"),
                )
                if "create_response" in turn_detection:
                    self._create_response = bool(turn_detection["create_response"])
                if "interrupt_response" in turn_detection:
                    self._interrupt_response = bool(turn_detection["interrupt_response"])

        await self._send_event(
            "session.updated",
            session=self._session_snapshot(),
        )

    async def _handle_audio_append(self, message: dict[str, Any]) -> None:
        """Handle input_audio_buffer.append — accumulate PCM16 audio."""
        audio_b64 = message.get("audio", "")
        if not audio_b64:
            return

        try:
            raw = base64.b64decode(audio_b64)
        except Exception:
            await self._send_error("Invalid base64 audio data", "invalid_audio")
            return

        # Whatever the client sends (24 kHz PCM, µ-law 8 kHz…) is turned into
        # the internal 16 kHz PCM16 here, so VAD, STT, durations and offsets
        # all see real time. 24 kHz read as 16 kHz played 0.67× slow
        # (2026-11-16, OpenClaw).
        pcm_bytes = self._input_decoder.feed(raw)
        if not pcm_bytes:
            return
        self.audio_buffer.extend(pcm_bytes)

        # Run VAD if enabled
        if self.vad_enabled:
            vad_event = self._vad.process_chunk(pcm_bytes, _INPUT_SAMPLE_RATE)
            if vad_event == VadEvent.SPEECH_STARTED:
                # Barge-in (2026-10-30): real speech detected while the
                # assistant is still mid-response — interrupt it immediately
                # rather than letting it talk over the user, matching
                # OpenAI's default server_vad behavior. Previously this only
                # emitted the event; the in-progress response kept running
                # to completion regardless of the user already talking.
                if self._interrupt_response and (
                    (self._response_task and not self._response_task.done())
                    or self._early_response is not None
                ):
                    await self._cancel_current_response()
                await self._send_event(
                    "input_audio_buffer.speech_started",
                    audio_start_ms=self._buffer_duration_ms(),
                )
                await self._reserve_slot("speech")
                # Stream partial hypotheses for this segment as it's spoken.
                self._start_partial()
            elif vad_event == VadEvent.SPEECH_STOPPED:
                await self._send_event(
                    "input_audio_buffer.speech_stopped",
                    audio_end_ms=self._buffer_duration_ms(),
                )
                # Auto-commit on speech stop; answer unless the client asked
                # to trigger responses itself (turn_detection.create_response).
                if self._create_response or self.transcription_only:
                    await self._commit_and_respond()
                else:
                    await self._commit_audio_only()

    async def _handle_audio_commit(self, message: dict[str, Any]) -> None:
        """Handle input_audio_buffer.commit — process the buffered audio."""
        await self._commit_and_respond()

    async def _handle_audio_clear(self, message: dict[str, Any]) -> None:
        """Handle input_audio_buffer.clear — discard buffered audio."""
        self.audio_buffer.clear()
        self._vad.reset()
        await self._send_event("input_audio_buffer.cleared")

    async def _handle_response_create(self, message: dict[str, Any]) -> None:
        """Handle response.create — generate a response (optionally from text)."""
        if self.transcription_only:
            # No LLM in a transcription session; flush any buffered audio so its
            # transcript is emitted, but don't generate a response.
            if self.audio_buffer:
                await self._commit_audio_only()
            await self._send_error(
                "response.create is not available in a transcription-only session.",
                "unsupported_in_transcription_mode",
            )
            return
        # A response is already being generated: refuse, as OpenAI does
        # (``conversation_already_has_active_response``), instead of cancelling
        # it. A client that commits itself while server_vad is on (our own
        # Playground until 0.186.15) sent a second response.create ~0.3 s
        # after the server's, which killed the good answer and re-asked the
        # same question. To replace a response, send response.cancel first;
        # the user talking over it still interrupts it through the VAD.
        if self._response_task is not None and not self._response_task.done():
            # Buffered audio stays for the next commit.
            await self._send_error(
                "Conversation already has an active response; send response.cancel first.",
                "conversation_already_has_active_response",
            )
            return

        # Manual turns (turn_detection: null) commit the buffered audio
        # first, since nothing else will. With server_vad the VAD owns the
        # buffer: it commits on speech_stopped. Committing here too (until
        # 0.218.2) ran an extra STT after every function_call_output +
        # response.create, and transcribing the leftover noise/silence after
        # a VAD event made Whisper hallucinate a user turn. Whatever is
        # buffered stays for the VAD's next commit.
        if self.audio_buffer and not self.vad_enabled:
            await self._commit_audio_only()

        # Allow overriding instructions and generation params for just this
        # one response (2026-10-30: previously only ``instructions`` was
        # read here — ``tools``/``tool_choice``/``temperature``/
        # ``max_response_output_tokens`` sent in the real spec's per-turn
        # ``response`` object were silently dropped).
        create_cfg = message.get("response", {})
        instructions_override = create_cfg.get("instructions")
        response_overrides = {
            key: create_cfg[key]
            for key in (
                "tools",
                "tool_choice",
                "temperature",
                "max_response_output_tokens",
                "reasoning_effort",
                "reasoning_budget",
                "thinking_audio",
                "thinking_phrases",
                "thinking_phrase",
                "thinking_phrase_interval_s",
                "thinking_sound",
                "answer_cue",
                "error_cue",
                "status_phrases",
                "thinking_min_wait_s",
                "thinking_duck_db",
                "thinking_phrase_gain_db",
                "speed",
            )
            if key in create_cfg
        }

        await self._generate_response(
            instructions_override=instructions_override,
            response_overrides=response_overrides or None,
        )

    async def _handle_response_cancel(self, message: dict[str, Any]) -> None:
        """Handle response.cancel — cancel an in-progress response."""
        await self._cancel_current_response()
        self._response_task = None

    async def _handle_conversation_item_create(self, message: dict[str, Any]) -> None:
        """Handle conversation.item.create — inject an item into the history.

        Added 2026-10-30; previously unhandled entirely (fell through to
        "Unknown event type"). Two cases matter here:

        - A text-only user message (``type: "message"``) — the ONLY way a
          client can put something in the conversation without it being
          transcribed audio; without this handler a text-capable Realtime
          client had no way to say anything at all.
        - A tool result (``type: "function_call_output"``) — how the client
          feeds a function's return value back in after executing a tool
          call from a previous ``response.done``. Required for the
          tools/function-calling round trip to actually close the loop.
        """
        item = message.get("item", {})
        item_type = item.get("type")
        item_id = item.get("id") or _new_item_id()

        if item_type == "function_call_output":
            call_id = item.get("call_id")
            output = item.get("output", "")
            self.conversation.append(
                {"id": item_id, "role": "tool", "tool_call_id": call_id, "content": str(output)}
            )
            await self._send_event(
                "conversation.item.created",
                item={
                    "id": item_id,
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output,
                },
            )
        elif item_type == "message":
            role = item.get("role", "user")
            content_parts = item.get("content", [])
            text = "".join(
                str(part.get("text", ""))
                for part in content_parts
                if isinstance(part, dict) and part.get("type") in ("input_text", "text")
            )
            self.conversation.append({"id": item_id, "role": role, "content": text})
            await self._send_event(
                "conversation.item.created",
                item={"id": item_id, "type": "message", "role": role, "content": content_parts},
            )
        else:
            await self._send_error(
                f"Unsupported conversation.item.create type: {item_type!r}",
                "unsupported_item_type",
            )

    async def _handle_conversation_item_truncate(self, message: dict[str, Any]) -> None:
        """Handle conversation.item.truncate — acknowledge only.

        This session doesn't keep a separately replayable audio buffer per
        conversation item (TTS audio is streamed straight out, not stored),
        so there's nothing to actually truncate at the audio level. Still
        ack with the matching event — a client doing standard barge-in
        bookkeeping sends this right after interrupting and would otherwise
        get "Unknown event type" for routine behavior.
        """
        await self._send_event(
            "conversation.item.truncated",
            item_id=message.get("item_id"),
            content_index=message.get("content_index", 0),
            audio_end_ms=message.get("audio_end_ms", 0),
        )

    async def _handle_conversation_item_delete(self, message: dict[str, Any]) -> None:
        """Handle conversation.item.delete — remove an item from history."""
        item_id = message.get("item_id")
        self.conversation = [entry for entry in self.conversation if entry.get("id") != item_id]
        await self._send_event("conversation.item.deleted", item_id=item_id)

    # ── Pipeline helpers ────────────────────────────────────────────────

    async def _should_use_native_audio(self) -> bool:
        """Decide whether the selected LLM can ingest raw audio directly.

        Caches the answer on the session — the LLM does not change mid-session
        unless explicitly re-routed via ``session.update.input_audio_routing``.
        """
        if self._input_audio_routing == "native":
            self._native_audio_input = True
            return True
        if self._input_audio_routing == "stt":
            self._native_audio_input = False
            return False
        if self._native_audio_input is not None:
            return self._native_audio_input
        try:
            state = await self._model_manager.get_state(self.llm_worker_key)
        except Exception:
            state = None
        caps = getattr(state, "capabilities", None) if state else None
        self._native_audio_input = bool(getattr(caps, "audio_input", False))
        return self._native_audio_input

    async def _should_use_native_audio_output(self) -> bool:
        """Symmetric hook to ``_should_use_native_audio`` for output bypass.

        When the LLM advertises ``audio_output`` it emits PCM/Opus chunks in
        its response stream directly (Qwen2.5-Omni, GPT-4o-realtime). In that
        case the TTS step is redundant. Today no model in the registry sets
        this flag — the helper exists so the pipeline already routes around
        TTS when one shows up. Returns False if the LLM cannot be resolved.
        """
        if self._native_audio_output is not None:
            return self._native_audio_output
        try:
            state = await self._model_manager.get_state(self.llm_worker_key)
        except Exception:
            state = None
        caps = getattr(state, "capabilities", None) if state else None
        self._native_audio_output = bool(getattr(caps, "audio_output", False))
        return self._native_audio_output

    async def _commit_and_respond(self) -> None:
        """Commit the audio buffer and trigger the full pipeline.

        In transcription-only mode we stop after the transcript: no LLM response.
        """
        early = await self._open_early_response()
        self._early_response = early
        try:
            added = await self._commit_audio_only()
        except BaseException:
            if early is not None:
                await self._close_early_response(early, "error")
            raise
        finally:
            self._turn_stage = None
            self._early_response = None
        # Nothing usable in the turn (silence, noise dropped as a Whisper
        # hallucination): no user message, so no answer either. Answering it
        # made the assistant reply to things nobody said.
        if not self.transcription_only and added:
            await self._generate_response(early=early)
        elif early is not None:
            await self._close_early_response(early, "turn_ignored")

    def _early_waiting(self) -> bool:
        """Adaptive waiting sounds open the response at commit, so the music
        also covers the transcription (and a cold STT)."""
        return (
            not self.transcription_only
            and self.thinking_audio == "on"
            and self.thinking_sound == "adaptive"
            and "audio" in self.modalities
        )

    async def _estimate_wait_s(self, messages: list[dict[str, Any]]) -> float | None:
        """Seconds until the answer is expected to start: the LLM's cold load
        if it is not ready, a queue if its slots are full, and reading the
        prompt plus thinking (duration estimator, with the reasoning budget
        as output). None = unknown."""
        estimator = self._duration_estimator
        if not self.llm_model_id:
            return None
        try:
            ready = self._llm_ready.is_set()
            key = self.llm_worker_key or self.llm_model_id
            effort = str(self.reasoning_effort or "default").lower()
            from ocabra.core.realtime_wait_stats import voice_first_word_s

            # What this model's voice turns at this reasoning level really
            # took to say their first word (p75), plus a cold load and a
            # full queue. The generic estimator below is only the fallback:
            # it learns total durations of all traffic (mostly long coder
            # chats) and assumed the whole reasoning budget, so it predicted
            # 4.5 s for turns that started in 0.5-1 s (2026-12-09).
            voice = await voice_first_word_s(self.llm_model_id, effort)
            if voice is not None:
                wait = voice
                if not ready and estimator is not None:
                    cold = await estimator.estimate(
                        self.llm_model_id, currently_loaded=False, input_tokens=0, max_tokens=1
                    )
                    wait += float(getattr(cold, "cold_start_s", 0.0) or 0.0)
                queue = self._worker_pool.peek_queue_state(key)
                if queue and queue.get("saturated"):
                    remaining = (
                        estimator.in_flight_remaining(key, model_id=self.llm_model_id)
                        if estimator is not None
                        else None
                    )
                    wait += float(remaining if remaining is not None else 60.0)
                return wait
            if estimator is None:
                return None
            state = await self._model_manager.get_state(key)
            chars = sum(
                len(json.dumps(m.get("content") or "", ensure_ascii=False)) for m in messages
            )
            effort = str(self.reasoning_effort or "").lower()
            thinking_tokens = 16 if effort in ("off", "none") else int(self.reasoning_budget or 300)
            estimate = await estimator.estimate(
                self.llm_model_id,
                backend_type=getattr(state, "backend_type", None),
                currently_loaded=ready,
                input_tokens=chars // 4,
                max_tokens=max(16, thinking_tokens),
            )
            wait = float(estimate.expected_s)
            queue = self._worker_pool.peek_queue_state(key)
            if queue and queue.get("saturated"):
                remaining = estimator.in_flight_remaining(key, model_id=self.llm_model_id)
                wait += float(remaining if remaining is not None else 60.0)
            return wait
        except Exception as exc:  # noqa: BLE001 - unknown just means «play»
            logger.debug("realtime_wait_estimate_failed", error=str(exc)[:200])
            return None

    async def _waiting_quiet_s(self, messages: list[dict[str, Any]], min_wait: float) -> float:
        """How long the waiting sounds hold back: ``min_wait`` when the answer
        is expected sooner than that, else 0 (play as usual)."""
        if min_wait <= 0:
            return 0.0
        expected = await self._estimate_wait_s(messages)
        if expected is None or expected >= min_wait:
            return 0.0
        logger.debug("realtime_waiting_sounds_skipped", expected_s=round(expected, 2))
        return min_wait

    async def _open_early_response(self) -> _EarlyResponse | None:
        if not self._early_waiting():
            return None
        await self._cancel_current_response()
        self._cancel_event = asyncio.Event()
        response_id = _new_response_id()
        item_id = _new_item_id()
        await self._send_event(
            "response.created",
            response={"id": response_id, "status": "in_progress", "output": []},
        )
        stage = _WaitStage(self, response_id)
        stage.set(
            "stt_loading" if self._stt_loading and not self._stt_ready.is_set() else "transcribing"
        )
        self._turn_stage = stage
        answer_started = asyncio.Event()
        thinking = asyncio.Event()
        filler = asyncio.create_task(
            self._thinking_filler(
                response_id,
                item_id,
                answer_started,
                thinking,
                audio=True,
                mode="on",
                phrases=self.thinking_phrases,
                interval_s=self.thinking_phrase_interval_s,
                sound="adaptive",
                speed=await self._effective_speed(),
                stage=stage,
                status_phrases=self.status_phrases,
                start_delay_s=0.3,
                quiet_s=await self._waiting_quiet_s(
                    self._build_llm_messages(None), self.thinking_min_wait_s
                ),
            ),
            name="realtime-thinking-filler",
        )
        return _EarlyResponse(response_id, item_id, stage, answer_started, thinking, [], filler)

    async def _close_early_response(self, early: _EarlyResponse, reason: str) -> None:
        """An early response whose turn had nothing to answer (or failed)."""
        early.answer_started.set()
        if not early.filler_task.done():
            early.filler_task.cancel()
        with suppress(Exception):
            await self._end_thinking(early.response_id, early.thinking, early.thinking_done)
        await self._send_event(
            "response.done",
            response={
                "id": early.response_id,
                "status": "cancelled",
                "status_details": {"type": "cancelled", "reason": reason},
                "output": [],
            },
        )

    async def _commit_transcription(self) -> None:
        """Transcription-only commit: finalize the current segment with timestamps
        (and speakers if diarized), reusing the partial segment's item_id so the
        client can reconcile ``.delta`` partials with this ``.completed``."""
        await self._stop_partial()
        item_id = self._partial_item_id or _new_item_id()
        self._partial_item_id = None
        self._partial_prev_words = []
        self._partial_emitted = []

        if not self.audio_buffer:
            await self._send_event("input_audio_buffer.committed", item_id=item_id)
            return

        pcm_data = bytes(self.audio_buffer)
        self.audio_buffer.clear()
        self._vad.reset()
        await self._send_event("input_audio_buffer.committed", item_id=item_id)

        # If the model is still cold-loading, wait — the audio is already captured
        # in ``pcm_data`` so a commit during the cold start is transcribed once
        # ready rather than lost.
        await self._stt_ready.wait()

        offset = self._audio_offset_s
        result = await self._transcribe_verbose(pcm_data)
        self._audio_offset_s += len(pcm_data) / 2 / _INPUT_SAMPLE_RATE

        # Drop Whisper hallucinations over silence before anything else.
        if self._suppress_hallucinations:
            self._filter_hallucinations(result)

        # Consistent diarization across segments: remap this segment's local
        # pyannote labels to session-global ids via the embedding registry. Labels
        # without an embedding this segment (very short turns) inherit the last
        # global speaker for continuity instead of leaking a raw ``SPEAKER_XX``.
        embeddings = result.get("speaker_embeddings") or {}
        if embeddings or result["speakers"]:
            mapping = self._reconcile_speakers(embeddings)

            def _global(local: Any) -> str | None:
                if local is None:
                    return self._last_speaker
                if local in mapping:
                    return mapping[local]
                return self._last_speaker  # unmapped local label → continuity

            for seg in result["segments"]:
                if seg.get("speaker") is not None:
                    seg["speaker"] = _global(seg["speaker"])
            for wd in result["words"]:
                if wd.get("speaker") is not None:
                    wd["speaker"] = _global(wd["speaker"])
            result["speakers"] = sorted({g for s in result["speakers"] if (g := _global(s))})
            self._save_registry()

        def _abs(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
            out = []
            for e in entries:
                e2 = dict(e)
                for k in ("start", "end"):
                    v = e2.get(k)
                    if isinstance(v, (int, float)):
                        e2[k] = round(float(v) + offset, 3)
                out.append(e2)
            return out

        transcript = result["text"]
        if transcript:
            self.conversation.append({"id": item_id, "role": "user", "content": transcript})
        await self._send_event(
            "conversation.item.input_audio_transcription.completed",
            item_id=item_id,
            content_index=0,
            transcript=transcript,
            # oCabra extensions (standard clients ignore unknown fields):
            segments=_abs(result["segments"]),
            words=_abs(result["words"]),
            speakers=result["speakers"],
        )

    async def _commit_audio_only(self) -> bool:
        """Commit the audio buffer.

        Routing depends on the selected LLM's ``audio_input`` capability:
        - native audio LLM → embed the WAV as an ``input_audio`` content part
          and let the LLM transcribe + answer in one shot (no Whisper).
        - everything else → send to Whisper as before, store the transcript
          as a plain text user message.
        """
        if self.transcription_only:
            await self._commit_transcription()
            return False

        if not self.audio_buffer:
            await self._send_event("input_audio_buffer.committed", item_id=_new_item_id())
            return False

        pcm_data = bytes(self.audio_buffer)
        self.audio_buffer.clear()
        self._vad.reset()

        item_id = _new_item_id()
        await self._send_event("input_audio_buffer.committed", item_id=item_id)

        if not self.transcription_only and await self._should_use_native_audio():
            wav_bytes = _pcm16_to_wav(pcm_data, _INPUT_SAMPLE_RATE)
            audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
            self.conversation.append(
                {
                    "id": item_id,
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": audio_b64, "format": "wav"},
                        }
                    ],
                }
            )
            await self._send_event(
                "conversation.item.created",
                item={
                    "id": item_id,
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            # Transcript is left empty here — populated by the
                            # parallel STT task below (if enabled) via the
                            # standard ``input_audio_transcription.completed``
                            # event the UI already knows how to render.
                            "transcript": "",
                        }
                    ],
                },
            )
            if self._transcribe_user_audio and self.stt_model_id:
                spawn(
                    self._emit_parallel_user_transcript(pcm_data, item_id),
                    name="realtime-parallel-stt",
                )
            return True

        # STT path: transcribe audio. During a cold start the audio is
        # already captured in ``pcm_data``; wait for the STT instead of losing
        # the turn.
        if self._stt_loading and not self._stt_ready.is_set():
            await self._send_event(
                "session.loading",
                model=self.stt_model_id,
                role="stt",
                message="Waiting for STT to finish loading...",
            )
            from ocabra.config import settings

            try:
                await asyncio.wait_for(
                    self._stt_ready.wait(), timeout=max(1, int(settings.model_load_wait_timeout_s))
                )
            except TimeoutError:
                pass
        if self._turn_stage is not None:
            self._turn_stage.set("transcribing")
        transcript = await self._transcribe(_trim_silence(pcm_data))

        if transcript:
            self.conversation.append({"id": item_id, "role": "user", "content": transcript})
            await self._send_event(
                "conversation.item.created",
                item={
                    "id": item_id,
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "transcript": transcript,
                        }
                    ],
                },
            )
            # The standard event OpenAI clients listen to for the user's
            # words. Only the native-audio and transcription-only paths sent
            # it; this classic STT path left it inside conversation.item.created
            # (2026-11-16, OpenClaw showed no user transcript).
            await self._send_event(
                "conversation.item.input_audio_transcription.completed",
                item_id=item_id,
                content_index=0,
                transcript=transcript,
            )
            return True
        await self._report_empty_turn(item_id)
        return False

    async def _report_empty_turn(self, item_id: str) -> None:
        """Close a committed turn that produced no user message.

        Until 0.186.14 nothing followed ``input_audio_buffer.committed`` when
        the transcript was empty (silence, noise dropped as a Whisper
        hallucination) or the STT failed: the client waited for an answer
        that was never coming (GLaDOS box, 2026-12-08 04:37, 60 s of silence
        and a closed session). Now:

        * STT failure → ``conversation.item.input_audio_transcription.failed``
          with the error (OpenAI's event).
        * Nothing to answer → ``…transcription.completed`` with an empty
          transcript and ``ignored_reason`` (``no_speech`` /
          ``hallucination``; oCabra extension): no response follows.
        """
        if self._slot_reservation_mode() == "turn":
            await self._release_slot()
        reason, detail = getattr(self, "_stt_outcome", ("no_speech", None))
        if reason in ("error", "unavailable"):
            await self._send_event(
                "conversation.item.input_audio_transcription.failed",
                item_id=item_id,
                content_index=0,
                error={
                    "type": "transcription_error",
                    "code": f"stt_{reason}",
                    "message": detail or "transcription failed",
                },
            )
            return
        await self._send_event(
            "conversation.item.input_audio_transcription.completed",
            item_id=item_id,
            content_index=0,
            transcript="",
            ignored_reason=reason if reason in ("no_speech", "hallucination") else "no_speech",
        )

    async def _cancel_current_response(self) -> None:
        """Cancel the in-progress response task, if any. Shared by the
        explicit ``response.cancel`` handler and barge-in (speech detected
        while the assistant is still talking)."""
        self._cancel_event.set()
        if self._response_task and not self._response_task.done():
            self._response_task.cancel()
            try:
                await self._response_task
            except (asyncio.CancelledError, Exception):
                pass

    async def _generate_response(
        self,
        instructions_override: str | None = None,
        response_overrides: dict[str, Any] | None = None,
        early: _EarlyResponse | None = None,
    ) -> None:
        """Run the LLM -> TTS pipeline and stream results back.

        ``early``: the response already opened at commit (adaptive waiting
        sounds) — this continues it instead of opening another. If it was
        cancelled meanwhile (the person spoke again), it is closed and a new
        one starts as usual.
        """
        if early is not None and (self._cancel_event.is_set() or early.filler_task.cancelled()):
            await self._close_early_response(early, "interrupted")
            early = None
        if early is None:
            await self._cancel_current_response()
            self._cancel_event = asyncio.Event()
        # The response runs as this session (current_session_id): routers
        # resolved inside it — an agent's hops and subagents — do not veto
        # the worker the session itself holds. They did, and every hop of
        # agent/glados-mks on recomendado-sota tried to cold-load another
        # model next to ornith and failed with 409 (2026-12-08, 50-77 s turns).
        from ocabra.core.request_priority import current_slot_reservation
        from ocabra.core.session_registry import current_session_id

        context = contextvars.copy_context()
        context.run(current_session_id.set, self._session_id)
        context.run(current_slot_reservation.set, self._slot_reservation)
        self._response_task = asyncio.create_task(
            self._run_pipeline(instructions_override, response_overrides, early=early),
            name="realtime-pipeline",
            context=context,
        )

    async def _run_pipeline(
        self,
        instructions_override: str | None = None,
        response_overrides: dict[str, Any] | None = None,
        early: _EarlyResponse | None = None,
    ) -> None:
        """Execute the full STT -> LLM -> TTS pipeline."""
        from ocabra.core.request_priority import current_admission_observer

        response_id = early.response_id if early is not None else _new_response_id()
        output_item_id = early.item_id if early is not None else _new_item_id()
        start_time = time.monotonic()
        stage = early.stage if early is not None else _WaitStage(self, response_id)
        # The LLM request waiting for a slot of its model shows as «queued».
        current_admission_observer.set(stage.on_admission)
        self._last_llm_error = None

        # Surface routing decision per-turn for ops/debugging. The decision
        # itself was made (and cached) at commit time; this just reports it.
        mode = "native_audio" if self._native_audio_input else "stt"
        logger.debug(
            "realtime_turn_route",
            mode=mode,
            llm=self.llm_model_id,
            session_id=self._session_id,
        )

        if early is None:
            await self._send_event(
                "response.created",
                response={
                    "id": response_id,
                    "status": "in_progress",
                    "output": [],
                },
            )

        filler_task: asyncio.Task[None] | None = early.filler_task if early is not None else None
        tts_task: asyncio.Task[None] | None = None
        thinking = early.thinking if early is not None else asyncio.Event()
        # appended once ``response.thinking`` done is sent
        thinking_done: list[bool] = early.thinking_done if early is not None else []
        try:
            # Build LLM messages
            messages = self._build_llm_messages(instructions_override)

            # Resolve symmetric output routing once per turn. When the LLM
            # emits audio natively (audio_output capability) we skip the
            # discrete TTS step — the response audio chunks come through the
            # same LLM stream. Today no model declares this; keeps the door
            # open for Qwen2.5-Omni / GPT-4o-realtime style backends.
            tts_bypassed_by_native = await self._should_use_native_audio_output()
            tts_enabled = (
                "audio" in self.modalities and self.tts_model_id and not tts_bypassed_by_native
            )

            # Stream LLM response
            full_text = ""
            sentence_buffer = ""
            audio_sent = False
            # Sentences go to their own task, so reading the LLM never waits
            # for a synthesis and the next sentence is synthesized while the
            # previous one plays.
            tts_queue: asyncio.Queue[Any] = asyncio.Queue()
            tts_spoken: list[bool] = []
            queued_any = False

            cue = _answer_cue((response_overrides or {}).get("answer_cue", self.answer_cue))
            speak_speed = await self._effective_speed((response_overrides or {}).get("speed"))

            async def _speak_queue() -> None:
                while True:
                    sentence = await tts_queue.get()
                    if sentence is None:
                        return
                    if self._cancel_event.is_set():
                        continue
                    if sentence is _CUE:
                        await self._send_answer_cue(cue, response_id, output_item_id)
                        continue
                    if not tts_spoken and self._filler_played_for == response_id:
                        # Waiting sounds went out: mark where the answer
                        # starts so the listener can tell them apart.
                        await self._send_answer_cue(cue, response_id, output_item_id)
                    await self._synthesize_and_send(
                        sentence, response_id, output_item_id, speed=speak_speed
                    )
                    tts_spoken.append(True)

            tts_task = asyncio.create_task(_speak_queue(), name="realtime-tts-queue")
            # index -> accumulated tool call fragments (id/name arrive once,
            # on the first fragment for that index; arguments stream in
            # pieces, same shape OpenAI's own chat/completions streaming
            # uses for tool_calls — see _stream_llm's docstring).
            tool_calls_acc: dict[int, dict[str, Any]] = {}
            tool_call_item_ids: dict[int, str] = {}

            # Thinking: ``response.thinking`` events and, with
            # ``thinking_audio=filler``, babble until the first answer text.
            answer_started = early.answer_started if early is not None else asyncio.Event()
            per_response = response_overrides or {}
            wait_mode = _thinking_mode(per_response.get("thinking_audio", self.thinking_audio))
            wait_phrases = _thinking_phrases(
                per_response.get(
                    "thinking_phrases",
                    per_response.get("thinking_phrase", self.thinking_phrases),
                )
            )
            wait_interval = _phrase_interval(
                per_response.get("thinking_phrase_interval_s", self.thinking_phrase_interval_s)
            )
            wait_sound = _thinking_sound(per_response.get("thinking_sound", self.thinking_sound))
            wait_status = (
                _status_phrases(per_response["status_phrases"])
                if "status_phrases" in per_response
                else self.status_phrases
            )
            error_cue = _error_cue(per_response.get("error_cue", self.error_cue))
            from ocabra.core.realtime_waiting_mix import parse_duck, parse_gain_db

            if filler_task is None:
                filler_task = asyncio.create_task(
                    self._thinking_filler(
                        response_id,
                        output_item_id,
                        answer_started,
                        thinking,
                        audio=bool(tts_enabled),
                        mode=wait_mode,
                        phrases=wait_phrases,
                        interval_s=wait_interval,
                        sound=wait_sound,
                        speed=speak_speed,
                        stage=stage,
                        status_phrases=wait_status,
                        duck_db=(
                            parse_duck(per_response["thinking_duck_db"])
                            if "thinking_duck_db" in per_response
                            else "session"
                        ),
                        phrase_gain_db=(
                            parse_gain_db(per_response["thinking_phrase_gain_db"])
                            if "thinking_phrase_gain_db" in per_response
                            else None
                        ),
                        quiet_s=await self._waiting_quiet_s(
                            messages,
                            _min_wait(
                                per_response.get("thinking_min_wait_s", self.thinking_min_wait_s)
                            ),
                        )
                        if wait_mode == "on" and tts_enabled
                        else 0.0,
                    ),
                    name="realtime-thinking-filler",
                )
            # A tool of an agent running after it already spoke: the same
            # waiting sound (music only, no phrases) until it speaks again.
            tool_wait: asyncio.Event | None = None
            tool_thinking = asyncio.Event()
            tool_thinking_done: list[bool] = []
            tool_filler_played: list[bool] = []

            # Wait for the LLM (it may still be loading from a cold start).
            # Inside the response since 0.190.4, after its waiting sounds have
            # started: a 20-80 s cold load used to be silence. A load that
            # already failed is retried once here (the card may have room
            # now) instead of waiting 300 s for a load nobody is running.
            if not self._llm_ready.is_set():
                stage.set("loading")
                await self._send_event(
                    "session.loading",
                    model=self.llm_model_id,
                    role="llm",
                    message="Waiting for LLM to finish loading...",
                )
                if not self._llm_failed.is_set():
                    await self._wait_first(self._llm_ready, self._llm_failed, max_s=300)
                if not self._llm_ready.is_set():
                    if not self._llm_failed.is_set():
                        await self._send_error(
                            "LLM model failed to load within timeout", "model_load_timeout"
                        )
                        answer_started.set()
                        await self._end_failed_response(
                            response_id, output_item_id, error_cue, wait_status
                        )
                        return
                    if not await self._load_llm_role():
                        # _load_model_with_progress already sent the error.
                        answer_started.set()
                        await self._end_failed_response(
                            response_id, output_item_id, error_cue, wait_status
                        )
                        return

            stage.set("prefill")
            async for event in self._stream_llm(messages, response_overrides=response_overrides):
                if self._cancel_event.is_set():
                    break

                if event["type"] == "reasoning":
                    stage.set("reasoning")
                    if not thinking.is_set():
                        thinking.set()
                        await self._send_event(
                            "response.thinking",
                            response_id=response_id,
                            status="started",
                            source="reasoning",
                        )
                    continue
                if event["type"] == "tool_running":
                    stage.set("tool")
                    # The agent stops talking while its tools run: say what
                    # it had pending now («Voy a mirarlo.»), not after them.
                    if tts_enabled and sentence_buffer.strip():
                        tts_queue.put_nowait(sentence_buffer.strip())
                        queued_any = True
                        sentence_buffer = ""
                    if answer_started.is_set() and tool_wait is None and tts_enabled:
                        tool_wait = asyncio.Event()
                        tool_thinking = asyncio.Event()
                        tool_thinking_done = []
                        tool_filler_played = []
                        tool_filler_task = asyncio.create_task(
                            self._thinking_filler(
                                response_id,
                                output_item_id,
                                tool_wait,
                                tool_thinking,
                                audio=True,
                                mode=wait_mode,
                                phrases=[],
                                interval_s=wait_interval,
                                sound=wait_sound,
                                source="tool",
                                played=tool_filler_played,
                                stage=stage,
                                status_phrases=wait_status,
                            ),
                            name="realtime-tool-filler",
                        )
                        self._tool_filler_tasks.append(tool_filler_task)
                    continue
                if event["type"] == "tool_done":
                    stage.set("prefill")
                    continue
                if tool_wait is not None:
                    # The agent speaks again after its tools.
                    tool_wait.set()
                    tool_wait = None
                    await self._end_thinking(response_id, tool_thinking, tool_thinking_done)
                    if tool_filler_played:
                        tts_queue.put_nowait(_CUE)
                if not answer_started.is_set():
                    answer_started.set()
                    await self._end_thinking(response_id, thinking, thinking_done)

                if event["type"] == "content":
                    text_chunk = event["text"]
                    full_text += text_chunk

                    await self._send_event(
                        "response.audio_transcript.delta",
                        response_id=response_id,
                        item_id=output_item_id,
                        content_index=0,
                        delta=text_chunk,
                    )

                    # Buffer text and queue TTS for complete sentences (the
                    # first chunk earlier, see _first_clause).
                    sentence_buffer += text_chunk
                    if tts_enabled and not queued_any:
                        early = _first_clause(sentence_buffer)
                        sentences_now = _split_sentences(sentence_buffer)
                        if early is not None and len(sentences_now) <= 1:
                            head, sentence_buffer = early
                            tts_queue.put_nowait(head)
                            queued_any = True
                    sentences = _split_sentences(sentence_buffer)

                    if len(sentences) > 1:
                        # All but the last are complete sentences
                        for sentence in sentences[:-1]:
                            if self._cancel_event.is_set():
                                break
                            if tts_enabled:
                                tts_queue.put_nowait(sentence)
                                queued_any = True
                        sentence_buffer = sentences[-1]

                elif event["type"] == "tool_call_delta":
                    idx = event["index"]
                    acc = tool_calls_acc.get(idx)
                    if acc is None:
                        # First fragment for this index — id/name are only
                        # sent once, here.
                        call_id = event.get("id") or f"call_{uuid.uuid4().hex[:24]}"
                        name = event.get("name") or ""
                        acc = {"id": call_id, "name": name, "arguments": ""}
                        tool_calls_acc[idx] = acc
                        call_item_id = _new_item_id()
                        tool_call_item_ids[idx] = call_item_id
                        await self._send_event(
                            "response.output_item.added",
                            response_id=response_id,
                            output_index=idx,
                            item={
                                "id": call_item_id,
                                "type": "function_call",
                                "call_id": call_id,
                                "name": name,
                                "arguments": "",
                            },
                        )
                        await self._send_event(
                            "conversation.item.created",
                            item={
                                "id": call_item_id,
                                "type": "function_call",
                                "call_id": call_id,
                                "name": name,
                            },
                        )
                    args_delta = event.get("arguments_delta") or ""
                    if args_delta:
                        acc["arguments"] += args_delta
                        await self._send_event(
                            "response.function_call_arguments.delta",
                            response_id=response_id,
                            item_id=tool_call_item_ids[idx],
                            call_id=acc["id"],
                            delta=args_delta,
                        )

                elif event["type"] == "finish":
                    pass  # finish_reason available for logging only today

            llm_error = self._last_llm_error
            if (
                llm_error is not None
                and not full_text
                and not tool_calls_acc
                and not self._cancel_event.is_set()
            ):
                # The LLM request failed (no room for the model, backend
                # error). Until 0.194 the response closed as «completed» and
                # empty: the person heard nothing and never knew why
                # (2026-12-09, two 409s in a row on glados-box-3-2).
                answer_started.set()
                tts_queue.put_nowait(None)
                with suppress(Exception):
                    await tts_task
                status_code, message = llm_error
                await self._send_error(f"LLM request failed: {message}", f"llm_{status_code}")
                await self._end_failed_response(response_id, output_item_id, error_cue, wait_status)
                return

            # Flush remaining text, then wait for the voice to catch up.
            if sentence_buffer.strip() and not self._cancel_event.is_set() and tts_enabled:
                tts_queue.put_nowait(sentence_buffer)
                queued_any = True
            tts_queue.put_nowait(None)
            await tts_task
            audio_sent = audio_sent or bool(tts_spoken)

            if not self._cancel_event.is_set():
                output_items: list[dict[str, Any]] = []

                # Add assistant message to conversation
                if full_text:
                    self.conversation.append(
                        {"id": output_item_id, "role": "assistant", "content": full_text}
                    )
                    output_items.append(
                        {
                            "id": output_item_id,
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "audio", "transcript": full_text}],
                        }
                    )

                # Finalize any tool calls: tell the client, and persist an
                # assistant message carrying tool_calls (standard OpenAI chat
                # shape) so the next turn's history is coherent once the
                # client answers with conversation.item.create
                # (function_call_output) + response.create.
                if tool_calls_acc:
                    assistant_tool_calls = []
                    for idx in sorted(tool_calls_acc):
                        acc = tool_calls_acc[idx]
                        await self._send_event(
                            "response.function_call_arguments.done",
                            response_id=response_id,
                            item_id=tool_call_item_ids[idx],
                            call_id=acc["id"],
                            name=acc["name"],
                            arguments=acc["arguments"],
                        )
                        assistant_tool_calls.append(
                            {
                                "id": acc["id"],
                                "type": "function",
                                "function": {"name": acc["name"], "arguments": acc["arguments"]},
                            }
                        )
                        output_items.append(
                            {
                                "id": tool_call_item_ids[idx],
                                "type": "function_call",
                                "call_id": acc["id"],
                                "name": acc["name"],
                                "arguments": acc["arguments"],
                            }
                        )
                    self.conversation.append(
                        {
                            "id": output_item_id,
                            "role": "assistant",
                            "content": full_text or None,
                            "tool_calls": assistant_tool_calls,
                        }
                    )

                # Send completion events
                await self._send_event(
                    "response.audio_transcript.done",
                    response_id=response_id,
                    item_id=output_item_id,
                    content_index=0,
                    transcript=full_text,
                )

                if audio_sent or self._filler_played_for == response_id:
                    await self._send_event(
                        "response.audio.done",
                        response_id=response_id,
                        item_id=output_item_id,
                        content_index=0,
                    )

                elapsed = time.monotonic() - start_time
                await self._send_event(
                    "response.done",
                    response={
                        "id": response_id,
                        "status": "completed",
                        "output": output_items,
                        "usage": {
                            "total_tokens": 0,  # TODO: get real usage from LLM
                            "input_tokens": 0,
                            "output_tokens": 0,
                        },
                    },
                    metadata={
                        "elapsed_s": round(elapsed, 3),
                    },
                )

        except asyncio.CancelledError:
            await self._send_event(
                "response.done",
                response={
                    "id": response_id,
                    "status": "cancelled",
                    "output": [],
                },
            )
        except Exception as exc:
            logger.exception("realtime_pipeline_error")
            await self._send_error(
                f"Pipeline error: {exc}",
                "pipeline_error",
            )
            await self._end_failed_response(
                response_id, output_item_id, self.error_cue, self.status_phrases
            )
        finally:
            # The turn is over: a reservation it did not use goes back, and
            # ``connected`` takes the next one.
            reservation = self._slot_reservation
            if reservation is not None and (
                reservation.consumed or self._slot_reservation_mode() != "connected"
            ):
                await self._release_slot()
            await self._reserve_slot("answered")
            for task in self._tool_filler_tasks:
                if not task.done():
                    task.cancel()
            self._tool_filler_tasks = []
            if tts_task is not None and not tts_task.done():
                tts_task.cancel()
            if filler_task is not None and not filler_task.done():
                filler_task.cancel()
            if thinking.is_set() and not thinking_done:
                with suppress(Exception):
                    await self._end_thinking(response_id, thinking, thinking_done)

    async def _emit_parallel_user_transcript(self, pcm_data: bytes, item_id: str) -> None:
        """Run Whisper in parallel and emit a transcription event.

        Only fires when native-audio mode is active and
        ``session.transcribe_user_audio`` is true. Failures are silent — the
        LLM response is the primary signal; the transcript is purely cosmetic.
        """
        try:
            transcript = await self._transcribe(pcm_data)
        except Exception as exc:
            logger.warning(
                "realtime_parallel_stt_failed",
                session_id=self._session_id,
                error=str(exc),
            )
            return
        if not transcript:
            return
        await self._send_event(
            "conversation.item.input_audio_transcription.completed",
            item_id=item_id,
            content_index=0,
            transcript=transcript,
        )

    # ── STT (Whisper) ───────────────────────────────────────────────────

    async def _load_stt_then_ready(self) -> None:
        """Background STT load for transcription-only mode. Sets ``_stt_ready`` when
        done (or on failure, so buffered commits stop waiting and degrade cleanly)."""
        try:
            await self._load_model_with_progress("stt", self.stt_model_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("realtime_stt_bg_load_failed", error=str(exc))
        finally:
            self._stt_ready.set()

    async def _warm_up(self, *, stt_needed: bool) -> None:
        """One throwaway synthesis and transcription as soon as each model is
        ready, so the first real turn does not pay for the warm-up (onnx/CUDA
        lazy init): 2.8-3.6 s for the first TTS of a session, 1.4-1.8 s for
        the first STT, against ~0.5 s afterwards (2026-12-08). Not recorded
        in the stats; failures are ignored."""
        from ocabra.config import settings

        wait_s = max(1, int(settings.model_load_wait_timeout_s))

        async def tts() -> None:
            if not self.tts_model_id or "audio" not in self.modalities:
                return
            await self._wait_first(self._tts_ready, self._tts_failed, max_s=wait_s)
            worker = self._worker_pool.get_worker(self.tts_model_id)
            if not self._tts_ready.is_set() or worker is None:
                return
            async with httpx.AsyncClient(timeout=30.0) as client:
                await client.post(
                    f"http://127.0.0.1:{worker.port}/synthesize",
                    json={
                        "input": "Hola.",
                        "voice": self.voice,
                        "response_format": "wav",
                        "speed": await self._effective_speed(),
                    },
                )
            await self._prepare_waiting_sounds()

        async def stt() -> None:
            if not stt_needed or not self.stt_model_id:
                return
            try:
                await asyncio.wait_for(self._stt_ready.wait(), timeout=wait_s)
            except TimeoutError:
                return
            worker = self._worker_pool.get_worker(self.stt_model_id)
            if worker is None:
                return
            silence = _pcm16_to_wav(b"\x00\x00" * (_INPUT_SAMPLE_RATE // 2), _INPUT_SAMPLE_RATE)
            async with httpx.AsyncClient(timeout=30.0) as client:
                await client.post(
                    f"http://127.0.0.1:{worker.port}/transcribe",
                    files={"file": ("warmup.wav", silence, "audio/wav")},
                    data=self._stt_data({"response_format": "json"}),
                )

        results = await asyncio.gather(tts(), stt(), return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                logger.info("realtime_warm_up_failed", error=str(result)[:200])

    def _stt_data(self, base: dict[str, Any]) -> dict[str, Any]:
        """Add the session's language/prompt hints to a Whisper request body."""
        if self._stt_language:
            base["language"] = self._stt_language
        if self._stt_prompt:
            base["prompt"] = self._stt_prompt
        return base

    async def _transcribe(self, pcm_data: bytes) -> str:
        """Send PCM16 audio to Whisper worker for transcription."""
        if not self.stt_model_id:
            logger.warning("realtime_no_stt_model", session_id=self._session_id)
            self._stt_outcome = ("unavailable", "no STT model configured for this session")
            return ""

        started_at = datetime.now(UTC)
        started_monotonic = time.monotonic()
        status_code = 200
        error_message: str | None = None
        output_tokens = 0
        # Why the transcript came back empty, for the client (see
        # _commit_audio_only): ok / no_speech / hallucination / unavailable / error.
        self._stt_outcome = ("ok", None)
        request_id = self._model_manager.begin_request(
            self.stt_model_id, source="realtime_stt", user=self._user
        )
        try:
            worker = await self._ensure_stt_worker()
            if not worker:
                status_code = 503
                error_message = "STT worker unavailable"
                logger.warning("realtime_stt_worker_missing", model_id=self.stt_model_id)
                self._stt_outcome = ("unavailable", "the transcription model could not be loaded")
                return ""
            wav_bytes = _pcm16_to_wav(pcm_data, _INPUT_SAMPLE_RATE)
            url = f"http://127.0.0.1:{worker.port}/transcribe"
            async with httpx.AsyncClient(timeout=60.0) as client:
                # verbose_json: the segments carry Whisper's own no_speech_prob,
                # which the hallucination filter needs. Conversation turns used
                # plain json and skipped the filter, so a noise burst that set
                # off the VAD came back as invented text — often in another
                # script when no language was set (2026-11-16, OpenClaw).
                resp = await client.post(
                    url,
                    files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                    data=self._stt_data(
                        {
                            "response_format": "verbose_json",
                            "temperature": "0.0",
                            "timestamp_granularities": ["segment"],
                        }
                    ),
                )
                resp.raise_for_status()
                result = resp.json()
                if self._suppress_hallucinations and result.get("segments"):
                    before = (result.get("text") or "").strip()
                    self._filter_hallucinations(result)
                    if before and not (result.get("text") or "").strip():
                        logger.info(
                            "realtime_hallucination_dropped",
                            session_id=self._session_id,
                            chars=len(before),
                        )
                        self._stt_outcome = ("hallucination", None)
                text = (result.get("text") or "").strip()
                output_tokens = len(text.split())
                if not text and self._stt_outcome[0] == "ok":
                    self._stt_outcome = ("no_speech", None)
                return text
        except asyncio.CancelledError:
            status_code = 499
            error_message = "Realtime request cancelled"
            raise
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            error_message = str(exc)
            logger.warning(
                "realtime_stt_error",
                session_id=self._session_id,
                model_id=self.stt_model_id,
                error=error_message,
            )
            self._stt_outcome = ("error", f"transcription failed ({status_code})")
            return ""
        except Exception as exc:
            status_code = 502
            error_message = str(exc)
            logger.warning(
                "realtime_stt_error",
                session_id=self._session_id,
                model_id=self.stt_model_id,
                error=error_message,
            )
            kind = "timed out" if isinstance(exc, httpx.TimeoutException) else "failed"
            self._stt_outcome = ("error", f"transcription {kind}")
            return ""
        finally:
            self._model_manager.end_request(self.stt_model_id, request_id)
            await self._record_request(
                model_id=self.stt_model_id,
                request_kind="realtime_transcription",
                started_at=started_at,
                started_monotonic=started_monotonic,
                status_code=status_code,
                error_message=error_message,
                input_tokens=0,
                output_tokens=output_tokens,
                work_size_meta={"audio_seconds": round(len(pcm_data) / 2 / _INPUT_SAMPLE_RATE, 3)},
            )

    async def _transcribe_verbose(self, pcm_data: bytes) -> dict[str, Any]:
        """Transcribe with segment/word timestamps (and speakers if the profile
        diarizes). Returns ``{text, segments, words, speakers}``; empty on error."""
        empty = {"text": "", "segments": [], "words": [], "speakers": [], "speaker_embeddings": {}}
        if not self.stt_model_id:
            return empty
        started_at = datetime.now(UTC)
        started_monotonic = time.monotonic()
        status_code = 200
        error_message: str | None = None
        output_tokens = 0
        request_id = self._model_manager.begin_request(
            self.stt_model_id, source="realtime_stt", user=self._user
        )
        try:
            worker = await self._ensure_stt_worker()
            if not worker:
                status_code = 503
                error_message = "STT worker unavailable"
                return empty
            wav_bytes = _pcm16_to_wav(pcm_data, _INPUT_SAMPLE_RATE)
            url = f"http://127.0.0.1:{worker.port}/transcribe"
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    url,
                    files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                    data=self._stt_data(
                        {
                            "response_format": "verbose_json",
                            "temperature": "0.0",
                            "timestamp_granularities": ["segment", "word"],
                            **({"diarize": "true"} if self._stt_diarize else {}),
                        }
                    ),
                )
                resp.raise_for_status()
                r = resp.json()
                text = (r.get("text") or "").strip()
                output_tokens = len(text.split())
                return {
                    "text": text,
                    "segments": r.get("segments") or [],
                    "words": r.get("words") or [],
                    "speakers": r.get("speakers") or [],
                    "speaker_embeddings": r.get("speaker_embeddings") or {},
                }
        except asyncio.CancelledError:
            status_code = 499
            error_message = "Realtime request cancelled"
            raise
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            error_message = str(exc)
            logger.warning(
                "realtime_stt_verbose_error",
                session_id=self._session_id,
                model_id=self.stt_model_id,
                error=error_message,
            )
            return empty
        except Exception as exc:
            status_code = 502
            error_message = str(exc)
            logger.warning(
                "realtime_stt_verbose_error",
                session_id=self._session_id,
                model_id=self.stt_model_id,
                error=error_message,
            )
            return empty
        finally:
            self._model_manager.end_request(self.stt_model_id, request_id)
            await self._record_request(
                model_id=self.stt_model_id,
                request_kind="realtime_transcription",
                started_at=started_at,
                started_monotonic=started_monotonic,
                status_code=status_code,
                error_message=error_message,
                input_tokens=0,
                output_tokens=output_tokens,
                work_size_meta={"audio_seconds": round(len(pcm_data) / 2 / _INPUT_SAMPLE_RATE, 3)},
            )

    async def _ensure_stt_worker(self):
        """Return a stable STT worker, waiting through an active unload."""
        if not self.stt_model_id:
            return None

        from ocabra.config import settings
        from ocabra.core.model_manager import ModelStatus

        deadline = time.monotonic() + max(1, int(settings.model_load_wait_timeout_s))
        while time.monotonic() < deadline:
            state = await self._model_manager.get_state(self.stt_model_id)
            if state is not None and state.status == ModelStatus.UNLOADING:
                await asyncio.sleep(0.1)
                continue

            worker = self._worker_pool.get_worker(self.stt_model_id)
            if worker is not None and (state is None or state.status == ModelStatus.LOADED):
                await self._set_model_status("stt", self.stt_model_id, "ready")
                return worker

            # Evicted or unloading mid-session: say so, the turn waits for it.
            await self._set_model_status("stt", self.stt_model_id, "loading")
            try:
                await self._model_manager.load(self.stt_model_id)
            except Exception as exc:  # noqa: BLE001 - retry until bounded deadline
                logger.info(
                    "realtime_stt_load_wait",
                    session_id=self._session_id,
                    model_id=self.stt_model_id,
                    error=str(exc),
                )
                await asyncio.sleep(0.1)
                continue

            worker = self._worker_pool.get_worker(self.stt_model_id)
            if worker is not None:
                await self._set_model_status("stt", self.stt_model_id, "ready")
                return worker

        await self._set_model_status(
            "stt", self.stt_model_id, "failed", "could not be loaded in time"
        )
        return None

    def _filter_hallucinations(self, result: dict[str, Any]) -> None:
        """Drop hallucinated-over-silence segments from a transcription result
        (streaming only), recomputing text/words to match. Mutates ``result``."""
        segments = result.get("segments") or []
        kept = [s for s in segments if not _is_hallucinated_segment(s)]
        if len(kept) == len(segments):
            return
        keep_ranges = [(float(s.get("start") or 0.0), float(s.get("end") or 0.0)) for s in kept]
        result["segments"] = kept
        result["text"] = " ".join(str(s.get("text") or "").strip() for s in kept).strip()
        result["words"] = [
            w
            for w in (result.get("words") or [])
            if any(a <= float(w.get("start") or 0.0) <= b for a, b in keep_ranges)
        ]

    def _reconcile_speakers(self, local_embeddings: dict[str, list[float]]) -> dict[str, str]:
        """Map a segment's local pyannote labels (SPEAKER_00…) to session-global
        ``speaker_N`` ids by matching embeddings against the registry. Matching uses
        the best similarity over each speaker's exemplars (robust to intra-speaker
        variation), respects a ``num_speakers`` cap (no new speaker once reached —
        the main anti-drift guard), and only mints a new speaker above threshold."""
        mapping: dict[str, str] = {}
        for local_label, emb in local_embeddings.items():
            if not emb:
                continue
            best_id: str | None = None
            best_sim = -1.0
            for entry in self._speaker_registry:
                sim = max(
                    (_cosine(emb, ex) for ex in entry["exemplars"]),
                    default=_cosine(emb, entry["centroid"]),
                )
                if sim > best_sim:
                    best_sim, best_id = sim, entry["id"]
            at_cap = self._max_speakers > 0 and len(self._speaker_registry) >= self._max_speakers
            if best_id is not None and (best_sim >= _SPEAKER_SIM_THRESHOLD or at_cap):
                entry = next(e for e in self._speaker_registry if e["id"] == best_id)
                n = entry["count"]
                if len(entry["centroid"]) != len(emb):
                    # Solo pasa si el registro venia persistido de un modelo de
                    # diarizacion con otra dimension y at_cap ha forzado el
                    # emparejamiento. zip truncaba el centroide al mas corto y
                    # dejaba el registro corrupto para el resto de la sesion;
                    # adoptamos la geometria nueva y descartamos los ejemplares
                    # viejos, que ya no son comparables.
                    entry["centroid"] = list(emb)
                    entry["exemplars"] = []
                else:
                    entry["centroid"] = [
                        (c * n + e2) / (n + 1) for c, e2 in zip(entry["centroid"], emb, strict=True)
                    ]
                entry["count"] = n + 1
                entry["exemplars"].append(list(emb))
                if len(entry["exemplars"]) > _MAX_EXEMPLARS:
                    entry["exemplars"].pop(0)
                mapping[local_label] = best_id
            else:
                new_id = f"speaker_{len(self._speaker_registry) + 1}"
                self._speaker_registry.append(
                    {"id": new_id, "centroid": list(emb), "count": 1, "exemplars": [list(emb)]}
                )
                mapping[local_label] = new_id
            self._last_speaker = mapping[local_label]
        return mapping

    def _save_registry(self) -> None:
        """Persist the speaker registry so a reconnecting session with the same
        conversation_id resumes the same speaker ids."""
        if not self._conversation_id:
            return
        _REGISTRY_STORE[self._conversation_id] = {
            "registry": self._speaker_registry,
            "last": self._last_speaker,
            "ts": time.time(),
        }

    def _load_registry(self) -> None:
        if not self._conversation_id:
            return
        now = time.time()
        _prune_registry_store(now)
        stored = _REGISTRY_STORE.get(self._conversation_id)
        if stored and now - stored.get("ts", 0.0) <= _REGISTRY_TTL_S:
            self._speaker_registry = stored["registry"]
            self._last_speaker = stored.get("last")
            logger.info(
                "realtime_speaker_registry_resumed",
                conversation_id=self._conversation_id,
                speakers=len(self._speaker_registry),
            )

    def _start_partial(self) -> None:
        """Begin emitting partial hypotheses for the current (uncommitted) segment."""
        if not self.transcription_only or self._partial_task is not None:
            return
        self._partial_item_id = _new_item_id()
        self._partial_prev_words = []
        self._partial_emitted = []
        self._partial_task = asyncio.create_task(
            self._partial_loop(self._partial_item_id), name="realtime-partial-stt"
        )

    async def _stop_partial(self) -> None:
        task = self._partial_task
        self._partial_task = None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task

    async def _partial_loop(self, item_id: str) -> None:
        """Re-transcribe the growing buffer on an interval and emit the newly
        stable word-prefix as ``input_audio_transcription.delta`` (LocalAgreement-2:
        a word is committed once two consecutive hypotheses agree on it)."""
        last_buf_len = -1
        stagnant_ticks = 0
        try:
            while True:
                await asyncio.sleep(_PARTIAL_INTERVAL_S)
                # Guard A — Starlette normally raises on the main receive_text
                # loop when the client disconnects, but a half-closed TCP (no
                # FIN delivered, e.g. network drop or client crash) leaves this
                # background task spinning forever on a dead buffer. Check the
                # WS state directly and bail.
                if self.ws.client_state != WebSocketState.CONNECTED:
                    logger.info(
                        "realtime_partial_abort_ws_closed",
                        session_id=self._session_id,
                    )
                    return
                if not self._stt_ready.is_set():
                    continue  # no partials until the model finishes cold-loading
                buf = bytes(self.audio_buffer)
                # Guard B — detect a dead peer that stopped sending audio: if
                # the buffer length hasn't grown over ``_PARTIAL_STAGNANT_MAX``
                # consecutive ticks, assume the client is gone and release the
                # whisper worker.
                if len(buf) == last_buf_len:
                    stagnant_ticks += 1
                    if stagnant_ticks >= _PARTIAL_STAGNANT_MAX:
                        logger.info(
                            "realtime_partial_abort_idle",
                            session_id=self._session_id,
                            buffer_bytes=len(buf),
                            idle_ticks=stagnant_ticks,
                        )
                        return
                    continue
                stagnant_ticks = 0
                last_buf_len = len(buf)
                if len(buf) < _PARTIAL_MIN_BYTES:
                    continue
                text = await self._transcribe(buf)
                words = text.split()
                if not words:
                    continue
                # Skip partials that are just a known filler (Whisper silence
                # hallucination) so the live preview doesn't flicker "Gracias/Adiós".
                if (
                    self._suppress_hallucinations
                    and _normalize_phrase(text) in _HALLUCINATION_PHRASES
                ):
                    continue
                stable = _common_prefix(self._partial_prev_words, words)
                self._partial_prev_words = words
                if len(stable) > len(self._partial_emitted):
                    delta_words = stable[len(self._partial_emitted) :]
                    self._partial_emitted = stable
                    await self._send_event(
                        "conversation.item.input_audio_transcription.delta",
                        item_id=item_id,
                        content_index=0,
                        delta=" ".join(delta_words) + " ",
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — partials must never kill the session
            logger.warning("realtime_partial_error", error=str(exc))

    # ── LLM streaming ───────────────────────────────────────────────────

    async def _stream_llm(
        self,
        messages: list[dict[str, Any]],
        *,
        response_overrides: dict[str, Any] | None = None,
    ) -> AsyncIteratorWrapper:
        """Stream the LLM response via the shared chat-completions pipeline.

        Routes through :meth:`WorkerPool.forward_stream` so the same code path
        as ``/v1/chat/completions`` is reused (Ollama URL resolution, reasoning
        field normalisation). Native-audio LLMs receive the
        message verbatim — including ``input_audio`` content parts.

        ``to_backend_body`` — the SAME translation chat.py/completions.py use
        — is reused here too (2026-10-30; previously this hand-built a bare
        ``{model, messages, stream}`` body, silently dropping every
        generation param a client could set: temperature, max_tokens, tools,
        reasoning_effort, reasoning_budget). Reusing it means Realtime
        inherits the backend-specific reasoning_effort/reasoning_budget/
        thinking-disable translation for free instead of reimplementing it.

        Yields dicts tagged by ``type``:
          - ``{"type": "content", "text": str}`` — a text delta.
          - ``{"type": "tool_call_delta", "index": int, "id": str|None,
            "name": str|None, "arguments_delta": str}`` — a fragment of a
            streamed tool call; ``id``/``name`` are only present on the first
            fragment for a given ``index`` (matches OpenAI's own streaming
            tool-call shape).
          - ``{"type": "finish", "reason": str|None}`` — end of this
            response's stream (``finish_reason`` from the backend, e.g.
            ``"stop"``/``"tool_calls"``/``"length"``).
        """
        started_at = datetime.now(UTC)
        started_monotonic = time.monotonic()
        status_code = 200
        error_message: str | None = None
        input_tokens = _message_word_count(messages)
        output_tokens = 0
        # For the voice wait estimate (core/realtime_wait_stats): how long the
        # first word took and how much the model reasoned before it, for
        # turns whose model was already loaded.
        reasoning_deltas = 0
        sent_monotonic: float | None = None
        first_output_ms: int | None = None
        loaded_here = False
        effort = "default"
        line_buf = b""
        skip_next_data = False
        tool_call_names: dict[int, str] = {}  # index -> name, for stats/logging only
        try:
            worker = self._worker_pool.get_worker(self.llm_worker_key)
            if not worker:
                loaded_here = True
                try:
                    if self.llm_worker_key != self.llm_model_id:
                        from ocabra.core.inference.loading import ensure_worker_loaded

                        await ensure_worker_loaded(
                            self._model_manager,
                            self.llm_model_id,
                            self.llm_worker_key,
                            self._llm_load_overrides,
                            preferred_gpu=self._llm_preferred_gpu,
                            load_policy=self._llm_load_policy,
                        )
                    else:
                        await self._model_manager.load(self.llm_worker_key)
                    worker = self._worker_pool.get_worker(self.llm_worker_key)
                except Exception as exc:
                    status_code = 503
                    error_message = str(exc)
                    logger.warning(
                        "realtime_llm_load_failed",
                        model_id=self.llm_worker_key,
                        error=error_message,
                    )
                if not worker:
                    status_code = 503
                    error_message = error_message or "LLM worker unavailable"
                    logger.warning("realtime_llm_worker_missing", model_id=self.llm_worker_key)
                    return

            state = await self._model_manager.get_state(self.llm_worker_key)
            if not state:
                status_code = 503
                error_message = "LLM state unavailable"
                logger.warning("realtime_llm_state_missing", model_id=self.llm_worker_key)
                return

            from ocabra.core.inference.reasoning import to_backend_body

            raw_body: dict[str, Any] = {"messages": messages, "stream": True}
            gen = {**self._generation_defaults(), **(response_overrides or {})}
            if gen.get("temperature") is not None:
                raw_body["temperature"] = gen["temperature"]
            if gen.get("max_response_output_tokens") is not None:
                raw_body["max_tokens"] = gen["max_response_output_tokens"]
            if gen.get("reasoning_effort") is not None:
                raw_body["reasoning_effort"] = gen["reasoning_effort"]
            if gen.get("reasoning_budget") is not None:
                raw_body["reasoning_budget"] = gen["reasoning_budget"]
            effort = str(raw_body.get("reasoning_effort") or "default").lower()
            tools = gen.get("tools")
            if tools:
                raw_body["tools"] = _realtime_tools_to_chat_format(tools)
                raw_body["tool_choice"] = gen.get("tool_choice") or "auto"
            if self._agent_stream is not None:
                # Agent tools (MCP, subagents) run server-side inside the
                # loop; only the session's own functions come back as
                # tool_calls. Each hop goes through the normal pipeline.
                source = self._agent_stream(messages, raw_body)
            else:
                # Through the fair-share gate like every other request (until
                # 0.193 a Realtime turn without an agent skipped it: it was not
                # counted, and waited in llama-server's own FIFO).
                source = self._worker_pool.forward_stream(
                    self.llm_worker_key,
                    "/v1/chat/completions",
                    to_backend_body(state, raw_body),
                    **self._gate_args(state),
                )

            sent_monotonic = time.monotonic()
            async for chunk in source:
                if self._cancel_event.is_set():
                    status_code = 499
                    error_message = "Realtime response cancelled"
                    break
                line_buf += chunk
                while b"\n" in line_buf:
                    raw_line, line_buf = line_buf.split(b"\n", 1)
                    line = raw_line.rstrip(b"\r").decode("utf-8", errors="ignore")
                    if line.startswith("event: "):
                        # oCabra agent progress (``progress_events``): its
                        # tools start / finish. Only the name matters here.
                        sse_event = line[7:].strip()
                        if sse_event == "ocabra.tool_started":
                            yield {"type": "tool_running"}
                        elif sse_event == "ocabra.tool_result":
                            yield {"type": "tool_done"}
                        skip_next_data = sse_event.startswith("ocabra.")
                        continue
                    if not line.startswith("data: "):
                        continue
                    if skip_next_data:
                        skip_next_data = False  # the payload of that event
                        continue
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        return
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(data, dict) and data.get("error"):
                        err = data["error"]
                        raise RuntimeError(
                            str(err.get("message") if isinstance(err, dict) else err)
                        )
                    choices = data.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    if delta.get("reasoning_content") or delta.get("reasoning"):
                        reasoning_deltas += 1
                        yield {"type": "reasoning"}
                    content = delta.get("content")
                    if content:
                        output_tokens += len(content.split())
                        if first_output_ms is None and sent_monotonic is not None:
                            first_output_ms = int((time.monotonic() - sent_monotonic) * 1000)
                        yield {"type": "content", "text": content}
                    if delta.get("tool_calls") and first_output_ms is None and sent_monotonic:
                        first_output_ms = int((time.monotonic() - sent_monotonic) * 1000)
                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", 0)
                        fn = tc.get("function") or {}
                        name = fn.get("name")
                        if name:
                            tool_call_names[idx] = name
                        yield {
                            "type": "tool_call_delta",
                            "index": idx,
                            "id": tc.get("id"),
                            "name": name,
                            "arguments_delta": fn.get("arguments") or "",
                        }
                    finish_reason = choices[0].get("finish_reason")
                    if finish_reason:
                        yield {"type": "finish", "reason": finish_reason}
        except asyncio.CancelledError:
            status_code = 499
            error_message = "Realtime request cancelled"
            raise
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            error_message = str(exc)
            logger.warning("realtime_llm_http_error", status=exc.response.status_code)
            self._last_llm_error = (status_code, error_message[:300])
        except Exception as exc:
            status_code = getattr(exc, "status_code", None) or 502
            error_message = str(exc)
            logger.warning("realtime_llm_stream_error", error=error_message)
            self._last_llm_error = (status_code, error_message[:300])
        finally:
            await self._record_request(
                model_id=self.llm_model_id,
                request_kind="realtime_chat",
                started_at=started_at,
                started_monotonic=started_monotonic,
                status_code=status_code,
                error_message=error_message,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                reasoning_tokens=reasoning_deltas if sent_monotonic is not None else None,
                work_size_meta=(
                    {"ttft_ms": first_output_ms, "reasoning_effort": effort}
                    if first_output_ms is not None and not loaded_here
                    else None
                ),
            )

    # ── TTS ─────────────────────────────────────────────────────────────

    async def _synthesize_and_send(
        self,
        text: str,
        response_id: str,
        item_id: str,
        speed: float | None = None,
    ) -> None:
        """Synthesize text to audio and send as response.audio.delta events."""
        if not self.tts_model_id:
            return

        started_at = datetime.now(UTC)
        started_monotonic = time.monotonic()
        status_code = 200
        error_message: str | None = None
        spoken_s: float | None = None
        try:
            # Wait for TTS to be ready (may still be loading). Once a load has
            # failed, retry it once per response and otherwise skip the audio
            # (the text still goes out) instead of waiting 60 s per sentence.
            if not self._tts_ready.is_set():
                if not self._tts_failed.is_set():
                    await self._wait_first(self._tts_ready, self._tts_failed, max_s=60)
                if not self._tts_ready.is_set():
                    if self._tts_retried_for == response_id:
                        status_code = 503
                        error_message = "TTS unavailable"
                        return
                    self._tts_retried_for = response_id
                    if not await self._load_tts_role():
                        status_code = 503
                        error_message = "TTS unavailable"
                        return

            worker = self._worker_pool.get_worker(self.tts_model_id)
            if not worker:
                await self._model_manager.load(self.tts_model_id)
                worker = self._worker_pool.get_worker(self.tts_model_id)
            if not worker:
                status_code = 503
                error_message = "TTS worker unavailable"
                logger.warning("realtime_tts_worker_missing", model_id=self.tts_model_id)
                return

            url = f"http://127.0.0.1:{worker.port}/synthesize"

            # WAV, not raw PCM: the header carries the TTS's real rate. Raw
            # "pcm" from piper is 22.05 kHz and was sent as if it were 24 kHz,
            # so every answer played ~9 % fast and high (2026-11-16).
            if speed is None:
                speed = await self._effective_speed()
            payload = {
                "input": text,
                "voice": self.voice,
                "response_format": "wav",
                "speed": speed,
            }

            # Shared TTS cache (core/tts_cache.py): with ``tts_cache`` the
            # session reuses phrases it already said and keeps its short ones.
            from ocabra.core.tts_cache import get_tts_cache

            tts_cache = get_tts_cache()
            key = self._tts_cache_key(text, speed)
            cached = await tts_cache.get(key) if self.tts_cache else None
            if cached is not None:
                audio_bytes = cached[0]
            else:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    resp = await client.post(url, json=payload)
                    resp.raise_for_status()
                    audio_bytes = resp.content
                if (
                    self.tts_cache
                    and audio_bytes
                    and len(text.split()) <= self._tts_cache_max_words
                ):
                    await tts_cache.put(key, audio_bytes, "audio/wav")

            if not audio_bytes:
                return
            audio_bytes, spoken_s = self._encode_tts_audio(audio_bytes)
            await self._send_audio(audio_bytes, response_id, item_id)

        except TimeoutError:
            status_code = 503
            error_message = "TTS model load timeout"
            logger.warning("realtime_tts_load_timeout", model_id=self.tts_model_id)
        except asyncio.CancelledError:
            status_code = 499
            error_message = "Realtime request cancelled"
            raise
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            error_message = str(exc)
            logger.warning("realtime_tts_error", error=error_message)
        except Exception as exc:
            status_code = 502
            error_message = str(exc)
            logger.warning("realtime_tts_error", error=error_message)
        finally:
            await self._record_request(
                model_id=self.tts_model_id,
                request_kind="realtime_tts",
                started_at=started_at,
                started_monotonic=started_monotonic,
                status_code=status_code,
                error_message=error_message,
                input_tokens=len(text.split()),
                output_tokens=0,
                work_size_meta={
                    "text_chars": len(text),
                    **({"audio_seconds": spoken_s} if spoken_s else {}),
                },
            )

    # ── Message helpers ─────────────────────────────────────────────────

    def _tts_cache_key(self, text: str, speed: float = 1.0) -> str:
        """Shared TTS cache key of a sentence in this session's voice (WAV)."""
        from ocabra.core.tts_cache import cache_key

        return cache_key(
            kind="realtime-wav",
            model=self.tts_model_id,
            voice=self.voice,
            text=text.strip(),
            speed=round(float(speed), 3),
        )

    def _known_speed(self) -> float:
        """The session's speed without waiting on the profile registry (for
        the snapshot): the client's, the TTS profile's once looked up, or
        the realtime default."""
        from ocabra.config import settings

        if self.speed is not None:
            return self.speed
        profile_speed = self._profile_speed.get(self.tts_model_id or "")
        if profile_speed is not None:
            return profile_speed
        return _tts_speed(settings.realtime_default_tts_speed) or 1.0

    async def _effective_speed(self, override: Any = None) -> float:
        """Voice speed of a synthesis: the response's ``speed``, else the
        session's, else the TTS profile's ``request_defaults.speed`` (what
        ``/v1/audio/speech`` uses for that voice), else
        ``realtime_default_tts_speed``. Until 0.190.5 it was always 1.0."""
        from ocabra.config import settings

        for value in (override, self.speed):
            speed = _tts_speed(value)
            if speed is not None:
                return speed
        model = self.tts_model_id or ""
        if model not in self._profile_speed:
            found: float | None = None
            registry = self._profile_registry
            lister = getattr(registry, "list_by_model", None) if registry is not None else None
            if model and callable(lister):
                try:
                    profiles = await lister(model)
                    profile = next(
                        (p for p in profiles if getattr(p, "is_default", False)), None
                    ) or (profiles[0] if profiles else None)
                    defaults = getattr(profile, "request_defaults", None) or {}
                    found = (
                        _tts_speed(defaults.get("speed")) if isinstance(defaults, dict) else None
                    )
                except Exception:  # noqa: BLE001 - the setting below is the fallback
                    found = None
            self._profile_speed[model] = found
        if self._profile_speed[model] is not None:
            return self._profile_speed[model]
        return _tts_speed(settings.realtime_default_tts_speed) or 1.0

    def _encode_tts_audio(self, audio_bytes: bytes) -> tuple[bytes, float | None]:
        """TTS output (WAV, or raw PCM at the default rate) in the session's
        output format; also the seconds it lasts."""
        parsed = split_wav(audio_bytes)
        if parsed is None:
            # A worker that ignored the format: raw PCM at the default rate.
            pcm, src_rate = audio_bytes, _SAMPLE_RATE
        else:
            pcm, src_rate = parsed
        encoder = OutputAudioEncoder(self.output_audio_format, self.output_audio_rate, src_rate)
        spoken_s = round(len(pcm) / 2 / src_rate, 3) if src_rate else None
        return encoder.feed(pcm), spoken_s

    async def _send_audio(
        self,
        audio_bytes: bytes,
        response_id: str,
        item_id: str,
        *,
        filler: bool = False,
        cue: bool = False,
    ) -> None:
        """Send encoded audio as ``response.audio.delta`` chunks (~0.5 s each).

        ``filler``: babble while thinking (``thinking_audio``); the chunks
        carry ``filler: true`` so a client can tell them from the answer.
        """
        chunk_size = max(
            160, bytes_per_second(self.output_audio_format, self.output_audio_rate) // 2
        )
        async with self._audio_lock:
            for i in range(0, len(audio_bytes), chunk_size):
                if self._cancel_event.is_set():
                    break
                chunk = audio_bytes[i : i + chunk_size]
                await self._send_event(
                    "response.audio.delta",
                    response_id=response_id,
                    item_id=item_id,
                    content_index=0,
                    delta=base64.b64encode(chunk).decode("ascii"),
                    **({"filler": True} if filler else {}),
                    **({"answer_cue": True} if cue else {}),
                )

    async def _filler_audio(self, phrase: str, speed: float | None = None) -> bytes | None:
        """A waiting phrase in the session's voice as PCM16 mono at the output
        rate (mixed with the music and encoded by the waiting loop), cached."""
        if speed is None:
            speed = await self._effective_speed()
        key = (
            "phrase_pcm",
            self.tts_model_id,
            self.voice,
            speed,
            phrase,
            self.output_audio_rate,
        )
        if key in self._filler_cache:
            return self._filler_cache[key]
        from ocabra.core.tts_cache import get_tts_cache

        # Waiting phrases are configuration, not conversation: kept in the
        # shared TTS cache so every session (and a restart) has them ready.
        shared = get_tts_cache()
        shared_key = self._tts_cache_key(phrase, speed)
        cached = await shared.get(shared_key)
        if cached is not None:
            wav = cached[0]
        else:
            if not self.tts_model_id or not self._tts_ready.is_set():
                return None
            worker = self._worker_pool.get_worker(self.tts_model_id)
            if not worker:
                return None
            try:
                async with httpx.AsyncClient(timeout=20.0) as client:
                    resp = await client.post(
                        f"http://127.0.0.1:{worker.port}/synthesize",
                        json={
                            "input": phrase,
                            "voice": self.voice,
                            "response_format": "wav",
                            "speed": speed,
                        },
                    )
                    resp.raise_for_status()
            except Exception as exc:  # noqa: BLE001 - a missing phrase is only silence
                logger.info("realtime_filler_synth_failed", error=str(exc)[:200])
                return None
            wav = resp.content
            await shared.put(shared_key, wav, "audio/wav")
        parsed = split_wav(wav)
        pcm, src_rate = parsed if parsed is not None else (wav, _SAMPLE_RATE)
        audio = OutputAudioEncoder(PCM16, self.output_audio_rate, src_rate).feed(pcm)
        self._filler_cache[key] = audio
        return audio

    async def _adaptive_loop_pcm(self, stage: str) -> bytes:
        """Raw PCM16 8 s loop of one waiting state at the output rate, cached."""
        from ocabra.core.realtime_thinking_sounds import adaptive_stage_pcm16

        key = ("adaptive", stage, self.output_audio_rate)
        if key not in self._filler_cache:
            self._filler_cache[key] = await asyncio.to_thread(
                adaptive_stage_pcm16, stage, self.output_audio_rate
            )
        return self._filler_cache[key]

    async def _thinking_loop_audio(self, sound: str) -> bytes:
        """The synthetic thinking loop (``music``/``tone``) as PCM16 mono at the
        output rate, cached; the waiting loop mixes and encodes it."""
        from ocabra.core.realtime_thinking_sounds import thinking_sound_pcm16

        key = ("loop_pcm", sound, self.output_audio_rate)
        if key not in self._filler_cache:
            self._filler_cache[key] = await asyncio.to_thread(
                thinking_sound_pcm16, sound, self.output_audio_rate
            )
        return self._filler_cache[key]

    async def _library_track(self, name: str) -> bytes | None:
        """A music library track at the output rate, or None if it is gone."""
        from ocabra.core.realtime_music import track_pcm

        return await asyncio.to_thread(track_pcm, name, self.output_audio_rate)

    async def _next_shuffled_track(self) -> bytes | None:
        """``shuffle``: the next track of this session's shuffled order; no
        repeats until all have played, then a new order."""
        import random

        from ocabra.core.realtime_music import track_names

        for _ in range(2):
            if not self._shuffle_bag:
                names = await asyncio.to_thread(track_names)
                if not names:
                    return None
                random.shuffle(names)
                if len(names) > 1 and names[0] == self._shuffle_last:
                    names.append(names.pop(0))
                self._shuffle_bag = names
            while self._shuffle_bag:
                name = self._shuffle_bag.pop(0)
                pcm = await self._library_track(name)
                if pcm:
                    self._shuffle_last = name
                    return pcm
        return None

    async def _waiting_bed(self, sound: str) -> Any:
        """The background of a wait (``realtime_waiting_mix``), or None.

        Never fails the turn: a missing or broken library track (or any error
        building the bed) falls back to the synthetic ``music``, and if that
        fails too, to no background (phrases only).
        """
        from ocabra.core.realtime_waiting_mix import GuardedBed, LoopBed

        async def music_bed() -> Any:
            pcm = await self._thinking_loop_audio("music")
            return LoopBed(pcm) if pcm else None

        try:
            bed = await self._build_waiting_bed(sound)
        except Exception as exc:  # noqa: BLE001 - the wait must go on
            logger.warning("realtime_waiting_bed_failed", sound=sound, error=str(exc)[:200])
            try:
                bed = await music_bed()
            except Exception as exc2:  # noqa: BLE001
                logger.warning("realtime_waiting_fallback_failed", error=str(exc2)[:200])
                return None
        return GuardedBed(bed, music_bed) if bed is not None else None

    async def _build_waiting_bed(self, sound: str) -> Any:
        from ocabra.core.realtime_waiting_mix import LoopBed, StageBed, TrackBed

        async def music_pcm() -> bytes:
            return await self._thinking_loop_audio("music")

        if sound == "adaptive":
            return StageBed(self._adaptive_loop_pcm)
        if sound == "shuffle":
            first = await self._next_shuffled_track()
            if first is None:
                logger.warning("realtime_music_library_empty", fallback="music")
                return LoopBed(await self._thinking_loop_audio("music"))
            queue = [first]

            async def shuffled() -> bytes | None:
                return queue.pop() if queue else await self._next_shuffled_track()

            return TrackBed(shuffled, music_pcm)
        if sound.startswith("file:"):
            name = sound[5:]
            if not await self._library_track(name):
                logger.warning("realtime_music_track_missing", track=name, fallback="music")
                return LoopBed(await self._thinking_loop_audio("music"))

            async def same() -> bytes | None:
                return await self._library_track(name)

            return TrackBed(same, music_pcm)
        if sound in ("music", "tone"):
            return LoopBed(await self._thinking_loop_audio(sound))
        return None

    async def _prepare_waiting_sounds(self) -> None:
        """Synthesize/generate the waiting sounds before they are needed.

        Done on the fly they took about as long as a short think (the first
        phrase synthesis plus generating the music): by the time they were
        ready the answer had started and nothing played (2026-12-08). Called
        once the TTS is warm and again when the session changes them.
        """
        if self.thinking_audio != "on" or "audio" not in self.modalities:
            return
        try:
            for phrase in self.thinking_phrases:
                await self._filler_audio(phrase)
            if self.thinking_sound == "adaptive":
                from ocabra.core.realtime_thinking_sounds import STAGES

                for stage in STAGES:
                    await self._adaptive_loop_pcm(stage)
            elif self.thinking_sound in ("music", "tone"):
                await self._thinking_loop_audio(self.thinking_sound)
            elif self.thinking_sound.startswith("file:"):
                await self._library_track(self.thinking_sound[5:])
            for phrase in (self.status_phrases or {}).values():
                await self._filler_audio(phrase)
            if self.answer_cue != "none":
                from ocabra.core.realtime_thinking_sounds import answer_cue_pcm16

                await asyncio.to_thread(answer_cue_pcm16, self.answer_cue, self.output_audio_rate)
            if self.error_cue != "none":
                from ocabra.core.realtime_thinking_sounds import error_cue_pcm16

                await asyncio.to_thread(error_cue_pcm16, self.error_cue, self.output_audio_rate)
        except Exception as exc:  # noqa: BLE001 - it would just be done later
            logger.info("realtime_waiting_sounds_prepare_failed", error=str(exc)[:200])

    async def _thinking_filler(
        self,
        response_id: str,
        item_id: str,
        answer_started: asyncio.Event,
        thinking: asyncio.Event,
        *,
        audio: bool = True,
        mode: str = "off",
        phrases: list[str] | None = None,
        interval_s: float = 8.0,
        sound: str = "none",
        source: str = "waiting",
        played: list[bool] | None = None,
        speed: float | None = None,
        stage: _WaitStage | None = None,
        status_phrases: dict[str, str] | None = None,
        start_delay_s: float = 1.0,
        quiet_s: float = 0.0,
        duck_db: float | None | str = "session",
        phrase_gain_db: float | None = None,
    ) -> None:
        """Waiting sounds while no answer text has come out (``thinking_audio=on``).

        After ~1 s without text (reasoning, a long prefill): ``phrases`` in
        order, in the session's voice, the first at once and each next one
        ``interval_s`` after the previous ends (none more once used up); in
        between, ``sound`` (soft elevator music, a chime, or silence). Stops
        at the first words, a cancel or ``realtime_thinking_max_s``. Audio
        goes out at playback speed, at most ~0.5 s ahead, so it stops almost
        as soon as the answer starts (a burst would leave minutes queued in
        the client). Chunks carry ``filler: true``. ``response.thinking`` is
        sent whether or not there is sound.

        ``sound="adaptive"``: the music follows ``stage`` (one mix per state,
        crossfaded at the same point of the loop), and with ``status_phrases``
        each state that has a text says it once on entering it. The generic
        ``phrases`` wait until the turn is past transcription.
        """
        from ocabra.config import settings

        try:
            await asyncio.wait_for(answer_started.wait(), timeout=start_delay_s)
            return
        except TimeoutError:
            pass
        if not thinking.is_set():
            thinking.set()
            await self._send_event(
                "response.thinking", response_id=response_id, status="started", source=source
            )
        if not audio or mode != "on":
            return
        # The answer is expected soon (``thinking_min_wait_s``): no music or
        # phrases unless the wait turns out longer than that, or reaches a
        # state that is long by nature (loading, queued).
        hold_until = time.monotonic() + max(0.0, quiet_s - start_delay_s)
        while time.monotonic() < hold_until:
            if answer_started.is_set() or self._cancel_event.is_set():
                return
            if stage is not None and stage.value in _LONG_STAGES:
                break
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    answer_started.wait(), timeout=min(0.1, hold_until - time.monotonic())
                )
        if answer_started.is_set():
            return

        from ocabra.core.realtime_waiting_mix import Ducker, apply_gain, db_to_gain, mix

        rate = self.output_audio_rate
        started = time.monotonic()
        sent_s = 0.0  # audio queued so far, in seconds since ``started``
        pending = list(phrases or [])
        next_phrase_at = 0.0  # in the same timeline as ``sent_s``
        adaptive = sound == "adaptive"
        max_s = float(settings.realtime_thinking_max_s)
        # Everything is mixed as PCM16 mono at the output rate and encoded
        # last, chunk by chunk: the music can drop under a phrase instead of
        # stopping, and the phrases can sit below the answer's level.
        chunk_bytes = int(rate * 0.25) * 2
        chunk_s = chunk_bytes / 2 / rate
        encoder = OutputAudioEncoder(self.output_audio_format, rate, rate)
        bed = await self._waiting_bed(sound)
        duck = self.thinking_duck_db if duck_db == "session" else duck_db
        ducker = Ducker(duck) if (bed is not None and duck is not None) else None
        gain = db_to_gain(
            self.thinking_phrase_gain_db if phrase_gain_db is None else phrase_gain_db
        )
        phrase_pcm = b""
        phrase_pos = 0
        said: set[str] = set()

        def stopped() -> bool:
            return answer_started.is_set() or self._cancel_event.is_set()

        async def start_phrase(text: str, at_s: float) -> float:
            """Queue a phrase; returns when it ends (timeline of ``sent_s``)."""
            nonlocal phrase_pcm, phrase_pos
            clip = await self._filler_audio(text, speed)
            if not clip:
                return at_s
            phrase_pcm = apply_gain(clip, gain)
            phrase_pos = 0
            return at_s + len(phrase_pcm) / 2 / rate

        while not stopped() and time.monotonic() - started < max_s:
            now = time.monotonic() - started
            if sent_s - now > 0.5:
                # Enough queued: wait for it to play (or for the answer).
                try:
                    await asyncio.wait_for(answer_started.wait(), timeout=sent_s - now - 0.4)
                except TimeoutError:
                    pass
                continue
            current = (stage.value if stage is not None else None) or "reasoning"
            at = max(sent_s, now)
            if phrase_pos >= len(phrase_pcm):
                if status_phrases and current not in said and status_phrases.get(current):
                    # Entering a state with its own phrase («estoy cargando»).
                    said.add(current)
                    ends = await start_phrase(status_phrases[current], at)
                    next_phrase_at = max(next_phrase_at, ends + interval_s)
                else:
                    phrases_ready = not adaptive or current not in ("transcribing", "stt_loading")
                    if pending and phrases_ready and at >= next_phrase_at:
                        ends = await start_phrase(pending.pop(0), at)
                        next_phrase_at = ends + interval_s
                if stopped():
                    break
            phrase_active = phrase_pos < len(phrase_pcm)
            voice = phrase_pcm[phrase_pos : phrase_pos + chunk_bytes] if phrase_active else b""
            phrase_pos += len(voice)
            if bed is None:
                if not voice:
                    if not pending and not (
                        status_phrases
                        and any(k not in said and v for k, v in status_phrases.items())
                    ):
                        return  # no sound and no phrases left: nothing more to play
                    # Silence until the next phrase (or the answer, or a state).
                    try:
                        await asyncio.wait_for(
                            answer_started.wait(),
                            timeout=max(0.05, min(0.5, next_phrase_at - now)),
                        )
                    except TimeoutError:
                        pass
                    continue
                chunk = voice
            elif voice and ducker is None:
                # ``thinking_duck_db="pause"``: the music waits for the phrase.
                chunk = voice
            else:
                music = await bed.next(chunk_bytes, current)
                if ducker is not None:
                    music = ducker.apply(music, bool(voice), chunk_s)
                chunk = mix(music, voice) if voice else music
            out = encoder.feed(chunk)
            self._filler_played_for = response_id
            if played is not None:
                played.append(True)
            if out:
                await self._send_audio(out, response_id, item_id, filler=True)
            sent_s = at + len(chunk) / 2 / rate

    async def _send_answer_cue(self, cue: str, response_id: str, item_id: str) -> None:
        """The ``answer_cue`` sound right before the first words of the answer."""
        if cue == "none":
            return
        from ocabra.core.realtime_thinking_sounds import answer_cue_pcm16

        key = ("cue", cue, self.output_audio_format, self.output_audio_rate)
        if key not in self._filler_cache:
            pcm = await asyncio.to_thread(answer_cue_pcm16, cue, self.output_audio_rate)
            encoder = OutputAudioEncoder(
                self.output_audio_format, self.output_audio_rate, self.output_audio_rate
            )
            self._filler_cache[key] = encoder.feed(pcm) if pcm else b""
        if self._filler_cache[key]:
            await self._send_audio(self._filler_cache[key], response_id, item_id, cue=True)

    async def _end_failed_response(
        self,
        response_id: str,
        item_id: str | None = None,
        cue: str = "none",
        status_phrases: dict[str, str] | None = None,
    ) -> None:
        """Close a failed response; with audio, ``error_cue`` (two descending
        notes) and the «error» status phrase say so instead of silence."""
        if item_id and "audio" in self.modalities and not self._cancel_event.is_set():
            with suppress(Exception):
                if cue != "none":
                    from ocabra.core.realtime_thinking_sounds import error_cue_pcm16

                    key = ("error_cue", cue, self.output_audio_format, self.output_audio_rate)
                    if key not in self._filler_cache:
                        pcm = await asyncio.to_thread(error_cue_pcm16, cue, self.output_audio_rate)
                        encoder = OutputAudioEncoder(
                            self.output_audio_format,
                            self.output_audio_rate,
                            self.output_audio_rate,
                        )
                        self._filler_cache[key] = encoder.feed(pcm) if pcm else b""
                    if self._filler_cache[key]:
                        await self._send_audio(
                            self._filler_cache[key], response_id, item_id, filler=True
                        )
                phrase = (status_phrases or {}).get("error")
                if phrase:
                    clip = await self._filler_audio(phrase)
                    if clip:
                        from ocabra.core.realtime_waiting_mix import apply_gain, db_to_gain

                        clip = apply_gain(clip, db_to_gain(self.thinking_phrase_gain_db))
                        encoder = OutputAudioEncoder(
                            self.output_audio_format,
                            self.output_audio_rate,
                            self.output_audio_rate,
                        )
                        await self._send_audio(
                            encoder.feed(clip), response_id, item_id, filler=True
                        )
        await self._send_event(
            "response.done",
            response={"id": response_id, "status": "failed", "output": []},
        )

    async def _end_thinking(
        self, response_id: str, thinking: asyncio.Event, done: list[bool]
    ) -> None:
        """``response.thinking`` done, once, if it was started."""
        if thinking.is_set() and not done:
            done.append(True)
            await self._send_event("response.thinking", response_id=response_id, status="done")

    def _build_llm_messages(self, instructions_override: str | None = None) -> list[dict[str, Any]]:
        """Build the messages array for the LLM, including system instructions.

        Conversation entries may carry either plain ``content`` strings (STT
        path) or a list of OpenAI-style content parts (native-audio path —
        ``input_audio``). Both forms are forwarded verbatim. Each entry also
        carries an ``id`` (used for ``conversation.item.delete``/matching
        SSE events to their item) that must NOT reach the backend chat
        endpoint — stripped here, not at append time, so the rest of the
        session code can keep treating ``self.conversation`` entries as
        plain chat messages with one extra key.
        """
        messages: list[dict[str, Any]] = []

        instructions = instructions_override or self.instructions
        if instructions:
            messages.append({"role": "system", "content": instructions})

        messages.extend(
            {k: v for k, v in entry.items() if k != "id"} for entry in self.conversation
        )
        return messages

    def _generation_defaults(self) -> dict[str, Any]:
        """Session-level generation params, as a plain dict so
        ``_stream_llm`` can merge per-turn ``response.create`` overrides on
        top with ``{**defaults, **overrides}`` without a dozen ``if``s."""
        return {
            "temperature": self.temperature,
            "max_response_output_tokens": self.max_response_output_tokens,
            "reasoning_effort": self.reasoning_effort,
            "reasoning_budget": self.reasoning_budget,
            "tools": self.tools,
            "tool_choice": self.tool_choice,
        }

    def _buffer_duration_ms(self) -> int:
        """Calculate the duration of the audio buffer in milliseconds."""
        num_samples = len(self.audio_buffer) // _SAMPLE_WIDTH
        return int((num_samples / _INPUT_SAMPLE_RATE) * 1000)

    def _session_snapshot(self) -> dict[str, Any]:
        """Return the effective session configuration.

        Beta fields at the root plus, for GA clients, the GA shape
        (``type``, ``output_modalities`` and ``audio.input``/``.output``),
        so either dialect reads back what is really in force.
        """
        snapshot = self._session_snapshot_beta()
        if self._dialect_ga:
            snapshot["type"] = "transcription" if self.transcription_only else "realtime"
            snapshot["output_modalities"] = ["audio"] if "audio" in self.modalities else ["text"]
            snapshot["audio"] = {
                "input": {
                    "format": ga_format(self.input_audio_format, self.input_audio_rate),
                    "transcription": snapshot["input_audio_transcription"],
                    "turn_detection": snapshot["turn_detection"],
                },
                "output": {
                    "format": ga_format(self.output_audio_format, self.output_audio_rate),
                    "voice": self.voice,
                    "speed": snapshot["speed"],
                },
            }
        return snapshot

    def _session_snapshot_beta(self) -> dict[str, Any]:
        transcription: dict[str, Any] | None = None
        if self.stt_model_id:
            transcription = {"model": self.stt_model_id}
            if self._stt_language:
                transcription["language"] = self._stt_language
            if self._stt_prompt:
                transcription["prompt"] = self._stt_prompt
        return {
            "id": self._session_id,
            "model": self.agent_model or self.llm_model_id,
            "modalities": self.modalities,
            "instructions": self.instructions,
            "voice": self.voice,
            "speed": self._known_speed(),
            "input_audio_format": self.input_audio_format,
            "output_audio_format": self.output_audio_format,
            # oCabra extensions: the real rates in force.
            "input_audio_sample_rate": self.input_audio_rate,
            "output_audio_sample_rate": self.output_audio_rate,
            "input_audio_transcription": transcription,
            "turn_detection": (
                {
                    "type": "server_vad",
                    "threshold": self._vad.SPEECH_THRESHOLD,
                    "silence_duration_ms": self._vad.SILENCE_DURATION_MS,
                    "prefix_padding_ms": self._vad._prefix_padding_ms,
                    "create_response": self._create_response,
                    "interrupt_response": self._interrupt_response,
                }
                if self.vad_enabled
                else None
            ),
            "tools": self.tools,
            "tool_choice": self.tool_choice,
            "temperature": self.temperature,
            "max_response_output_tokens": self.max_response_output_tokens,
            # oCabra extensions (standard clients ignore unknown fields):
            "reasoning_effort": self.reasoning_effort,
            "reasoning_budget": self.reasoning_budget,
            "thinking_audio": self.thinking_audio,
            "thinking_phrases": self.thinking_phrases,
            "thinking_phrase_interval_s": self.thinking_phrase_interval_s,
            "thinking_sound": self.thinking_sound,
            "answer_cue": self.answer_cue,
            "error_cue": self.error_cue,
            "status_phrases": self.status_phrases or False,
            "thinking_min_wait_s": self.thinking_min_wait_s,
            "thinking_duck_db": "pause" if self.thinking_duck_db is None else self.thinking_duck_db,
            "thinking_phrase_gain_db": self.thinking_phrase_gain_db,
            "tts_cache": self.tts_cache,
            "input_audio_routing": self._input_audio_routing,
            "transcribe_user_audio": self._transcribe_user_audio,
        }

    # ── WebSocket event helpers ─────────────────────────────────────────

    async def _send_event(self, event_type: str, **kwargs: Any) -> None:
        """Send a server event to the client."""
        if self._dialect_ga:
            event_type = _GA_EVENT_NAMES.get(event_type, event_type)
        event: dict[str, Any] = {
            "type": event_type,
            "event_id": _new_event_id(),
        }
        event.update(kwargs)
        try:
            await self.ws.send_text(json.dumps(event))
        except Exception:
            # Connection may be closed — suppress to allow cleanup
            pass

    async def _send_error(self, message: str, code: str) -> None:
        """Send an error event to the client."""
        await self._send_event(
            "error",
            error={
                "type": "invalid_request_error",
                "code": code,
                "message": message,
            },
        )

    async def _send_session_created(self) -> None:
        """Send the initial session.created event."""
        await self._send_event(
            "session.created",
            session=self._session_snapshot(),
        )


# Type alias for the async generator used by _stream_llm.
# Python async generators don't have a named type in typing, so we use a comment.
AsyncIteratorWrapper = Any  # noqa: N816 — used only as return type hint
