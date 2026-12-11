"""Mezcla de los sonidos de espera de Realtime en PCM16 mono.

El bucle de espera (``RealtimeSession._thinking_filler``) arma cada trozo de
0,25 s mezclando un fondo («cama»: música sintética, por capas o pistas de la
biblioteca) con la frase de espera que esté sonando, y solo después lo
codifica al formato del cliente. Así la música puede bajar bajo la frase en
vez de cortarse (``thinking_duck_db``) y las frases pueden sonar más bajas que
la respuesta (``thinking_phrase_gain_db``).

Todo trabaja con PCM16 mono a la tasa de salida de la sesión.
"""

from __future__ import annotations

import math
from array import array
from collections.abc import Awaitable, Callable
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

#: Fundido de entrada de cada pista de la biblioteca y de salida al acabar.
TRACK_FADE_IN_S = 0.3
TRACK_FADE_OUT_S = 0.5
#: Lo que tarda la música en bajar bajo una frase y en volver a subir.
DUCK_DOWN_S = 0.15
DUCK_UP_S = 0.4


def db_to_gain(db: float) -> float:
    return 10.0 ** (float(db) / 20.0)


def _samples(pcm: bytes) -> array:
    out = array("h")
    out.frombytes(pcm[: len(pcm) - len(pcm) % 2])
    return out


def apply_gain(pcm: bytes, gain: float) -> bytes:
    if gain == 1.0 or not pcm:
        return pcm
    return array("h", (max(-32767, min(32767, int(s * gain))) for s in _samples(pcm))).tobytes()


def ramp(pcm: bytes, start: float, end: float) -> bytes:
    """Gain going linearly from ``start`` to ``end`` across the chunk."""
    if start == end:
        return apply_gain(pcm, start)
    samples = _samples(pcm)
    n = len(samples)
    if not n:
        return pcm
    step = (end - start) / n
    return array(
        "h",
        (max(-32767, min(32767, int(s * (start + step * i)))) for i, s in enumerate(samples)),
    ).tobytes()


def mix(bed: bytes, voice: bytes) -> bytes:
    """``bed`` + ``voice`` (the longer one sets the length), limited so the sum
    never wraps around: clipped at full scale."""
    a = _samples(bed)
    b = _samples(voice)
    n = max(len(a), len(b))
    return array(
        "h",
        (
            max(-32767, min(32767, (a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)))
            for i in range(n)
        ),
    ).tobytes()


def faded_track(pcm: bytes, rate: int) -> bytes:
    """A library track with its fade-in (and a fade-out to chain the next)."""
    samples = _samples(pcm)
    n = len(samples)
    fade_in = min(n, int(TRACK_FADE_IN_S * rate))
    fade_out = min(n - fade_in, int(TRACK_FADE_OUT_S * rate))
    for i in range(fade_in):
        samples[i] = int(samples[i] * (i / fade_in))
    for i in range(fade_out):
        j = n - 1 - i
        samples[j] = int(samples[j] * (i / fade_out))
    return samples.tobytes()


class LoopBed:
    """A synthetic loop (``music``/``tone``) played round and round."""

    def __init__(self, pcm: bytes) -> None:
        self._pcm = pcm
        self._pos = 0

    async def next(self, n: int, stage: str | None = None) -> bytes:
        if not self._pcm:
            return b"\x00" * n
        out = bytearray()
        while len(out) < n:
            take = self._pcm[self._pos : self._pos + (n - len(out))]
            out += take
            self._pos = (self._pos + len(take)) % len(self._pcm)
        return bytes(out)


class StageBed:
    """``adaptive``: one loop per waiting state, all the same length; on a
    change of state the new one continues at the same point, crossfaded."""

    def __init__(self, loop_for: Callable[[str], Awaitable[bytes]]) -> None:
        self._loop_for = loop_for
        self._pos = 0
        self._last: str | None = None

    async def next(self, n: int, stage: str | None = None) -> bytes:
        from ocabra.core.realtime_thinking_sounds import crossfade_pcm16

        current = stage or "reasoning"
        raw = await self._loop_for(current)
        if not raw:
            return b"\x00" * n

        def at(loop: bytes) -> bytes:
            chunk = loop[self._pos : self._pos + n]
            return chunk + loop[: n - len(chunk)] if len(chunk) < n else chunk

        chunk = at(raw)
        if self._last is not None and self._last != current:
            old = await self._loop_for(self._last)
            if old:
                chunk = crossfade_pcm16(at(old), chunk)
        self._last = current
        self._pos = (self._pos + n) % len(raw)
        return chunk


class TrackBed:
    """Library tracks one after another (the same one for ``file:``, the
    session's shuffle for ``shuffle``), each starting from the beginning with
    its fade-in and ending with a fade-out."""

    def __init__(
        self,
        next_track: Callable[[], Awaitable[bytes | None]],
        fallback: Callable[[], Awaitable[bytes]] | None = None,
    ) -> None:
        self._next_track = next_track
        self._fallback = fallback
        self._fallback_bed: LoopBed | None = None
        self._pcm: bytes = b""
        self._pos = 0

    async def next(self, n: int, stage: str | None = None) -> bytes:
        if self._fallback_bed is not None:
            return await self._fallback_bed.next(n, stage)
        out = bytearray()
        empty_turns = 0
        while len(out) < n:
            if self._pos >= len(self._pcm):
                self._pcm = await self._next_track() or b""
                self._pos = 0
                if not self._pcm:
                    empty_turns += 1
                    if empty_turns > 1:
                        # The track (or the whole library) is gone mid-wait:
                        # the synthetic loop from here on, not silence.
                        if self._fallback is not None:
                            logger.warning("realtime_music_track_gone", fallback="music")
                            self._fallback_bed = LoopBed(await self._fallback())
                            out += await self._fallback_bed.next(n - len(out), stage)
                        else:
                            out += b"\x00" * (n - len(out))
                        break
                    continue
            take = self._pcm[self._pos : self._pos + (n - len(out))]
            out += take
            self._pos += len(take)
        return bytes(out)


class GuardedBed:
    """Any bed that cannot fail the wait: if it raises, the ``fallback`` bed
    (the synthetic ``music``) takes over; if that fails too, silence."""

    def __init__(self, primary: Any, fallback: Callable[[], Awaitable[Any]]) -> None:
        self._primary = primary
        self._fallback = fallback
        self._fallback_bed: Any = None
        self._fallback_tried = False

    async def next(self, n: int, stage: str | None = None) -> bytes:
        if self._primary is not None:
            try:
                return await self._primary.next(n, stage)
            except Exception as exc:  # noqa: BLE001 - the wait must go on
                logger.warning(
                    "realtime_waiting_bed_failed", error=str(exc)[:200], fallback="music"
                )
                self._primary = None
        if not self._fallback_tried:
            self._fallback_tried = True
            try:
                self._fallback_bed = await self._fallback()
            except Exception as exc:  # noqa: BLE001
                logger.warning("realtime_waiting_fallback_failed", error=str(exc)[:200])
        if self._fallback_bed is not None:
            try:
                return await self._fallback_bed.next(n, stage)
            except Exception as exc:  # noqa: BLE001
                logger.warning("realtime_waiting_fallback_failed", error=str(exc)[:200])
                self._fallback_bed = None
        return b"\x00" * n


class Ducker:
    """Music level under the waiting phrases: down to ``duck_gain`` in
    ``DUCK_DOWN_S`` while a phrase plays, back to 1 in ``DUCK_UP_S``."""

    def __init__(self, duck_db: float) -> None:
        self.duck_gain = db_to_gain(min(0.0, float(duck_db)))
        self.level = 1.0

    def apply(self, bed: bytes, phrase_active: bool, chunk_s: float) -> bytes:
        target = self.duck_gain if phrase_active else 1.0
        span = 1.0 - self.duck_gain
        if span <= 0:
            return bed
        if target < self.level:
            new = max(target, self.level - span * chunk_s / DUCK_DOWN_S)
        else:
            new = min(target, self.level + span * chunk_s / DUCK_UP_S)
        out = ramp(bed, self.level, new)
        self.level = new
        return out


def parse_duck(value: object) -> float | None:
    """``thinking_duck_db``: dB the music drops under a phrase (≤ 0; 0 = it
    does not drop), or ``"pause"`` (None): the music stops while the phrase
    plays, as before 0.202."""
    if isinstance(value, str) and value.strip().lower() == "pause":
        return None
    try:
        db = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return -14.0
    if math.isnan(db):
        return -14.0
    return max(-60.0, min(0.0, db))


def parse_gain_db(value: object, default: float = -6.0) -> float:
    try:
        db = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return default if math.isnan(db) else max(-30.0, min(6.0, db))
