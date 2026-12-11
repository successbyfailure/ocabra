"""Biblioteca de música de espera de Realtime (``thinking_sound="file:…"``).

Pistas subidas desde el panel (Ajustes → General → Realtime API), guardadas
en ``realtime_music_dir`` ya convertidas: WAV mono de 16 bits a 24 kHz, con el
volumen igualado al de la música sintética (``music``), para que cambiar de
fondo no suba ni baje el volumen de la espera. Se eligen con
``thinking_sound``: ``"file:<nombre>"`` (esa pista en bucle) o ``"shuffle"``
(todas en orden mezclado por sesión).

No guarda nada de las conversaciones: son ficheros de configuración.
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import threading
import wave
from array import array
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)

STORE_RATE = 24000
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_EXTENSIONS = (".mp3", ".ogg", ".wav", ".flac", ".m4a", ".oga", ".opus")
FFMPEG_TIMEOUT_S = 120.0
#: Tope de duración de una pista (lo que sobre se corta).
MAX_TRACK_S = 15 * 60
_NAME_RE = re.compile(r"^[\w][\w .\-]{0,63}$")


class MusicLibraryError(ValueError):
    pass


def music_dir() -> Path:
    from ocabra.config import settings

    return Path(settings.realtime_music_dir)


def clean_name(name: str) -> str:
    """A track name safe as a file name (letters, digits, space, ``_ - .``)."""
    text = str(name or "").strip()
    if text.lower().endswith(".wav"):
        text = text[:-4]
    if not _NAME_RE.fullmatch(text) or text.startswith(".") or ".." in text:
        raise MusicLibraryError(
            "Nombre no válido: letras, números, espacios y _ - . (máx. 64 caracteres)"
        )
    return text


def track_path(name: str) -> Path:
    return music_dir() / f"{clean_name(name)}.wav"


def list_tracks() -> list[dict]:
    directory = music_dir()
    if not directory.is_dir():
        return []
    out = []
    for path in sorted(directory.glob("*.wav"), key=lambda p: p.stem.lower()):
        try:
            with wave.open(str(path), "rb") as wav:
                seconds = wav.getnframes() / float(wav.getframerate() or STORE_RATE)
            stat = path.stat()
        except (OSError, wave.Error, EOFError):
            continue
        out.append(
            {
                "name": path.stem,
                "seconds": round(seconds, 1),
                "bytes": stat.st_size,
                "modified": stat.st_mtime,
            }
        )
    return out


def track_names() -> list[str]:
    return [t["name"] for t in list_tracks()]


@lru_cache(maxsize=1)
def _target_rms() -> float:
    """RMS of the synthetic ``music`` loop: the level library tracks match."""
    from ocabra.core.realtime_thinking_sounds import thinking_sound_pcm16

    return _rms(thinking_sound_pcm16("music", STORE_RATE)) or 1500.0


def _rms(pcm: bytes) -> float:
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - len(pcm) % 2])
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def _normalize(pcm: bytes) -> bytes:
    """Same loudness as the synthetic music, without clipping peaks."""
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - len(pcm) % 2])
    if not samples:
        return pcm
    rms = math.sqrt(sum(s * s for s in samples) / len(samples))
    if rms <= 0:
        return pcm
    gain = _target_rms() / rms
    peak = max(abs(s) for s in samples)
    if peak * gain > 0.9 * 32767:
        gain = 0.9 * 32767 / peak
    return array("h", (int(s * gain) for s in samples)).tobytes()


async def _decode(data: bytes) -> bytes:
    """Any supported audio file → PCM16 mono at ``STORE_RATE`` (ffmpeg)."""
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-t",
        str(MAX_TRACK_S),
        "-ac",
        "1",
        "-ar",
        str(STORE_RATE),
        "-f",
        "s16le",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(data), timeout=FFMPEG_TIMEOUT_S)
    except TimeoutError as exc:
        proc.kill()
        raise MusicLibraryError("La conversión ha tardado demasiado") from exc
    if proc.returncode != 0 or not out:
        detail = err.decode("utf-8", errors="ignore").strip()[:200]
        raise MusicLibraryError(f"No se ha podido leer el audio: {detail or 'formato no válido'}")
    return out


def _write_wav(path: Path, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with wave.open(str(tmp), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(STORE_RATE)
        wav.writeframes(pcm)
    os.replace(tmp, path)


async def import_track(name: str, data: bytes, filename: str = "") -> dict:
    """Convert and store an uploaded file as track ``name`` (replaces one with
    the same name)."""
    target = track_path(name)
    if not data:
        raise MusicLibraryError("El archivo está vacío")
    if len(data) > MAX_UPLOAD_BYTES:
        raise MusicLibraryError(f"El archivo pasa de {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    ext = os.path.splitext(filename or "")[1].lower()
    if filename and ext not in ALLOWED_EXTENSIONS:
        raise MusicLibraryError("Formato no admitido: " + ", ".join(ALLOWED_EXTENSIONS))
    pcm = await _decode(data)
    pcm = await asyncio.to_thread(_normalize, pcm)
    await asyncio.to_thread(_write_wav, target, pcm)
    clear_cache()
    logger.info("realtime_music_imported", name=target.stem, seconds=len(pcm) / 2 / STORE_RATE)
    return next(t for t in list_tracks() if t["name"] == target.stem)


def rename_track(old: str, new: str) -> dict:
    source, target = track_path(old), track_path(new)
    if not source.exists():
        raise FileNotFoundError(old)
    if target.exists() and target != source:
        raise MusicLibraryError(f"Ya hay una pista llamada «{target.stem}»")
    os.replace(source, target)
    clear_cache()
    return next(t for t in list_tracks() if t["name"] == target.stem)


def delete_track(name: str) -> None:
    path = track_path(name)
    if not path.exists():
        raise FileNotFoundError(name)
    path.unlink()
    clear_cache()


#: Decoded tracks, keyed by (name, rate, mtime, size): a file replaced,
#: renamed or deleted on disk (also by hand) is never served stale, and a
#: missing one is not remembered as missing. Bounded by bytes (a 15 min track
#: at 24 kHz is ~43 MB).
_PCM_CACHE: OrderedDict[tuple, bytes] = OrderedDict()
_PCM_CACHE_MAX_BYTES = 128 * 1024 * 1024
_pcm_cache_lock = threading.Lock()


def clear_cache() -> None:
    with _pcm_cache_lock:
        _PCM_CACHE.clear()


def track_pcm(name: str, rate: int) -> bytes | None:
    """PCM16 mono of a track at ``rate`` (with its fades), or None if missing
    or unreadable (the caller falls back to the synthetic ``music``)."""
    from ocabra.core.realtime_audio import PCM16, OutputAudioEncoder
    from ocabra.core.realtime_waiting_mix import faded_track

    try:
        path = track_path(name)
        stat = path.stat()
    except (MusicLibraryError, OSError):
        return None
    key = (path.name, rate, stat.st_mtime_ns, stat.st_size)
    with _pcm_cache_lock:
        if key in _PCM_CACHE:
            _PCM_CACHE.move_to_end(key)
            return _PCM_CACHE[key]
    try:
        with wave.open(str(path), "rb") as wav:
            src_rate = wav.getframerate()
            pcm = wav.readframes(wav.getnframes())
        if src_rate != rate:
            pcm = OutputAudioEncoder(PCM16, rate, src_rate).feed(pcm)
        pcm = faded_track(pcm, rate)
    except Exception as exc:  # noqa: BLE001 - a bad file must not break a wait
        logger.warning("realtime_music_track_unreadable", track=name, error=str(exc)[:200])
        return None
    if not pcm:
        return None
    with _pcm_cache_lock:
        # Older versions of the same track (same name and rate) go first.
        for old in [k for k in _PCM_CACHE if k[:2] == key[:2]]:
            del _PCM_CACHE[old]
        _PCM_CACHE[key] = pcm
        total = sum(len(v) for v in _PCM_CACHE.values())
        while total > _PCM_CACHE_MAX_BYTES and len(_PCM_CACHE) > 1:
            _, dropped = _PCM_CACHE.popitem(last=False)
            total -= len(dropped)
    return pcm
