"""Caché de audio sintetizado (TTS) para frases que se repiten.

Los asistentes de voz dicen muchas veces lo mismo («Voy a pensarlo», «Hecho»,
las frases de espera): sintetizarlo cada vez cuesta 0,3-1 s por frase en piper
sobre CPU. Esta caché guarda el audio por (modelo, voz, texto, formato y
parámetros del motor) y lo sirve al instante.

Qué se guarda y cuánto (regla de privacidad de CLAUDE.md):

* Solo lo que se pide guardar: ``cache: true`` en ``/v1/audio/speech``,
  ``tts_cache`` en una sesión Realtime (frases cortas) y las frases de espera
  configuradas (``thinking_phrases``).
* Modo normal: memoria y disco (``tts_cache_dir``), porque es lo que hace que
  la app vaya mejor tras un reinicio; cada entrada caduca
  ``tts_cache_ttl_hours`` después de su último uso y la limpieza periódica
  (``tts_cache_loop``) la borra, además de recortar el disco a
  ``tts_cache_disk_mb``.
* Modo ``zero_data``: solo memoria; la carpeta del disco se vacía.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class _Entry:
    data: bytes
    content_type: str
    used_at: float


def cache_key(**parts: Any) -> str:
    """Stable key for a synthesis: every input that changes the audio."""
    canonical = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


class TTSCache:
    """Memory LRU plus (outside ``zero_data``) a disk copy, both with TTL."""

    def __init__(self) -> None:
        self._memory: OrderedDict[str, _Entry] = OrderedDict()
        self._memory_bytes = 0
        self._lock = asyncio.Lock()
        self.hits = 0
        self.misses = 0

    # ── settings ────────────────────────────────────────────────

    @staticmethod
    def _settings():
        from ocabra.config import settings

        return settings

    def _ttl_s(self) -> float:
        return max(60.0, float(self._settings().tts_cache_ttl_hours) * 3600)

    def _dir(self) -> Path:
        return Path(self._settings().tts_cache_dir)

    @staticmethod
    def _disk_allowed() -> bool:
        from ocabra.core import privacy

        return not privacy.zero_data()

    # ── memory ──────────────────────────────────────────────────

    def _memory_put(self, key: str, entry: _Entry) -> None:
        old = self._memory.pop(key, None)
        if old is not None:
            self._memory_bytes -= len(old.data)
        self._memory[key] = entry
        self._memory_bytes += len(entry.data)
        limit = max(1, int(self._settings().tts_cache_memory_mb)) * 1024 * 1024
        while self._memory_bytes > limit and self._memory:
            _, dropped = self._memory.popitem(last=False)
            self._memory_bytes -= len(dropped.data)

    # ── public API ──────────────────────────────────────────────

    async def get(self, key: str) -> tuple[bytes, str] | None:
        now = time.time()
        entry = self._memory.get(key)
        if entry is not None:
            if now - entry.used_at > self._ttl_s():
                self._memory.pop(key, None)
                self._memory_bytes -= len(entry.data)
            else:
                entry.used_at = now
                self._memory.move_to_end(key)
                self.hits += 1
                return entry.data, entry.content_type
        if self._disk_allowed():
            found = await asyncio.to_thread(self._disk_get, key, now)
            if found is not None:
                data, content_type = found
                self._memory_put(key, _Entry(data, content_type, now))
                self.hits += 1
                return found
        self.misses += 1
        return None

    async def put(self, key: str, data: bytes, content_type: str) -> None:
        if not data:
            return
        now = time.time()
        self._memory_put(key, _Entry(data, content_type, now))
        if self._disk_allowed():
            try:
                await asyncio.to_thread(self._disk_put, key, data, content_type)
            except OSError as exc:
                logger.info("tts_cache_disk_write_failed", error=str(exc)[:200])

    async def cleanup(self) -> dict[str, int]:
        """Drop expired entries; in ``zero_data`` empty the disk copy."""
        now = time.time()
        ttl = self._ttl_s()
        expired = [k for k, e in self._memory.items() if now - e.used_at > ttl]
        for key in expired:
            entry = self._memory.pop(key)
            self._memory_bytes -= len(entry.data)
        removed = await asyncio.to_thread(self._disk_cleanup, now, ttl, self._disk_allowed())
        return {"memory_expired": len(expired), "disk_removed": removed}

    async def clear(self) -> None:
        self._memory.clear()
        self._memory_bytes = 0
        await asyncio.to_thread(self._disk_cleanup, time.time(), 0.0, False)

    def stats(self) -> dict[str, Any]:
        directory = self._dir()
        disk_files = disk_bytes = 0
        if directory.is_dir():
            for path in directory.glob("*.audio"):
                disk_files += 1
                disk_bytes += path.stat().st_size
        return {
            "memory_entries": len(self._memory),
            "memory_bytes": self._memory_bytes,
            "disk_entries": disk_files,
            "disk_bytes": disk_bytes,
            "disk_enabled": self._disk_allowed(),
            "ttl_hours": self._settings().tts_cache_ttl_hours,
            "hits": self.hits,
            "misses": self.misses,
        }

    # ── disk (blocking; called in a thread) ─────────────────────

    def _paths(self, key: str) -> tuple[Path, Path]:
        directory = self._dir()
        return directory / f"{key}.audio", directory / f"{key}.json"

    def _disk_get(self, key: str, now: float) -> tuple[bytes, str] | None:
        audio, meta = self._paths(key)
        try:
            if now - audio.stat().st_mtime > self._ttl_s():
                audio.unlink(missing_ok=True)
                meta.unlink(missing_ok=True)
                return None
            data = audio.read_bytes()
            content_type = json.loads(meta.read_text()).get("content_type", "audio/wav")
            os.utime(audio, (now, now))  # validity counts from the last use
            return data, content_type
        except (OSError, ValueError):
            return None

    def _disk_put(self, key: str, data: bytes, content_type: str) -> None:
        directory = self._dir()
        directory.mkdir(parents=True, exist_ok=True)
        audio, meta = self._paths(key)
        tmp = audio.with_suffix(".tmp")
        tmp.write_bytes(data)
        meta.write_text(json.dumps({"content_type": content_type}))
        os.replace(tmp, audio)

    def _disk_cleanup(self, now: float, ttl: float, keep: bool) -> int:
        directory = self._dir()
        if not directory.is_dir():
            return 0
        removed = 0
        files = []
        for audio in directory.glob("*.audio"):
            try:
                mtime = audio.stat().st_mtime
                size = audio.stat().st_size
            except OSError:
                continue
            if not keep or now - mtime > ttl:
                audio.unlink(missing_ok=True)
                audio.with_suffix(".json").unlink(missing_ok=True)
                removed += 1
            else:
                files.append((mtime, size, audio))
        for stray in directory.glob("*.tmp"):
            stray.unlink(missing_ok=True)
        limit = max(1, int(self._settings().tts_cache_disk_mb)) * 1024 * 1024
        total = sum(size for _, size, _ in files)
        for _, size, audio in sorted(files):  # oldest use first
            if total <= limit:
                break
            audio.unlink(missing_ok=True)
            audio.with_suffix(".json").unlink(missing_ok=True)
            total -= size
            removed += 1
        return removed


_CACHE: TTSCache | None = None


def get_tts_cache() -> TTSCache:
    global _CACHE
    if _CACHE is None:
        _CACHE = TTSCache()
    return _CACHE


async def tts_cache_loop(stop: asyncio.Event) -> None:
    """Hourly cleanup (and once at start, which also empties the disk copy
    when the node runs in ``zero_data``)."""
    cache = get_tts_cache()
    while not stop.is_set():
        try:
            result = await cache.cleanup()
            if any(result.values()):
                logger.info("tts_cache_cleanup", **result)
        except Exception as exc:  # noqa: BLE001 - the loop must survive
            logger.warning("tts_cache_cleanup_failed", error=str(exc)[:200])
        try:
            await asyncio.wait_for(stop.wait(), timeout=3600)
        except TimeoutError:
            pass
