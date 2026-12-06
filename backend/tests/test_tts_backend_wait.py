"""El backend TTS espera a que el worker cargue (hasta 300 s), no ~30 s.

Qwen3-TTS 1.7B tarda más de 30 s en cargar y antes se mataba sano a mitad
de carga (06/12, «TTS worker failed to start»).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from ocabra.backends import tts_backend
from ocabra.backends.tts_backend import TTSBackend


def test_waits_beyond_the_old_sixty_polls(monkeypatch):
    backend = TTSBackend.__new__(TTSBackend)
    backend._workers = {"m": SimpleNamespace(process=SimpleNamespace(returncode=None))}
    polls = {"n": 0}

    async def health(_model_id):
        polls["n"] += 1
        return polls["n"] > 100  # sano al cabo de ~50 s

    clock = {"t": 0.0}

    async def fake_sleep(seconds):
        clock["t"] += seconds

    monkeypatch.setattr(backend, "health_check", health)
    monkeypatch.setattr(tts_backend.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(tts_backend.time, "monotonic", lambda: clock["t"])
    assert asyncio.run(backend._wait_until_healthy("m")) is True


def test_gives_up_when_the_process_dies(monkeypatch):
    backend = TTSBackend.__new__(TTSBackend)
    backend._workers = {"m": SimpleNamespace(process=SimpleNamespace(returncode=1))}
    assert asyncio.run(backend._wait_until_healthy("m")) is False
