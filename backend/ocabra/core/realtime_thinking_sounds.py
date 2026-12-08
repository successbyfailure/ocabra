"""Sonidos de espera de Realtime mientras el LLM piensa (``thinking_sound``).

Se generan aquí, en PCM16 mono, sin ficheros ni dependencias, y se cachean por
tasa de muestreo. Los dos son bucles que se pueden repetir sin corte:

* ``music``: «música de ascensor», un arpegio suave sobre Cmaj7 → Am7 → Dm7 →
  G7 (2 s por acorde, 8 s el bucle) con un colchón de los mismos acordes.
* ``tone``: una campanita suave cada 2,5 s.

Y la señal de respuesta (``answer_cue``): ``chime``, dos notas rápidas
ascendentes justo antes de la respuesta, para distinguirla de la espera.

El volumen es bajo a propósito: es un fondo mientras se espera, no una
respuesta.
"""

from __future__ import annotations

import math
from array import array
from functools import lru_cache

SOUNDS = ("music", "tone", "none")
CUES = ("chime", "none")

# Frecuencias (Hz) de las notas usadas.
_NOTES = {
    "C3": 130.81,
    "D3": 146.83,
    "F3": 174.61,
    "G3": 196.00,
    "A3": 220.00,
    "C4": 261.63,
    "D4": 293.66,
    "E4": 329.63,
    "F4": 349.23,
    "G4": 392.00,
    "A4": 440.00,
    "B4": 493.88,
    "C5": 523.25,
    "D5": 587.33,
    "E5": 659.25,
}

# (bajo, notas del arpegio) por acorde.
_PROGRESSION = [
    ("C3", ["C4", "E4", "G4", "B4", "C5", "B4", "G4", "E4"]),
    ("A3", ["A4", "C5", "E5", "G4", "E5", "C5", "A4", "E4"]),
    ("D3", ["D4", "F4", "A4", "C5", "D5", "C5", "A4", "F4"]),
    ("G3", ["G4", "B4", "D5", "F4", "D5", "B4", "G4", "D4"]),
]
_CHORD_S = 2.0
_NOTE_S = _CHORD_S / 8


def _to_pcm16(samples: list[float]) -> bytes:
    out = array("h", (max(-32767, min(32767, int(s * 32767))) for s in samples))
    return out.tobytes()


def _music(rate: int) -> list[float]:
    total = int(rate * _CHORD_S * len(_PROGRESSION))
    buf = [0.0] * total
    two_pi = 2 * math.pi
    for c, (bass, arpeggio) in enumerate(_PROGRESSION):
        chord_start = int(c * _CHORD_S * rate)
        chord_len = int(_CHORD_S * rate)
        # Colchón: el bajo y las tres primeras notas, muy bajito, con subida y
        # bajada lentas para que los acordes se encadenen sin clic.
        pad = [_NOTES[bass]] + [_NOTES[n] for n in arpeggio[:3]]
        for i in range(chord_len):
            t = i / rate
            env = min(1.0, t / 0.4, (_CHORD_S - t) / 0.4)
            value = sum(math.sin(two_pi * f * t) for f in pad) / len(pad)
            buf[chord_start + i] += 0.05 * env * value
        # Arpegio: notas de campana suave (fundamental + algo de 2.º armónico)
        # con caída exponencial.
        for n, name in enumerate(arpeggio):
            freq = _NOTES[name]
            start = chord_start + int(n * _NOTE_S * rate)
            length = int(0.9 * rate)
            for i in range(length):
                idx = (start + i) % total
                t = i / rate
                env = min(1.0, t / 0.01) * math.exp(-t / 0.3)
                tone = math.sin(two_pi * freq * t) + 0.25 * math.sin(two_pi * 2 * freq * t)
                buf[idx] += 0.09 * env * tone
    return buf


def _tone(rate: int) -> list[float]:
    period = 2.5
    total = int(rate * period)
    two_pi = 2 * math.pi
    buf = [0.0] * total
    for i in range(int(1.4 * rate)):
        t = i / rate
        env = min(1.0, t / 0.005) * math.exp(-t / 0.35)
        buf[i] = 0.12 * env * (math.sin(two_pi * 880.0 * t) + 0.3 * math.sin(two_pi * 1320.0 * t))
    return buf


@lru_cache(maxsize=8)
def thinking_sound_pcm16(sound: str, rate: int) -> bytes:
    """PCM16 mono a ``rate`` Hz de un bucle de espera (vacío para ``none``)."""
    if sound == "music":
        return _to_pcm16(_music(rate))
    if sound == "tone":
        return _to_pcm16(_tone(rate))
    return b""


def _chime(rate: int) -> list[float]:
    """Two quick rising notes (E5 → A5), ~0.45 s: «here comes the answer»."""
    two_pi = 2 * math.pi
    total = int(0.45 * rate)
    buf = [0.0] * total
    for start_s, freq in ((0.0, 659.25), (0.12, 880.0)):
        start = int(start_s * rate)
        for i in range(total - start):
            t = i / rate
            env = min(1.0, t / 0.004) * math.exp(-t / 0.12)
            buf[start + i] += (
                0.14 * env * (math.sin(two_pi * freq * t) + 0.2 * math.sin(two_pi * 2 * freq * t))
            )
    return buf


@lru_cache(maxsize=8)
def answer_cue_pcm16(cue: str, rate: int) -> bytes:
    """PCM16 mono at ``rate`` Hz of the answer cue (empty for ``none``)."""
    return _to_pcm16(_chime(rate)) if cue == "chime" else b""
