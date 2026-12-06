"""Evaluación por fuente del modelo final, sobre clips limpios.

La prueba oficial de microWakeWord mezcla todas las positivas con ruido fuerte
(−5 a 10 dB) y da una sola cifra. Para decidir si un modelo sirve hace falta
saber *con quién* falla: voces sintéticas no vistas, locutores reales
clonados no vistos, las grabaciones del usuario y las casi palabras (que no
deberían activarlo). Simula ESPHome: media móvil de ``sliding_window`` ventanas
≥ umbral.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# (carpeta, prefijo del fichero) → fuente
SOURCES = (
    ("holdout", "hold", "sinteticas_no_vistas", True),
    ("holdout", "qw-", "clones_no_vistos", True),
    ("holdout", "cb-", "clones_no_vistos", True),
    ("holdout", "usr-", "tus_grabaciones", True),
    ("adversarial", "adv_", "casi_palabras", False),
    ("adversarial", "adv-", "casi_palabras", False),
)
MAX_PER_SOURCE = 400


def _score(model: Any, path: Path, window: int) -> float:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != 16000:
        audio = resample_poly(audio, 16000, rate).astype("float32")
    pad = np.zeros(8000, dtype="float32")
    pcm = (np.clip(np.concatenate([pad, audio, pad]), -1, 1) * 32767).astype(np.int16)
    probs = np.asarray(model.predict_clip(pcm, step_ms=10), dtype="float32")
    if len(probs) < window:
        return 0.0
    return float(np.convolve(probs, np.ones(window) / window, "valid").max())


def evaluate(tflite: Path, samples: Path, cutoff: float, window: int = 5) -> dict[str, Any]:
    """``{fuente: {n, detected, detected_at_0_5, median, positive}}``.

    En las positivas ``detected`` es el acierto; en las casi palabras, la tasa
    de falsas activaciones (cuanto más baja, mejor).
    """
    import numpy as np
    from microwakeword.inference import Model

    model = Model(str(tflite), stride=3)
    scores: dict[str, list[float]] = {}
    positive: dict[str, bool] = {}
    for folder, prefix, source, is_positive in SOURCES:
        files = sorted((samples / folder).glob(f"{prefix}*.wav"))
        bucket = scores.setdefault(source, [])
        room = MAX_PER_SOURCE - len(bucket)
        step = max(1, len(files) // max(room, 1)) if room > 0 else 0
        for path in files[::step][:room] if step else []:
            bucket.append(_score(model, path, window))
        positive[source] = is_positive
    report: dict[str, Any] = {}
    for source, values in scores.items():
        if not values:
            continue
        arr = np.asarray(values)
        report[source] = {
            "n": int(arr.size),
            "positive": positive[source],
            "detected": round(float(np.mean(arr >= cutoff)), 4),
            "detected_at_0_5": round(float(np.mean(arr >= 0.5)), 4),
            "median": round(float(np.median(arr)), 4),
        }
    return report
