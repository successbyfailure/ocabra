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
    ("holdout", "hold", "synthetic_unseen", True),
    ("holdout", "qw-", "clones_unseen", True),
    ("holdout", "cb-", "clones_unseen", True),
    ("user_holdout", "usr-", "user_recordings", True),
    ("holdout", "usr-", "user_recordings", True),  # trabajos de antes de la 0.191
    ("adversarial", "adv_", "near_misses", False),
    ("adversarial", "adv-", "near_misses", False),
    # Frases parecidas grabadas por el usuario y reservadas (no se entrenan).
    ("near_holdout", "usr-", "user_near_misses", False),
)
MAX_PER_SOURCE = 400
# Peores casos que se guardan por fuente para escucharlos desde la UI
MAX_EXAMPLES = 20


def _fresh_model(tflite: Path) -> Any:
    """Un ``Model`` por clip, calentado con un segundo de silencio.

    El modelo es de streaming y guarda estado entre llamadas: con un solo
    ``Model`` para todos los clips, cada uno empezaba con lo que dejó el
    anterior (07/12: una casi palabra puntuaba 0,87 detrás de otra y 0,002
    sola; la primera casi palabra heredaba la última positiva, 0,95). Con el
    estado a cero, en cambio, las primeras salidas valen 0,2–0,3 aunque sea
    silencio. ESPHome lleva escuchando desde antes: un segundo de silencio
    deja el estado como en el dispositivo. Igual que la prueba del api
    (``ocabra.core.wakeword_inference``).
    """
    import numpy as np
    from microwakeword.inference import Model

    model = Model(str(tflite), stride=3)
    model.predict_clip(np.zeros(16000, dtype=np.int16), step_ms=10)
    return model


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
    """``{fuente: {count, recall, recall_at_0_5, median, examples}}`` para las
    positivas y ``{count, false_accept, false_accept_at_0_5, median, examples}``
    para las casi palabras (cuanto más baja, mejor). ``examples`` son los peores
    casos (``[{file, score}]``, ver ``_worst_examples``). Claves y campos los
    lee la UI.
    """
    import numpy as np

    scores: dict[str, list[float]] = {}
    files_by_source: dict[str, list[str]] = {}
    positive: dict[str, bool] = {}
    for folder, prefix, source, is_positive in SOURCES:
        files = sorted((samples / folder).glob(f"{prefix}*.wav"))
        bucket = scores.setdefault(source, [])
        names = files_by_source.setdefault(source, [])
        room = MAX_PER_SOURCE - len(bucket)
        step = max(1, len(files) // max(room, 1)) if room > 0 else 0
        for path in files[::step][:room] if step else []:
            bucket.append(_score(_fresh_model(tflite), path, window))
            names.append(f"{folder}/{path.name}")
        positive[source] = is_positive
    report: dict[str, Any] = {}
    for source, values in scores.items():
        if not values:
            continue
        arr = np.asarray(values)
        rate = round(float(np.mean(arr >= cutoff)), 4)
        rate_05 = round(float(np.mean(arr >= 0.5)), 4)
        name = "recall" if positive[source] else "false_accept"
        report[source] = {
            "count": int(arr.size),
            name: rate,
            f"{name}_at_0_5": rate_05,
            "median": round(float(np.median(arr)), 4),
            "examples": _worst_examples(files_by_source[source], values, positive[source]),
        }
    return report


def _worst_examples(
    names: list[str], values: list[float], is_positive: bool
) -> list[dict[str, Any]]:
    """Los peores casos de una fuente, para escucharlos: las positivas con la
    puntuación más baja (perdidas o casi) y las casi palabras con la más alta
    (las que lo activan). ``file`` es ``<carpeta>/<nombre>`` dentro de
    ``samples/``.
    """
    pairs = sorted(zip(names, values, strict=True), key=lambda p: p[1], reverse=not is_positive)
    return [{"file": name, "score": round(float(score), 4)} for name, score in pairs[:MAX_EXAMPLES]]
