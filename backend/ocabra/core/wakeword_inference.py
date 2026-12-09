"""Inferencia en streaming de una palabra de activación entrenada, en el api.

Reproduce ``microwakeword.inference.Model`` (lo que usa el entrenador para
evaluar, ``backend/training/wakeword/wakeword_eval.py``) sin TensorFlow:

- características con ``pymicro_features.MicroFrontend`` (40 canales, ventana
  de 30 ms, paso de 10 ms), alimentado de 160 en 160 muestras como
  ``microwakeword.audio.audio_utils.generate_features_for_clip``;
- trozos de ``input_feature_slices`` (la dimensión temporal de la entrada del
  modelo) cada ``stride`` = 3 pasos;
- cuantización de la entrada ``x / escala + punto_cero`` truncada a int8 (como
  ``quantize_input_data``) y salida ``(q - punto_cero) / 255`` (como
  ``dequantize_output_data``, que asume uint8);
- un intérprete nuevo por audio, calentado con un segundo de silencio: el
  modelo guarda su estado interno entre invocaciones (streaming).

Además simula a ESPHome: media móvil de ``window`` probabilidades y una
detección cuando la media llega al umbral, con un periodo refractario de 1 s.
Las dependencias (``ai-edge-litert``, ``pymicro-features``, ``numpy``) se
importan dentro de las funciones: el api arranca aunque falten.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

SAMPLE_RATE = 16000
STEP_MS = 10
STRIDE = 3
# Medio segundo de silencio a cada lado, como ``wakeword_eval._score``: el
# estado del modelo arranca en silencio y la palabra al final no se corta.
PAD_SAMPLES = 8000
# Tras una detección, cuánto no se cuenta otra: con 1 s una sola palabra salía
# dos veces (la media móvil sigue alta un rato, 07/12).
REFRACTORY_S = 2.0
WARMUP_SAMPLES = SAMPLE_RATE


def available() -> bool:
    """¿Están las dependencias de inferencia instaladas en este proceso?"""
    try:
        import ai_edge_litert.interpreter  # noqa: F401
        import numpy  # noqa: F401
        import pymicro_features  # noqa: F401
    except ImportError:
        return False
    return True


def read_wav_pcm16(path: Path) -> Any:
    """Muestras int16 de un WAV 16 kHz mono 16 bits (lo que deja ``convert_to_wav16k``)."""
    import numpy as np

    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
            raise ValueError("Se esperaba WAV mono de 16 bits")
        if handle.getframerate() != SAMPLE_RATE:
            raise ValueError(f"Se esperaba {SAMPLE_RATE} Hz")
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)


def features(pcm: Any) -> Any:
    """Espectrograma (n, 40) float32, idéntico a ``generate_features_for_clip(use_c=True)``."""
    import numpy as np
    from pymicro_features import MicroFrontend

    audio = pcm.astype(np.int16).tobytes()
    frontend = MicroFrontend()
    out = []
    index = 0
    while index + 160 * 2 < len(audio):
        result = frontend.process_samples(audio[index : index + 160 * 2])
        index += result.samples_read * 2
        if result.features:
            out.append(result.features)
    return np.array(out).astype(np.float32)


class Streamer:
    """El ``.tflite`` en streaming, como ``microwakeword.inference.Model`` (``stride`` 3).

    El intérprete guarda el estado interno del modelo entre llamadas a
    :meth:`predict`, igual que ``Model`` (la evaluación del entrenador usa un
    solo ``Model`` para todos los clips, así que cada clip empieza con el
    estado que dejó el silencio del anterior).
    """

    def __init__(self, tflite: Path, stride: int = STRIDE) -> None:
        import numpy as np
        from ai_edge_litert.interpreter import Interpreter

        self.stride = stride
        self.interpreter = Interpreter(model_path=str(tflite))
        self.interpreter.allocate_tensors()
        self.inputs = self.interpreter.get_input_details()
        self.output = self.interpreter.get_output_details()[0]
        self.quantized = self.inputs[0]["dtype"] == np.int8
        for item in self.inputs:
            self.interpreter.set_tensor(
                item["index"],
                np.zeros(item["shape"], dtype=np.int8 if self.quantized else np.float32),
            )
        #: El trozo ``i`` de :meth:`predict` acaba en el paso ``slices + i * stride``.
        self.slices = int(self.inputs[0]["shape"][1])

    def predict(self, spectrogram: Any) -> list[float]:
        """Probabilidad por trozo, como ``Model.predict_spectrogram``."""
        import numpy as np

        first = self.inputs[0]
        scale = zero = 0.0
        out_zero = 0
        if self.quantized:
            params = first["quantization_parameters"]
            scale, zero = params["scales"][0], params["zero_points"][0]
            out_zero = self.output["quantization_parameters"]["zero_points"][0]
        probabilities: list[float] = []
        for last in range(self.slices, len(spectrogram) + 1, self.stride):
            chunk = spectrogram[last - self.slices : last]
            if len(chunk) != self.slices:
                continue
            if self.quantized:
                # Truncado (``astype``), no redondeo: igual que ``quantize_input_data``.
                chunk = (chunk / scale + zero).astype(first["dtype"])
            self.interpreter.set_tensor(first["index"], np.reshape(chunk, first["shape"]))
            self.interpreter.invoke()
            value = self.interpreter.get_tensor(self.output["index"])[0][0]
            if self.quantized:
                value = 1 / 255.0 * (np.float32(value) - out_zero)
            probabilities.append(float(value))
        return probabilities


def detections(
    times: list[float], smoothed: list[float], cutoff: float, refractory_s: float = REFRACTORY_S
) -> list[float]:
    """Instantes en que la media móvil llega al umbral, separados al menos ``refractory_s``."""
    found: list[float] = []
    for t, p in zip(times, smoothed, strict=True):
        if p >= cutoff and (not found or t - found[-1] >= refractory_s):
            found.append(t)
    return found


def run(tflite: Path, pcm: Any, cutoff: float, window: int) -> dict[str, Any]:
    """Prueba completa de un audio (int16, 16 kHz).

    Returns:
        ``{probabilities: [[t_s, p]], smoothed: [[t_s, media]], detections: [t_s],
        cutoff, window, max_probability, seconds}``. ``t_s`` es el final del
        trozo respecto al principio del audio (sin el relleno de silencio).
    """
    import numpy as np

    window = max(1, int(window))
    pad = np.zeros(PAD_SAMPLES, dtype=np.int16)
    streamer = Streamer(tflite)
    # Calentamiento: con el estado a cero las primeras salidas valen 0,2–0,3
    # aunque sea silencio (y la media móvil de un audio sin la palabra salía
    # 0,14). ESPHome lleva escuchando desde antes; un segundo de silencio deja
    # el estado como lo deja el clip anterior en la evaluación del entrenador.
    streamer.predict(features(np.zeros(WARMUP_SAMPLES, dtype=np.int16)))
    spectrogram = features(np.concatenate([pad, pcm.astype(np.int16), pad]))
    raw = streamer.predict(spectrogram)
    pad_s = PAD_SAMPLES / SAMPLE_RATE
    times = [
        round((streamer.slices + i * STRIDE) * STEP_MS / 1000 - pad_s, 3) for i in range(len(raw))
    ]
    smoothed: list[float] = []
    for i in range(len(raw)):
        part = raw[max(0, i - window + 1) : i + 1]
        # Hasta tener ``window`` valores ESPHome no decide; aquí la media
        # cuenta los que faltan como 0 (igual que su búfer inicial a cero).
        smoothed.append(sum(part) / window)
    return {
        "probabilities": [[t, round(p, 4)] for t, p in zip(times, raw, strict=True)],
        "smoothed": [[t, round(p, 4)] for t, p in zip(times, smoothed, strict=True)],
        "detections": [max(0.0, t) for t in detections(times, smoothed, cutoff)],
        "cutoff": cutoff,
        "window": window,
        "max_probability": round(max(raw), 4) if raw else 0.0,
        "max_smoothed": round(max(smoothed), 4) if smoothed else 0.0,
        "seconds": round(len(pcm) / SAMPLE_RATE, 3),
    }


class LiveDetector:
    """La palabra entrenada sobre audio que llega por trozos (una placa en directo).

    Mismo cálculo que :func:`run` (características de 10 ms, trozos cada
    ``STRIDE`` pasos, media móvil de ``window`` y periodo refractario) pero
    incremental: :meth:`feed` recibe PCM int16 en bytes y devuelve lo nuevo.
    El intérprete se calienta con un segundo de silencio, como en ``run``.
    """

    def __init__(self, tflite: Path, cutoff: float, window: int) -> None:
        import numpy as np
        from pymicro_features import MicroFrontend

        self.cutoff = float(cutoff)
        self.window = max(1, int(window))
        self.streamer = Streamer(tflite)
        self.streamer.predict(features(np.zeros(WARMUP_SAMPLES, dtype=np.int16)))
        self._frontend = MicroFrontend()
        self._pending = b""
        self._spectrogram: list[Any] = []
        self._next_last = self.streamer.slices
        self._raw: list[float] = []
        self._last_detection: float | None = None
        #: Pasos de 10 ms ya descartados del principio de ``_spectrogram``.
        self._offset_frames = 0

    def feed(self, pcm: bytes) -> dict[str, Any]:
        """Procesa ``pcm`` (int16 LE, 16 kHz).

        Returns:
            ``{scores: [[t_s, media]], detections: [[t_s, media]]}`` de lo
            procesado ahora; ``t_s`` cuenta desde el primer trozo recibido.
        """
        import numpy as np

        self._pending += pcm
        index = 0
        while index + 160 * 2 < len(self._pending):
            result = self._frontend.process_samples(self._pending[index : index + 160 * 2])
            index += result.samples_read * 2
            if result.features:
                self._spectrogram.append(result.features)
        self._pending = self._pending[index:]
        scores: list[list[float]] = []
        found: list[list[float]] = []
        slices = self.streamer.slices
        while self._next_last <= len(self._spectrogram):
            last = self._next_last
            chunk = np.array(self._spectrogram[last - slices : last], dtype=np.float32)
            self._raw.extend(self.streamer.predict(chunk))
            self._next_last += STRIDE
            part = self._raw[-self.window :]
            smoothed = sum(part) / self.window
            t = round((last + self._offset_frames) * STEP_MS / 1000, 3)
            scores.append([t, round(smoothed, 4)])
            if smoothed >= self.cutoff and (
                self._last_detection is None or t - self._last_detection >= REFRACTORY_S
            ):
                self._last_detection = t
                found.append([t, round(smoothed, 4)])
        # Solo hace falta lo que la ventana del modelo pueda volver a mirar.
        keep = slices + STRIDE
        if len(self._spectrogram) > 4 * keep:
            drop = len(self._spectrogram) - keep
            self._spectrogram = self._spectrogram[drop:]
            self._next_last -= drop
            self._offset_frames += drop
        if len(self._raw) > 4 * self.window:
            self._raw = self._raw[-self.window :]
        return {"scores": scores, "detections": found}
