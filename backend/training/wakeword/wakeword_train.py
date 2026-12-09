#!/usr/bin/env python3
"""Entrena una palabra de activación con microWakeWord para ESPHome.

Corre en la imagen ``backend/training/wakeword/Dockerfile`` (TensorFlow +
piper-sample-generator), con la carpeta del trabajo en ``/work`` y la caché
compartida en ``/cache``. Lee ``/work/job.json`` y deja en ``/work/out``:

- ``<slug>.tflite`` y ``<slug>.json`` (manifiesto v2 de ESPHome
  ``micro_wake_word``), listos para servir juntos por HTTP;
- ``report.json`` con las métricas y la curva falsas activaciones/h ↔
  falsos rechazos del modelo cuantizado en streaming.

Como ``train.py`` (LoRA), emite eventos ``@@ {"event": ...}`` por la salida
estándar: ``phase``, ``progress``, ``metric``, ``done`` y ``error``.

Etapas (cada una se salta si ya está hecha, para poder repetir solo el final).
La api las lanza en dos contenedores: preparar (``--stop-after generating``,
sin GPU, con la red del api) y entrenar (GPU, con tope de memoria para TF).

1. ``assets``: negativos precomputados de microWakeWord (CC BY-NC 4.0),
   respuestas al impulso (MIT), ruido de fondo (FMA xsmall + un trozo de
   AudioSet), voces de Piper del idioma, generador LibriTTS, habla real del
   idioma (Multilingual LibriSpeech, CC BY 4.0) y, si se clona, un clip de
   referencia por locutor de cada corpus. Todo en la caché.
2. ``generating``: la palabra con las voces de Piper y con el generador de
   LibriTTS (fonemas «anglicados»); voces reservadas para la prueba; casi
   palabras como negativos difíciles.
3. ``clones``: la palabra (y las casi palabras) con la voz de locutores reales
   clonada por Qwen3-TTS / Chatterbox a través de la API (``wakeword_voices``).
   Las grabaciones del usuario se reparten entre entrenamiento y prueba.
4. ``filtering``: el STT de oCabra aparta lo generado que no se entiende.
5. ``features``: aumentado (ruido, reverberación, EQ…) y espectrogramas;
   el audio de la casa del usuario entrena y mide falsas activaciones.
6. ``training``: ``microwakeword.model_train_eval`` (mixednet).
7. ``exporting``: umbral para la meta de falsas activaciones/h y manifiesto.
8. ``evaluating``: aciertos por fuente en clips limpios (``wakeword_eval``).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import urllib.request
import wave
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

CACHE = Path(os.environ.get("WAKEWORD_CACHE", "/cache/wakeword"))
GENERATOR_URL = (
    "https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/"
    "en_US-libritts_r-medium.pt"
)
PSG_MODELS = Path(os.environ.get("PSG_MODELS", "/opt/piper-sample-generator/models"))
NEGATIVE_SETS = ("speech", "dinner_party", "no_speech", "dinner_party_eval")
AUDIOSET_SHARD = "data/bal_train/09.parquet"
# Locutores de Piper que se reservan para la prueba (todas sus calidades: el
# recall de la prueba tiene que ser con voces que el modelo no ha oído).
HOLDOUT_SPEAKERS = {"es": ["daniela", "ald"]}
# Voces de rhasspy/piper-voices que no dicen lo que se les pide (comprobado con
# Whisper el 05/12: 0 de 9 frases reconocibles, con cualquier nivel de ruido).
BROKEN_VOICES = {"es_ES-mls_10246-low", "es_ES-mls_9972-low", "es_MX-ald-medium"}
MLS_LANG = {"es": "spanish", "fr": "french", "de": "german", "it": "italian", "pt": "portuguese"}

DEFAULTS: dict[str, Any] = {
    "language": "es",
    "voices": "all",  # o lista de ids de rhasspy/piper-voices
    "piper_samples": 3000,
    "generator_samples": 3000,
    "holdout_samples": 400,
    "adversarial_phrases": [],  # además de cada palabra suelta
    "adversarial_samples": 1500,
    "spanish_speech": True,
    "stt_filter": False,
    "official_negatives": True,
    "user_holdout_share": 0.3,
    "adversarial_per_speaker": 6,
    "train": {
        "steps": 10000,
        "batch_size": 128,
        "learning_rate": 0.001,
        "positive_class_weight": 1,
        "negative_class_weight": 35,
        "eval_step_interval": 500,
        "clip_duration_ms": 1500,
    },
    "target_faph": 0.5,
    "sliding_window_size": 5,
}

log = logging.getLogger("wakeword")


# ── Eventos ──────────────────────────────────────────────────────────────────


# Subtarea en curso de la etapa (``task``/``tasks``/``task_label``): se añade a
# cada ``progress`` de esa etapa para que la UI calcule la fracción exacta de la
# etapa, ``((task - 1) + done / total) / tasks``, y no solo la del trozo actual.
_TASK: dict[str, Any] = {}

# Subtareas de cada etapa (en orden). Textos para la UI, en castellano llano.
TASK_PIPER = "Voces Piper"
TASK_LIBRITTS = "LibriTTS"
TASK_PIPER_HOLDOUT = "Voces Piper de prueba"
TASK_PIPER_ADVERSARIAL = "Casi palabras"
TASK_CLONES_SEEN = "Clones para entrenar"
TASK_CLONES_HOLDOUT = "Clones de prueba"
TASK_CLONES_ADVERSARIAL = "Casi palabras clonadas"
TASK_FILTER = {"seen": "Muestras de entrenamiento", "holdout": "Muestras de prueba"}
TASK_FEATURES_POSITIVE = "Positivas"
TASK_FEATURES_ADVERSARIAL = "Casi palabras"
TASK_FEATURES_SPEECH = "Habla real"
TASK_FEATURES_AMBIENT = "Audio de tu casa"
TASK_FEATURES_USER = "Vuestras tomas"
TASK_FEATURES_USER_NEAR = "Vuestras frases parecidas"
#: Peso de vuestras tomas frente a las positivas sintéticas (2.0, miles de clips):
#: como conjunto aparte salen en ~1 de cada 8 positivas de cada lote. Mezcladas
#: entre las sintéticas pesaban una de cada varios cientos.
USER_POSITIVE_WEIGHT = 0.3
USER_NEAR_WEIGHT = 3.0


def emit(event: str, **fields: Any) -> None:
    if event == "progress" and _TASK and fields.get("stage") == _TASK["stage"]:
        fields = {**fields, **{k: v for k, v in _TASK.items() if k != "stage"}}
    print("@@ " + json.dumps({"event": event, **fields}, ensure_ascii=False), flush=True)


def phase(name: str, **fields: Any) -> None:
    _TASK.clear()
    emit("phase", phase=name, **fields)
    log.info("== %s", name)


def stage_tasks(stage: str, labels: list[str]) -> Callable[..., None]:
    """Las subtareas previstas de una etapa; devuelve ``begin(label, total)``,
    que marca la subtarea en curso y emite su arranque (``done=0``: el
    ``progress`` del trabajo se mezcla, y sin esto quedaría el ``done`` de la
    subtarea anterior)."""

    def begin(label: str, total: int | None = None) -> None:
        _TASK.clear()
        _TASK.update(stage=stage, task=labels.index(label) + 1, tasks=len(labels), task_label=label)
        emit("progress", stage=stage, done=0, total=total)

    return begin


def generating_tasks(job: dict, has_generator: bool, adversarial: list[str]) -> list[str]:
    """Subtareas de ``generating`` según la configuración (solo las activas)."""
    tasks = []
    if job["piper_samples"]:
        tasks.append(TASK_PIPER)
    if has_generator:
        tasks.append(TASK_LIBRITTS)
    if job["holdout_samples"]:
        tasks.append(TASK_PIPER_HOLDOUT)
    if adversarial and job["adversarial_samples"] and job["piper_samples"]:
        tasks.append(TASK_PIPER_ADVERSARIAL)
    return tasks


def clone_tasks(job: dict, adversarial: list[str]) -> list[str]:
    """Subtareas de ``clones``: entrenar, prueba y, si hay, casi palabras."""
    tasks = [TASK_CLONES_SEEN, TASK_CLONES_HOLDOUT]
    if adversarial and job["adversarial_per_speaker"]:
        tasks.append(TASK_CLONES_ADVERSARIAL)
    return tasks


def feature_tasks(
    positive: bool,
    adversarial: bool,
    speech: bool,
    ambient: bool,
    user: bool = False,
    user_near: bool = False,
) -> list[str]:
    """Subtareas de ``features`` que faltan por hacer (lo ya hecho no cuenta).
    Las de vuestras grabaciones, al final: son lo único que cambia al «Mejorar»."""
    pairs = (
        (positive, TASK_FEATURES_POSITIVE),
        (adversarial, TASK_FEATURES_ADVERSARIAL),
        (speech, TASK_FEATURES_SPEECH),
        (ambient, TASK_FEATURES_AMBIENT),
        (user, TASK_FEATURES_USER),
        (user_near, TASK_FEATURES_USER_NEAR),
    )
    return [label for wanted, label in pairs if wanted]


# ── Utilidades ───────────────────────────────────────────────────────────────


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "wakeword"


# Lo deja el gestor al copiar las muestras de otro trabajo («Mejorar»): las
# ``usr-*`` copiadas se quitan y las grabaciones del usuario se reparten de nuevo.
REPLACE_USER = ".replace_user"


def reset_user_samples(samples: Path) -> int:
    """Quita las grabaciones del usuario ya repartidas (``usr-*``); también las
    que un trabajo de antes de la 0.191 dejó mezcladas en ``seen``/``holdout``."""
    removed = 0
    for split in ("user_seen", "user_holdout", "seen", "holdout"):
        for path in (samples / split).glob("usr-*.wav") if (samples / split).is_dir() else []:
            path.unlink()
            removed += 1
    return removed


def folder_bytes(path: Path) -> int:
    """Lo que ocupan los ficheros de una carpeta (sin seguir enlaces)."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def done_marker(path: Path) -> Path:
    return path / ".ok"


def is_done(path: Path) -> bool:
    return done_marker(path).exists()


def mark_done(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    done_marker(path).touch()


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("descargando %s", url)
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.rename(dest)
    return dest


def hf_file(repo: str, filename: str, repo_type: str = "dataset") -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename, repo_type=repo_type, cache_dir=str(CACHE / "hf")))


def to_wav16k(data: bytes, dest: Path, max_s: float | None = None) -> bool:
    """Decodifica cualquier audio (bytes) a WAV mono 16 kHz con ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", "pipe:0", "-ac", "1", "-ar", "16000"]
    if max_s:
        cmd += ["-t", str(max_s)]
    cmd += ["-sample_fmt", "s16", str(dest)]
    result = subprocess.run(cmd, input=data, capture_output=True)
    return result.returncode == 0 and dest.exists() and dest.stat().st_size > 1000


def parquet_audio(path: Path) -> Any:
    """(índice, bytes) de la columna de audio de un parquet de HF."""
    import pyarrow.parquet as pq

    table = pq.ParquetFile(str(path))
    index = 0
    for batch in table.iter_batches(batch_size=64, columns=["audio"]):
        for row in batch.column("audio").to_pylist():
            data = row.get("bytes") if isinstance(row, dict) else None
            if data:
                yield index, data
            index += 1


# ── 1. Recursos (caché) ──────────────────────────────────────────────────────


def ensure_negatives() -> None:
    for name in NEGATIVE_SETS:
        folder = CACHE / "negatives" / name
        if is_done(folder):
            continue
        zip_path = hf_file("kahrendt/microwakeword", f"{name}.zip")
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(CACHE / "negatives")
        mark_done(folder)


def ensure_rirs() -> Path:
    folder = CACHE / "rir"
    if not is_done(folder):
        from huggingface_hub import snapshot_download

        snap = snapshot_download(
            "davidscripka/MIT_environmental_impulse_responses",
            repo_type="dataset",
            allow_patterns=["16khz/*.wav"],
            cache_dir=str(CACHE / "hf"),
        )
        folder.mkdir(parents=True, exist_ok=True)
        for wav in Path(snap, "16khz").glob("*.wav"):
            shutil.copy2(wav, folder / wav.name)
        mark_done(folder)
    return folder


def ensure_background() -> list[Path]:
    fma = CACHE / "background" / "fma_16k"
    if not is_done(fma):
        fma.mkdir(parents=True, exist_ok=True)
        zip_path = hf_file("mchl914/fma_xsmall", "fma_xs.zip")
        with zipfile.ZipFile(zip_path) as archive:
            names = [n for n in archive.namelist() if n.endswith(".mp3")]

            def convert(name: str) -> None:
                to_wav16k(archive.read(name), fma / (Path(name).stem + ".wav"))

            # ZipFile no es seguro entre hilos al leer: se convierte en serie.
            for name in names:
                convert(name)
        mark_done(fma)
    audioset = CACHE / "background" / "audioset_16k"
    if not is_done(audioset):
        audioset.mkdir(parents=True, exist_ok=True)
        shard = hf_file("agkphysics/AudioSet", AUDIOSET_SHARD)
        with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
            list(
                pool.map(
                    lambda item: to_wav16k(item[1], audioset / f"as_{item[0]:05d}.wav"),
                    parquet_audio(shard),
                )
            )
        mark_done(audioset)
    return [fma, audioset]


def piper_voice_ids(language: str, wanted: Any) -> list[str]:
    catalog = json.loads(hf_file("rhasspy/piper-voices", "voices.json", "model").read_text())
    ids = sorted(
        k
        for k, v in catalog.items()
        if v["language"]["family"] == language and k not in BROKEN_VOICES
    )
    if wanted != "all":
        ids = [v for v in ids if v in set(wanted)]
    return ids


def ensure_voices(language: str, wanted: Any) -> list[Path]:
    catalog = json.loads(hf_file("rhasspy/piper-voices", "voices.json", "model").read_text())
    paths = []
    for voice_id in piper_voice_ids(language, wanted):
        onnx = next(f for f in catalog[voice_id]["files"] if f.endswith(".onnx"))
        model = hf_file("rhasspy/piper-voices", onnx, "model")
        hf_file("rhasspy/piper-voices", onnx + ".json", "model")
        paths.append(model)
    return paths


def ensure_generator() -> Path:
    dest = CACHE / "generator" / "en_US-libritts_r-medium.pt"
    if not dest.exists():
        download(GENERATOR_URL, dest)
    config = Path(str(dest) + ".json")
    if not config.exists():
        # La configuración no está en la release: viene en models/ del repo.
        shutil.copy2(PSG_MODELS / "en_US-libritts_r-medium.pt.json", config)
    return dest


def ensure_real_speech(language: str) -> dict[str, Path]:
    """Habla real del idioma (MLS dev → entrenar, test → falsas activaciones)."""
    lang = MLS_LANG.get(language)
    if lang is None:
        return {}
    out = {}
    for split in ("dev", "test"):
        folder = CACHE / "speech" / f"mls_{language}_{split}"
        if not is_done(folder):
            folder.mkdir(parents=True, exist_ok=True)
            shard = hf_file(
                "facebook/multilingual_librispeech", f"{lang}/{split}-00000-of-00001.parquet"
            )
            with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
                list(
                    pool.map(
                        lambda item, f=folder: to_wav16k(item[1], f / f"{item[0]:05d}.wav"),
                        parquet_audio(shard),
                    )
                )
            mark_done(folder)
        out[split] = folder
    return out


# ── 2. Muestras ──────────────────────────────────────────────────────────────


def phonemes(language: str, text: str) -> str:
    from piper.phonemize_espeak import EspeakPhonemizer

    sentences = EspeakPhonemizer().phonemize(language, text)
    return "".join("".join(s) for s in sentences)


# El generador de LibriTTS es inglés: con fonemas que no vio al entrenar
# (β, ʝ, vocales puras) suelta ruido («Oye, Kata», «Oikabe»: 0/40 reconocidas
# por Whisper). Traducidos a fonemas del inventario en-us se entiende (v5/v7
# del 06/12: 26/30 y 25/30). Dos acentos: vocales tensas (A) y reducidas (B).
_CONSONANTS_EN = {"β": "b", "ð": "ð", "ɣ": "ɡ", "ʝ": "j", "ʎ": "j", "x": "h",
                  "ɲ": "nj", "r": "ɹ", "ɾ": "ɹ", "θ": "θ", "ʃ": "ʃ", "tʃ": "tʃ"}  # fmt: skip
_VOWELS_EN = {
    "A": {"stressed": {"a": "æ", "e": "eɪ", "i": "i", "o": "oʊ", "u": "u"},
          "unstressed": {"a": "ə", "e": "eɪ", "i": "i", "o": "oʊ", "u": "u"},
          "diphthongs": {"oj": "ɔɪ", "aj": "aɪ", "ej": "eɪ", "aw": "aʊ", "ow": "oʊ"}},
    "B": {"stressed": {"a": "ɑː", "e": "eɪ", "i": "i", "o": "oʊ", "u": "u"},
          "unstressed": {"a": "ə", "e": "ə", "i": "ɪ", "o": "oʊ", "u": "ʊ"},
          "diphthongs": {}},
}  # fmt: skip


def anglicize(ipa: str, accent: str) -> str:
    """Fonemas españoles (espeak ``es``) → fonemas que conoce el generador en-us."""
    table = _VOWELS_EN[accent]
    out: list[str] = []
    chars = [_CONSONANTS_EN.get(c, c) for c in ipa]
    i = 0
    while i < len(chars):
        c = chars[i]
        stressed = i > 0 and chars[i - 1] == "ˈ"
        pair = c + (chars[i + 1] if i + 1 < len(chars) else "")
        if pair in table["diphthongs"]:
            out.append(table["diphthongs"][pair])
            i += 2
            continue
        if c in table["stressed"]:
            out.append(table["stressed" if stressed else "unstressed"][c])
        else:
            out.append(c)
        i += 1
    text = "".join(out).rstrip(" ,.")
    return text + "."


def _quiet_onnxruntime() -> None:
    """Piper crea sus sesiones de onnxruntime sin fijar hilos y onnxruntime
    intenta atarlos a CPUs que el contenedor no tiene: cientos de líneas
    «[E:onnxruntime] pthread_setaffinity_np failed» que parecen errores y no lo
    son (06/12). Con el número de hilos explícito no lo intenta."""
    import onnxruntime as ort

    if getattr(ort, "_ocabra_quiet", False):
        return
    original = ort.SessionOptions

    def options() -> Any:
        opts = original()
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
        opts.inter_op_num_threads = 1
        return opts

    ort.SessionOptions = options  # type: ignore[assignment]
    ort._ocabra_quiet = True  # type: ignore[attr-defined]


def generate_piper(
    texts: list[str], voices: list[Path], count: int, folder: Path, prefix: str
) -> None:
    """``count`` clips repartidos entre voces, hablantes, velocidades y ruido."""
    from piper import PiperVoice, SynthesisConfig

    folder.mkdir(parents=True, exist_ok=True)
    _quiet_onnxruntime()
    loaded = [PiperVoice.load(str(v)) for v in voices]
    rng = random.Random(f"{prefix}{count}")
    for i in range(count):
        if (folder / f"{prefix}_{i:05d}.wav").exists():
            continue
        voice = loaded[i % len(loaded)]
        config = SynthesisConfig(
            speaker_id=rng.randrange(voice.config.num_speakers),
            length_scale=rng.uniform(0.75, 1.35),
            noise_scale=rng.uniform(0.4, 0.9),
            noise_w_scale=rng.uniform(0.5, 1.0),
        )
        with wave.open(str(folder / f"{prefix}_{i:05d}.wav"), "wb") as wav:
            voice.synthesize_wav(texts[i % len(texts)], wav_file=wav, syn_config=config)
        if i % 200 == 0:
            emit("progress", stage="generating", source=prefix, done=i, total=count)
    if count:
        emit("progress", stage="generating", source=prefix, done=count, total=count)


def generate_libritts(
    phoneme_texts: list[str], model_path: Path, count: int, folder: Path, batch: int = 50
) -> None:
    """Generador de 904 hablantes con pares de hablantes al azar (el CLI los
    recorre en orden: con pocos miles de muestras casi todas serían del 0)."""
    import numpy as np
    import torch
    from piper_sample_generator.__main__ import (
        audio_float_to_int16,
        generate_audio,
        get_phonemes,
    )

    folder.mkdir(parents=True, exist_ok=True)
    existing = len(list(folder.glob("gen_*.wav")))
    if existing >= count:
        return
    torch.set_num_threads(os.cpu_count() or 4)
    model = torch.load(model_path, weights_only=False)
    model.eval()
    config = json.loads(Path(str(model_path) + ".json").read_text())
    sample_rate = config["audio"]["sample_rate"]
    speakers = min(config["num_speakers"], 800)  # los últimos tienen artefactos
    rng = random.Random(count)
    index = existing
    while index < count:
        size = min(batch, count - index)
        ids = [
            get_phonemes("en-us", config, rng.choice(phoneme_texts), False, True)
            for _ in range(size)
        ]
        width = max(len(x) for x in ids)
        ids = [x + [1] * (width - len(x)) for x in ids]
        with torch.no_grad():
            audio, samples = generate_audio(
                model,
                torch.LongTensor([rng.randrange(speakers) for _ in range(size)]),
                torch.LongTensor([rng.randrange(speakers) for _ in range(size)]),
                ids,
                rng.uniform(0.2, 0.8),
                rng.uniform(0.5, 0.9),
                rng.uniform(0.6, 1.0),
                rng.uniform(0.8, 1.3),
                None,
            )
        for j in range(size):
            last = int(samples[j].flatten().sum().item())
            audio[j, 0, last + 1 :] = 0
        pcm = audio_float_to_int16(audio.cpu().numpy())
        for j in range(size):
            data = np.trim_zeros(pcm[j].flatten())
            with wave.open(str(folder / f"gen_{index:05d}.wav"), "wb") as wav:
                wav.setframerate(sample_rate)
                wav.setsampwidth(2)
                wav.setnchannels(1)
                wav.writeframes(data.tobytes())
            index += 1
        emit("progress", stage="generating", source="libritts", done=index, total=count)


# ── 3. Características ───────────────────────────────────────────────────────


def augmenter(rirs: Path, backgrounds: list[Path], duration_s: float | None = 3.2) -> Any:
    """Aumentado del notebook oficial. ``duration_s=None`` deja el clip entero
    (habla larga: el recorte por defecto se quedaría con los últimos 3,2 s)."""
    from microwakeword.audio.augmentation import Augmentation

    return Augmentation(
        augmentation_duration_s=duration_s,
        augmentation_probabilities={
            "SevenBandParametricEQ": 0.1,
            "TanhDistortion": 0.1,
            "PitchShift": 0.1,
            "BandStopFilter": 0.1,
            "AddColorNoise": 0.1,
            "AddBackgroundNoise": 0.75,
            "Gain": 1.0,
            "RIR": 0.5,
        },
        impulse_paths=[str(rirs)],
        background_paths=[str(p) for p in backgrounds],
        background_min_snr_db=-5,
        background_max_snr_db=10,
        min_jitter_s=0.195 if duration_s else 0.0,
        max_jitter_s=0.205 if duration_s else 0.0,
    )


def write_mmap(out_dir: Path, generator: Any) -> int:
    from mmap_ninja.ragged import RaggedMmap

    count = 0

    def counted():
        nonlocal count
        for item in generator:
            count += 1
            yield item

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    RaggedMmap.from_generator(
        out_dir=str(out_dir), sample_generator=counted(), batch_size=100, verbose=False
    )
    return count


def positive_features(
    train_dir: Path, holdout_dir: Path, aug: Any, features: Path
) -> dict[str, int]:
    """train/validation de las voces vistas; testing solo de las reservadas."""
    from microwakeword.audio.clips import Clips
    from microwakeword.audio.spectrograms import SpectrogramGeneration

    seen = Clips(
        input_directory=str(train_dir),
        file_pattern="*.wav",
        random_split_seed=10,
        split_count=0.1,
    )
    counts = {}
    for split, name, repeat, slide in (
        ("train", "training", 2, 10),
        ("validation", "validation", 1, 10),
    ):
        spec = SpectrogramGeneration(clips=seen, augmenter=aug, slide_frames=slide, step_ms=10)
        counts[name] = write_mmap(
            features / name / "wakeword_mmap",
            spec.spectrogram_generator(split=split, repeat=repeat),
        )
        emit(
            "progress",
            stage="features",
            set=f"positive/{name}",
            count=counts[name],
            done=len(counts),
            total=3,
        )
    unseen = Clips(input_directory=str(holdout_dir), file_pattern="*.wav")
    spec = SpectrogramGeneration(clips=unseen, augmenter=aug, slide_frames=1, step_ms=10)
    counts["testing"] = write_mmap(
        features / "testing" / "wakeword_mmap", spec.spectrogram_generator()
    )
    emit(
        "progress",
        stage="features",
        set="positive/testing",
        count=counts["testing"],
        done=3,
        total=3,
    )
    return counts


def user_positive_features(
    train_dir: Path, holdout_dir: Path, aug: Any, features: Path
) -> dict[str, int]:
    """Como :func:`positive_features` pero para las tomas del usuario, que
    pueden ser pocas: sin validación si no da para separarla y sin prueba si
    no hay reservadas."""
    from microwakeword.audio.clips import Clips
    from microwakeword.audio.spectrograms import SpectrogramGeneration

    files = list(train_dir.glob("*.wav"))
    split = 0.1 if len(files) >= 10 else 0
    seen = Clips(
        input_directory=str(train_dir),
        file_pattern="*.wav",
        random_split_seed=10 if split else None,
        split_count=split if split else 0.1,
    )
    counts: dict[str, int] = {}
    passes = (
        (("train", "training", 2), ("validation", "validation", 1))
        if split
        else (("train", "training", 2),)
    )
    for split_name, name, repeat in passes:
        spec = SpectrogramGeneration(clips=seen, augmenter=aug, slide_frames=10, step_ms=10)
        generator = (
            spec.spectrogram_generator(split=split_name, repeat=repeat)
            if split
            else spec.spectrogram_generator(repeat=repeat)
        )
        counts[name] = write_mmap(features / name / "wakeword_mmap", generator)
    if any(holdout_dir.glob("*.wav")):
        unseen = Clips(input_directory=str(holdout_dir), file_pattern="*.wav")
        spec = SpectrogramGeneration(clips=unseen, augmenter=aug, slide_frames=1, step_ms=10)
        counts["testing"] = write_mmap(
            features / "testing" / "wakeword_mmap", spec.spectrogram_generator()
        )
    emit("progress", stage="features", set="user", count=sum(counts.values()), done=1, total=1)
    return counts


def negative_features_from_audio(folder: Path, aug: Any | None, out: Path) -> int:
    from microwakeword.audio.clips import Clips
    from microwakeword.audio.spectrograms import SpectrogramGeneration

    clips = Clips(input_directory=str(folder), file_pattern="*.wav")
    spec = SpectrogramGeneration(clips=clips, augmenter=aug, step_ms=10)
    return write_mmap(out, spec.spectrogram_generator())


# ── 4. Entrenamiento ─────────────────────────────────────────────────────────


VALIDATION_RE = re.compile(r"Validation Batch #(\d+): .*Loss = ([0-9.]+); Mini-Batch #(\d+)")
STEP_RE = re.compile(
    r"Step (\d+) \(nonstreaming\): Validation: recall at no faph = ([0-9.]+) with cutoff ([0-9.]+), "
    r"accuracy = ([0-9.]+)%, recall = ([0-9.]+)%, precision = ([0-9.]+)%, "
    r"ambient false positives = (\d+), estimated false positives per hour = ([0-9.]+), "
    r"loss = ([0-9.]+), auc = ([0-9.]+), average viable recall = ([0-9.]+)"
)
CUTOFF_RE = re.compile(r"Cutoff ([0-9.]+): frr=([0-9.]+); faph=([0-9.]+)")


# TensorFlow coge toda la GPU que puede (allow_growth crece y no suelta: 7,8 GB
# en la 3060 el 06/12 para un modelo de 26 k parámetros). Con un tope, el gestor
# reserva solo eso y la tarjeta sigue sirviendo modelos al lado.
TF_RUNNER = """
import os, runpy, sys
import tensorflow as tf
limit = int(os.environ.get("WAKEWORD_TF_MEMORY_MB") or 0)
for gpu in tf.config.list_physical_devices("GPU"):
    if limit:
        tf.config.set_logical_device_configuration(
            gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=limit)])
sys.argv = ["model_train_eval", *sys.argv[1:]]
runpy.run_module("microwakeword.model_train_eval", run_name="__main__")
"""


def run_training(config_path: Path, train_cfg: dict, log_file: Path) -> None:
    cmd = [
        sys.executable, "-u", "-c", TF_RUNNER,
        "--training_config", str(config_path),
        "--train", "1",
        "--restore_checkpoint", "1",
        "--test_tf_nonstreaming", "0",
        "--test_tflite_nonstreaming", "0",
        "--test_tflite_nonstreaming_quantized", "0",
        "--test_tflite_streaming", "0",
        "--test_tflite_streaming_quantized", "1",
        "--use_weights", "best_weights",
        "mixednet",
        "--pointwise_filters", "64,64,64,64",
        "--repeat_in_block", "1, 1, 1, 1",
        "--mixconv_kernel_sizes", "[5], [7,11], [9,15], [23]",
        "--residual_connection", "0,0,0,0",
        "--first_conv_filters", "32",
        "--first_conv_kernel_size", "5",
        "--stride", "3",
    ]  # fmt: skip
    interval = int(train_cfg["eval_step_interval"])
    total = int(train_cfg["steps"])
    last_emit = 0.0
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert proc.stdout is not None
    buffer = b""
    with log_file.open("a", encoding="utf-8") as handle:
        while True:
            chunk = proc.stdout.read1(65536)
            if not chunk:
                break
            buffer += chunk
            # El entrenador reescribe la línea de progreso con \r: se trocea por
            # \r y \n y solo se reenvían las líneas completas que interesan.
            parts = re.split(rb"[\r\n]", buffer)
            buffer = parts.pop()
            for raw in parts:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                match = VALIDATION_RE.search(line)
                if match:
                    batch, loss, mini = int(match[1]), float(match[2]), int(match[3])
                    step = (batch - 1) * interval + mini
                    now = time.monotonic()
                    if now - last_emit > 10:
                        last_emit = now
                        emit(
                            "progress",
                            stage="training",
                            step=step,
                            total_steps=total,
                            loss=loss,
                        )
                    continue
                handle.write(line + "\n")
                handle.flush()
                print(line, flush=True)
                match = STEP_RE.search(line)
                if match:
                    emit(
                        "progress",
                        stage="training",
                        step=int(match[1]),
                        total_steps=total,
                        eval_loss=float(match[9]),
                        recall=float(match[5]) / 100,
                        precision=float(match[6]) / 100,
                        ambient_faph=float(match[8]),
                        average_viable_recall=float(match[11]),
                    )
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"microwakeword.model_train_eval terminó con código {code}")


def pick_cutoff(roc: list[dict], target_faph: float) -> dict:
    """El umbral más bajo (más recall) que cumple la meta de falsas activaciones/h."""
    # El 1,00 de la curva es «no activarse nunca» (frr=1): no cuenta como opción.
    usable = [p for p in roc if p["cutoff"] < 1.0 and p["frr"] < 1.0] or roc
    viable = [p for p in usable if p["faph"] <= target_faph]
    if not viable:
        # Ninguno cumple la meta: el que menos se dispara (el informe lo dice).
        return min(usable, key=lambda p: (p["faph"], p["frr"]))
    return min(viable, key=lambda p: (p["frr"], p["cutoff"]))


# ── Principal ────────────────────────────────────────────────────────────────


PRESET_STEPS = {"rapido": 10000, "normal": 25000, "a_fondo": 50000}


def load_job(path: Path) -> dict:
    """``job.json`` → parámetros internos.

    Acepta el esquema de la api (``sources``/``negatives``/``train.preset``,
    ver ``docs/tasks/wakeword-training-plan.md``) y el plano de la PoC.
    """
    job = json.loads(path.read_text())
    merged = {**DEFAULTS, **job}
    train = dict(job.get("train") or {})
    if train.get("preset") in PRESET_STEPS and "steps" not in train:
        train["steps"] = PRESET_STEPS[train["preset"]]
    merged["train"] = {**DEFAULTS["train"], **train}
    if "adversarial_weight" in train:
        merged["adversarial_weight"] = train["adversarial_weight"]
    sources = job.get("sources") or {}
    piper = sources.get("piper")
    if isinstance(piper, dict):
        merged["voices"] = piper.get("voices") or "all"
        merged["piper_samples"] = int(piper.get("count", 3000)) if piper.get("enabled", True) else 0
        # Prueba y casi palabras proporcionales a lo pedido (antes 400 y 1500
        # fijos aunque se pidieran 200 muestras).
        merged["holdout_samples"] = min(400, max(50, merged["piper_samples"] // 7))
        merged["adversarial_samples"] = min(1500, merged["piper_samples"] // 2)
        if not piper.get("enabled", True):
            merged["holdout_samples"] = 0
    libritts = sources.get("libritts")
    if isinstance(libritts, dict):
        merged["generator_samples"] = (
            int(libritts.get("count", 3000)) if libritts.get("enabled", True) else 0
        )
    clones = sources.get("clones") or {}
    merged["clones"] = clones if clones.get("enabled") and clones.get("engines") else None
    merged["user_holdout_share"] = float(sources.get("user_holdout_share", 0.3))
    negatives = job.get("negatives") or {}
    merged["official_negatives"] = bool(negatives.get("official", True))
    if "speech_language" in negatives:
        merged["spanish_speech"] = bool(negatives["speech_language"])
    merged["adversarial_per_speaker"] = int(negatives.get("adversarial_per_speaker", 6))
    merged["stt_filter"] = bool(job.get("stt_filter", False))
    if not merged.get("wake_word"):
        raise ValueError("Falta 'wake_word'")
    if not merged.get("phrases"):
        merged["phrases"] = [merged["wake_word"]]
    return merged


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", default="/work/job.json")
    parser.add_argument(
        "--stop-after", choices=["assets", "generating", "features", "training"], default=None
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for noisy in ("piper", "piper_sample_generator", "urllib3", "httpx", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    work = Path(args.job).resolve().parent
    out = work / "out"
    out.mkdir(exist_ok=True)
    job = load_job(Path(args.job))
    language = job["language"]
    slug = slugify(job["wake_word"])
    started = time.time()

    phase("assets")
    ensure_negatives()
    rirs = ensure_rirs()
    backgrounds = ensure_background()
    voices = ensure_voices(language, job["voices"])
    if not voices:
        raise ValueError(f"No hay voces de Piper para el idioma '{language}'")
    # El api no ve esta caché (la monta solo el entrenador): se le cuenta cuánto
    # ocupa para la tarjeta «Espacio en disco» de Entrenamiento.
    emit("metric", cache_bytes=folder_bytes(CACHE))
    holdout = set(HOLDOUT_SPEAKERS.get(language, []))

    def speaker(path: Path) -> str:
        return path.stem.split("-")[1] if path.stem.count("-") >= 2 else path.stem

    train_voices = [v for v in voices if speaker(v) not in holdout] or voices
    holdout_voices = [v for v in voices if speaker(v) in holdout] or voices[-1:]
    generator = ensure_generator() if job["generator_samples"] else None
    speech = ensure_real_speech(language) if job["spanish_speech"] else {}
    emit(
        "metric",
        voices=[v.stem for v in train_voices],
        holdout_voices=[v.stem for v in holdout_voices],
    )
    clones = job.get("clones")
    refs: list[dict] = []
    if clones and not is_done(work / "samples"):
        from wakeword_voices import ensure_refs

        refs = ensure_refs(CACHE, list(clones.get("corpora") or []), hf_file, emit)
        if not refs:
            raise ValueError("No hay locutores de referencia para clonar")
    if args.stop_after == "assets":
        return 0

    phase("generating")
    samples = work / "samples"
    # Una vez generadas (y quizá filtradas), no se rellenan los huecos: lo que
    # se apartó por ininteligible no tiene que volver a aparecer sin filtrar.
    already = is_done(samples)
    phrases = list(job["phrases"])
    phoneme_texts = [phonemes(language, p) for p in phrases]
    generator_texts = sorted({anglicize(t, accent) for t in phoneme_texts for accent in ("A", "B")})
    emit("metric", phonemes=phoneme_texts, generator_phonemes=generator_texts)
    words = [w for p in phrases for w in re.findall(r"\w+", p) if len(w) > 2]
    adversarial = sorted(set(words + list(job["adversarial_phrases"])) - set(phrases))
    gen_tasks = [] if already else generating_tasks(job, generator is not None, adversarial)
    begin = stage_tasks("generating", gen_tasks)
    if not already:
        # Las llamadas con 0 muestras se mantienen: crean la carpeta, que
        # leen las etapas siguientes.
        if TASK_PIPER in gen_tasks:
            begin(TASK_PIPER, job["piper_samples"])
        generate_piper(phrases, train_voices, job["piper_samples"], samples / "seen", "piper")
        if generator is not None:
            begin(TASK_LIBRITTS, job["generator_samples"])
            generate_libritts(
                generator_texts, generator, job["generator_samples"], samples / "seen"
            )
        if TASK_PIPER_HOLDOUT in gen_tasks:
            begin(TASK_PIPER_HOLDOUT, job["holdout_samples"])
        generate_piper(phrases, holdout_voices, job["holdout_samples"], samples / "holdout", "hold")
    if TASK_PIPER_ADVERSARIAL in gen_tasks:
        begin(TASK_PIPER_ADVERSARIAL, job["adversarial_samples"])
        generate_piper(
            adversarial, voices, job["adversarial_samples"], samples / "adversarial", "adv"
        )
    emit("metric", adversarial_phrases=adversarial)
    if not already:
        from wakeword_voices import Api, generate_clones, place_user_samples, split_speakers

        api = Api(emit=emit) if (clones or job["stt_filter"]) else None
        if clones and api is not None:
            phase("clones")
            begin = stage_tasks("clones", clone_tasks(job, adversarial))
            train_refs, holdout_refs = split_speakers(
                refs, float(clones.get("holdout_share", 0.15))
            )
            engines = list(clones["engines"])
            per = int(clones.get("per_speaker", 20))
            begin(TASK_CLONES_SEEN)
            counts = {
                "seen": generate_clones(api, CACHE, train_refs, engines, phrases, per,
                                        language, samples / "seen", "", emit, "clones"),
            }  # fmt: skip
            begin(TASK_CLONES_HOLDOUT)
            counts["holdout"] = generate_clones(
                api, CACHE, holdout_refs, engines, phrases, max(3, per // 4), language,
                samples / "holdout", "", emit, "clones",
            )  # fmt: skip
            if adversarial and job["adversarial_per_speaker"]:
                begin(TASK_CLONES_ADVERSARIAL)
                counts["adversarial"] = generate_clones(
                    api, CACHE, train_refs, engines[:1], adversarial,
                    job["adversarial_per_speaker"], language, samples / "adversarial",
                    "adv-", emit, "clones",
                )  # fmt: skip
            emit("metric", clones=counts, speakers={"train": len(train_refs),
                                                    "holdout": len(holdout_refs)})  # fmt: skip
        if (samples / REPLACE_USER).exists():
            reset_user_samples(samples)
        user = place_user_samples(work, job["user_holdout_share"])
        if user["train"] or user["holdout"]:
            emit("metric", user_samples=user)
        if job["stt_filter"] and api is not None:
            from wakeword_voices import stt_filter

            phase("filtering")
            generated = ("piper_", "gen_", "hold_", "qw-", "cb-")
            splits = ("seen", "holdout")
            begin = stage_tasks("filtering", [TASK_FILTER[split] for split in splits])
            filtered = {}
            for split in splits:
                begin(TASK_FILTER[split])
                filtered[split] = stt_filter(
                    api, samples / split, phrases, language, generated, emit
                )
            emit("metric", stt_filter=filtered)
        mark_done(samples)
    elif (samples / REPLACE_USER).exists():
        # Muestras reutilizadas de otro trabajo (``.ok`` copiado): solo se
        # vuelven a repartir las grabaciones del usuario (entran las nuevas).
        from wakeword_voices import place_user_samples

        reset_user_samples(samples)
        user = place_user_samples(work, job["user_holdout_share"])
        if user["train"] or user["holdout"]:
            emit("metric", user_samples=user)
    # Frases parecidas grabadas por el usuario: siempre se vuelven a repartir
    # (idempotente; un «Mejorar» puede cambiar los conjuntos elegidos).
    from wakeword_voices import place_user_near_misses

    near = place_user_near_misses(work)
    if near["train"] or near["holdout"]:
        emit("metric", user_near_misses=near)
    (samples / REPLACE_USER).unlink(missing_ok=True)
    if args.stop_after == "generating":
        return 0

    phase("features")
    features = work / "features"
    aug = augmenter(rirs, backgrounds)
    feature_list = []
    use_adversarial = bool(adversarial and job["adversarial_samples"])
    real = features / f"speech_{language}"
    home = features / "ambient_user"
    ambient_files = sorted((samples / "ambient").glob("*/*.wav"))
    ambient_cut = len(ambient_files) * 7 // 10 if len(ambient_files) > 1 else 0
    user_pos = features / "user_positive"
    user_adv = features / "user_adversarial"
    user_seen = sorted((samples / "user_seen").glob("usr-*.wav"))
    user_holdout = sorted((samples / "user_holdout").glob("usr-*.wav"))
    user_near = sorted((samples / "user_adversarial").glob("usr-adv-*.wav"))
    begin = stage_tasks(
        "features",
        feature_tasks(
            not is_done(features / "positive"),
            use_adversarial and not is_done(features / "adversarial"),
            bool(speech) and not is_done(real),
            bool(ambient_files) and not is_done(home),
            bool(user_seen) and not is_done(user_pos),
            bool(user_near) and not is_done(user_adv),
        ),
    )
    if not is_done(features / "positive"):
        begin(TASK_FEATURES_POSITIVE, 3)
        counts = positive_features(
            samples / "seen", samples / "holdout", aug, features / "positive"
        )
        emit("metric", positive_features=counts)
        mark_done(features / "positive")
    feature_list.append(
        {
            "features_dir": str(features / "positive"),
            "sampling_weight": 2.0,
            "penalty_weight": 1.0,
            "truth": True,
            "truncation_strategy": "truncate_start",
            "type": "mmap",
        }
    )
    if use_adversarial:
        if not is_done(features / "adversarial"):
            begin(TASK_FEATURES_ADVERSARIAL, 1)
            n = negative_features_from_audio(
                samples / "adversarial", aug, features / "adversarial" / "training" / "adv_mmap"
            )
            emit("progress", stage="features", set="adversarial", done=1, total=1)
            emit("metric", adversarial_features=n)
            mark_done(features / "adversarial")
        feature_list.append(
            {
                "features_dir": str(features / "adversarial"),
                "sampling_weight": float(job.get("adversarial_weight", 5.0)),
                "penalty_weight": 1.0,
                "truth": False,
                "truncation_strategy": "truncate_start",
                "type": "mmap",
            }
        )
    if speech:
        if not is_done(real):
            begin(TASK_FEATURES_SPEECH, 2)
            n_train = negative_features_from_audio(
                speech["dev"],
                augmenter(rirs, backgrounds, None),
                real / "training" / f"mls_{language}_dev_mmap",
            )
            emit("progress", stage="features", set=f"speech/{language}", done=1, total=2)
            # Sin aumentado: es la medida de falsas activaciones con habla real.
            n_val = negative_features_from_audio(
                speech["test"], None, real / "validation_ambient" / f"mls_{language}_test_mmap"
            )
            shutil.copytree(
                real / "validation_ambient", real / "testing_ambient", dirs_exist_ok=True
            )
            emit("progress", stage="features", set=f"speech/{language}", done=2, total=2)
            emit("metric", real_speech_features={"training": n_train, "ambient": n_val})
            mark_done(real)
        feature_list.append(
            {
                "features_dir": str(real),
                "sampling_weight": 10.0,
                "penalty_weight": 1.0,
                "truth": False,
                "truncation_strategy": "random",
                "type": "mmap",
            }
        )
    if ambient_files:
        # Audio de la casa del usuario: lo que más se parece a donde va a
        # escuchar. Una parte entrena como negativo y el resto mide las
        # falsas activaciones (si solo hay un fichero, solo mide).
        if not is_done(home):
            cut = ambient_cut
            begin(TASK_FEATURES_AMBIENT, 2 if cut else 1)
            for split, files in (("train", ambient_files[:cut]), ("test", ambient_files[cut:])):
                staging = work / "samples" / f"_ambient_{split}"
                staging.mkdir(parents=True, exist_ok=True)
                for src in files:
                    target = staging / f"{src.parent.name[:8]}-{src.name}"
                    if not target.exists():
                        shutil.copy2(src, target)
            if cut:
                negative_features_from_audio(
                    work / "samples" / "_ambient_train", None, home / "training" / "home_mmap"
                )
                emit("progress", stage="features", set="ambient", done=1, total=2)
            negative_features_from_audio(
                work / "samples" / "_ambient_test", None,
                home / "validation_ambient" / "home_mmap",
            )  # fmt: skip
            emit("progress", stage="features", set="ambient", done=2 if cut else 1,
                 total=2 if cut else 1)  # fmt: skip
            shutil.copytree(
                home / "validation_ambient", home / "testing_ambient", dirs_exist_ok=True
            )
            mark_done(home)
        feature_list.append(
            {
                "features_dir": str(home),
                "sampling_weight": 10.0,
                "penalty_weight": 1.0,
                "truth": False,
                "truncation_strategy": "random",
                "type": "mmap",
            }
        )
    # Vuestras grabaciones, lo último: con tomas nuevas («Mejorar») es lo único
    # que se recalcula; lo sintético viene del trabajo anterior.
    if user_seen:
        if not is_done(user_pos):
            begin(TASK_FEATURES_USER, 3 if user_holdout else 2)
            counts = user_positive_features(
                samples / "user_seen", samples / "user_holdout", aug, user_pos
            )
            emit("metric", user_positive_features=counts)
            mark_done(user_pos)
        feature_list.append(
            {
                "features_dir": str(user_pos),
                "sampling_weight": USER_POSITIVE_WEIGHT,
                "penalty_weight": 1.0,
                "truth": True,
                "truncation_strategy": "truncate_start",
                "type": "mmap",
            }
        )
    if user_near:
        if not is_done(user_adv):
            begin(TASK_FEATURES_USER_NEAR, 1)
            n = negative_features_from_audio(
                samples / "user_adversarial", aug, user_adv / "training" / "user_adv_mmap"
            )
            emit("metric", user_adversarial_features=n)
            mark_done(user_adv)
        feature_list.append(
            {
                "features_dir": str(user_adv),
                "sampling_weight": USER_NEAR_WEIGHT,
                "penalty_weight": 1.0,
                "truth": False,
                "truncation_strategy": "truncate_start",
                "type": "mmap",
            }
        )
    negatives = CACHE / "negatives"
    official = (
        (("speech", 10.0), ("dinner_party", 10.0), ("no_speech", 5.0))
        if job["official_negatives"]
        else ()
    )
    for name, weight in official:
        feature_list.append(
            {
                "features_dir": str(negatives / name),
                "sampling_weight": weight,
                "penalty_weight": 1.0,
                "truth": False,
                "truncation_strategy": "random",
                "type": "mmap",
            }
        )
    feature_list.append(
        {
            "features_dir": str(negatives / "dinner_party_eval"),
            "sampling_weight": 0.0,
            "penalty_weight": 1.0,
            "truth": False,
            "truncation_strategy": "split",
            "type": "mmap",
        }
    )
    if args.stop_after == "features":
        return 0

    phase("training", total_steps=job["train"]["steps"])
    t = job["train"]
    train_dir = work / "trained"
    config = {
        "window_step_ms": 10,
        "train_dir": str(train_dir),
        "features": feature_list,
        "training_steps": [int(t["steps"])],
        "positive_class_weight": [t["positive_class_weight"]],
        "negative_class_weight": [t["negative_class_weight"]],
        "learning_rates": [float(t["learning_rate"])],
        "batch_size": int(t["batch_size"]),
        "time_mask_max_size": [0],
        "time_mask_count": [0],
        "freq_mask_max_size": [0],
        "freq_mask_count": [0],
        "eval_step_interval": int(t["eval_step_interval"]),
        "clip_duration_ms": int(t["clip_duration_ms"]),
        "target_minimization": 0.9,
        "minimization_metric": None,
        "maximization_metric": "average_viable_recall",
    }
    import yaml

    config_path = work / "training_parameters.yaml"
    config_path.write_text(yaml.safe_dump(config))
    run_training(config_path, t, work / "train.log")
    if args.stop_after == "training":
        return 0

    phase("exporting")
    folder = train_dir / "tflite_stream_state_internal_quant"
    tflite = folder / "stream_state_internal_quant.tflite"
    roc = [
        {"cutoff": float(m[1]), "frr": float(m[2]), "faph": float(m[3])}
        for m in CUTOFF_RE.finditer((folder / "tflite_streaming_roc.txt").read_text())
    ]
    chosen = pick_cutoff(roc, float(job["target_faph"]))
    shutil.copy2(tflite, out / f"{slug}.tflite")
    manifest = {
        "type": "micro",
        "wake_word": job["wake_word"],
        "author": job.get("author") or "oCabra",
        "website": job.get("website") or "",
        "model": f"{slug}.tflite",
        "trained_languages": [language],
        "version": 2,
        "micro": {
            "probability_cutoff": round(chosen["cutoff"], 2),
            "feature_step_size": 10,
            "sliding_window_size": int(job["sliding_window_size"]),
            "tensor_arena_size": int(job.get("tensor_arena_size") or 30000),
            "minimum_esphome_version": "2024.7.0",
        },
    }
    (out / f"{slug}.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    report = {
        "wake_word": job["wake_word"],
        "slug": slug,
        "probability_cutoff": chosen["cutoff"],
        "expected_faph": chosen["faph"],
        "expected_frr": chosen["frr"],
        "target_faph": job["target_faph"],
        "roc": roc,
        "tflite_bytes": tflite.stat().st_size,
        "seconds": round(time.time() - started),
    }
    phase("evaluating")
    from wakeword_eval import evaluate

    report["by_source"] = evaluate(
        out / f"{slug}.tflite", samples, chosen["cutoff"], int(job["sliding_window_size"])
    )
    if chosen["faph"] > float(job["target_faph"]):
        report["warning"] = (
            f"Ningún umbral cumple la meta de {job['target_faph']} falsas activaciones por "
            f"hora; se usa el que menos se dispara ({chosen['faph']}/h)."
        )
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    emit("done", report={k: v for k, v in report.items() if k != "roc"})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        emit("error", message=f"{type(exc).__name__}: {exc}")
        raise
