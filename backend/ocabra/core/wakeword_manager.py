"""Palabras de activación (microWakeWord → ESPHome) entrenadas desde oCabra.

Ver ``docs/tasks/wakeword-training-plan.md``. Hermano de
:mod:`ocabra.core.training_manager` (LoRA), con el que comparte el formato de
eventos (``@@ {...}``) y la forma de lanzar contenedores (docker-agent,
``training.run``). Cada trabajo son dos ejecuciones del mismo entrenador
(``backend/training/wakeword/wakeword_train.py``):

- ``wakeword-prepare`` (sin GPU, en la red del api): recursos, voces Piper y
  LibriTTS, clones y filtro STT **a través de la API** (``127.0.0.1:8000``)
  con una clave temporal del usuario que encargó el trabajo. El scheduler reparte la GPU
  entre los modelos de TTS/STT como con cualquier otra petición.
- ``wakeword-train`` (una GPU): TensorFlow con tope de memoria
  (``wakeword_tf_memory_mb``), así que solo se reserva eso (+1 GB de margen)
  con ``lock_vram`` y no la tarjeta entera como en los LoRA.

Las grabaciones del usuario son **conjuntos reutilizables**
(``wakeword/samples/<id>/*.wav``, 16 kHz mono 16 bits, normalizados al subir);
el gestor los copia a la carpeta del trabajo antes de preparar. El resultado
(``<slug>.tflite`` + ``<slug>.json``) se copia a ``wakeword/served/<id>/`` y se
sirve sin auth en ``/wakewords/<id>/<token>/<slug>.json`` (ESPHome no manda
cabeceras; el token de la ruta la hace no adivinable).

La clave de la preparación es **del usuario que encargó el trabajo** (sus
permisos y sus estadísticas; hereda el grupo si lo encargó con una clave de
grupo), caduca en ``JOB_KEY_HOURS`` y se borra al acabar la preparación. Nunca
la de benchmarks: su tráfico se captura y CLAUDE.md prohíbe extenderlo.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import io
import json
import os
import re
import secrets
import shutil
import time
import uuid
import wave
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog
from sqlalchemy import select

from ocabra.config import settings
from ocabra.core.training_manager import finite, parse_event, tail_lines, thin
from ocabra.core.wakeword_planning import STAGE_END, track_stage
from ocabra.database import AsyncSessionLocal
from ocabra.db.wakeword import WakewordJob, WakewordSampleSet

logger = structlog.get_logger(__name__)

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "training" / "wakeword"
ACTIVE = ("queued", "preparing", "training")
RUNNING = ("preparing", "training")
#: Versión del entrenador con la que se crea un trabajo (``config._trainer``; los
#: anteriores a esto no la llevan y cuentan como 1). Súbela cuando un cambio del
#: entrenador haga que merezca la pena reentrenar, y explica por qué en
#: ``TRAINER_CHANGES``: la ficha de cada palabra avisa de lo que le afecta.
TRAINER_VERSION = 3
#: version → (qué mejoró, solo afecta a los trabajos con tomas propias)
TRAINER_CHANGES: dict[int, tuple[str, bool]] = {
    2: (
        "El entrenamiento recorta ahora el silencio de vuestras tomas: con él, la palabra "
        "quedaba medio fuera de lo que mira el modelo y aprendía peor de vuestra voz.",
        True,
    ),
    3: (
        "Vuestras tomas y frases parecidas se procesan aparte y al final: al añadir más se "
        "reentrena en mucho menos tiempo, y pesan más frente a las miles de voces sintéticas.",
        True,
    ),
}


def trainer_updates(config: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Mejoras del entrenador posteriores a las de este trabajo: ``[{version,
    text, needs_user_takes}]``."""
    version = int((config or {}).get("_trainer") or 1)
    return [
        {"version": v, "text": text, "needs_user_takes": needs}
        for v, (text, needs) in sorted(TRAINER_CHANGES.items())
        if v > version
    ]


#: Pausa antes de reintentar un trabajo que no pudo arrancar su contenedor.
AGENT_RETRY_S = 20.0
#: Veces que una preparación cortada vuelve a la cola antes de darla por fallida.
MAX_CUT_RETRIES = 3
FINISHED = ("completed", "failed", "cancelled")
CURVE_KEYS = ("loss", "eval_loss", "recall", "ambient_faph")
CURVE_MAX_POINTS = 2000
PROGRESS_SAVE_EVERY_S = 10.0
#: positive: la palabra dicha por el usuario; ambient: el ruido de la casa;
#: near_miss: frases parecidas que NO deben activarla, dichas por el usuario.
SAMPLE_KINDS = ("positive", "ambient", "near_miss")
AUDIO_EXTENSIONS = (".wav", ".mp3", ".ogg", ".oga", ".opus", ".webm", ".m4a", ".flac", ".aac")
# Una toma con la palabra no dura más que esto: lo largo es un error (o audio
# de la casa subido al conjunto equivocado).
MAX_POSITIVE_SECONDS = 30.0
# El audio de la casa puede ser largo, pero no sin límite.
MAX_AMBIENT_SECONDS = 3600.0
MAX_UPLOAD_BYTES = 1024 * 2**20
MAX_ZIP_MEMBERS = 5000
FFMPEG_TIMEOUT_S = 300
# Usuario de servicio de la 0.183.x: ya no se usa (la clave es del dueño del
# trabajo); se borra al arrancar si existe.
LEGACY_SERVICE_USERNAME = "ocabra-wakeword"
# Clave temporal del dueño del trabajo para la preparación (clones y filtro STT).
JOB_KEY_PREFIX = "Entrenamiento de palabra"
JOB_KEY_HOURS = 12
API_URL = "http://127.0.0.1:8000"
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,80}$")
SAMPLE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.wav$")
# Carpetas de ``samples/`` de un trabajo que se pueden escuchar desde la UI
JOB_SAMPLE_FOLDERS = ("seen", "holdout", "adversarial")
PROFILE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,200}$")
# Margen sobre el tope de TensorFlow (contexto CUDA, cuDNN…). Se suma al
# ``vram_buffer_mb`` que ya descuenta ``get_free_vram``: con 1024 pedía 8,7 GB
# reales para un TF de 7 GB y, con whisper (PIN) en la 3060, no cabía nunca
# (08/12, «Oye Pepe» esperando en «reserving» con 8,5 GB libres).
VRAM_MARGIN_MB = 512
# Política ``free_only``: cada cuánto se mira si ya hay VRAM libre.
GPU_WAIT_POLL_S = 10.0
# Probar el modelo con tu voz: audio corto y pocas inferencias a la vez (CPU).
MAX_TEST_SECONDS = 15.0
TEST_CONCURRENCY = 2
# Casi palabras sugeridas por un LLM: lo que se espera a la respuesta.
SUGGEST_TIMEOUT_S = 120.0


class WakewordError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


# ── Catálogo de recursos ─────────────────────────────────────────────────────

# Voces Piper buenas por idioma. Las rotas (mls_10246, mls_9972, ald-medium)
# se quedan fuera a propósito: generan audio ininteligible (PoC 06/12).
PIPER_VOICES: dict[str, list[dict[str, Any]]] = {
    "es": [
        {"id": "es_AR-daniela-high", "name": "Daniela (Argentina)", "quality": "high"},
        {"id": "es_ES-carlfm-x_low", "name": "Carlfm (España)", "quality": "x_low"},
        {"id": "es_ES-davefx-medium", "name": "Davefx (España)", "quality": "medium"},
        {
            "id": "es_ES-sharvard-medium",
            "name": "Sharvard (España)",
            "quality": "medium",
            "speakers": 2,
        },
        {"id": "es_MX-ald-x_low", "name": "Ald (México)", "quality": "x_low"},
        {"id": "es_MX-claude-high", "name": "Claude (México)", "quality": "high"},
    ],
}
BROKEN_PIPER_VOICES = ("es_ES-mls_10246-low", "es_ES-mls_9972-low", "es_MX-ald-medium")

# Corpus de locutores reales para clonar (marcador: ``refs/<id>/index.json``).
CORPORA: list[dict[str, Any]] = [
    {"id": "mls", "name": "Multilingual LibriSpeech", "accent": "España y otros",
     "language": "es", "speakers": 40, "license": "CC BY 4.0"},
    {"id": "voxpopuli", "name": "VoxPopuli", "accent": "Parlamento Europeo",
     "language": "es", "speakers": 49, "license": "CC0"},
    {"id": "google-ar", "name": "Google crowdsourced (Argentina)", "accent": "Argentina",
     "language": "es", "speakers": 28, "license": "CC BY-SA 4.0"},
    {"id": "google-cl", "name": "Google crowdsourced (Chile)", "accent": "Chile",
     "language": "es", "speakers": 18, "license": "CC BY-SA 4.0"},
    {"id": "google-co", "name": "Google crowdsourced (Colombia)", "accent": "Colombia",
     "language": "es", "speakers": 17, "license": "CC BY-SA 4.0"},
]  # fmt: skip

# Negativos, ruido y reverberación (marcadores en la caché del entrenador).
NEGATIVES: list[dict[str, Any]] = [
    {"id": "microwakeword", "name": "Negativos precomputados de microWakeWord", "kind": "negative",
     "license": "CC BY-NC 4.0", "non_commercial": True, "size_bytes": 18 * 10**9,
     "markers": ["negatives/speech", "negatives/dinner_party", "negatives/no_speech",
                 "negatives/dinner_party_eval"]},
    {"id": "mls_speech", "name": "Habla real del idioma (MLS dev/test)", "kind": "speech",
     "license": "CC BY 4.0", "non_commercial": False, "size_bytes": 2 * 10**9,
     "language": "es", "markers": ["speech/mls_{language}_dev", "speech/mls_{language}_test"]},
    {"id": "background", "name": "Ruido de fondo (FMA xsmall + AudioSet)", "kind": "noise",
     "license": "mixta, no comercial", "non_commercial": True, "size_bytes": 350 * 10**6,
     "markers": ["background/fma_16k", "background/audioset_16k"]},
    {"id": "mit_rir", "name": "Respuestas al impulso del MIT", "kind": "rir",
     "license": "uso de investigación", "non_commercial": True, "size_bytes": 10 * 10**6,
     "markers": ["rir"]},
]  # fmt: skip


def cache_dir_in_api() -> Path | None:
    """La caché de recursos vista desde el api, o None si el api no la ve.

    Por defecto vive bajo ``training_data_dir`` (que el api monta); si se
    apuntó a otro disco del host con ``wakeword_cache_host_dir``, el api solo
    la ve si casualmente esa ruta existe también dentro del contenedor.
    """
    host = settings.wakeword_cache_host_dir.strip()
    path = Path(host) if host else Path(settings.training_data_dir) / "cache" / "wakeword"
    try:
        return path if path.is_dir() else None
    except OSError:
        return None


def _cached(cache: Path | None, markers: list[str]) -> bool | None:
    if cache is None:
        return None
    try:
        return all((cache / m / ".ok").exists() for m in markers)
    except OSError:
        return None


def resources_catalog(language: str, cache: Path | None) -> dict[str, Any]:
    """Catálogo estático del idioma con lo que ya está en caché (None = no se sabe)."""
    voices = [
        {**v, "license": "según voz (MIT/CC)"}
        for v in PIPER_VOICES.get(language, [])
        if v["id"] not in BROKEN_PIPER_VOICES
    ]
    corpora = []
    for corpus in CORPORA:
        if corpus["language"] != language:
            continue
        cached: bool | None = None
        if cache is not None:
            try:
                cached = (cache / "refs" / corpus["id"] / "index.json").exists()
            except OSError:
                cached = None
        corpora.append({**corpus, "size_bytes": None, "cached": cached})
    negatives = []
    for item in NEGATIVES:
        if item.get("language") and item["language"] != language:
            continue
        markers = [m.format(language=language) for m in item["markers"]]
        negatives.append(
            {
                **{k: v for k, v in item.items() if k != "markers"},
                "cached": _cached(cache, markers),
            }
        )
    generator_cached: bool | None = None
    if cache is not None:
        with contextlib.suppress(OSError):
            generator_cached = (cache / "generator" / "en_US-libritts_r-medium.pt").exists()
    return {
        "language": language,
        "piper": {"voices": voices, "hidden_broken": list(BROKEN_PIPER_VOICES)},
        "libritts": {
            "available": True,
            "count": 904,
            "license": "MIT (piper-sample-generator) / CC BY 4.0 (LibriTTS-R)",
            "notes": "Generador inglés: solo sirve con fonemas «anglicados».",
            "cached": generator_cached,
        },
        "corpora": corpora,
        "negatives": negatives,
        "clone_engines": [],
        "cache_visible": cache is not None,
    }


def is_clone_engine(profile_id: str, backend: str | None, base_model_id: str | None) -> bool:
    """Qwen3-TTS Base (backend ``tts``) o Chatterbox multilingüe."""
    text = f"{profile_id} {base_model_id or ''}".lower()
    if backend == "tts":
        return "qwen3-tts" in text and "base" in text
    if backend == "chatterbox":
        return "multilingual" in text
    return False


# ── Puro: job.json, eventos, nombres ─────────────────────────────────────────


def gpu_policy(config: dict[str, Any] | None) -> str:
    """``config.train.gpu_policy`` del trabajo: ``free_only`` (defecto: espera
    a que haya VRAM libre sin expulsar) o ``make_room`` (expulsa lo expulsable,
    el comportamiento de la 0.183)."""
    train = (config or {}).get("train")
    policy = train.get("gpu_policy") if isinstance(train, dict) else None
    return "make_room" if policy == "make_room" else "free_only"


def build_job_file(job: WakewordJob) -> dict[str, Any]:
    """``job.json`` que lee ``wakeword_train.py`` (esquema del plan)."""
    config = {
        k: v
        for k, v in dict(job.config or {}).items()
        if k not in ("id", "name", "wake_word", "language")
    }
    return {
        "id": str(job.id),
        "name": job.name,
        "wake_word": job.wake_word,
        "language": job.language,
        **config,
    }


def apply_event(job: WakewordJob, event: dict[str, Any]) -> None:
    """Refleja un evento de ``wakeword_train.py`` en el trabajo (sin guardar)."""
    event = finite(event)
    kind = event.get("event")
    if kind == "phase":
        job.phase = str(event.get("phase") or "") or job.phase
        # La subtarea es de la etapa anterior: que no se arrastre a la nueva.
        if job.progress and "task" in job.progress:
            job.progress = {
                k: v for k, v in job.progress.items() if k not in ("task", "tasks", "task_label")
            }
        if event.get("total_steps"):
            job.progress = {**(job.progress or {}), "total_steps": event["total_steps"]}
    elif kind == "progress":
        fields = {k: v for k, v in event.items() if k != "event"}
        progress = {**(job.progress or {}), **fields}
        # ``waiting: null`` = se reanudó: la espera deja de mostrarse.
        if "waiting" in fields and not fields["waiting"]:
            progress.pop("waiting", None)
        job.progress = progress
        step = event.get("step")
        curve = dict(job.curve or {})
        for key in CURVE_KEYS:
            value = event.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if isinstance(step, int):
                    points = list(curve.get(key) or [])
                    points.append([step, round(float(value), 5)])
                    curve[key] = thin(points, CURVE_MAX_POINTS)
        job.curve = curve
    elif kind == "metric":
        metrics = {k: v for k, v in event.items() if k != "event"}
        job.report = {**(job.report or {}), **metrics}
    elif kind == "done":
        if isinstance(event.get("report"), dict):
            job.report = {**(job.report or {}), **event["report"]}
    elif kind == "error":
        job.error = str(event.get("message") or "error")[:4000]


def deep_merge(base: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """``changes`` sobre ``base``; los diccionarios se mezclan, el resto se sustituye."""
    out = dict(base)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def safe_sample_name(original: str) -> str:
    """Nombre de fichero seguro para una toma: sin rutas ni caracteres raros, ``.wav``."""
    base = original.replace("\\", "/").rsplit("/", 1)[-1]
    stem = base.rsplit(".", 1)[0] if "." in base else base
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._")[:80]
    return f"{stem or 'toma'}.wav"


def _clean_name(name: Any) -> str:
    clean = str(name or "").strip()
    if not 1 <= len(clean) <= 120:
        raise WakewordError("El nombre tiene que tener entre 1 y 120 caracteres")
    return clean


def valid_sample_name(name: str) -> bool:
    return bool(SAMPLE_NAME_RE.match(name)) and ".." not in name


def token_matches(expected: str | None, given: str) -> bool:
    """Comparación en tiempo constante; sin token (trabajo sin terminar) nunca casa."""
    if not expected or not given:
        return False
    return hmac.compare_digest(expected.encode(), given.encode())


def esphome_yaml(url: str) -> str:
    """Fragmento de ``micro_wake_word`` para pegar en la configuración de ESPHome."""
    return f"micro_wake_word:\n  models:\n    - model: {url}\n"


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate() or 16000
    return round(frames / rate, 3)


async def convert_to_wav16k(src: Path, dest: Path, max_seconds: float) -> float:
    """Convierte cualquier audio a WAV 16 kHz mono 16 bits con ffmpeg.

    Corta a ``max_seconds + 1`` para no convertir horas de audio por error;
    devuelve la duración del resultado. Lanza :class:`WakewordError` si
    ffmpeg no lo entiende.
    """
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-t", str(int(max_seconds) + 1),
        "-vn", "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", "-f", "wav", str(dest),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )  # fmt: skip
    try:
        _out, err = await asyncio.wait_for(proc.communicate(), timeout=FFMPEG_TIMEOUT_S)
    except TimeoutError as exc:
        proc.kill()
        await proc.wait()
        raise WakewordError("La conversión del audio tardó demasiado") from exc
    if proc.returncode != 0:
        await asyncio.to_thread(dest.unlink, missing_ok=True)
        message = (err or b"").decode("utf-8", errors="replace").strip().splitlines()[-1:] or [""]
        raise WakewordError(f"No es un audio que se pueda leer ({message[0][:200]})")
    return await asyncio.to_thread(wav_seconds, dest)


def unzip_audio(archive: Path, dest: Path, limit_bytes: int = MAX_UPLOAD_BYTES) -> list[Path]:
    """Extrae del ZIP solo los audios, con nombres saneados y tope de tamaño.

    No usa ``extractall``: cada miembro se escribe con un nombre propio dentro
    de ``dest`` (nada de rutas del ZIP), y se corta si lo descomprimido pasa de
    ``limit_bytes`` (bombas ZIP).
    """
    out: list[Path] = []
    total = 0
    try:
        handle = zipfile.ZipFile(archive)
    except zipfile.BadZipFile as exc:
        raise WakewordError("El ZIP no es válido") from exc
    with handle:
        members = [
            m
            for m in handle.infolist()
            if not m.is_dir()
            and m.filename.lower().endswith(AUDIO_EXTENSIONS)
            and not m.filename.rsplit("/", 1)[-1].startswith(".")
            and "__MACOSX" not in m.filename
        ]
        if len(members) > MAX_ZIP_MEMBERS:
            raise WakewordError(f"El ZIP tiene más de {MAX_ZIP_MEMBERS} audios")
        for index, member in enumerate(members):
            total += member.file_size
            if total > limit_bytes:
                raise WakewordError("El ZIP descomprimido es demasiado grande")
            ext = "." + member.filename.rsplit(".", 1)[-1].lower()
            target = dest / f"{index:05d}{ext}"
            written = 0
            with handle.open(member) as src, target.open("wb") as dst:
                while chunk := src.read(1 << 20):
                    written += len(chunk)
                    if (
                        written > member.file_size
                        or total - member.file_size + written > limit_bytes
                    ):
                        raise WakewordError("El ZIP descomprimido es demasiado grande")
                    dst.write(chunk)
            out.append(target)
            # Se conserva el nombre original (saneado después) al lado.
            target.with_suffix(target.suffix + ".name").write_text(member.filename)
    return out


# ── Gestor ───────────────────────────────────────────────────────────────────


class WakewordManager:
    def __init__(self, app: Any) -> None:
        self._app = app
        self.root = Path(settings.training_data_dir) / "wakeword"
        self._tasks: dict[uuid.UUID, asyncio.Task] = {}
        self._lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._loop_task: asyncio.Task | None = None
        self._last_save: dict[uuid.UUID, float] = {}
        self._pending: dict[uuid.UUID, list[dict]] = {}
        self._set_locks: dict[uuid.UUID, asyncio.Lock] = {}
        self._test_slots = asyncio.Semaphore(TEST_CONCURRENCY)
        # Preparaciones cortadas y devueltas a la cola, por trabajo (MAX_CUT_RETRIES)
        self._cut_retries: dict[uuid.UUID, int] = {}

    # ── ciclo de vida ──
    async def start(self) -> None:
        for sub in ("samples", "jobs", "served", "tmp"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        if not settings.wakeword_cache_host_dir.strip():
            (Path(settings.training_data_dir) / "cache" / "wakeword").mkdir(
                parents=True, exist_ok=True
            )
        try:
            await self._drop_legacy_identity()
            await self._revoke_job_keys()
        except Exception as exc:  # noqa: BLE001 — limpieza; no impide arrancar
            logger.warning("wakeword_key_cleanup_failed", error=str(exc))
        await self._recover()
        self._loop_task = asyncio.create_task(self._scheduler(), name="wakeword-scheduler")

    async def stop(self) -> None:
        tasks = [self._loop_task, *self._tasks.values()]
        for task in tasks:
            if task:
                task.cancel()
        for task in tasks:
            if task:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    async def _drop_legacy_identity(self) -> None:
        """Borra el usuario de servicio ``ocabra-wakeword`` de la 0.183.x (y sus claves)."""
        import sqlalchemy as sa

        from ocabra.db.auth import ApiKey, User

        async with AsyncSessionLocal() as session:
            user = await session.scalar(
                select(User).where(User.username == LEGACY_SERVICE_USERNAME)
            )
            if user is None:
                return
            await session.execute(sa.delete(ApiKey).where(ApiKey.user_id == user.id))
            await session.delete(user)
            await session.commit()
            logger.info("wakeword_legacy_service_user_removed")

    async def _mint_job_key(self, job: WakewordJob) -> tuple[str, uuid.UUID]:
        """Clave temporal **del usuario que encargó el trabajo** para la preparación.

        Las peticiones de clonación y STT pasan con sus permisos (grupos) y
        cuentan a su nombre en las estadísticas. Si lo encargó con una clave
        limitada a un grupo, esta hereda el grupo. Caduca en
        ``JOB_KEY_HOURS`` y se borra al acabar la preparación. Es de clase
        ``background``: sus peticiones esperan (503 ``background_waiting``) en
        vez de expulsar modelos de producción.
        """
        from datetime import timedelta

        from ocabra.core.auth_manager import generate_api_key
        from ocabra.db.auth import ApiKey

        if job.created_by is None:
            raise WakewordError(
                "El trabajo no tiene dueño: no se puede llamar a la API en su nombre"
            )
        owner = (job.config or {}).get("_owner") or {}
        group = owner.get("key_group_id")
        raw, key_hash, prefix = generate_api_key()
        key_id = uuid.uuid4()
        async with AsyncSessionLocal() as session:
            session.add(
                ApiKey(
                    id=key_id,
                    user_id=job.created_by,
                    name=f"{JOB_KEY_PREFIX} «{job.wake_word}» (temporal)"[:200],
                    key_hash=key_hash,
                    key_prefix=prefix,
                    expires_at=datetime.now(UTC) + timedelta(hours=JOB_KEY_HOURS),
                    group_id=uuid.UUID(group) if group else None,
                    # Trabajo de fondo: cede ante el tráfico de los usuarios y no
                    # expulsa modelos (core/background_requests.py).
                    request_class="background",
                )
            )
            await session.commit()
        return raw, key_id

    async def _revoke_key(self, key_id: uuid.UUID) -> None:
        import sqlalchemy as sa

        from ocabra.db.auth import ApiKey

        async with AsyncSessionLocal() as session:
            await session.execute(sa.delete(ApiKey).where(ApiKey.id == key_id))
            await session.commit()

    async def _revoke_job_keys(self) -> None:
        """Las claves temporales que quedaron de una preparación cortada por un reinicio."""
        import sqlalchemy as sa

        from ocabra.db.auth import ApiKey

        async with AsyncSessionLocal() as session:
            await session.execute(
                sa.delete(ApiKey).where(ApiKey.name.like(f"{JOB_KEY_PREFIX} %(temporal)"))
            )
            await session.commit()

    async def _recover(self) -> None:
        """Recupera lo que estaba en marcha cuando murió la API.

        La preparación es reanudable: el generador omite los WAV que ya
        existen, por lo que vuelve a la cola conservando el trabajo hecho. Lo
        mismo un trabajo que esperaba la GPU (``training`` en ``reserving``):
        TensorFlow aún no había empezado. El entrenamiento TensorFlow ya en
        marcha no tiene un checkpoint reanudable y se marca como fallido para
        no mezclar una ejecución parcial con otra nueva.
        """
        async with AsyncSessionLocal() as session:
            rows = (
                await session.execute(select(WakewordJob).where(WakewordJob.status.in_(RUNNING)))
            ).scalars()
            for job in rows:
                if job.status == "preparing" or (
                    job.status == "training" and job.phase in (None, "reserving")
                ):
                    job.status = "queued"
                    job.error = None
                    job.started_at = None
                    job.finished_at = None
                    job.phase = None
                    progress = dict(job.progress or {})
                    progress["waiting"] = {
                        "reason": "La API se reinició; la preparación se reanudará sola",
                        "since": time.time(),
                    }
                    job.progress = progress
                else:
                    job.status = "failed"
                    job.error = "La API se reinició durante el entrenamiento; vuelve a lanzarlo"
                    job.finished_at = datetime.now(UTC)
                    job.phase = None
            await session.commit()
        self._wake.set()

    # ── recursos ──
    async def resources(self, language: str) -> dict[str, Any]:
        catalog = resources_catalog(language, cache_dir_in_api())
        catalog["clone_engines"] = await self.clone_engines()
        catalog["piper"]["installed"] = [p["model_id"] for p in await self.piper_profiles()]
        return catalog

    async def _profiles(self) -> list[tuple[Any, str | None, Any]]:
        """(perfil, backend, estado) de los perfiles habilitados."""
        registry = getattr(self._app.state, "profile_registry", None)
        mm = getattr(self._app.state, "model_manager", None)
        if registry is None:
            return []
        out = []
        for profile in await registry.list_enabled():
            base = profile.base_model_id or ""
            state = await mm.get_state(base) if (mm is not None and base) else None
            backend = (
                getattr(state, "backend_type", None)
                or profile.backend
                or (base.split("/", 1)[0] if "/" in base else None)
            )
            out.append((profile, backend, state))
        return out

    @staticmethod
    def _loaded(state: Any) -> bool:
        status = getattr(state, "status", None)
        return str(getattr(status, "value", status)) == "loaded"

    async def clone_engines(self) -> list[dict[str, Any]]:
        return [
            {
                "model_id": profile.profile_id,
                "name": profile.display_name or profile.profile_id,
                "backend": backend,
                "loaded": self._loaded(state),
            }
            for profile, backend, state in await self._profiles()
            if is_clone_engine(profile.profile_id, backend, profile.base_model_id)
        ]

    async def piper_profiles(self) -> list[dict[str, Any]]:
        return [
            {"model_id": profile.profile_id, "name": profile.display_name or profile.profile_id}
            for profile, backend, _state in await self._profiles()
            if backend == "piper" or profile.profile_id.startswith("piper")
        ]

    # ── escucha previa ──
    async def preview(
        self,
        *,
        phrase: str,
        language: str,
        source: str,
        voice: str | None = None,
        engine: str | None = None,
        reference: dict[str, str] | None = None,
        count: int = 4,
        auth_headers: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Unos pocos clips con la frase, sintetizados por la API de oCabra con
        las credenciales de quien pregunta (``auth_headers``: su Authorization
        o su cookie de sesión)."""
        if not auth_headers:
            raise WakewordError("Sin credenciales para llamar a la API", 401)
        count = max(1, min(int(count), 6))
        requests: list[tuple[str, dict[str, Any]]] = []
        if source in ("clone", "engine"):
            engines = {e["model_id"] for e in await self.clone_engines()}
            if not engine or engine not in engines:
                raise WakewordError(
                    "Elige un motor de clonación instalado (Qwen3-TTS Base o Chatterbox multilingüe)",
                    409,
                )
            body: dict[str, Any] = {"model": engine, "input": phrase, "language": language}
            if reference:
                body["reference_audio"] = base64.b64encode(
                    (
                        await self.sample_file(uuid.UUID(reference["set_id"]), reference["name"])
                    ).read_bytes()
                ).decode()
            for i in range(count):
                requests.append((f"{engine} #{i + 1}", dict(body)))
        elif source == "piper":
            piper = await self.piper_profiles()
            lang = language.lower().split("-")[0]
            same_language = [p for p in piper if f"-{lang}-" in f"-{p['model_id'].lower()}-"]
            if voice:
                chosen = [p for p in piper if p["model_id"] == voice]
            else:
                chosen = same_language
            if not chosen:
                raise WakewordError(
                    "No hay ninguna voz Piper de este idioma instalada en oCabra para "
                    "escucharla aquí (el entrenador descarga las suyas al preparar)",
                    409,
                )
            speeds = (1.0, 0.9, 1.1)
            for i in range(count):
                profile = chosen[i % len(chosen)]
                speed = speeds[(i // len(chosen)) % len(speeds)]
                requests.append(
                    (
                        f"{profile['name']} ×{speed}",
                        {"model": profile["model_id"], "input": phrase, "speed": speed},
                    )
                )
        elif source == "libritts":
            raise WakewordError(
                "LibriTTS solo se genera dentro del entrenador; no se puede escuchar aquí", 409
            )
        else:
            raise WakewordError(f"Fuente desconocida: {source}")
        return await self._synthesize(requests, auth_headers)

    async def _synthesize(
        self, requests: list[tuple[str, dict[str, Any]]], auth_headers: dict[str, str]
    ) -> list[dict[str, Any]]:
        import httpx

        clips: list[dict[str, Any]] = []
        async with httpx.AsyncClient(
            base_url=API_URL,
            timeout=httpx.Timeout(300.0, connect=10.0),
            headers=auth_headers,
        ) as client:
            for label, body in requests:
                try:
                    response = await client.post(
                        "/v1/audio/speech", json={**body, "response_format": "wav"}
                    )
                except httpx.HTTPError as exc:
                    clips.append({"label": label, "error": str(exc)[:300]})
                    continue
                if response.status_code != 200:
                    try:
                        detail = response.json().get("error", {}).get("message")
                    except (ValueError, AttributeError):
                        detail = None
                    clips.append(
                        {"label": label, "error": detail or f"HTTP {response.status_code}"}
                    )
                    continue
                clips.append(
                    {
                        "label": label,
                        "mime": "audio/wav",
                        "audio_b64": base64.b64encode(response.content).decode(),
                    }
                )
        return clips

    # ── conjuntos de muestras ──
    def sample_dir(self, set_id: uuid.UUID) -> Path:
        return self.root / "samples" / str(set_id)

    async def create_sample_set(
        self, data: dict[str, Any], user_id: uuid.UUID | None
    ) -> WakewordSampleSet:
        if data.get("kind") not in SAMPLE_KINDS:
            raise WakewordError(f"'kind' tiene que ser uno de {list(SAMPLE_KINDS)}")
        async with AsyncSessionLocal() as session:
            row = WakewordSampleSet(
                name=data["name"],
                kind=data["kind"],
                language=data.get("language"),
                phrase=data.get("phrase"),
                sample_count=0,
                total_seconds=0.0,
                speakers=[],
                created_by=user_id,
            )
            session.add(row)
            await session.commit()
            await session.refresh(row)
        self.sample_dir(row.id).mkdir(parents=True, exist_ok=True)
        return row

    async def get_sample_set(self, set_id: uuid.UUID) -> WakewordSampleSet:
        async with AsyncSessionLocal() as session:
            row = await session.get(WakewordSampleSet, set_id)
            if row is None:
                raise WakewordError("Conjunto no encontrado", 404)
            return row

    async def rename_sample_set(self, set_id: uuid.UUID, name: str) -> WakewordSampleSet:
        """Cambia el nombre de un conjunto (1–120 caracteres, sin espacios a los lados)."""
        clean = _clean_name(name)
        async with AsyncSessionLocal() as session:
            row = await session.get(WakewordSampleSet, set_id)
            if row is None:
                raise WakewordError("Conjunto no encontrado", 404)
            row.name = clean
            await session.commit()
            await session.refresh(row)
            return row

    async def delete_sample_set(self, set_id: uuid.UUID) -> None:
        async with AsyncSessionLocal() as session:
            row = await session.get(WakewordSampleSet, set_id)
            if row is None:
                raise WakewordError("Conjunto no encontrado", 404)
            busy = (
                (await session.execute(select(WakewordJob).where(WakewordJob.status.in_(ACTIVE))))
                .scalars()
                .all()
            )
            for job in busy:
                if str(set_id) in _set_ids(job.config):
                    raise WakewordError("Lo usa un trabajo en marcha; espera o cancélalo", 409)
            await session.delete(row)
            await session.commit()
        await asyncio.to_thread(shutil.rmtree, self.sample_dir(set_id), True)

    def _index(self, set_id: uuid.UUID) -> dict[str, dict[str, Any]]:
        path = self.sample_dir(set_id) / "index.json"
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text())
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    def _write_index(self, set_id: uuid.UUID, index: dict[str, dict[str, Any]]) -> None:
        path = self.sample_dir(set_id) / "index.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(index, ensure_ascii=False, indent=1))
        tmp.replace(path)

    async def _refresh_set(self, set_id: uuid.UUID, index: dict[str, dict[str, Any]]) -> None:
        async with AsyncSessionLocal() as session:
            row = await session.get(WakewordSampleSet, set_id)
            if row is None:
                return
            row.sample_count = len(index)
            row.total_seconds = round(sum(float(v.get("seconds") or 0) for v in index.values()), 2)
            row.speakers = sorted({v["speaker"] for v in index.values() if v.get("speaker")})
            row.updated_at = datetime.now(UTC)
            await session.commit()

    def _lock_for(self, set_id: uuid.UUID) -> asyncio.Lock:
        return self._set_locks.setdefault(set_id, asyncio.Lock())

    async def add_files(
        self, set_id: uuid.UUID, uploads: list[tuple[str, Path]], speaker: str | None
    ) -> dict[str, Any]:
        """Convierte y guarda las subidas (``(nombre original, fichero temporal)``).

        Un ``.zip`` se abre y se procesa cada audio de dentro. Lo que no se
        puede leer o es demasiado largo se devuelve en ``rejected``.
        """
        row = await self.get_sample_set(set_id)
        limit = MAX_AMBIENT_SECONDS if row.kind == "ambient" else MAX_POSITIVE_SECONDS
        folder = self.sample_dir(set_id)
        folder.mkdir(parents=True, exist_ok=True)
        speaker = (speaker or "").strip()[:80] or None
        added: list[dict[str, Any]] = []
        rejected: list[dict[str, str]] = []
        work = Path(await asyncio.to_thread(_mkdtemp, self.root / "tmp"))
        try:
            items: list[tuple[str, Path]] = []
            for original, path in uploads:
                if original.lower().endswith(".zip"):
                    try:
                        inner = await asyncio.to_thread(
                            unzip_audio, path, Path(await asyncio.to_thread(_mkdtemp, work))
                        )
                    except WakewordError as exc:
                        rejected.append({"name": original, "reason": str(exc)})
                        continue
                    for member in inner:
                        name_file = member.with_suffix(member.suffix + ".name")
                        items.append((name_file.read_text(), member))
                elif original.lower().endswith(AUDIO_EXTENSIONS):
                    items.append((original, path))
                else:
                    rejected.append({"name": original, "reason": "Formato no admitido"})
            async with self._lock_for(set_id):
                index = self._index(set_id)
                for original, path in items:
                    name = _unique(safe_sample_name(original), index, folder)
                    dest = folder / name
                    try:
                        seconds = await convert_to_wav16k(path, dest, limit)
                    except WakewordError as exc:
                        rejected.append({"name": original, "reason": str(exc)})
                        continue
                    if seconds > limit:
                        dest.unlink(missing_ok=True)
                        rejected.append({"name": original, "reason": f"Dura más de {int(limit)} s"})
                        continue
                    if seconds < 0.2:
                        dest.unlink(missing_ok=True)
                        rejected.append({"name": original, "reason": "Está vacío"})
                        continue
                    entry = {
                        "speaker": speaker,
                        "seconds": seconds,
                        "size": dest.stat().st_size,
                        "created_at": datetime.now(UTC).isoformat(),
                    }
                    index[name] = entry
                    added.append({"name": name, **entry})
                self._write_index(set_id, index)
                await self._refresh_set(set_id, index)
        finally:
            await asyncio.to_thread(shutil.rmtree, work, True)
        return {"added": added, "rejected": rejected}

    async def list_files(self, set_id: uuid.UUID) -> list[dict[str, Any]]:
        await self.get_sample_set(set_id)
        index = self._index(set_id)
        return [{"name": name, **meta} for name, meta in sorted(index.items())]

    async def sample_file(self, set_id: uuid.UUID, name: str) -> Path:
        await self.get_sample_set(set_id)
        if not valid_sample_name(name):
            raise WakewordError("Nombre de fichero no válido", 400)
        path = self.sample_dir(set_id) / name
        if not path.is_file():
            raise WakewordError("Fichero no encontrado", 404)
        return path

    async def delete_file(self, set_id: uuid.UUID, name: str) -> None:
        path = await self.sample_file(set_id, name)
        async with self._lock_for(set_id):
            index = self._index(set_id)
            index.pop(name, None)
            path.unlink(missing_ok=True)
            self._write_index(set_id, index)
            await self._refresh_set(set_id, index)

    # ── trabajos ──
    async def _check_gpu(self, gpu: Any) -> None:
        gm = getattr(self._app.state, "gpu_manager", None)
        states = await gm.get_all_states() if gm else []
        if not isinstance(gpu, int) or not any(s.index == gpu for s in states):
            raise WakewordError(f"No existe la GPU {gpu} en este nodo")

    async def _check_sets(self, config: dict[str, Any]) -> None:
        sources = config.get("sources") or {}
        negatives = config.get("negatives") or {}
        wanted = (
            [("positive", s) for s in sources.get("user_sets") or []]
            + [("ambient", s) for s in negatives.get("ambient_sets") or []]
            + [("near_miss", s) for s in negatives.get("near_miss_sets") or []]
        )
        async with AsyncSessionLocal() as session:
            for kind, raw in wanted:
                try:
                    set_id = uuid.UUID(str(raw))
                except ValueError as exc:
                    raise WakewordError(f"Conjunto no válido: {raw}") from exc
                row = await session.get(WakewordSampleSet, set_id)
                if row is None:
                    raise WakewordError(f"No existe el conjunto {raw}", 404)
                if row.kind != kind:
                    raise WakewordError(
                        f"El conjunto «{row.name}» es de tipo {row.kind}, no {kind}"
                    )

    async def create_job(
        self,
        data: dict[str, Any],
        user_id: uuid.UUID | None,
        parent_id: uuid.UUID | None = None,
        owner: Any = None,
    ) -> WakewordJob:
        config = dict(data.get("config") or {})
        config.pop("_owner", None)
        # El que lo va a entrenar, no el del trabajo del que sale («Mejorar»).
        config["_trainer"] = TRAINER_VERSION
        await self._check_gpu(data.get("gpu"))
        await self._check_sets(config)
        await self._check_reuse(config)
        if owner is not None:
            await self._check_engine_access(config, owner)
            if getattr(owner, "key_group_id", None):
                config["_owner"] = {"key_group_id": str(owner.key_group_id)}
        async with AsyncSessionLocal() as session:
            job = WakewordJob(
                name=data.get("name") or data["wake_word"],
                wake_word=data["wake_word"],
                language=data["language"],
                config=config,
                gpu=data.get("gpu"),
                parent_id=parent_id,
                status="queued",
                created_by=user_id,
            )
            session.add(job)
            await session.commit()
            await session.refresh(job)
        self._wake.set()
        return job

    async def _check_engine_access(self, config: dict[str, Any], owner: Any) -> None:
        """Los clones se piden con la clave del dueño: si no puede usar un
        motor, mejor saberlo al encargar que a mitad de la preparación."""
        clones = (config.get("sources") or {}).get("clones") or {}
        if not clones.get("enabled"):
            return
        bases = {p.profile_id: p.base_model_id for p, _b, _s in await self._profiles()}
        denied = [
            engine
            for engine in clones.get("engines") or []
            if not owner.can_access_model(engine, bases.get(engine))
        ]
        if denied:
            raise WakewordError(
                "No tienes acceso a estos motores de clonación: " + ", ".join(denied), 403
            )

    async def iterate_job(
        self,
        job_id: uuid.UUID,
        changes: dict[str, Any],
        user_id: uuid.UUID | None,
        owner: Any = None,
    ) -> WakewordJob:
        """Trabajo nuevo con la configuración de otro y los cambios mezclados encima."""
        parent = await self.get_job(job_id)
        data = {
            "name": changes.get("name") or parent.name,
            "wake_word": changes.get("wake_word") or parent.wake_word,
            "language": changes.get("language") or parent.language,
            "gpu": changes["gpu"] if changes.get("gpu") is not None else parent.gpu,
            "config": deep_merge(dict(parent.config or {}), dict(changes.get("config") or {})),
        }
        # Por defecto reutiliza las muestras del padre (``reuse_samples_from``;
        # ``null``/``false``/``""`` en los cambios lo desactiva).
        if "reuse_samples_from" not in (changes.get("config") or {}):
            data["config"]["reuse_samples_from"] = str(parent.id)
        return await self.create_job(data, user_id, parent_id=parent.id, owner=owner)

    async def cancel_job(self, job_id: uuid.UUID) -> WakewordJob:
        async with AsyncSessionLocal() as session:
            job = await session.get(WakewordJob, job_id)
            if job is None:
                raise WakewordError("Trabajo no encontrado", 404)
            if job.status not in ACTIVE:
                raise WakewordError("El trabajo ya terminó", 409)
            job.status, job.error, job.phase = "cancelled", "Cancelado", None
            job.finished_at = datetime.now(UTC)
            await session.commit()
        task = self._tasks.get(job_id)
        if task:
            # Cancelar la tarea cierra el stream de docker-agent, que para el contenedor.
            task.cancel()
        return await self.get_job(job_id)

    async def delete_job(self, job_id: uuid.UUID) -> None:
        async with AsyncSessionLocal() as session:
            job = await session.get(WakewordJob, job_id)
            if job is None:
                raise WakewordError("Trabajo no encontrado", 404)
            if job.status in ACTIVE:
                raise WakewordError("Está en marcha; cancélalo antes", 409)
            await session.delete(job)
            await session.commit()
        for folder in (self.job_dir(job_id), self.served_dir(job_id)):
            await asyncio.to_thread(shutil.rmtree, folder, True)

    async def get_job(self, job_id: uuid.UUID) -> WakewordJob:
        async with AsyncSessionLocal() as session:
            job = await session.get(WakewordJob, job_id)
            if job is None:
                raise WakewordError("Trabajo no encontrado", 404)
            return job

    async def rename_job(self, job_id: uuid.UUID, name: str) -> WakewordJob:
        """Cambia el nombre de un trabajo (1–120 caracteres); vale en cualquier estado."""
        clean = _clean_name(name)
        async with AsyncSessionLocal() as session:
            job = await session.get(WakewordJob, job_id)
            if job is None:
                raise WakewordError("Trabajo no encontrado", 404)
            job.name = clean
            await session.commit()
            await session.refresh(job)
            return job

    async def job_sample(self, job_id: uuid.UUID, folder: str, name: str) -> Path:
        """Un clip de ``samples/<carpeta>/`` del trabajo (los peores casos de la
        evaluación se escuchan desde la UI). 400 ante nombres raros, 404 si no
        está; la ruta resuelta tiene que quedar dentro de ``samples/``.
        """
        await self.get_job(job_id)
        if folder not in JOB_SAMPLE_FOLDERS or not valid_sample_name(name):
            raise WakewordError("Nombre de fichero no válido", 400)
        root = (self.job_dir(job_id) / "samples").resolve()
        path = (root / folder / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise WakewordError("Fichero no encontrado", 404)
        return path

    def job_dir(self, job_id: uuid.UUID) -> Path:
        return self.root / "jobs" / str(job_id)

    def served_dir(self, job_id: uuid.UUID) -> Path:
        return self.root / "served" / str(job_id)

    def job_log(self, job_id: uuid.UUID, limit: int) -> list[str]:
        return tail_lines(self.job_dir(job_id) / "log.txt", limit)

    def artifact(self, job: WakewordJob, what: str) -> Path:
        """``tflite`` o ``json`` servidos de un trabajo terminado."""
        slug = (job.artifacts or {}).get("slug")
        if job.status != "completed" or not slug or what not in ("tflite", "json"):
            raise WakewordError("Este trabajo no tiene resultado", 404)
        path = self.served_dir(job.id) / f"{slug}.{what}"
        if not path.is_file():
            raise WakewordError("Falta el fichero del resultado", 404)
        return path

    def artifacts_zip(self, job: WakewordJob) -> bytes:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for what in ("tflite", "json"):
                path = self.artifact(job, what)
                archive.write(path, path.name)
            report = self.job_dir(job.id) / "out" / "report.json"
            if report.is_file():
                archive.write(report, "report.json")
        return buffer.getvalue()

    async def public_file(self, job_id: uuid.UUID, token: str, filename: str) -> Path:
        """Fichero de la ruta pública de ESPHome; 404 ante cualquier duda."""
        async with AsyncSessionLocal() as session:
            job = await session.get(WakewordJob, job_id)
        if job is None or not token_matches(job.public_token, token):
            raise WakewordError("No encontrado", 404)
        slug = (job.artifacts or {}).get("slug")
        if not slug or filename not in (f"{slug}.json", f"{slug}.tflite"):
            raise WakewordError("No encontrado", 404)
        return self.artifact(job, filename.rsplit(".", 1)[1])

    # ── ejecución ──
    async def _scheduler(self) -> None:
        """Lanza lo que está en cola, uno a la vez."""
        while True:
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=30)
            except TimeoutError:
                pass
            self._wake.clear()
            try:
                if self._lock.locked() or self._tasks:
                    continue
                async with AsyncSessionLocal() as session:
                    job = (
                        await session.execute(
                            select(WakewordJob)
                            .where(WakewordJob.status == "queued")
                            .order_by(WakewordJob.created_at)
                            .limit(1)
                        )
                    ).scalar_one_or_none()
                if job is not None:
                    self._spawn(job.id)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                logger.exception("wakeword_scheduler_failed")

    def _spawn(self, job_id: uuid.UUID) -> None:
        task = asyncio.create_task(self._run(job_id), name=f"wakeword-job-{job_id}")
        self._tasks[job_id] = task

        def done(_t: asyncio.Task) -> None:
            self._tasks.pop(job_id, None)
            self._wake.set()

        task.add_done_callback(done)

    async def _claim(self, job_id: uuid.UUID) -> WakewordJob | None:
        async with AsyncSessionLocal() as session:
            job = await session.get(WakewordJob, job_id)
            if job is None or job.status != "queued":
                return None
            job.status, job.phase, job.started_at = "preparing", "copying", datetime.now(UTC)
            # El informe se conserva: un trabajo nuevo no lo tiene y uno que se
            # reanuda tras un reinicio sigue con sus cifras (clones, filtro STT).
            job.error, job.progress, job.curve = None, None, None
            await session.commit()
            await session.refresh(job)
            return job

    async def _set(self, job_id: uuid.UUID, **fields: Any) -> WakewordJob | None:
        """Cambia campos de un trabajo en marcha (no toca uno ya terminado o cancelado)."""
        async with AsyncSessionLocal() as session:
            job = await session.get(WakewordJob, job_id)
            if job is None or job.status in FINISHED:
                return None
            for key, value in fields.items():
                setattr(job, key, value)
            await session.commit()
            await session.refresh(job)
            return job

    async def prepare_folder(self, job: WakewordJob) -> Path:
        """Carpeta del trabajo: scripts, muestras del usuario y ``job.json``."""
        folder = self.job_dir(job.id)
        (folder / "out").mkdir(parents=True, exist_ok=True)
        reuse = await self._reuse_samples(job, folder)
        for src in sorted(SCRIPTS_DIR.glob("*.py")):
            shutil.copy2(src, folder / src.name)
        config = job.config or {}
        groups = {
            "user": (config.get("sources") or {}).get("user_sets") or [],
            "ambient": (config.get("negatives") or {}).get("ambient_sets") or [],
            "near": (config.get("negatives") or {}).get("near_miss_sets") or [],
        }
        for group, ids in groups.items():
            for raw in ids:
                set_id = uuid.UUID(str(raw))
                src = self.sample_dir(set_id)
                dest = folder / "samples" / group / str(set_id)
                if dest.exists():
                    await asyncio.to_thread(shutil.rmtree, dest)
                dest.mkdir(parents=True)
                for wav in sorted(src.glob("*.wav")):
                    await asyncio.to_thread(shutil.copy2, wav, dest / wav.name)
        (folder / "job.json").write_text(
            json.dumps(build_job_file(job), ensure_ascii=False, indent=2)
        )
        # La GPU por nombre y lo reutilizado: las estimaciones aprenden de esto.
        metric: dict[str, Any] = {"event": "metric", "gpu_name": await self._gpu_name(job.gpu)}
        if reuse is not None:
            metric["reuse"] = reuse
            with (folder / "log.txt").open("a", encoding="utf-8") as handle:
                handle.write(
                    f"[api] reutilizar muestras: {json.dumps(reuse, ensure_ascii=False)}\n"
                )
        try:
            await self._apply_events(job.id, [metric], force=True)
        except Exception as exc:  # noqa: BLE001 — informativo; no impide entrenar
            logger.warning("wakeword_metric_failed", job_id=str(job.id), error=str(exc))
        return folder

    async def _apply_events(
        self, job_id: uuid.UUID, events: list[dict], *, force: bool = False
    ) -> None:
        if not events and not self._pending.get(job_id):
            return
        now = asyncio.get_running_loop().time()
        important = any(e.get("event") != "progress" for e in events)
        if (
            not (force or important)
            and now - self._last_save.get(job_id, 0) < PROGRESS_SAVE_EVERY_S
        ):
            self._pending.setdefault(job_id, []).extend(events)
            return
        events = [*self._pending.pop(job_id, []), *events]
        self._last_save[job_id] = now
        async with AsyncSessionLocal() as session:
            job = await session.get(WakewordJob, job_id)
            if job is None or job.status in FINISHED:
                return
            for event in events:
                apply_event(job, event)
                track_stage(job, event, time.time())
            await session.commit()

    async def _stream(self, job_id: uuid.UUID, folder: Path, kind: str, **args: Any) -> int | None:
        """Una ejecución del entrenador; vuelca la salida en ``log.txt``."""
        from ocabra.core import docker_ops

        code: int | None = None
        lines = docker_ops.stream("training.run", kind=kind, id=str(job_id), **args)
        try:
            with (folder / "log.txt").open("a", encoding="utf-8") as handle:
                handle.write(f"[api] {kind}\n")
                async for line in lines:
                    if line.startswith(docker_ops.EXIT_MARKER):
                        code = int(line[len(docker_ops.EXIT_MARKER) :])
                        break
                    handle.write(line + "\n")
                    handle.flush()
                    event = parse_event(line)
                    if event:
                        await self._apply_events(job_id, [event])
        finally:
            await lines.aclose()
        await self._apply_events(job_id, [], force=True)
        # Cierra la etapa en curso (tiempos por etapa para las estimaciones).
        await self._apply_events(job_id, [{"event": STAGE_END, "ok": code == 0}], force=True)
        return code

    async def _run(self, job_id: uuid.UUID) -> None:
        async with self._lock:
            job = await self._claim(job_id)
            if job is None:
                return
            gpu = job.gpu
            lock_key = f"service:wakeword-{job_id}"
            gm = getattr(self._app.state, "gpu_manager", None)
            mm = getattr(self._app.state, "model_manager", None)
            locked = False
            preparing = False
            try:
                folder = await self.prepare_folder(job)
                await self._set(job_id, phase="assets")
                api_key, key_id = await self._mint_job_key(job)
                preparing = True
                try:
                    code = await self._stream(job_id, folder, "wakeword-prepare", api_key=api_key)
                finally:
                    await self._revoke_key(key_id)
                preparing = False
                if code != 0:
                    await self._finalize(job_id, ok=False, error=self._failure(folder, code))
                    return
                job = await self._set(job_id, status="training", phase="reserving")
                if job is None or job.status != "training":
                    return
                if gm is not None and gpu is not None:
                    need = int(settings.wakeword_tf_memory_mb) + VRAM_MARGIN_MB
                    if gpu_policy(job.config) == "free_only":
                        await self._wait_for_free_vram(job_id, gm, gpu, need)
                    elif mm is not None:
                        from ocabra.core.scheduler import InsufficientVRAMError

                        try:
                            await mm.ensure_vram_free(
                                f"wakeword-{job_id}", need, gpu, suppress_reload_seconds=300
                            )
                        except InsufficientVRAMError as exc:
                            raise WakewordError(
                                f"No se pudieron liberar {need} MB en la GPU {gpu}: {exc}"
                            ) from exc
                    await gm.lock_vram(
                        gpu, need, lock_key, label=f"Entrenamiento de palabra «{job.wake_word}»"
                    )
                    locked = True
                code = await self._stream(job_id, folder, "wakeword-train", gpu=gpu)
                await self._finalize(
                    job_id,
                    ok=code == 0,
                    error=None if code == 0 else self._failure(folder, code),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                from ocabra.core.docker_ops import AgentNotStarted, AgentUnavailable

                if isinstance(exc, AgentNotStarted) or (
                    preparing
                    and isinstance(exc, AgentUnavailable)
                    and self._cut_retries.get(job_id, 0) < MAX_CUT_RETRIES
                ):
                    # Nada llegó a ejecutarse (docker-agent no contestaba: 07/12,
                    # un despliegue lo recreó justo cuando arrancaba el trabajo
                    # de otro usuario) o se cortó la preparación, que es
                    # reanudable (07/12: al reiniciar el api, el flujo se cortó
                    # antes de que llegara la cancelación y el trabajo de Turri
                    # quedó como fallido). Vuelve a la cola y sigue con los
                    # audios ya generados; un corte que se repite acaba fallando.
                    if not isinstance(exc, AgentNotStarted):
                        self._cut_retries[job_id] = self._cut_retries.get(job_id, 0) + 1
                    await self._requeue(job_id, str(exc))
                else:
                    logger.exception("wakeword_job_failed", job_id=str(job_id))
                    await self._finalize(job_id, ok=False, error=str(exc)[:4000])
            finally:
                if locked and gm is not None and gpu is not None:
                    await gm.unlock_vram(gpu, lock_key)

    async def _requeue(self, job_id: uuid.UUID, reason: str) -> None:
        """Devuelve a la cola un trabajo que no pudo arrancar su contenedor y
        espera ``AGENT_RETRY_S`` (con el trabajo aún en ``_tasks``, así el
        planificador no lo relanza enseguida)."""
        logger.warning("wakeword_job_requeued", job_id=str(job_id), reason=reason)
        await self._set(job_id, status="queued", phase=None, started_at=None)
        await self._apply_events(
            job_id,
            [
                {
                    "event": "progress",
                    "waiting": {
                        "reason": "El servicio de contenedores no responde; se reintenta solo",
                        "since": time.time(),
                    },
                }
            ],
            force=True,
        )
        await asyncio.sleep(AGENT_RETRY_S)

    async def _wait_for_free_vram(self, job_id: uuid.UUID, gm: Any, gpu: int, need: int) -> None:
        """Política ``free_only``: espera, sin expulsar nada, a que la GPU tenga
        ``need`` MB libres (``get_free_vram`` ya descuenta reservas y margen).

        Mientras espera deja ``progress.waiting = {reason, since}`` (lo muestra
        la interfaz) y lo borra al seguir. Se cancela con el trabajo: cancelarlo
        cancela esta tarea y el ``sleep``.
        """
        since: float | None = None
        while True:
            free = int(await gm.get_free_vram(gpu))
            if free >= need:
                if since is not None:
                    await self._apply_events(
                        job_id, [{"event": "progress", "waiting": None}], force=True
                    )
                return
            if since is None:
                since = time.time()
                reason = (
                    f"Esperando {need} MB libres en la GPU {gpu} (hay {free}); "
                    "no se expulsa ningún modelo"
                )
                await self._apply_events(
                    job_id,
                    [
                        {
                            "event": "progress",
                            "stage": "reserving",
                            "waiting": {"reason": reason, "since": since},
                        }
                    ],
                    force=True,
                )
            await asyncio.sleep(GPU_WAIT_POLL_S)

    @staticmethod
    def _failure(folder: Path, code: int | None) -> str:
        tail = "\n".join(tail_lines(folder / "log.txt", 20))
        return f"El entrenador terminó con código {code}\n{tail}"[:4000]

    async def _finalize(self, job_id: uuid.UUID, *, ok: bool, error: str | None) -> None:
        out = self.job_dir(job_id) / "out"
        async with AsyncSessionLocal() as session:
            job = await session.get(WakewordJob, job_id)
            if job is None or job.status in FINISHED:
                return
            report_file = out / "report.json"
            if report_file.exists():
                with contextlib.suppress(ValueError):
                    job.report = finite(
                        {**(job.report or {}), **json.loads(report_file.read_text())}
                    )
            slug = str((job.report or {}).get("slug") or "")
            if ok:
                if not SLUG_RE.match(slug):
                    ok, error = False, "El entrenador no dejó un resultado (falta «slug»)"
                elif not (out / f"{slug}.tflite").is_file() or not (out / f"{slug}.json").is_file():
                    ok, error = False, f"Faltan {slug}.tflite o {slug}.json en la salida"
            if ok:
                served = self.served_dir(job_id)
                served.mkdir(parents=True, exist_ok=True)
                for ext in ("tflite", "json"):
                    await asyncio.to_thread(
                        shutil.copy2, out / f"{slug}.{ext}", served / f"{slug}.{ext}"
                    )
                job.artifacts = {
                    "slug": slug,
                    "tflite": f"{slug}.tflite",
                    "json": f"{slug}.json",
                    "tflite_kb": round((served / f"{slug}.tflite").stat().st_size / 1024, 1),
                }
                job.public_token = secrets.token_urlsafe(24)
                job.status = "completed"
                job.error = None
            else:
                job.status = "failed"
                job.error = error or job.error or "Falló"
            job.phase = None
            job.finished_at = datetime.now(UTC)
            await session.commit()

    # ── Segunda tanda (07/12): casi palabras, estimación, umbral servido,
    # prueba del modelo, reutilizar muestras y pods. Bloque aparte a propósito
    # (lógica pura en ``wakeword_planning`` y ``wakeword_inference``). ──

    async def suggest_model(self, owner: Any = None) -> str | None:
        """Modelo de chat para sugerir casi palabras.

        ``settings.wakeword_suggest_model`` si está puesto; si no, el primer
        router de chat habilitado (``recomendado-*`` antes que el resto, por
        orden alfabético) y, si no hay routers, el primer perfil de chat
        cargado. Solo los que ``owner`` puede usar.
        """
        configured = settings.wakeword_suggest_model.strip()
        if configured:
            return configured
        profiles = await self._profiles()

        def allowed(profile: Any) -> bool:
            return owner is None or owner.can_access_model(
                profile.profile_id, profile.base_model_id
            )

        routers = sorted(
            (
                p
                for p, _b, _s in profiles
                if getattr(p, "profile_kind", None) == "router"
                and getattr(p, "category", "llm") == "llm"
                and allowed(p)
            ),
            key=lambda p: (not p.profile_id.startswith("recomendado-"), p.profile_id),
        )
        if routers:
            return routers[0].profile_id
        for profile, _backend, state in profiles:
            if (
                getattr(profile, "profile_kind", "execution") != "router"
                and getattr(profile, "category", None) == "llm"
                and self._loaded(state)
                and allowed(profile)
            ):
                return profile.profile_id
        return None

    async def near_misses(
        self,
        *,
        phrase: str,
        language: str,
        variants: list[str] | None = None,
        auth_headers: dict[str, str] | None = None,
        owner: Any = None,
    ) -> dict[str, Any]:
        """Casi palabras sugeridas por un LLM de oCabra, con las credenciales
        de quien pregunta (``auth_headers``)."""

        from ocabra.core.wakeword_planning import (
            clean_suggestions,
            near_miss_messages,
            parse_suggestions,
        )

        if not auth_headers:
            raise WakewordError("Sin credenciales para llamar a la API", 401)
        model = await self.suggest_model(owner)
        if not model:
            raise WakewordError(
                "No hay ningún modelo de chat disponible para sugerir casi palabras "
                "(instala uno o fija wakeword_suggest_model)",
                503,
            )
        variants = [v for v in variants or [] if v.strip()]
        body = {
            "model": model,
            "messages": near_miss_messages(phrase, language, variants),
            "temperature": 0.8,
            "max_tokens": 700,
            "reasoning_effort": "off",
            "stream": False,
        }
        # El LLM repite mucho (12 propuestas → 4–7 distintas, 07/12): si salen
        # pocas se pide otra tanda, más variada, y se juntan.
        found: list[str] = []
        for attempt in range(3):
            text = await self._suggest_once(model, body, auth_headers)
            found = clean_suggestions(found + parse_suggestions(text), phrase, variants)
            if len(found) >= 8:
                break
            body = {**body, "temperature": min(1.2, 0.8 + 0.2 * (attempt + 1))}
        return {"suggestions": found, "model": model}

    async def _suggest_once(
        self, model: str, body: dict[str, Any], auth_headers: dict[str, str]
    ) -> str:
        import httpx

        try:
            async with httpx.AsyncClient(
                base_url=API_URL,
                timeout=httpx.Timeout(SUGGEST_TIMEOUT_S, connect=10.0),
                headers=auth_headers,
            ) as client:
                response = await client.post("/v1/chat/completions", json=body)
        except httpx.TimeoutException as exc:
            raise WakewordError(f"El modelo {model} tardó demasiado en responder", 504) from exc
        except httpx.HTTPError as exc:
            raise WakewordError(f"No se pudo llamar al modelo {model}: {exc}", 502) from exc
        if response.status_code != 200:
            try:
                detail = response.json().get("error", {}).get("message")
            except (ValueError, AttributeError):
                detail = None
            status = 503 if response.status_code in (429, 503) else 502
            raise WakewordError(
                f"El modelo {model} respondió {response.status_code}: "
                f"{detail or response.text[:200]}",
                status,
            )
        try:
            message = response.json()["choices"][0]["message"]
            return message.get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise WakewordError(f"Respuesta inesperada del modelo {model}", 502) from exc

    async def _history(self) -> list[dict[str, Any]]:
        """Trabajos terminados con tiempos por etapa, del más reciente al más viejo."""
        from ocabra.core.wakeword_planning import HISTORY_JOBS

        async with AsyncSessionLocal() as session:
            rows = (
                await session.execute(
                    select(WakewordJob)
                    .where(WakewordJob.status.in_(("completed", "failed")))
                    .order_by(WakewordJob.finished_at.desc())
                    .limit(HISTORY_JOBS * 4)
                )
            ).scalars()
            out = []
            for job in rows:
                report = job.report or {}
                if not report.get("stage_seconds"):
                    continue
                user = report.get("user_samples") or {}
                out.append(
                    {
                        "config": job.config or {},
                        "gpu": job.gpu,
                        "gpu_name": report.get("gpu_name"),
                        "stage_seconds": report["stage_seconds"],
                        "reuse": report.get("reuse") or {},
                        "user_samples": int(user.get("train", 0)) + int(user.get("holdout", 0))
                        if isinstance(user, dict)
                        else 0,
                    }
                )
            return out

    async def _gpu_name(self, gpu: int | None) -> str | None:
        gm = getattr(self._app.state, "gpu_manager", None)
        if gm is None or gpu is None:
            return None
        with contextlib.suppress(Exception):
            for state in await gm.get_all_states():
                if state.index == gpu:
                    return state.name
        return None

    def _assets_seconds(self, config: dict[str, Any], language: str) -> float | None:
        """Lo que falta en la caché, a ritmo de descarga; None si no se ve la caché."""
        from ocabra.core.wakeword_planning import DEFAULT_FIXED, DOWNLOAD_BPS

        cache = cache_dir_in_api()
        if cache is None:
            return None
        catalog = resources_catalog(language, cache)
        negatives = config.get("negatives") or {}
        missing = 0
        for item in catalog["negatives"]:
            if item["id"] == "microwakeword" and not negatives.get("official", True):
                continue
            if item["id"] == "mls_speech" and not negatives.get("speech_language", True):
                continue
            if item.get("cached") is False:
                missing += int(item.get("size_bytes") or 0)
        seconds = DEFAULT_FIXED["assets"] + missing / DOWNLOAD_BPS
        clones = (config.get("sources") or {}).get("clones") or {}
        if clones.get("enabled"):
            wanted = set(clones.get("corpora") or [])
            absent = [c for c in catalog["corpora"] if c["id"] in wanted and c["cached"] is False]
            seconds += 300 * len(absent)  # un clip de referencia por locutor de cada corpus
        return seconds

    async def estimate(
        self, config: dict[str, Any], gpu: int | None, language: str = "es"
    ) -> dict[str, Any]:
        """Tiempo previsto por etapa (ver :func:`wakeword_planning.estimate`).

        Si ``config.reuse_samples_from`` apunta a un trabajo compatible, las
        etapas de muestras (y de características si se pueden copiar) cuentan 0.
        """
        from ocabra.core.wakeword_planning import estimate

        language = (language or "es").split("-")[0].lower()
        skip: tuple[str, ...] = ()
        reuse_from = config.get("reuse_samples_from")
        if reuse_from:
            with contextlib.suppress(WakewordError, ValueError):
                parent = await self.get_job(uuid.UUID(str(reuse_from)))
                plan = await asyncio.to_thread(
                    self._reuse_decision,
                    parent,
                    (config, parent.wake_word, language),
                    config,
                )
                if plan.get("samples") == "full":
                    skip = ("generating", "clones", "filtering")
                    if plan.get("features"):
                        skip = (*skip, "features")
        user_samples = 0
        for raw in (config.get("sources") or {}).get("user_sets") or []:
            with contextlib.suppress(ValueError, OSError):
                user_samples += len(self._index(uuid.UUID(str(raw))))
        return estimate(
            config,
            gpu,
            await self._gpu_name(gpu),
            await self._history(),
            user_samples=user_samples,
            assets_seconds=await asyncio.to_thread(self._assets_seconds, config, language),
            skip=skip,
        )

    async def set_cutoff(
        self, job_id: uuid.UUID, cutoff: float, window: int | None = None
    ) -> WakewordJob:
        """Guarda el umbral (y la ventana) en el manifiesto servido y en ``out/``.

        La URL de ESPHome y las descargas pasan a llevarlo; el trabajo anota
        ``report.served_cutoff`` (con FA/h y rechazos esperados según la curva).
        """
        from ocabra.core.wakeword_planning import rewrite_manifest, served_cutoff_entry

        if not 0.5 <= float(cutoff) <= 0.99:
            raise WakewordError("El umbral tiene que estar entre 0,5 y 0,99")
        if window is not None and not 1 <= int(window) <= 10:
            raise WakewordError("La ventana tiene que estar entre 1 y 10")
        async with AsyncSessionLocal() as session:
            job = await session.get(WakewordJob, job_id)
            if job is None:
                raise WakewordError("Trabajo no encontrado", 404)
            if job.status != "completed":
                raise WakewordError("Solo se puede cambiar el umbral de un trabajo terminado", 409)
            served = self.artifact(job, "json")
            manifest = await asyncio.to_thread(rewrite_manifest, served, cutoff, window)
            slug = job.artifacts["slug"]
            out_manifest = self.job_dir(job_id) / "out" / f"{slug}.json"
            if out_manifest.is_file():
                await asyncio.to_thread(rewrite_manifest, out_manifest, cutoff, window)
            micro = manifest.get("micro") or {}
            report = dict(job.report or {})
            report["served_cutoff"] = served_cutoff_entry(
                cutoff, int(micro.get("sliding_window_size") or 5), report.get("roc")
            )
            job.report = report
            await session.commit()
            await session.refresh(job)
            return job

    async def test_model(self, job_id: uuid.UUID, upload: Path) -> dict[str, Any]:
        """Pasa un audio (≤ ``MAX_TEST_SECONDS``) por el ``.tflite`` servido."""
        from ocabra.core import wakeword_inference

        if not wakeword_inference.available():
            raise WakewordError(
                "Falta ai-edge-litert o pymicro-features en esta imagen del api", 503
            )
        job = await self.get_job(job_id)
        tflite = self.artifact(job, "tflite")
        manifest = json.loads(self.artifact(job, "json").read_text())
        micro = manifest.get("micro") or {}
        cutoff = float(micro.get("probability_cutoff") or 0.9)
        window = int(micro.get("sliding_window_size") or 5)
        work = Path(await asyncio.to_thread(_mkdtemp, self.root / "tmp"))
        try:
            wav = work / "test.wav"
            seconds = await convert_to_wav16k(upload, wav, MAX_TEST_SECONDS)
            if seconds > MAX_TEST_SECONDS + 0.05:
                raise WakewordError(f"Dura más de {int(MAX_TEST_SECONDS)} s")
            if seconds < 0.2:
                raise WakewordError("Está vacío")

            def run() -> dict[str, Any]:
                pcm = wakeword_inference.read_wav_pcm16(wav)
                return wakeword_inference.run(tflite, pcm, cutoff, window)

            async with self._test_slots:
                return await asyncio.to_thread(run)
        finally:
            await asyncio.to_thread(shutil.rmtree, work, True)

    async def _check_reuse(self, config: dict[str, Any]) -> None:
        raw = config.get("reuse_samples_from")
        if raw in (None, False, ""):
            config.pop("reuse_samples_from", None)
            return
        try:
            ident = uuid.UUID(str(raw))
        except ValueError as exc:
            raise WakewordError(f"reuse_samples_from no es un trabajo: {raw}") from exc
        await self.get_job(ident)
        config["reuse_samples_from"] = str(ident)

    @staticmethod
    def _listing(folder: Path) -> dict[str, int]:
        """``{set/nombre: bytes}`` de los WAV de ``folder/<set>/``."""
        if not folder.is_dir():
            return {}
        return {
            f"{p.parent.name}/{p.name}": p.stat().st_size for p in sorted(folder.glob("*/*.wav"))
        }

    def _current_listing(self, ids: list[Any]) -> dict[str, int]:
        out: dict[str, int] = {}
        for raw in ids:
            folder = self.sample_dir(uuid.UUID(str(raw)))
            for path in sorted(folder.glob("*.wav")) if folder.is_dir() else []:
                out[f"{raw}/{path.name}"] = path.stat().st_size
        return out

    def _reuse_decision(
        self, parent: WakewordJob, child: tuple[dict[str, Any], str, str], config: dict[str, Any]
    ) -> dict[str, Any]:
        """:func:`wakeword_planning.reuse_plan` más las comprobaciones de ficheros.

        Añade ``features``: lista de subcarpetas de ``features/`` copiables.
        """
        from ocabra.core.wakeword_planning import reuse_plan

        source = self.job_dir(parent.id) / "samples"
        if not source.is_dir():
            return {"samples": None, "reason": "el trabajo anterior no tiene muestras"}
        plan = reuse_plan(
            (parent.config or {}, parent.wake_word, parent.language),
            child,
            parent_generated=(source / ".ok").exists(),
        )
        plan["from"] = str(parent.id)
        plan["features"] = []
        if plan["samples"] != "full":
            return plan
        features = self.job_dir(parent.id) / "features"
        old_cfg = parent.config or {}
        old_sources = old_cfg.get("sources") or {}
        new_sources = config.get("sources") or {}
        same_user = self._listing(source / "user") == self._current_listing(
            new_sources.get("user_sets") or []
        ) and float(old_sources.get("user_holdout_share", 0.3)) == float(
            new_sources.get("user_holdout_share", 0.3)
        )
        same_ambient = self._listing(source / "ambient") == self._current_listing(
            (config.get("negatives") or {}).get("ambient_sets") or []
        )
        # Las frases parecidas del usuario entran en las casi palabras.
        same_near = self._listing(source / "near") == self._current_listing(
            (config.get("negatives") or {}).get("near_miss_sets") or []
        )
        language = child[2].split("-")[0].lower()
        # Desde el entrenador 3 vuestras grabaciones van en características
        # propias: las sintéticas valen aunque cambien vuestras tomas.
        separate = int(old_cfg.get("_trainer") or 1) >= 3
        candidates = {
            "positive": separate or same_user,
            "adversarial": separate or same_near,
            "user_positive": same_user,
            "user_adversarial": same_near,
            f"speech_{language}": bool(
                (config.get("negatives") or {}).get("speech_language", True)
            ),
            "ambient_user": same_ambient,
        }
        plan["features"] = [
            name for name, ok in candidates.items() if ok and (features / name / ".ok").exists()
        ]
        return plan

    async def _reuse_samples(self, job: WakewordJob, folder: Path) -> dict[str, Any] | None:
        """Copia (con enlaces duros si se puede) las muestras de otro trabajo.

        Ver «Qué invalida qué» en :mod:`ocabra.core.wakeword_planning`. Se
        copia ``samples/`` salvo las grabaciones del usuario y el audio de la
        casa (el gestor los vuelve a poner) y, si procede, carpetas de
        ``features/`` con su ``.ok``. Nunca ``trained/`` ni ``out/``.
        """
        config = job.config or {}
        raw = config.get("reuse_samples_from")
        if not raw:
            return None
        samples = folder / "samples"
        if any((samples / d).exists() for d in ("seen", "holdout", "adversarial", ".ok")):
            return None  # ya tiene las suyas (reintento)
        try:
            parent = await self.get_job(uuid.UUID(str(raw)))
        except (WakewordError, ValueError):
            return {"samples": None, "from": str(raw), "reason": "no existe el trabajo"}
        if parent.status in ACTIVE:
            return {"samples": None, "from": str(raw), "reason": "el trabajo está en marcha"}
        plan = await asyncio.to_thread(
            self._reuse_decision, parent, (config, job.wake_word, job.language), config
        )
        if not plan.get("samples"):
            return plan
        await asyncio.to_thread(self._copy_reused, parent.id, folder, plan)
        return plan

    def _copy_reused(self, parent_id: uuid.UUID, folder: Path, plan: dict[str, Any]) -> None:
        source = self.job_dir(parent_id)
        skip = {
            "user",
            "ambient",
            "near",
            "_ambient_train",
            "_ambient_test",
            # Vuestras grabaciones repartidas: el entrenador las vuelve a poner.
            "user_seen",
            "user_holdout",
            "user_adversarial",
            "near_holdout",
        }
        samples = folder / "samples"
        samples.mkdir(parents=True, exist_ok=True)
        for item in sorted((source / "samples").iterdir()):
            if item.name in skip:
                continue
            if item.is_dir():
                _link_tree(item, samples / item.name)
            elif item.name == ".ok":
                if plan["samples"] == "full":
                    (samples / ".ok").touch()
            elif item.is_file():
                _link_file(item, samples / item.name)
        # El entrenador quita las ``usr-*`` copiadas y reparte las de ahora.
        (samples / ".replace_user").touch()
        for name in plan.get("features") or []:
            _link_tree(source / "features" / name, folder / "features" / name)

    async def pod_bundle(self, job_id: uuid.UUID) -> dict[str, Any]:
        """Empaqueta un trabajo para entrenarlo en un pod (preparado, sin uso).

        Prepara la carpeta como para ejecutarlo aquí y deja en ``tmp/`` un
        ``.tar.gz`` con scripts, ``job.json`` y las muestras del usuario. Lo
        que falta para usarlo está en el plan («Entrenar en pod: qué falta»).
        """
        from ocabra.core.wakeword_planning import write_pod_bundle

        job = await self.get_job(job_id)
        folder = await self.prepare_folder(job)
        dest = self.root / "tmp" / f"pod-{job_id}.tar.gz"
        return await asyncio.to_thread(write_pod_bundle, folder, dest)


def _set_ids(config: dict[str, Any] | None) -> set[str]:
    config = config or {}
    return {
        str(s)
        for s in [
            *((config.get("sources") or {}).get("user_sets") or []),
            *((config.get("negatives") or {}).get("ambient_sets") or []),
            *((config.get("negatives") or {}).get("near_miss_sets") or []),
        ]
    }


def _unique(name: str, index: dict[str, Any], folder: Path) -> str:
    stem = name[: -len(".wav")]
    candidate, n = name, 2
    while candidate in index or (folder / candidate).exists():
        candidate = f"{stem}-{n}.wav"
        n += 1
    return candidate


def _link_file(src: Path, dest: Path) -> None:
    """Enlace duro si es el mismo sistema de ficheros; si no, copia."""
    if dest.exists():
        return
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def _link_tree(src: Path, dest: Path) -> None:
    """Copia un árbol con enlaces duros (los ficheros ocultos, como ``.ok``, incluidos)."""
    for root, _dirs, files in os.walk(src):
        target = dest / Path(root).relative_to(src)
        target.mkdir(parents=True, exist_ok=True)
        for name in files:
            _link_file(Path(root) / name, target / name)


def _mkdtemp(parent: Path) -> str:
    import tempfile

    parent.mkdir(parents=True, exist_ok=True)
    return tempfile.mkdtemp(dir=parent)
