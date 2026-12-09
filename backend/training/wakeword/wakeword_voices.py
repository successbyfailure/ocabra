"""Voces para entrenar una palabra de activación: locutores clonados, muestras
del usuario y filtro de inteligibilidad, a través de la API de oCabra.

Lo usa ``wakeword_train.py`` en la etapa de preparación (contenedor con la red
del api: ``OCABRA_API_URL`` + ``OCABRA_API_KEY``, una clave temporal del
usuario que encargó el trabajo). Ver ``docs/tasks/wakeword-training-plan.md``.

Por qué clonar: con 6 voces Piper el modelo memoriza timbres y falla con
locutores reales (30–67 % de aciertos en voces no vistas); clonando 129
locutores reales de corpus abiertos pasó a 96–100 % (PoC del 06/12).
"""

from __future__ import annotations

import base64
import glob
import io
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Corpus de locutores reales para clonar: (repo de HF, patrón de ficheros,
# columna de texto). MLS trae clips de 10–20 s: se recortan a 8 s y la
# transcripción ya no vale (se clona sin ella).
CORPORA: dict[str, dict[str, Any]] = {
    "mls": {
        "repo": "facebook/multilingual_librispeech",
        "files": ["spanish/dev-00000-of-00001.parquet", "spanish/test-00000-of-00001.parquet"],
        "text": "transcript",
        "language": "es",
    },
    "voxpopuli": {
        "repo": "facebook/voxpopuli",
        "files": ["es/validation-00000-of-00001.parquet"],
        "text": "raw_text",
        "language": "es",
    },
    "google-ar": {"repo": "ylacombe/google-argentinian-spanish", "text": "text", "language": "es"},
    "google-cl": {"repo": "ylacombe/google-chilean-spanish", "text": "text", "language": "es"},
    "google-co": {"repo": "ylacombe/google-colombian-spanish", "text": "text", "language": "es"},
}
LANGUAGE_NAMES = {"es": "Spanish", "en": "English", "fr": "French", "de": "German",
                  "it": "Italian", "pt": "Portuguese"}  # fmt: skip
STT_MODEL = os.environ.get("WAKEWORD_STT_MODEL", "recomendado-stt")
# La admisión de oCabra deja 4 peticiones a la vez por clave: 3 deja margen.
API_THREADS = int(os.environ.get("WAKEWORD_API_THREADS", "3"))
RETRY_BUDGET_S = float(os.environ.get("WAKEWORD_API_RETRY_S", "600"))
CUDA_RESTART_RETRY_S = 10.0

Emit = Callable[..., None]


# ── Cliente de la API ────────────────────────────────────────────────────────


def print_event(event: str, **fields: Any) -> None:
    """Línea de evento ``@@ {...}`` que lee el gestor (igual que ``wakeword_train.emit``)."""
    print("@@ " + json.dumps({"event": event, **fields}, ensure_ascii=False), flush=True)


def _own_queue(reason: str) -> bool:
    """¿Espera por la cola de peticiones de fondo (las propias), no por usuarios?"""
    return "busy with background requests" in reason


def background_waiting_reason(status: int, body: bytes) -> str | None:
    """El mensaje de un 503 ``background_waiting`` de oCabra, o ``None``.

    La clave temporal del trabajo es de clase «de fondo»: cuando la api no
    puede atenderla sin molestar al tráfico de los usuarios (o sin expulsar
    modelos) responde 503 con ``error.code = background_waiting``, arriba o
    dentro de ``detail``.
    """
    if status != 503:
        return None
    try:
        data = json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    detail = data.get("detail")
    candidates = [data.get("error"), detail.get("error") if isinstance(detail, dict) else None]
    for error in candidates:
        if isinstance(error, dict) and error.get("code") == "background_waiting":
            return str(error.get("message") or "Esperando turno en oCabra")
    return None


def cuda_worker_restart_reason(status: int, body: bytes) -> str | None:
    """Return the detail of a 503 caused by a poisoned worker CUDA context."""
    if status != 503:
        return None
    try:
        data = json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    detail: Any = data.get("detail")
    if isinstance(detail, dict):
        nested_error = detail.get("error")
        detail = detail.get("message") or (
            nested_error.get("message") if isinstance(nested_error, dict) else None
        )
    top_error = data.get("error")
    top_message = top_error.get("message") if isinstance(top_error, dict) else None
    text = str(detail or top_message or "")
    lowered = text.lower()
    if "gpu en mal estado" in lowered or "device-side assert" in lowered:
        return text or "El worker CUDA se está reiniciando"
    return None


class Api:
    def __init__(
        self, base: str | None = None, key: str | None = None, emit: Emit | None = None
    ) -> None:
        self.base = (base or os.environ.get("OCABRA_API_URL", "")).rstrip("/")
        self.key = key or os.environ.get("OCABRA_API_KEY", "")
        if not self.base or not self.key:
            raise RuntimeError("Faltan OCABRA_API_URL/OCABRA_API_KEY para usar la API")
        self.emit: Emit = emit or print_event
        # Etapa en curso, para el evento de espera (la fijan generate_clones y
        # stt_filter).
        self.stage = "preparing"
        # Varias hebras comparten el cliente: un solo aviso por periodo de espera.
        self._wait_lock = threading.Lock()
        self._waiting_since: float | None = None

    def _waiting(self, reason: str) -> None:
        with self._wait_lock:
            if self._waiting_since is not None:
                return
            self._waiting_since = time.time()
            since = self._waiting_since
        self.emit("progress", stage=self.stage, waiting={"reason": reason, "since": since})

    def _resumed(self) -> None:
        with self._wait_lock:
            if self._waiting_since is None:
                return
            self._waiting_since = None
        self.emit("progress", stage=self.stage, waiting=None)

    def _send(self, req: urllib.request.Request, timeout: float) -> bytes:
        """Reintenta 429/5xx (respetando Retry-After) y errores de red durante
        hasta ``RETRY_BUDGET_S``: al cambiar de motor la api expulsa uno y
        carga el otro, y eso puede durar minutos (10 clips perdidos el 06/12
        con un presupuesto de 10 intentos).

        Un 503 ``background_waiting`` (la clave es de fondo y la api le pide
        esperar) se reintenta **sin límite de tiempo**, con su Retry-After, y
        avisa una vez por espera con ``progress.waiting`` (``waiting: null`` al
        reanudar)."""
        last: Exception | None = None
        deadline = time.monotonic() + RETRY_BUDGET_S
        attempt = -1
        while time.monotonic() < deadline:
            attempt += 1
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = resp.read()
                self._resumed()
                return data
            except urllib.error.HTTPError as exc:
                last = exc
                body = exc.read() if exc.code == 503 else b""
                cuda_restart = cuda_worker_restart_reason(exc.code, body)
                if cuda_restart is not None:
                    # This process cannot recover: let oCabra replace it and
                    # avoid turning one assert into a tight three-thread retry
                    # storm. Unlike background_waiting, this still consumes
                    # the ordinary retry budget.
                    self._waiting("El worker TTS CUDA se está reiniciando")
                    retry_after = float(exc.headers.get("Retry-After") or CUDA_RESTART_RETRY_S)
                    time.sleep(max(1.0, min(60.0, retry_after)))
                    continue
                reason = background_waiting_reason(exc.code, body)
                if reason is not None:
                    # «Todos los slots ocupados por peticiones de fondo» es la
                    # propia cola del trabajo (varias a la vez contra un worker
                    # de 1 slot): se reintenta sin avisar. Avisar de esto salía
                    # en la UI como «hay tráfico de usuarios» (07/12).
                    if not _own_queue(reason):
                        self._waiting(reason)
                    # La espera no gasta el presupuesto de reintentos.
                    retry_after = float(exc.headers.get("Retry-After") or 15)
                    time.sleep(max(1.0, min(60.0, retry_after)))
                    deadline = time.monotonic() + RETRY_BUDGET_S
                    attempt = -1
                    continue
                # 500 incluido: llega cuando el modelo se expulsa con la petición
                # dentro (dos motores turnándose en una GPU pequeña, 06/12).
                if exc.code not in (429, 500, 502, 503, 504):
                    detail = exc.read()[:300].decode("utf-8", "replace")
                    raise RuntimeError(f"{req.full_url} → {exc.code}: {detail}") from exc
                time.sleep(min(30.0, float(exc.headers.get("Retry-After") or 2) + attempt))
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = exc
                time.sleep(min(30.0, 2 + attempt * 2))
        self._resumed()
        raise RuntimeError(f"{req.full_url} sin respuesta tras reintentos: {last}")

    def speech(self, payload: dict[str, Any], timeout: float = 300) -> bytes:
        req = urllib.request.Request(
            f"{self.base}/v1/audio/speech",
            json.dumps(payload).encode(),
            {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        return self._send(req, timeout)

    def transcribe(self, path: Path, language: str, timeout: float = 120) -> str:
        boundary = uuid.uuid4().hex
        parts = [
            ("model", STT_MODEL),
            ("language", language),
        ]
        body = b""
        for name, value in parts:
            body += (
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
            ).encode()
        body += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode()
        body += path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            f"{self.base}/v1/audio/transcriptions",
            body,
            {
                "Authorization": f"Bearer {self.key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
        )
        return json.loads(self._send(req, timeout)).get("text", "")


# ── Referencias: un clip por locutor ─────────────────────────────────────────


def _audio_seconds(data: bytes) -> float:
    import soundfile as sf

    try:
        return float(sf.info(io.BytesIO(data)).duration)
    except Exception:  # noqa: BLE001 — formato raro: ffprobe no lee WAV por tubería
        return 0.0


def _to_wav(data: bytes, dest: Path, rate: int, max_s: float | None = None) -> bool:
    cut = ["-t", str(max_s)] if max_s else []
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", "pipe:0", *cut, "-ac", "1", "-ar", str(rate)]
    result = subprocess.run([*cmd, str(dest)], input=data, capture_output=True)
    return result.returncode == 0 and dest.exists() and dest.stat().st_size > 1000


def ensure_refs(cache: Path, corpora: list[str], hf_file: Callable, emit: Emit) -> list[dict]:
    """Un clip de 4–8 s por locutor de cada corpus (24 kHz), con su texto si
    cabe entero. Se guardan en ``<cache>/refs/<corpus>/`` con un índice."""
    import pyarrow.parquet as pq
    from huggingface_hub import list_repo_files

    items: list[dict] = []
    for corpus in corpora:
        spec = CORPORA.get(corpus)
        if spec is None:
            continue
        folder = cache / "refs" / corpus
        index_file = folder / "index.json"
        if index_file.exists() and json.loads(index_file.read_text()):
            items += json.loads(index_file.read_text())
            continue
        folder.mkdir(parents=True, exist_ok=True)
        files = spec.get("files") or sorted(
            f for f in list_repo_files(spec["repo"], repo_type="dataset") if f.endswith(".parquet")
        )
        seen: set[str] = set()
        found: list[dict] = []
        for name in files:
            path = hf_file(spec["repo"], name)
            pf = pq.ParquetFile(str(path))
            # schema_arrow: ``schema.names`` da las columnas hoja (bytes, path…) y
            # se perdía «audio» (0 locutores el 06/12).
            names = pf.schema_arrow.names
            columns = [c for c in ("audio", "speaker_id", spec["text"], "gender") if c in names]
            gender_hint = (
                "female"
                if f"/{name}".count("/female/")
                else "male"
                if f"/{name}".count("/male/")
                else None
            )
            for batch in pf.iter_batches(batch_size=64, columns=columns):
                for row in batch.to_pylist():
                    speaker = str(row.get("speaker_id"))
                    data = (row.get("audio") or {}).get("bytes")
                    if speaker in seen or not data:
                        continue
                    seconds = _audio_seconds(data)
                    if seconds < 4:
                        continue
                    trimmed = seconds > 10
                    ref = f"{corpus}__{re.sub(r'[^A-Za-z0-9]', '', speaker)}"
                    if not _to_wav(data, folder / f"{ref}.wav", 24000, 8 if trimmed else None):
                        continue
                    seen.add(speaker)
                    found.append(
                        {
                            "name": ref,
                            "corpus": corpus,
                            "path": f"refs/{corpus}/{ref}.wav",
                            "text": None if trimmed else str(row.get(spec["text"]) or "").strip(),
                            "gender": row.get("gender") or gender_hint,
                        }
                    )
        if not found:
            raise RuntimeError(f"No se pudo sacar ningún locutor de {corpus}")
        index_file.write_text(json.dumps(found, ensure_ascii=False, indent=1))
        emit("metric", refs={corpus: len(found)})
        items += found
    return items


def split_speakers(refs: list[dict], holdout_share: float, seed: int = 7) -> tuple[list, list]:
    """Reparte locutores (no clips) entre entrenamiento y prueba, por corpus."""
    rng = random.Random(seed)
    train, holdout = [], []
    by_corpus: dict[str, list[dict]] = {}
    for ref in refs:
        by_corpus.setdefault(ref["corpus"], []).append(ref)
    for items in by_corpus.values():
        items = sorted(items, key=lambda r: r["name"])
        rng.shuffle(items)
        cut = max(1, round(len(items) * holdout_share)) if holdout_share > 0 else 0
        holdout += items[:cut]
        train += items[cut:]
    return train, holdout


# ── Clones ───────────────────────────────────────────────────────────────────


def engine_payload(engine: str, text: str, language: str, rng: random.Random) -> dict[str, Any]:
    """Petición a /v1/audio/speech con variedad por motor.

    Qwen3-TTS: ``max_new_tokens`` corto (frases de 1–3 s; sin tope alguna
    generación no termina). Chatterbox: expresividad, guía y temperatura al
    azar en rangos que se entienden (98 % pasa el STT en la PoC).
    """
    payload: dict[str, Any] = {
        "model": engine,
        "input": text,
        "language": LANGUAGE_NAMES.get(language, language),
        "response_format": "wav",
    }
    if "chatterbox" in engine:
        payload.update(
            exaggeration=round(rng.uniform(0.3, 0.7), 2),
            cfg_weight=round(rng.uniform(0.3, 0.6), 2),
            temperature=round(rng.uniform(0.6, 0.9), 2),
        )
    else:
        payload["max_new_tokens"] = min(120, max(48, 2 * len(text) + 36))
    return payload


def generate_clones(
    api: Api,
    cache: Path,
    refs: list[dict],
    engines: list[str],
    phrases: list[str],
    per_speaker: int,
    language: str,
    out: Path,
    prefix: str,
    emit: Emit,
    stage: str,
) -> int:
    """``per_speaker`` clips por locutor, repartidos entre los motores. Los
    que ya existen no se repiten (la etapa se puede reanudar)."""
    out.mkdir(parents=True, exist_ok=True)
    api.stage = stage
    # Qwen3-TTS Base clona en modo ICL y exige el texto de la referencia (400
    # «ref_text is required» si falta). Las de MLS van recortadas y sin texto:
    # se transcriben con el STT de oCabra (de paso clona mejor).
    if any("chatterbox" not in e for e in engines):
        missing = [r for r in refs if not r.get("text")]
        if missing:
            with ThreadPoolExecutor(API_THREADS) as pool:
                texts = list(
                    pool.map(lambda r: _safe_transcribe(api, cache / r["path"], language), missing)
                )
            for ref, text in zip(missing, texts, strict=True):
                ref["text"] = text or None
    jobs: list[tuple[Path, dict]] = []
    for ref in refs:
        audio_b64 = base64.b64encode((cache / ref["path"]).read_bytes()).decode()
        rng = random.Random(f"{prefix}{ref['name']}")
        for k in range(per_speaker):
            engine = engines[k % len(engines)]
            tag = "cb" if "chatterbox" in engine else "qw"
            dest = out / f"{prefix}{tag}-{ref['name'].replace('_', '')}_{k:04d}.wav"
            if dest.exists():
                continue
            payload = engine_payload(engine, rng.choice(phrases), language, rng)
            payload["reference_audio"] = audio_b64
            if "chatterbox" not in engine:
                if not ref.get("text"):
                    continue  # sin texto, Qwen rechaza la petición
                payload["reference_text"] = ref["text"]
            jobs.append((dest, payload))
    # Por motor, no alternando: si los dos no caben a la vez en la GPU, cada
    # cambio expulsa y recarga un modelo (122 de 225 fallos el 06/12).
    jobs.sort(key=lambda item: item[1]["model"])
    total = len(jobs)
    done = 0
    failed = 0

    def run(item: tuple[Path, dict]) -> bool:
        dest, payload = item
        try:
            wav = api.speech(payload)
        except RuntimeError:
            return False
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(wav)
        tmp.rename(dest)
        return True

    # Chatterbox has one generation slot and mutable voice conditionals. Three
    # HTTP threads only queue behind the worker and, after a CUDA failure,
    # multiply retries and reloads. Keep it single-flight; other engines retain
    # the configured API concurrency. Grouping also fulfils the promise above:
    # finish one engine before loading the next one.
    for engine, grouped in itertools.groupby(jobs, key=lambda item: item[1]["model"]):
        engine_jobs = list(grouped)
        workers = 1 if "chatterbox" in engine.lower() else API_THREADS
        with ThreadPoolExecutor(workers) as pool:
            for ok in pool.map(run, engine_jobs):
                done += 1
                failed += 0 if ok else 1
                if done % 25 == 0 or done == total:
                    emit("progress", stage=stage, done=done, total=total, failed=failed)
    if total and failed > total * 0.2:
        raise RuntimeError(f"La clonación falló en {failed} de {total} clips")
    return total - failed


def _safe_transcribe(api: Api, path: Path, language: str) -> str:
    try:
        return api.transcribe(path, language).strip()
    except RuntimeError:
        return ""


# ── Muestras del usuario ─────────────────────────────────────────────────────


#: Margen que se deja al recortar una toma propia: antes de la voz y después.
TRIM_LEAD_S = 0.2
TRIM_TAIL_S = 0.15
#: Ventana de energía para encontrar la voz.
TRIM_FRAME_S = 0.02


def trim_span(samples: Any, rate: int) -> tuple[int, int]:
    """Inicio y fin (muestras) de la voz en una toma, con margen.

    microWakeWord aprende con la palabra al final del clip (se queda con el
    final: ``truncation_strategy: truncate_start`` y el aumento pega el clip
    al final de la ventana). Una toma del grabador con 1–2 s de silencio
    detrás dejaba la palabra medio fuera (09/12). Umbral de energía relativo
    al pico de la toma y al ruido de fondo, para que valga con el micrófono
    del navegador y con el de una placa (que llega sin ganancia).
    """
    import numpy as np

    data = np.asarray(samples, dtype=np.float64)
    if data.size == 0:
        return 0, 0
    frame = max(1, int(rate * TRIM_FRAME_S))
    count = data.size // frame
    if count < 3:
        return 0, data.size
    rms = np.sqrt(np.mean(data[: count * frame].reshape(count, frame) ** 2, axis=1))
    floor = float(np.percentile(rms, 10))
    threshold = max(float(rms.max()) * 0.1, floor * 3.0)
    voiced = np.nonzero(rms >= threshold)[0]
    if voiced.size == 0:
        return 0, data.size
    start = max(0, int(voiced[0] * frame - TRIM_LEAD_S * rate))
    end = min(data.size, int((voiced[-1] + 1) * frame + TRIM_TAIL_S * rate))
    return start, end


def trim_take_file(src: Path, dest: Path) -> None:
    """Copia una toma propia (WAV 16 bits mono) recortando el silencio de los
    extremos; si no se puede leer como tal, la copia tal cual."""
    import wave

    import numpy as np

    try:
        with wave.open(str(src), "rb") as handle:
            if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
                raise ValueError("no es mono de 16 bits")
            rate = handle.getframerate()
            pcm = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
    except (wave.Error, ValueError, OSError):
        shutil.copy2(src, dest)
        return
    start, end = trim_span(pcm, rate)
    with wave.open(str(dest), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm[start:end].tobytes())


#: Frases parecidas del usuario que se reservan para medirlas (no se entrenan).
NEAR_HOLDOUT_SHARE = 0.3


def place_user_near_misses(
    work: Path, holdout_share: float = NEAR_HOLDOUT_SHARE, seed: int = 13
) -> dict[str, int]:
    """Las frases parecidas que grabó el usuario (``samples/near/<set>/``,
    «Oye, Pepa», «Hoy viene Pepe»): casi palabras de entrenamiento
    (``samples/user_adversarial/usr-adv-*``) y una parte aparte para medir con
    cuántas se activa (``samples/near_holdout/usr-*``). Recortadas como las
    tomas de la palabra. Lo que dejó un trabajo anterior se sustituye."""
    rng = random.Random(seed)
    adversarial = work / "samples" / "user_adversarial"
    holdout = work / "samples" / "near_holdout"
    legacy = work / "samples" / "adversarial"  # trabajos de antes de la 0.191
    for old in [
        *adversarial.glob("usr-adv-*.wav"),
        *holdout.glob("usr-*.wav"),
        *legacy.glob("usr-adv-*.wav"),
    ]:
        old.unlink()
    files = sorted(Path(p) for p in glob.glob(str(work / "samples" / "near" / "*" / "*.wav")))
    rng.shuffle(files)
    cut = round(len(files) * holdout_share) if len(files) >= 5 else 0
    counts = {"train": 0, "holdout": 0}
    for i, src in enumerate(files):
        if i < cut:
            dest = holdout / f"usr-{src.parent.name[:8]}-{src.stem}_{i:04d}.wav"
            counts["holdout"] += 1
        else:
            dest = adversarial / f"usr-adv-{src.parent.name[:8]}-{src.stem}_{i:04d}.wav"
            counts["train"] += 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        trim_take_file(src, dest)
    return counts


def place_user_samples(work: Path, holdout_share: float, seed: int = 11) -> dict[str, int]:
    """Las tomas del usuario (``samples/user/<set>/``) van a entrenamiento y
    una parte a la prueba: es la medida que de verdad importa (su voz, su
    micrófono). Prefijo ``usr-`` para distinguirlas en la evaluación."""
    rng = random.Random(seed)
    files = sorted(Path(p) for p in glob.glob(str(work / "samples" / "user" / "*" / "*.wav")))
    rng.shuffle(files)
    cut = round(len(files) * holdout_share) if len(files) >= 5 else 0
    counts = {"train": 0, "holdout": 0}
    for i, src in enumerate(files):
        # Carpetas propias (no ``seen``/``holdout``): sus características van
        # aparte y «Mejorar» con tomas nuevas no rehace las de las sintéticas.
        split = "user_holdout" if i < cut else "user_seen"
        dest = work / "samples" / split / f"usr-{src.parent.name[:8]}-{src.stem}_{i:04d}.wav"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            trim_take_file(src, dest)
        counts["holdout" if split == "user_holdout" else "train"] += 1
    return counts


# ── Filtro de inteligibilidad ────────────────────────────────────────────────


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", text).replace("k", "c")


def key_words(phrases: list[str]) -> list[str]:
    """La palabra más larga de cada variante: es la que el STT tiene que oír.
    Comparación sin espacios ni tildes y con k = c («Oshikabra» vale). También
    vale sin la «d» entre vocales, que en español se relaja al hablar: Whisper
    escribe «Glaos» por «Glados» (06/12). Nada de distancias de edición en
    general: «cobra» no puede pasar por «cabra».
    """
    words = {max(re.findall(r"\w+", p), key=len) for p in phrases if re.findall(r"\w+", p)}
    keys = {_norm(w) for w in words if _norm(w)}
    keys |= {re.sub(r"([aeiou])d([aeiou])", r"\1\2", k) for k in keys}
    return sorted(keys)


def stt_filter(
    api: Api,
    folder: Path,
    phrases: list[str],
    language: str,
    prefixes: tuple[str, ...],
    emit: Emit,
) -> dict[str, dict[str, int]]:
    """Aparta (a ``<carpeta>_rechazadas``) los clips generados que el STT de
    oCabra no reconoce. Las grabaciones del usuario no se filtran."""
    keys = key_words(phrases)
    api.stage = "filtering"
    # Lo que ya aprobó (muestras reutilizadas de otro trabajo y rellenadas) no
    # se vuelve a transcribir.
    kept_file = folder / ".stt_kept"
    kept = set(kept_file.read_text().split()) if kept_file.exists() else set()
    files = sorted(
        f for f in folder.glob("*.wav") if f.name.startswith(prefixes) and f.name not in kept
    )
    rejected_dir = folder.parent / f"{folder.name}_rechazadas"
    stats: dict[str, dict[str, int]] = {}
    done = 0

    def check(path: Path) -> tuple[Path, bool]:
        try:
            text = _norm(api.transcribe(path, language))
        except RuntimeError:
            return path, True  # sin STT no se descarta nada
        return path, any(k in text for k in keys)

    with ThreadPoolExecutor(API_THREADS) as pool:
        for path, ok in pool.map(check, files):
            done += 1
            source = path.name.split("_")[0].split("-")[0]
            entry = stats.setdefault(source, {"kept": 0, "rejected": 0})
            if ok:
                entry["kept"] += 1
                kept.add(path.name)
            else:
                entry["rejected"] += 1
                rejected_dir.mkdir(exist_ok=True)
                shutil.move(str(path), rejected_dir / path.name)
            if done % 50 == 0 or done == len(files):
                emit("progress", stage="filtering", set=folder.name, done=done, total=len(files))
    if folder.is_dir():
        # Fichero nuevo y no reescritura: puede ser un enlace duro al del
        # trabajo del que se copiaron las muestras.
        tmp = kept_file.with_suffix(".tmp")
        tmp.write_text("\n".join(sorted(kept)) + "\n")
        tmp.replace(kept_file)
        stats = _accumulate_stats(folder / ".stt_stats.json", stats)
    return stats


def _accumulate_stats(path: Path, new: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    """Suma ``new`` a las cifras de pasadas anteriores del filtro en esta carpeta.

    Una preparación reanudada solo transcribe lo que faltaba: sin esto el
    informe mostraba solo esos pocos clips (08/12, al reanudar «Oye Pepe»).
    """
    try:
        total = json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError):
        total = {}
    for source, entry in new.items():
        acc = total.setdefault(source, {"kept": 0, "rejected": 0})
        acc["kept"] = int(acc.get("kept", 0)) + entry["kept"]
        acc["rejected"] = int(acc.get("rejected", 0)) + entry["rejected"]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(total, sort_keys=True))
    tmp.replace(path)
    return total
