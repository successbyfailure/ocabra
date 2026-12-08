"""Datasets y entrenamientos LoRA/QLoRA lanzados desde oCabra.

Ver ``docs/tasks/training-plan.md``. Dos destinos para el mismo entrenador
(``backend/training/train.py``, en la imagen de Unsloth):

- **local**: una GPU del hub. Se le hace sitio como a un servicio
  (``ensure_vram_free`` + lock ``service:training-<id>``, que deja la tarjeta
  fuera del scheduler mientras dura) y docker-agent lanza el contenedor
  (operación ``training.run``). La salida llega por el stream.
- **pod**: un pod de RunPod con la misma imagen arranca ``pod_runner.py``, que
  descarga el paquete del trabajo del hub, entrena y devuelve eventos y
  artefactos por ``/ocabra/training/pod/<id>/*`` con un token propio. El pod no
  expone puertos y se termina al acabar (o al pasar ``training_pod_max_hours``).

Construir un dataset (``build_mix.py``) es siempre local y sin GPU.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import io
import json
import math
import re
import secrets
import shutil
import tarfile
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import structlog
from sqlalchemy import select

from ocabra.config import settings
from ocabra.database import AsyncSessionLocal
from ocabra.db.training import TrainingDataset, TrainingJob

logger = structlog.get_logger(__name__)

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "training"
ACTIVE = ("queued", "validating", "launching", "running", "uploading")
LOCAL_RUNNING = ("launching", "running", "uploading")
# Lo que un pod puede subir (rutas relativas a out/).
ARTIFACT_RE = re.compile(
    r"^(report\.json|checkpoint\.tar\.gz|[A-Za-z0-9._-]+\.gguf|lora/adapter_(config\.json|model\.safetensors))$"
)
CURVE_MAX_POINTS = 2000
PROGRESS_SAVE_EVERY_S = 10.0
POD_SILENCE_CHECK_S = 1800


class TrainingError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


# ── Puro: eventos, curva, nombres ────────────────────────────────────────────


def parse_event(line: str) -> dict[str, Any] | None:
    """Un evento del entrenador (``@@ {...}``) o del constructor (``{"event": ...}``)."""
    text = line.strip()
    if text.startswith("@@ "):
        text = text[3:]
    elif not text.startswith("{"):
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, dict) and isinstance(data.get("event"), str) else None


def finite(value: Any) -> Any:
    """NaN/±Inf → None, recursivo: Postgres rechaza esos valores en JSONB.

    El entrenador los manda cuando no puede calcular la loss (todas las
    etiquetas enmascaradas): antes cada lote de eventos daba 500 y el pod los
    reenviaba en bucle (04/12).
    """
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite(v) for v in value]
    return value


def apply_job_event(job: TrainingJob, event: dict[str, Any]) -> None:
    """Refleja un evento de ``train.py`` en el trabajo (sin guardar)."""
    event = finite(event)
    kind = event.get("event")
    if kind == "phase":
        job.phase = str(event.get("phase") or "") or job.phase
        if job.status in ("launching", "queued"):
            job.status = "running"
        if event.get("total_steps"):
            job.progress = {**(job.progress or {}), "total_steps": event["total_steps"]}
    elif kind == "progress":
        fields = {k: v for k, v in event.items() if k != "event"}
        job.progress = {**(job.progress or {}), **fields}
        step = event.get("step")
        curve = dict(job.curve or {})
        for key in ("loss", "eval_loss"):
            if isinstance(event.get(key), (int, float)) and isinstance(step, int):
                points = list(curve.get(key) or [])
                points.append([step, round(float(event[key]), 5)])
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


def apply_dataset_event(dataset: TrainingDataset, event: dict[str, Any]) -> None:
    event = finite(event)
    kind = event.get("event")
    if kind == "progress":
        dataset.progress = {k: v for k, v in event.items() if k != "event"}
    elif kind == "done" and isinstance(event.get("stats"), dict):
        dataset.stats = event["stats"]
    elif kind == "error":
        dataset.error = str(event.get("message") or "error")[:4000]


def thin(points: list, limit: int) -> list:
    """Como mucho ``limit`` puntos: se queda con uno de cada dos de la parte vieja."""
    if len(points) <= limit:
        return points
    half = len(points) // 2
    return points[:half:2] + points[half:]


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-.")[:80] or "lora"


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def tail_lines(path: Path, limit: int) -> list[str]:
    if not path.exists():
        return []
    with path.open("rb") as handle:
        handle.seek(0, 2)
        size = handle.tell()
        handle.seek(max(0, size - 400_000))
        lines = handle.read().decode("utf-8", errors="replace").splitlines()
    return lines[-limit:]


def build_job_file(job: TrainingJob) -> dict[str, Any]:
    """``job.json`` que lee ``train.py`` (rutas relativas a la carpeta del trabajo)."""
    params = dict(job.params or {})
    return {
        "id": str(job.id),
        "name": safe_name(job.name),
        "base_model": job.base_model,
        "chat_template": params.get("chat_template") or "gemma-4",
        "lora": params.get("lora") or {},
        "train": params.get("train") or {},
        "gguf": params.get("gguf") or {"convert": True},
        "dataset": {"train": "data/train.jsonl", "eval": "data/eval.jsonl"},
        **(
            {"resume_from": f"out/checkpoints/checkpoint-{params['resume']['step']}"}
            if params.get("resume")
            else {}
        ),
    }


# ── Gestor ───────────────────────────────────────────────────────────────────


def copy_local_inputs(recipe: dict, inputs: Path, folder: Path) -> list[str]:
    """Copia a ``<dataset>/input/`` los ficheros que piden las fuentes ``local``.

    El contenedor que construye solo ve la carpeta del dataset (y se borra en
    cada construcción), así que los ficheros propios (p. ej. la salida de
    ``self_distill.py``) se dejan en ``<training>/inputs/`` y se copian aquí.
    ``loader.file`` tiene que ser ``input/<nombre>``.
    """
    copied: list[str] = []
    for source in recipe.get("sources") or []:
        loader = source.get("loader") or {}
        if loader.get("type") != "local":
            continue
        rel = Path(str(loader.get("file") or ""))
        if len(rel.parts) != 2 or rel.parts[0] != "input" or rel.name in ("", ".", ".."):
            raise TrainingError(f"Fuente local no válida: {rel} (usa input/<fichero>)")
        src = inputs / rel.name
        if not src.is_file():
            raise TrainingError(f"Falta el fichero de entrada {src}", 409)
        (folder / "input").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, folder / "input" / rel.name)
        copied.append(rel.name)
    return copied


# Un pod entrenando manda algo al menos cada pocos minutos (progreso cada
# ``logging_steps``, fases, checkpoints). Lo más largo sin eventos es la
# evaluación, la prueba tras entrenar o la conversión, muy por debajo de esto.
# El 05/12 un pod se quedó 1 h 50 min mudo (H100 a 2,59 $/h) y solo lo habría
# cortado el tope de horas.
POD_SILENCE_MINUTES = 30


def pod_silent(seen: dict, job_id: Any, status: str, now: float) -> bool:
    """¿Lleva el pod de *job_id* más de ``POD_SILENCE_MINUTES`` sin avisar?

    Solo cuenta mientras entrena (``running``): arrancando, el pod aún no habla.
    La primera vez que se mira un trabajo sin registro se apunta ahora.
    """
    if status != "running":
        seen.pop(job_id, None)
        return False
    last = seen.setdefault(job_id, now)
    return now - last > POD_SILENCE_MINUTES * 60


class TrainingManager:
    def __init__(self, app: Any) -> None:
        self._app = app
        self.root = Path(settings.training_data_dir)
        self._tasks: dict[uuid.UUID, asyncio.Task] = {}
        self._local_lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._loop_task: asyncio.Task | None = None
        self._watch_task: asyncio.Task | None = None
        self._last_save: dict[uuid.UUID, float] = {}
        # Último aviso de cada pod (monotónico; en memoria: tras reiniciar la
        # api el reloj empieza de nuevo, que solo retrasa el corte).
        self._pod_seen: dict[uuid.UUID, float] = {}
        # Progreso recibido entre dos guardados (se guarda como mucho cada 10 s).
        self._pending: dict[uuid.UUID, list[dict]] = {}

    # ── ciclo de vida ──
    async def start(self) -> None:
        for sub in ("datasets", "jobs", "cache"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        await self._recover()
        self._loop_task = asyncio.create_task(self._scheduler(), name="training-scheduler")
        self._watch_task = asyncio.create_task(self._watchdog(), name="training-watchdog")

    async def stop(self) -> None:
        for task in [self._loop_task, self._watch_task, *self._tasks.values()]:
            if task:
                task.cancel()
        for task in [self._loop_task, self._watch_task, *self._tasks.values()]:
            if task:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    async def _recover(self) -> None:
        """Lo local que estaba en marcha murió con la api; los pods siguen solos."""
        async with AsyncSessionLocal() as session:
            rows = (
                await session.execute(
                    select(TrainingJob).where(
                        TrainingJob.status.in_(LOCAL_RUNNING), TrainingJob.target == "local"
                    )
                )
            ).scalars()
            for job in rows:
                job.status = "failed"
                job.error = "La api se reinició durante el entrenamiento local"
                job.finished_at = datetime.now(UTC)
            validating = (
                await session.execute(select(TrainingJob).where(TrainingJob.status == "validating"))
            ).scalars()
            for job in validating:
                job.status = "failed"
                job.error = "La api se reinició mientras se validaba en el hub; vuelve a lanzarlo"
                job.finished_at = datetime.now(UTC)
            datasets = (
                await session.execute(
                    select(TrainingDataset).where(TrainingDataset.status == "building")
                )
            ).scalars()
            for dataset in datasets:
                dataset.status = "failed"
                dataset.error = "La api se reinició mientras se construía"
            await session.commit()

    # ── datasets ──
    async def create_dataset(
        self, name: str, recipe: dict, description: str | None, user_id: uuid.UUID | None
    ) -> TrainingDataset:
        async with AsyncSessionLocal() as session:
            exists = (
                await session.execute(select(TrainingDataset).where(TrainingDataset.name == name))
            ).scalar_one_or_none()
            if exists is not None:
                raise TrainingError(f"Ya hay un dataset llamado «{name}»", 409)
            dataset = TrainingDataset(
                name=name, recipe=recipe, description=description, created_by=user_id
            )
            session.add(dataset)
            await session.commit()
            await session.refresh(dataset)
            return dataset

    async def build_dataset(self, dataset_id: uuid.UUID) -> TrainingDataset:
        async with AsyncSessionLocal() as session:
            dataset = await session.get(TrainingDataset, dataset_id)
            if dataset is None:
                raise TrainingError("Dataset no encontrado", 404)
            if dataset.status == "building":
                raise TrainingError("Ya se está construyendo", 409)
            if not (SCRIPTS_DIR / "build_mix.py").exists():
                raise TrainingError("Falta build_mix.py en esta versión de oCabra", 409)
            folder = self.root / "datasets" / str(dataset.id)
            if folder.exists():
                shutil.rmtree(folder)
            (folder / "out").mkdir(parents=True)
            self._copy_scripts(folder, ("build_mix.py", "decontam.py", "sources"))
            copy_local_inputs(dataset.recipe, self.root / "inputs", folder)
            (folder / "recipe.json").write_text(
                json.dumps(dataset.recipe, ensure_ascii=False, indent=2)
            )
            dataset.status, dataset.error, dataset.stats, dataset.progress = (
                "building",
                None,
                None,
                None,
            )
            await session.commit()
            await session.refresh(dataset)
        task = asyncio.create_task(
            self._run_build(dataset_id), name=f"training-dataset-{dataset_id}"
        )
        self._tasks[dataset_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(dataset_id, None))
        return dataset

    def _copy_scripts(self, folder: Path, names: tuple[str, ...]) -> None:
        for name in names:
            src = SCRIPTS_DIR / name
            if src.is_dir():
                shutil.copytree(src, folder / name, ignore=shutil.ignore_patterns("__pycache__"))
            elif src.exists():
                shutil.copy2(src, folder / name)

    async def _run_build(self, dataset_id: uuid.UUID) -> None:
        from ocabra.core import docker_ops

        folder = self.root / "datasets" / str(dataset_id)
        log = folder / "log.txt"
        code: int | None = None
        events: list[dict] = []
        try:
            lines = docker_ops.stream("training.run", kind="dataset", id=str(dataset_id))
            try:
                with log.open("a", encoding="utf-8") as handle:
                    async for line in lines:
                        if line.startswith(docker_ops.EXIT_MARKER):
                            code = int(line[len(docker_ops.EXIT_MARKER) :])
                            break
                        handle.write(line + "\n")
                        handle.flush()
                        event = parse_event(line)
                        if event:
                            events.append(event)
                            await self._update_dataset(dataset_id, event)
            finally:
                await lines.aclose()
        except asyncio.CancelledError:
            await self._finish_dataset(dataset_id, "cancelled", "Cancelado")
            raise
        except Exception as exc:  # noqa: BLE001
            await self._finish_dataset(dataset_id, "failed", str(exc)[:4000])
            return
        if code != 0:
            await self._finish_dataset(
                dataset_id, "failed", "\n".join(tail_lines(log, 30)) or f"código {code}"
            )
            return
        await self._finish_dataset(dataset_id, "ready", None)

    async def _update_dataset(self, dataset_id: uuid.UUID, event: dict) -> None:
        now = asyncio.get_running_loop().time()
        if (
            event.get("event") == "progress"
            and now - self._last_save.get(dataset_id, 0) < PROGRESS_SAVE_EVERY_S
        ):
            return
        self._last_save[dataset_id] = now
        async with AsyncSessionLocal() as session:
            dataset = await session.get(TrainingDataset, dataset_id)
            if dataset is not None:
                apply_dataset_event(dataset, event)
                await session.commit()

    async def _finish_dataset(self, dataset_id: uuid.UUID, status: str, error: str | None) -> None:
        folder = self.root / "datasets" / str(dataset_id) / "out"
        async with AsyncSessionLocal() as session:
            dataset = await session.get(TrainingDataset, dataset_id)
            if dataset is None:
                return
            dataset.status, dataset.error = status, error
            stats_file = folder / "stats.json"
            if stats_file.exists():
                with contextlib.suppress(ValueError):
                    dataset.stats = json.loads(stats_file.read_text())
            if status == "ready":
                dataset.train_examples = await asyncio.to_thread(
                    _count_lines, folder / "train.jsonl"
                )
                dataset.eval_examples = await asyncio.to_thread(_count_lines, folder / "eval.jsonl")
                dataset.built_at = datetime.now(UTC)
                if not dataset.train_examples:
                    dataset.status, dataset.error = "failed", "El dataset salió vacío"
            await session.commit()

    def dataset_files(self, dataset_id: uuid.UUID) -> dict[str, Path]:
        out = self.root / "datasets" / str(dataset_id) / "out"
        return {
            "train": out / "train.jsonl",
            "eval": out / "eval.jsonl",
            "stats": out / "stats.json",
        }

    def dataset_log(self, dataset_id: uuid.UUID, limit: int) -> list[str]:
        return tail_lines(self.root / "datasets" / str(dataset_id) / "log.txt", limit)

    def dataset_sample(self, dataset_id: uuid.UUID, count: int) -> list[dict]:
        path = self.dataset_files(dataset_id)["train"]
        out: list[dict] = []
        if not path.exists():
            return out
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                with contextlib.suppress(ValueError):
                    out.append(json.loads(line))
                if len(out) >= count:
                    break
        return out

    # ── trabajos ──
    async def create_job(self, data: dict[str, Any], user_id: uuid.UUID | None) -> TrainingJob:
        target = data["target"]
        spec = dict(data.get("target_spec") or {})
        async with AsyncSessionLocal() as session:
            dataset = await session.get(TrainingDataset, data["dataset_id"])
            if dataset is None or dataset.status != "ready":
                raise TrainingError("El dataset no existe o no está construido")
            if target == "local":
                gpu = spec.get("gpu")
                gm = getattr(self._app.state, "gpu_manager", None)
                states = await gm.get_all_states() if gm else []
                if not any(s.index == gpu for s in states):
                    raise TrainingError(f"No existe la GPU {gpu} en este nodo")
            elif target == "pod":
                if not spec.get("gpu_type_id"):
                    raise TrainingError("Elige el tipo de GPU del pod")
                await self._hub_url()  # falla pronto si no hay URL pública
            job = TrainingJob(
                name=data["name"],
                dataset_id=dataset.id,
                base_model=data["base_model"],
                served_model_id=data.get("served_model_id"),
                params=data.get("params") or {},
                target=target,
                target_spec=spec,
                status="queued",
                created_by=user_id,
            )
            session.add(job)
            await session.commit()
            await session.refresh(job)
        self._wake.set()
        return job

    async def cancel_job(self, job_id: uuid.UUID) -> TrainingJob:
        async with AsyncSessionLocal() as session:
            job = await session.get(TrainingJob, job_id)
            if job is None:
                raise TrainingError("Trabajo no encontrado", 404)
            if job.status not in ACTIVE:
                raise TrainingError("El trabajo ya terminó", 409)
            pod_id = job.pod_id if job.target == "pod" else None
            job.status, job.error, job.finished_at = "cancelled", "Cancelado", datetime.now(UTC)
            await session.commit()
        task = self._tasks.get(job_id)
        if task:
            task.cancel()
        if pod_id:
            await self._terminate_pod(pod_id)
        return await self.get_job(job_id)

    async def get_job(self, job_id: uuid.UUID) -> TrainingJob:
        async with AsyncSessionLocal() as session:
            job = await session.get(TrainingJob, job_id)
            if job is None:
                raise TrainingError("Trabajo no encontrado", 404)
            return job

    def job_log(self, job_id: uuid.UUID, limit: int) -> list[str]:
        return tail_lines(self.root / "jobs" / str(job_id) / "log.txt", limit)

    async def _scheduler(self) -> None:
        """Lanza lo que está en cola: pods en cuanto se piden; local, uno a la vez."""
        while True:
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=30)
            except TimeoutError:
                pass
            self._wake.clear()
            try:
                async with AsyncSessionLocal() as session:
                    queued = (
                        (
                            await session.execute(
                                select(TrainingJob)
                                .where(TrainingJob.status == "queued")
                                .order_by(TrainingJob.created_at)
                            )
                        )
                        .scalars()
                        .all()
                    )
                for job in queued:
                    if job.id in self._tasks:
                        continue
                    if job.target == "pod":
                        self._spawn(job.id, self._run_pod(job.id))
                    elif not self._local_lock.locked():
                        self._spawn(job.id, self._run_local(job.id))
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                logger.exception("training_scheduler_failed")

    def _spawn(self, job_id: uuid.UUID, coro: Any) -> None:
        task = asyncio.create_task(coro, name=f"training-job-{job_id}")
        self._tasks[job_id] = task

        def done(_t: asyncio.Task) -> None:
            self._tasks.pop(job_id, None)
            self._wake.set()

        task.add_done_callback(done)

    async def _prepare_folder(self, job: TrainingJob) -> Path:
        folder = self.root / "jobs" / str(job.id)
        (folder / "data").mkdir(parents=True, exist_ok=True)
        (folder / "out").mkdir(exist_ok=True)
        self._copy_scripts(folder, ("train.py",))
        files = self.dataset_files(job.dataset_id)
        for split in ("train", "eval"):
            if files[split].exists():
                await asyncio.to_thread(
                    shutil.copy2, files[split], folder / "data" / f"{split}.jsonl"
                )
            else:
                (folder / "data" / f"{split}.jsonl").write_text("")
        resume = (job.params or {}).get("resume")
        if resume:
            await asyncio.to_thread(
                _place_checkpoint, Path(resume["path"]), int(resume["step"]), folder, job.target
            )
        (folder / "job.json").write_text(
            json.dumps(build_job_file(job), ensure_ascii=False, indent=2)
        )
        return folder

    async def _claim(self, job_id: uuid.UUID, phase: str) -> TrainingJob | None:
        """Pasa de ``queued`` a ``launching``; None si lo cancelaron mientras."""
        async with AsyncSessionLocal() as session:
            job = await session.get(TrainingJob, job_id)
            if job is None or job.status != "queued":
                return None
            job.status, job.phase, job.started_at = "validating", phase, datetime.now(UTC)
            await session.commit()
            await session.refresh(job)
            return job

    async def _set(self, job_id: uuid.UUID, **fields: Any) -> TrainingJob | None:
        async with AsyncSessionLocal() as session:
            job = await session.get(TrainingJob, job_id)
            if job is None:
                return None
            for key, value in fields.items():
                setattr(job, key, value)
            await session.commit()
            await session.refresh(job)
            return job

    async def _apply_events(
        self, job_id: uuid.UUID, events: list[dict], *, force: bool = False
    ) -> None:
        if not events:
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
            job = await session.get(TrainingJob, job_id)
            if job is None or job.status in ("cancelled", "failed", "completed"):
                return
            for event in events:
                apply_job_event(job, event)
            await session.commit()

    async def _validate(self, job_id: uuid.UUID, folder: Path) -> bool:
        """``train.py --validate`` en el hub (CPU): falla gratis, antes de pagar.

        Comprueba parámetros, repos y plantilla, y deja los textos preparados;
        si va bien, ``job.json`` pasa a usarlos. Devuelve False si el trabajo
        falló (ya finalizado) o lo cancelaron.
        """
        from ocabra.core import docker_ops

        log = folder / "log.txt"
        code: int | None = None
        checks: dict[str, Any] | None = None
        lines = docker_ops.stream("training.run", kind="validate", id=str(job_id))
        try:
            with log.open("a", encoding="utf-8") as handle:
                handle.write("[hub] validando en el hub (CPU) antes de entrenar\n")
                async for line in lines:
                    if line.startswith(docker_ops.EXIT_MARKER):
                        code = int(line[len(docker_ops.EXIT_MARKER) :])
                        break
                    handle.write(line + "\n")
                    handle.flush()
                    event = parse_event(line)
                    if (
                        event
                        and event.get("event") == "done"
                        and isinstance(event.get("validation"), dict)
                    ):
                        checks = event["validation"]
                    elif event and event.get("event") == "error":
                        await self._apply_events(job_id, [event], force=True)
        finally:
            await lines.aclose()
        if code != 0 or checks is None:
            tail = "\n".join(tail_lines(log, 20))
            await self._finalize(
                job_id,
                ok=False,
                error=f"La validación en el hub falló (no se ha entrenado):\n{tail}"[:4000],
            )
            return False
        job_file = folder / "job.json"
        spec = json.loads(job_file.read_text())
        spec["dataset"].update(
            prepared=True, check="data/check.jsonl", skipped=checks.get("skipped") or {}
        )
        job_file.write_text(json.dumps(spec, ensure_ascii=False, indent=2))
        job = await self._set(job_id, report={"validation": checks})
        return job is not None and job.status == "validating"

    # ── local ──
    async def _run_local(self, job_id: uuid.UUID) -> None:
        from ocabra.core import docker_ops

        async with self._local_lock:
            job = await self._claim(job_id, "validating")
            if job is None:
                return
            gpu = int(job.target_spec.get("gpu"))
            lock_key = f"service:training-{job_id}"
            gm = getattr(self._app.state, "gpu_manager", None)
            mm = getattr(self._app.state, "model_manager", None)
            folder = await self._prepare_folder(job)
            log = folder / "log.txt"
            code: int | None = None
            if not await self._validate(job_id, folder):
                return
            await self._set(job_id, status="launching", phase="reserving")
            try:
                if gm is not None:
                    state = await gm.get_state(gpu)
                    need = max(0, int(state.total_vram_mb) - 512)
                    if mm is not None:
                        from ocabra.core.scheduler import InsufficientVRAMError

                        try:
                            await mm.ensure_vram_free(
                                f"training-{job_id}", need, gpu, suppress_reload_seconds=600
                            )
                        except InsufficientVRAMError as exc:
                            raise TrainingError(
                                f"No se pudo liberar la GPU {gpu} (¿un modelo fijado o un servicio la usa?): {exc}"
                            ) from exc
                    await gm.lock_vram(
                        gpu, need, lock_key, label=f"Entrenamiento LoRA «{job.name}»"
                    )
                lines = docker_ops.stream("training.run", kind="job", id=str(job_id), gpu=gpu)
                try:
                    with log.open("a", encoding="utf-8") as handle:
                        async for line in lines:
                            if line.startswith(docker_ops.EXIT_MARKER):
                                code = int(line[len(docker_ops.EXIT_MARKER) :])
                                break
                            handle.write(line + "\n")
                            handle.flush()
                            event = parse_event(line)
                            if event and event.get("event") == "checkpoint":
                                await self._record_checkpoint(
                                    job_id,
                                    int(event.get("step") or 0),
                                    str(folder / "out" / str(event.get("path"))),
                                )
                            elif event:
                                await self._apply_events(job_id, [event])
                finally:
                    await lines.aclose()
                await self._apply_events(job_id, [], force=True)
                await self._finalize(
                    job_id,
                    ok=code == 0,
                    error=None if code == 0 else f"El entrenador terminó con código {code}",
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.exception("training_local_failed", job_id=str(job_id))
                await self._finalize(job_id, ok=False, error=str(exc)[:4000])
            finally:
                if gm is not None:
                    await gm.unlock_vram(gpu, lock_key)

    # ── pod ──
    async def _cloud(self) -> Any:
        fm = getattr(self._app.state, "federation_manager", None)
        if fm is None or getattr(fm, "cloud", None) is None:
            raise TrainingError(
                "Activa la federación y configura RunPod para entrenar en pods", 409
            )
        return fm.cloud

    async def _hub_url(self) -> str:
        cloud = await self._cloud()
        cfg = (await cloud.get_provider("runpod"))["settings"]
        url = (cfg.get("hub_url") or settings.public_url or "").rstrip("/")
        if not url.startswith("https://"):
            raise TrainingError(
                "Hace falta una URL pública https (PUBLIC_URL) para que el pod hable con el hub",
                409,
            )
        return url

    async def _run_pod(self, job_id: uuid.UUID) -> None:
        job = await self._claim(job_id, "validating")
        if job is None:
            return
        try:
            folder = await self._prepare_folder(job)
            if not await self._validate(job_id, folder):
                return
            await self._set(job_id, status="launching", phase="pod")
            await asyncio.to_thread(_write_bundle, folder)
            token = secrets.token_urlsafe(32)
            hub = await self._hub_url()
            cloud = await self._cloud()
            client = await cloud._client("runpod")
            spec = job.target_spec
            runner = base64.b64encode((SCRIPTS_DIR / "pod_runner.py").read_bytes()).decode()
            body = {
                "name": f"ocabra-training-{str(job_id)[:8]}",
                "image": settings.training_image,
                "gpu": {
                    "id": spec["gpu_type_id"],
                    "count": int(spec.get("gpu_count", 1)),
                    "minCudaVersion": "12.8",
                },
                "cloud": spec.get("cloud", "SECURE"),
                "disk": int(spec.get("disk_gb") or settings.training_pod_disk_gb),
                "env": {
                    "OCABRA_TRAINING_URL": f"{hub}/ocabra/training/pod/{job_id}",
                    "OCABRA_TRAINING_TOKEN": token,
                    "OCABRA_TRAINING_RUNNER": runner,
                    "TQDM_DISABLE": "1",
                    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                },
                "ports": [],
                "entrypoint": ["/bin/bash", "-c"],
                "cmd": [
                    'echo "$OCABRA_TRAINING_RUNNER" | base64 -d > /tmp/pod_runner.py && exec python3 -u /tmp/pod_runner.py'
                ],
            }
            try:
                resp = await client._request("POST", "/pods", json=body)
                data = resp.json()
            finally:
                await client.aclose()
            await self._set(
                job_id,
                pod_id=str(data.get("id") or ""),
                cost_per_hr=data.get("costPerHr") or data.get("cost"),
                token_hash=token_hash(token),
                phase="pod-starting",
            )
            with (folder / "log.txt").open("a", encoding="utf-8") as handle:
                handle.write(
                    f"[hub] pod {data.get('id')} creado ({spec['gpu_type_id']}, {body['cloud']})\n"
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("training_pod_launch_failed", job_id=str(job_id))
            await self._finalize(job_id, ok=False, error=f"No se pudo crear el pod: {exc}"[:4000])

    async def pod_job(self, job_id: uuid.UUID, token: str) -> TrainingJob:
        """El trabajo de un pod, si el token es el suyo (si no, 404 para no dar pistas)."""
        job = await self.get_job(job_id)
        if not job.token_hash or not secrets.compare_digest(job.token_hash, token_hash(token)):
            raise TrainingError("No encontrado", 404)
        return job

    def pod_bundle(self, job: TrainingJob) -> Path:
        if job.status not in ("launching", "running"):
            raise TrainingError("El trabajo ya no está en marcha", 409)
        return self.root / "jobs" / str(job.id) / "bundle.tgz"

    def pod_secrets(self, job: TrainingJob) -> dict[str, str]:
        """Secretos que el pod usa en memoria (nunca en su configuración de RunPod).

        Lo que va en ``env`` del pod lo guarda RunPod y se ve en su panel y su
        API; esto lo pide el propio pod por su canal con token y ``pod_runner``
        se lo pasa al entrenador solo como entorno del proceso, sin escribirlo
        en disco. Solo mientras el trabajo está en marcha.
        """
        if job.status not in ("launching", "running"):
            raise TrainingError("El trabajo ya no está en marcha", 409)
        return {"hf_token": settings.hf_token or ""}

    async def pod_events(self, job: TrainingJob, events: list[dict], log: list[str]) -> None:
        if job.status not in ACTIVE:
            raise TrainingError("El trabajo ya terminó", 409)
        self._pod_seen[job.id] = time.monotonic()
        path = self.root / "jobs" / str(job.id) / "log.txt"
        if log:
            with path.open("a", encoding="utf-8") as handle:
                for line in log[-5000:]:
                    handle.write(str(line)[:4000] + "\n")
        if job.status == "launching":
            await self._set(job.id, status="running")
        await self._apply_events(
            job.id, [e for e in events if isinstance(e, dict)][-2000:], force=True
        )

    async def pod_artifact(
        self, job: TrainingJob, rel: str, data: bytes, offset: int, final: bool, step: int = 0
    ) -> int:
        """Escribe un trozo de un artefacto en ``offset``; con ``final`` lo da por completo."""
        if job.status not in ACTIVE:
            raise TrainingError("El trabajo ya terminó", 409)
        if not ARTIFACT_RE.match(rel):
            raise TrainingError("Artefacto no permitido")
        if offset < 0:
            raise TrainingError("offset no válido")
        checkpoint = rel == "checkpoint.tar.gz"
        if not checkpoint and job.status != "uploading":
            await self._set(job.id, status="uploading", phase="uploading")
        dest = self.root / "jobs" / str(job.id) / "out" / rel
        tmp = dest.with_name(dest.name + ".part")
        await asyncio.to_thread(_write_at, tmp, offset, data)
        if final:
            tmp.replace(dest)
            if checkpoint:
                await self._record_checkpoint(job.id, step, str(dest))
        return offset + len(data)

    async def _record_checkpoint(self, job_id: uuid.UUID, step: int, path: str) -> None:
        """El último checkpoint completo del trabajo (en el hub), para reanudar."""
        async with AsyncSessionLocal() as session:
            job = await session.get(TrainingJob, job_id)
            if job is None:
                return
            size = await asyncio.to_thread(_path_size, Path(path))
            job.artifacts = {
                **(job.artifacts or {}),
                "checkpoint": {
                    "step": step,
                    "path": path,
                    "mb": round(size / 2**20, 1),
                    "at": datetime.now(UTC).isoformat(),
                },
            }
            await session.commit()

    async def pod_finish(self, job: TrainingJob, exit_code: int, error: str | None) -> None:
        if job.status in ACTIVE:
            await self._apply_events(job.id, [], force=True)
            await self._finalize(
                job.id,
                ok=exit_code == 0,
                error=error
                or (None if exit_code == 0 else f"El entrenador terminó con código {exit_code}"),
            )
        if job.pod_id:
            await self._terminate_pod(job.pod_id)

    async def _terminate_pod(self, pod_id: str) -> None:
        try:
            cloud = await self._cloud()
            client = await cloud._client("runpod")
            try:
                await client.terminate_pod(pod_id)
            finally:
                await client.aclose()
        except Exception as exc:  # noqa: BLE001
            logger.warning("training_pod_terminate_failed", pod_id=pod_id, error=str(exc))

    async def _watchdog(self) -> None:
        """Pods pasados de tiempo o muertos sin avisar: terminar y dar por fallidos."""
        while True:
            await asyncio.sleep(60)
            try:
                async with AsyncSessionLocal() as session:
                    pods = (
                        (
                            await session.execute(
                                select(TrainingJob).where(
                                    TrainingJob.target == "pod", TrainingJob.status.in_(ACTIVE)
                                )
                            )
                        )
                        .scalars()
                        .all()
                    )
                now = datetime.now(UTC)
                for job in pods:
                    if not job.started_at or not job.pod_id:
                        continue
                    max_hours = float(
                        job.target_spec.get("max_hours") or settings.training_pod_max_hours
                    )
                    if now - job.started_at > timedelta(hours=max_hours):
                        await self._terminate_pod(job.pod_id)
                        await self._finalize(
                            job.id,
                            ok=False,
                            error=f"Superó el tope de {max_hours:g} h; pod terminado",
                        )
                        continue
                    if pod_silent(self._pod_seen, job.id, job.status, time.monotonic()):
                        await self._terminate_pod(job.pod_id)
                        await self._finalize(
                            job.id,
                            ok=False,
                            error=(
                                f"El pod lleva {POD_SILENCE_MINUTES} min sin dar noticias; "
                                "terminado (se puede reanudar desde el último checkpoint)"
                            ),
                        )
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                logger.exception("training_watchdog_failed")

    # ── final ──
    async def _finalize(self, job_id: uuid.UUID, *, ok: bool, error: str | None) -> None:
        folder = self.root / "jobs" / str(job_id) / "out"
        async with AsyncSessionLocal() as session:
            job = await session.get(TrainingJob, job_id)
            if job is None or job.status in ("cancelled", "completed", "failed"):
                return
            report_file = folder / "report.json"
            if report_file.exists():
                with contextlib.suppress(ValueError):
                    job.report = {**(job.report or {}), **json.loads(report_file.read_text())}
            # El checkpoint se conserva: sirve para reanudar si falló.
            artifacts: dict[str, Any] = {
                k: v for k, v in (job.artifacts or {}).items() if k == "checkpoint"
            }
            gguf = next(iter(sorted(folder.glob("*.gguf"))), None)
            if ok and gguf is not None:
                loras = Path(settings.models_dir) / "loras"
                loras.mkdir(parents=True, exist_ok=True)
                dest = loras / f"{safe_name(job.name)}-{str(job.id)[:8]}-lora-f16.gguf"
                await asyncio.to_thread(shutil.copy2, gguf, dest)
                artifacts["gguf"] = str(dest)
                artifacts["gguf_mb"] = round(dest.stat().st_size / 2**20, 1)
            if (folder / "lora" / "adapter_model.safetensors").exists():
                artifacts["adapter"] = str(folder / "lora")
            job.artifacts = artifacts or None
            if ok and gguf is None and (job.report or {}).get("gguf_error"):
                # Entrenó, pero no hay GGUF que servir (p. ej. LoRA de expertos MoE).
                job.error = (
                    "Entrenado, pero el LoRA no se pudo convertir a GGUF: "
                    + str(job.report["gguf_error"])[-1500:]
                )
            job.status = "completed" if ok else "failed"
            if not ok:
                job.error = error or job.error or "Falló"
            job.finished_at = datetime.now(UTC)
            if job.target == "pod" and job.cost_per_hr and job.started_at:
                # Desde que se pidió el pod (incluye validar y arrancar): lo que
                # factura RunPod es parecido; sirve para estimar el siguiente.
                hours = (job.finished_at - job.started_at).total_seconds() / 3600
                job.report = {
                    **(job.report or {}),
                    "pod_hours": round(hours, 3),
                    "cost_usd": round(hours * job.cost_per_hr, 3),
                }
            job.phase = None
            await session.commit()

    async def resume_job(
        self,
        job_id: uuid.UUID,
        target: str | None,
        target_spec: dict | None,
        user_id: uuid.UUID | None,
    ) -> TrainingJob:
        """Trabajo nuevo que sigue al anterior desde su último checkpoint."""
        old = await self.get_job(job_id)
        checkpoint = (old.artifacts or {}).get("checkpoint")
        if old.status in ACTIVE:
            raise TrainingError("El trabajo sigue en marcha", 409)
        if not checkpoint or not await asyncio.to_thread(Path(checkpoint["path"]).exists):
            raise TrainingError("Este trabajo no tiene un checkpoint guardado en el hub", 409)
        resume = {"job": str(old.id), "step": checkpoint["step"], "path": checkpoint["path"]}
        return await self.create_job(
            {
                "name": f"{old.name} · desde el paso {checkpoint['step']}",
                "dataset_id": old.dataset_id,
                "base_model": old.base_model,
                "served_model_id": old.served_model_id,
                "params": {**(old.params or {}), "resume": resume},
                "target": target or old.target,
                "target_spec": target_spec if target_spec is not None else old.target_spec,
            },
            user_id,
        )

    async def create_profile(
        self, job_id: uuid.UUID, profile_id: str, display_name: str | None
    ) -> str:
        job = await self.get_job(job_id)
        if job.status != "completed" or not (job.artifacts or {}).get("gguf"):
            raise TrainingError("El trabajo no tiene un LoRA GGUF listo", 409)
        if not job.served_model_id:
            raise TrainingError("El trabajo no tiene modelo servido al que aplicar el LoRA")
        registry = getattr(self._app.state, "profile_registry", None)
        if registry is None:
            raise TrainingError("Registro de perfiles no disponible", 503)
        async with AsyncSessionLocal() as session:
            try:
                profile = await registry.create(
                    session,
                    profile_id=profile_id,
                    base_model_id=job.served_model_id,
                    profile_kind="execution",
                    display_name=display_name
                    or f"{job.served_model_id.split('/')[-1]} + {job.name}",
                    description=f"LoRA entrenado en oCabra (trabajo {job.id})",
                    category="llm",
                    load_overrides={"llama_cpp": {"lora": job.artifacts["gguf"]}},
                    request_defaults=None,
                    enabled=True,
                    is_default=False,
                    routing_targets=None,
                    runtime_policy=None,
                )
            except ValueError as exc:
                raise TrainingError(str(exc)) from exc
        await self._set(job_id, profile_id=profile.profile_id)
        return profile.profile_id


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def _path_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else 0


def _place_checkpoint(src: Path, step: int, folder: Path, target: str) -> None:
    """Deja el checkpoint de un trabajo anterior donde lo busca el nuevo.

    Viene como ``checkpoint.tar.gz`` (subido por un pod) o como carpeta
    ``checkpoint-<paso>`` (local). Un pod lo recibe empaquetado en
    ``resume/``; en local se deja en ``out/checkpoints/``.
    """
    if target == "pod":
        dest = folder / "resume" / "checkpoint.tar.gz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.is_file():
            shutil.copy2(src, dest)
        else:
            with tarfile.open(dest, "w:gz") as tar:
                tar.add(src, arcname=src.name)
        return
    checkpoints = folder / "out" / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        with tarfile.open(src, "r:gz") as tar:
            tar.extractall(checkpoints, filter="data")
    else:
        shutil.copytree(src, checkpoints / f"checkpoint-{step}", dirs_exist_ok=True)


def _write_at(path: Path, offset: int, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if offset == 0:
        path.write_bytes(b"")
    elif not path.exists() or path.stat().st_size < offset:
        raise TrainingError("Falta un trozo anterior del artefacto", 409)
    with path.open("r+b") as handle:
        handle.seek(offset)
        handle.write(data)
        handle.truncate()


def _write_bundle(folder: Path) -> None:
    """``bundle.tgz`` con lo que necesita el pod: job.json, train.py y los textos
    ya preparados en el hub (más unos ejemplos en crudo para comprobar la
    plantilla); el dataset en crudo no viaja."""
    buf = io.BytesIO()
    names = ["job.json", "train.py"]
    names += [f"data/{n}" for n in ("prepared_train.jsonl", "prepared_eval.jsonl", "check.jsonl")]
    names.append("resume/checkpoint.tar.gz")
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in names:
            if (folder / name).exists():
                tar.add(folder / name, arcname=name)
    (folder / "bundle.tgz").write_bytes(buf.getvalue())
