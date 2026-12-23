import asyncio
import contextlib
import json
import re
import shutil
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import structlog
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from starlette.responses import StreamingResponse

from ocabra.api._deps_auth import UserContext, require_role
from ocabra.config import settings
from ocabra.core.background_tasks import spawn
from ocabra.core.compatibility import backends_for_artifact
from ocabra.core.model_ref import (
    KNOWN_BACKEND_TYPES,
    LLAMA_CPP_CONFIG_SECTION,
    build_model_ref,
    is_llama_cpp_family,
)
from ocabra.core.registration_defaults import launch_defaults
from ocabra.redis_client import get_key, lpush, publish, rpop, set_key, subscribe
from ocabra.registry.gguf_files import companion_kind, is_main_gguf
from ocabra.registry.hf_fetch import PARTIAL_SUFFIX, partial_bytes, remove_orphan_hub_partials
from ocabra.registry.huggingface import HuggingFaceRegistry
from ocabra.registry.ollama_registry import OllamaRegistry
from ocabra.schemas.registry import DownloadJob

logger = structlog.get_logger(__name__)

QUEUE_NAME = "queue:download"
# How the download panel names a GGUF that is not a model (gguf_files.companion_kind).
_COMPANION_LABELS = {
    "projector": "un proyector de visión (mmproj)",
    "draft": "una cabeza de borrador/MTP para decodificación especulativa",
    "adapter": "un adaptador LoRA",
    "imatrix": "una matriz de importancia",
    "table": "una tabla de consulta (n-gram) que usa otro modelo",
}
# Automatic resumes of one job after api restarts (see ``_cleanup_stale_jobs``).
_MAX_AUTO_RESUMES = 3
DOWNLOAD_PROGRESS_CHANNEL = "download:progress"


class DownloadCreateRequest(BaseModel):
    source: Literal["huggingface", "ollama", "bitnet"]
    model_ref: str
    artifact: str | None = None
    # Extra repo-relative files fetched next to ``artifact`` (see ``DownloadJob``).
    companion_files: list[str] | None = None
    register_config: dict | None = None
    # Exact-files mode, Hugging Face only (see ``DownloadJob``).
    allow_patterns: list[str] | None = None
    local_dir: str | None = None
    revision: str | None = None
    register: bool = True


def _safe_local_dir(local_dir: str) -> Path:
    """``<models_dir>/<local_dir>``, refusing anything that escapes it."""
    root = Path(settings.models_dir).resolve()
    rel = Path(local_dir)
    if not local_dir.strip() or rel.is_absolute() or ".." in rel.parts:
        raise ValueError("local_dir must be a relative path inside the models directory")
    target = (root / rel).resolve()
    if not target.is_relative_to(root) or target == root:
        raise ValueError("local_dir must be a relative path inside the models directory")
    return target


def _rc_get(register_config: dict, snake: str, default=None):
    """Read a ``register_config`` key accepting snake_case or camelCase.

    The UI builds this payload client-side and ``api/client.ts`` ships it with
    ``JSON.stringify`` — no case conversion anywhere — so it arrives camelCased
    while every reader here expects snake_case. The keys therefore all missed:
    the load policy and display name picked in the Explore install modal were
    silently discarded, and worse, ``extraConfig`` carrying the whole vLLM
    recipe preconfiguration was dropped, so the "con preconfiguracion" toast
    was never true (verified 2026-11-06: zero registered vLLM models carry a
    recipeId). Accepting both spellings fixes it regardless of client version.
    """
    camel = re.sub(r"_([a-z])", lambda m: m.group(1).upper(), snake)
    value = register_config.get(snake)
    if value is None:
        value = register_config.get(camel)
    return default if value is None else value


class DownloadManager:
    def __init__(self) -> None:
        self._hf_registry = HuggingFaceRegistry()
        self._ollama_registry = OllamaRegistry()
        self._workers: list[asyncio.Task] = []
        self._cleanup_task: asyncio.Task | None = None
        self._active_cancel_flags: dict[str, asyncio.Event] = {}
        # job_id -> folder it is writing to (partial-file housekeeping).
        self._active_targets: dict[str, Path] = {}
        self._stopping = False
        self._app = None

    async def start(self, app=None) -> None:
        self._app = app
        self._stopping = False
        self._workers = [worker for worker in self._workers if not worker.done()]
        if not self._workers:
            await self._cleanup_stale_jobs()
        while len(self._workers) < settings.download_workers:
            self._workers.append(asyncio.create_task(self._worker_loop(), name="download-worker"))
        if not self._cleanup_task or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(
                self._cleanup_loop(), name="download-manager-cleanup"
            )

    async def _cleanup_stale_jobs(self) -> None:
        """Deal with jobs left in 'downloading' state (server was killed mid-download).

        Hugging Face and BitNet downloads go back to the queue and continue
        from their partial files (``registry.hf_fetch``), up to
        ``_MAX_AUTO_RESUMES`` times; anything else is marked failed.
        """
        jobs = await self.list_jobs()
        for job in jobs:
            if job.status != "downloading":
                continue
            if job.source in {"huggingface", "bitnet"} and job.auto_resumes < _MAX_AUTO_RESUMES:
                resumed = job.model_copy(
                    update={
                        "status": "queued",
                        "speed_mb_s": None,
                        "eta_seconds": None,
                        "auto_resumes": job.auto_resumes + 1,
                    }
                )
                await self._save_and_publish(resumed)
                await lpush(QUEUE_NAME, {"job_id": job.job_id})
                logger.info("download_resumed_after_restart", job_id=job.job_id)
                continue
            failed = job.model_copy(
                update={
                    "status": "failed",
                    "error": "interrupted (server restart)",
                    "completed_at": datetime.now(UTC),
                }
            )
            await self._save_and_publish(failed)

    async def _cleanup_loop(self) -> None:
        """Periodically sweep terminal jobs whose result has had time to be
        seen — the queue would otherwise accumulate every download/update job
        ever run (111 stale entries found on 2026-11-02, days old)."""
        while True:
            await asyncio.sleep(max(60, int(settings.download_job_cleanup_poll_interval_s)))
            try:
                await self._sweep_old_jobs()
            except Exception:
                logger.exception("download_cleanup_sweep_failed")

    async def _sweep_old_jobs(self) -> int:
        now = datetime.now(UTC)
        completed_cutoff = now.timestamp() - settings.download_job_retention_completed_s
        failed_cutoff = now.timestamp() - settings.download_job_retention_failed_s
        redis = get_redis_safe()
        deleted = 0
        for job in await self.list_jobs():
            if job.status not in {"completed", "failed", "cancelled"} or job.completed_at is None:
                continue
            cutoff = completed_cutoff if job.status == "completed" else failed_cutoff
            if job.completed_at.timestamp() < cutoff:
                await redis.delete(f"download:job:{job.job_id}")
                deleted += 1
        return deleted

    async def stop(self) -> None:
        # Running transfers stop at their next progress tick and keep their
        # partial files and "downloading" status, so the next start resumes them.
        self._stopping = True
        tasks = self._workers + ([self._cleanup_task] if self._cleanup_task else [])
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._workers.clear()
        self._cleanup_task = None

    async def enqueue(
        self,
        source: str,
        model_ref: str,
        artifact: str | None = None,
        register_config: dict | None = None,
        kind: str = "install",
        allow_patterns: list[str] | None = None,
        local_dir: str | None = None,
        revision: str | None = None,
        register: bool = True,
        companion_files: list[str] | None = None,
    ) -> DownloadJob:
        if source not in {"huggingface", "ollama", "bitnet"}:
            raise ValueError("source must be 'huggingface', 'ollama' or 'bitnet'")
        if kind not in {"install", "update"}:
            raise ValueError("kind must be 'install' or 'update'")
        if local_dir is not None or allow_patterns is not None:
            if source != "huggingface" or not local_dir or not allow_patterns:
                raise ValueError(
                    "allow_patterns and local_dir go together, for Hugging Face downloads"
                )
            _safe_local_dir(local_dir)

        now = datetime.now(UTC)
        job = DownloadJob(
            job_id=uuid.uuid4().hex,
            source=source,
            model_ref=model_ref,
            artifact=artifact,
            companion_files=companion_files or None,
            register_config=register_config,
            status="queued",
            progress_pct=0.0,
            speed_mb_s=None,
            eta_seconds=None,
            error=None,
            started_at=now,
            completed_at=None,
            kind=kind,
            allow_patterns=allow_patterns,
            local_dir=local_dir,
            revision=revision,
            register=register,
        )

        await set_key(f"download:job:{job.job_id}", job.model_dump(mode="json"))
        await lpush(QUEUE_NAME, {"job_id": job.job_id})
        await self._publish_job_update(job)
        return job

    async def cancel(self, job_id: str) -> None:
        job = await self.get_job(job_id)
        if not job:
            raise KeyError(job_id)

        if job.status in {"completed", "failed", "cancelled"}:
            return

        cancel_event = self._active_cancel_flags.get(job_id)
        if cancel_event:
            cancel_event.set()

        updated = job.model_copy(update={"status": "cancelled", "completed_at": datetime.now(UTC)})
        await self._save_and_publish(updated)

    async def get_job(self, job_id: str) -> DownloadJob | None:
        raw = await get_key(f"download:job:{job_id}")
        if not raw:
            return None
        return DownloadJob.model_validate(raw)

    async def list_jobs(self) -> list[DownloadJob]:
        redis = get_redis_safe()
        keys = await redis.keys("download:job:*")

        jobs: list[DownloadJob] = []
        for key in keys:
            payload = await get_key(key)
            if payload:
                jobs.append(DownloadJob.model_validate(payload))
        jobs.sort(key=lambda j: j.started_at, reverse=True)
        return jobs

    async def _worker_loop(self) -> None:
        while True:
            payload = await rpop(QUEUE_NAME)
            if not payload:
                await asyncio.sleep(0.2)
                continue

            job_id = str(payload.get("job_id", ""))
            job = await self.get_job(job_id)
            if not job:
                continue
            if job.status == "cancelled":
                continue

            await self._execute_job(job)

    async def _execute_job(self, job: DownloadJob) -> None:
        cancel_flag = asyncio.Event()
        self._active_cancel_flags[job.job_id] = cancel_flag
        loop = asyncio.get_event_loop()
        # Progress updates are scheduled from the download thread and saved
        # asynchronously; one still in flight when the job ends used to land
        # after the terminal status and turn a failed job back into
        # "downloading". Saves go through one lock and none follow the end.
        save_lock = asyncio.Lock()
        finished = [False]

        async def _save_final(final: DownloadJob) -> None:
            async with save_lock:
                finished[0] = True
                await self._save_and_publish(final)

        # Preflight free-space check. Bail out before allocating anything if
        # the target dir is already below threshold — prevents the cascade of
        # 80 enqueued re-pulls all failing mid-stream when the first one
        # fills the disk. What this same download already has on disk (its
        # partial files) does not count as used: only the rest needs room,
        # otherwise a download cut near the threshold could never be resumed.
        target = self._job_target_dir(job)
        partial = 0
        if target is not None:
            partial = await asyncio.to_thread(self._reclaim_partials, target, job.job_id)
        try:
            free_bytes = await asyncio.to_thread(
                lambda: shutil.disk_usage(settings.models_dir).free
            )
        except Exception:
            free_bytes = None
        if free_bytes is not None:
            free_gb = (free_bytes + partial) / (1024**3)
            min_gb = float(settings.download_min_free_gb or 0)
            if free_gb < min_gb:
                failed = job.model_copy(
                    update={
                        "status": "failed",
                        "error": (
                            f"insufficient disk space: {free_bytes / (1024**3):.1f} GB free in "
                            f"{settings.models_dir}"
                            + (
                                f" (+{partial / (1024**3):.1f} GB already downloaded)"
                                if partial
                                else ""
                            )
                            + f" is below the configured download_min_free_gb threshold "
                            f"({min_gb:.0f} GB). Free space and retry."
                        ),
                        "completed_at": datetime.now(UTC),
                    }
                )
                await self._save_and_publish(failed)
                self._active_cancel_flags.pop(job.job_id, None)
                self._active_targets.pop(job.job_id, None)
                return

        downloading = job.model_copy(update={"status": "downloading"})
        await self._save_and_publish(downloading)

        async def _save_progress(updated: DownloadJob) -> None:
            async with save_lock:
                if not finished[0]:
                    await self._save_and_publish(updated)

        try:

            def _progress(pct: float, speed_mb_s: float | None) -> None:
                if cancel_flag.is_set() or self._stopping:
                    raise asyncio.CancelledError
                # Skip 100% update — _execute_job handles completed status to avoid race
                if pct >= 100:
                    return

                eta = None
                if speed_mb_s and speed_mb_s > 0:
                    remaining_mb = max(0.0, 1.0 - pct / 100.0) * 1024
                    eta = int(remaining_mb / speed_mb_s)

                updated = downloading.model_copy(
                    update={
                        "progress_pct": round(float(pct), 2),
                        "speed_mb_s": speed_mb_s,
                        "eta_seconds": eta,
                    }
                )
                try:
                    asyncio.get_running_loop()
                    spawn(_save_progress(updated))
                except RuntimeError:
                    loop.call_soon_threadsafe(loop.create_task, _save_progress(updated))

            if downloading.source == "huggingface" and downloading.local_dir:
                await self._hf_registry.download_files(
                    repo_id=downloading.model_ref,
                    target_dir=_safe_local_dir(downloading.local_dir),
                    allow_patterns=list(downloading.allow_patterns or []),
                    revision=downloading.revision,
                    progress_callback=_progress,
                )
            elif downloading.source == "huggingface":
                await self._hf_registry.download(
                    repo_id=downloading.model_ref,
                    target_dir=self._hf_download_dir(downloading),
                    progress_callback=_progress,
                    artifact=downloading.artifact,
                    companion_files=downloading.companion_files,
                )
            elif downloading.source == "bitnet":
                if not downloading.artifact:
                    raise ValueError("bitnet downloads require a .gguf artifact")
                # Same resumable path as the other Hugging Face downloads.
                await self._hf_registry.download_files(
                    repo_id=downloading.model_ref,
                    target_dir=self._hf_download_dir(downloading),
                    allow_patterns=[re.sub(r"([*?\[\]])", r"[\1]", downloading.artifact)],
                    progress_callback=_progress,
                )
            else:
                await self._ollama_registry.pull(
                    model_ref=downloading.model_ref,
                    progress_callback=_progress,
                )

            if cancel_flag.is_set():
                cancelled = downloading.model_copy(
                    update={"status": "cancelled", "completed_at": datetime.now(UTC)}
                )
                await _save_final(cancelled)
                return

            completed = downloading.model_copy(
                update={
                    "status": "completed",
                    "progress_pct": 100.0,
                    "eta_seconds": 0,
                    "completed_at": datetime.now(UTC),
                }
            )
            # Updates refresh bytes and metadata for existing deployments.
            # Auto-registration belongs only to first-time installs; running it
            # here created duplicate logical models/backends on update-all.
            if downloading.kind == "install" and downloading.register:
                warnings = await self._auto_register_model(downloading)
                if warnings:
                    completed = completed.model_copy(update={"setup_warnings": warnings})
            await _save_final(completed)
            if downloading.register:
                await self._refresh_registry_metadata(downloading)
        except asyncio.CancelledError:
            finished[0] = True
            if cancel_flag.is_set():
                cancelled = downloading.model_copy(
                    update={"status": "cancelled", "completed_at": datetime.now(UTC)}
                )
                await _save_final(cancelled)
                if target is not None:
                    # Cancelled on purpose: its partial files are not wanted.
                    await asyncio.to_thread(self._remove_partials, target, job.job_id)
            # Otherwise the api is shutting down: the job stays "downloading"
            # so the next start resumes it (``_cleanup_stale_jobs``).
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise
        except Exception as exc:
            failed = downloading.model_copy(
                update={
                    "status": "failed",
                    "error": str(exc),
                    "completed_at": datetime.now(UTC),
                }
            )
            await _save_final(failed)
        finally:
            self._active_cancel_flags.pop(job.job_id, None)
            self._active_targets.pop(job.job_id, None)

    def _job_target_dir(self, job: DownloadJob) -> Path | None:
        """Folder a Hugging Face / BitNet job downloads into (``None`` for Ollama)."""
        if job.source == "huggingface" and job.local_dir:
            try:
                return _safe_local_dir(job.local_dir)
            except ValueError:
                return None
        if job.source in {"huggingface", "bitnet"}:
            return self._hf_download_dir(job)
        return None

    def _reclaim_partials(self, target: Path, job_id: str) -> int:
        """Bytes of *target*'s resumable partial files, after deleting the
        dead temporary files ``huggingface_hub`` leaves behind when the process
        dies. Skipped while another running job writes to the same folder."""
        busy = target in {t for j, t in self._active_targets.items() if j != job_id}
        self._active_targets[job_id] = target
        if not busy:
            remove_orphan_hub_partials(target)
        return partial_bytes(target)

    def _remove_partials(self, target: Path, job_id: str) -> None:
        others = {t for j, t in self._active_targets.items() if j != job_id}
        if target in others or not target.is_dir():
            return
        for path in target.rglob(f"*{PARTIAL_SUFFIX}"):
            with contextlib.suppress(OSError):
                path.unlink()

    async def _auto_register_model(self, job: DownloadJob) -> list[str]:
        """Register downloaded model in the model manager if not already configured.

        Returns what the user should know about the result (backend not
        installed, presets that could not be planned…), shown on the job.
        """
        warnings: list[str] = []
        if not self._app:
            return warnings
        if (
            job.artifact
            and job.artifact.lower().endswith(".gguf")
            and not is_main_gguf(job.artifact)
        ):
            # A projector, draft/MTP head, adapter, lookup table or a later part
            # of a split: registered as a model it never loads («CLIP cannot be
            # used as main model», «illegal split file idx: 1»).
            kind = companion_kind(job.artifact)
            what = _COMPANION_LABELS.get(kind or "", "una parte de un GGUF partido")
            return [
                f"«{job.artifact}» es {what}, no un modelo: queda descargado pero no se "
                "registra. Elige la variante del modelo principal."
            ]
        try:
            mm = self._app.state.model_manager
            backend_model_id = self._job_model_id(job)
            register_config = job.register_config or {}
            backend_type = await self._resolve_job_backend(job)
            model_key = self._job_model_key(job)
            model_id = build_model_ref(backend_type, model_key)
            existing = await mm.get_state(model_id)
            if existing:
                return warnings
            installed = self._installed_backends()
            if installed is not None and backend_type not in installed | {"ollama"}:
                warnings.append(
                    f"El backend «{backend_type}» no está instalado: el modelo queda "
                    "registrado pero no cargará hasta que lo instales en Backends."
                )
            artifact = None
            if job.source == "ollama" and backend_type != "ollama":
                # An Ollama pull served by llama.cpp: read the tag's blob through
                # its manifest on every load (follows future ``ollama pull``s).
                from ocabra.core.compatibility import derive_artifact

                artifact = derive_artifact(
                    {"kind": "ollama_tag", "source": "ollama", "ref": job.model_ref}, backend_type
                )
            elif job.source == "ollama":
                artifact = {"kind": "ollama_tag", "source": "ollama", "ref": job.model_ref}
            extra_config = _rc_get(register_config, "extra_config") or {}
            # Single-file weights (BitNet / llama.cpp GGUF) are stored under
            # ``huggingface/<repo-->--<artifact stem>/<artifact>``. Pin the exact
            # path: the backends can't derive it from the ``repo::artifact``
            # model_id (the '::' separator and dots in version names defeat the
            # directory/stem heuristics), so without this the model registers
            # fine but fails to load with "GGUF model not found". RustingStrata
            # reads the same GGUF and refuses to load without an absolute
            # ``rustingstrata.model_path`` (a «Get models» recommendation
            # downloads straight for it, backends#48).
            if job.artifact and (
                job.source == "bitnet"
                or (
                    is_llama_cpp_family(backend_type) or backend_type in {"bitnet", "rustingstrata"}
                )
            ):
                stem = Path(job.artifact).stem.replace("/", "_")
                model_path = (
                    Path(settings.models_dir)
                    / "huggingface"
                    / f"{job.model_ref.replace('/', '--')}--{stem}"
                    / job.artifact
                )
                # Into the backend's own section, same as ``/registry/local/register``
                # does: both llama.cpp backends share ``llama_cpp`` and bitnet reads
                # ``bitnet``. Writing it at the top level worked for llama.cpp only
                # because its option lookup falls back to the root.
                section = (
                    LLAMA_CPP_CONFIG_SECTION
                    if is_llama_cpp_family(backend_type)
                    else "rustingstrata"
                    if backend_type == "rustingstrata"
                    else "bitnet"
                )
                section_cfg = extra_config.get(section)
                section_cfg = dict(section_cfg) if isinstance(section_cfg, dict) else {}
                section_cfg["model_path"] = str(model_path)
                extra_config = {**extra_config, section: section_cfg}

            if job.source == "huggingface" and backend_type == "whisper":
                nemo_path = self._find_downloaded_nemo_path(job)
                if nemo_path is not None:
                    extra_config = {**extra_config, "base_model_id": str(nemo_path)}

            # Nothing else fills these in: installing from Explore sends no
            # extra_config at all, and llama.cpp without one runs on the CPU
            # with a 4096-token window (see registration_defaults).
            extra_config = launch_defaults(backend_type, extra_config, artifact=artifact)

            await mm.add_model(
                model_id=model_id,
                backend_type=backend_type,
                display_name=_rc_get(register_config, "display_name") or model_key,
                load_policy=_rc_get(register_config, "load_policy", "on_demand"),
                pin_permanent=bool(_rc_get(register_config, "pin_permanent", False)),
                preferred_gpu=_rc_get(register_config, "preferred_gpu"),
                extra_config=extra_config or None,
                model_key=model_key,
                backend_model_id_override=backend_model_id if artifact is None else None,
                artifact=artifact,
            )
            # Playground / /v1/models look up by profile_id; without a default
            # profile the freshly downloaded model can't be selected until the
            # next restart (only startup and the Ollama loop trigger a sweep).
            profile_registry = getattr(self._app.state, "profile_registry", None)
            if profile_registry is not None:
                await profile_registry.on_model_added(model_id)
                warnings.extend(await self._auto_setup(model_id, register_config, profile_registry))
                # Extra deployments of the same file (e.g. the Ollama copy of a
                # pull served by llama.cpp, or upstream llama.cpp next to the fork).
                from ocabra.core import model_deployments as md

                for extra_backend in self._job_extra_backends(job, backend_type):
                    try:
                        await md.add_deployment(
                            model_key,
                            extra_backend,
                            model_manager=mm,
                            profile_registry=profile_registry,
                            source_backend=backend_type,
                            app_state=self._app.state,
                        )
                    except Exception:  # noqa: BLE001 — the primary deployment is already usable
                        logger.warning(
                            "download_extra_deployment_failed",
                            job_id=job.job_id,
                            model_key=model_key,
                            backend=extra_backend,
                            exc_info=True,
                        )
        except Exception:
            # Non-fatal (the model can be registered by hand), but it must be
            # visible: a silent ``pass`` here meant a finished download that
            # never showed up in Models, with nothing in the logs explaining why.
            logger.warning(
                "download_auto_register_failed",
                job_id=job.job_id,
                model_ref=job.model_ref,
                exc_info=True,
            )
            warnings.append(
                "La descarga terminó pero no se pudo dar de alta el modelo; "
                "regístralo a mano desde Modelos locales (detalles en el log de la api)."
            )
        return warnings

    async def _auto_setup(self, model_id: str, register_config: dict, registry: Any) -> list[str]:
        """Rungs for the new model, planned from llama.cpp's projection
        (``core.auto_setup.auto_configure``): on the devices chosen at download
        (``register_config.placement``: ``{"gpus": [...], "cpu": bool}``) or,
        without a choice, on every GPU here with RAM allowed. Before, a
        download without placement (Ollama ``/api/pull``, pods, replicas) kept
        a generic «normal» preset, or none when it did not fit. Returns the
        plan's warnings, shown on the job.
        """
        placement = _rc_get(register_config, "placement")
        from ocabra.core.auto_setup import auto_configure

        if not isinstance(placement, dict):
            # No devices chosen (Ollama /api/pull, a pod, a replica, the API):
            # every GPU here, and RAM if it does not fit them.
            return await auto_configure(self._app.state, model_id)
        return await auto_configure(
            self._app.state,
            model_id,
            gpus=[int(g) for g in placement.get("gpus") or []],
            allow_cpu=bool(placement.get("cpu")),
        )

    async def _resolve_job_backend(self, job: DownloadJob) -> str:
        """Backend a finished download is registered under.

        Shared by auto-registration and the metadata refresh so both address
        the same ``model_id``. The metadata refresh used to re-infer the
        backend on its own and ignore the user's explicit choice, so picking a
        non-default backend in Explore wrote the metadata to a model id that
        did not exist.

        An explicit choice from the UI wins over inference. The same repo can
        legitimately be served by more than one backend (safetensors + GGUF in
        one upload, or upstream llama.cpp vs the Makespace fork), and
        ``infer_backend_for_repo`` can only ever return one of them. Validated
        against KNOWN_BACKEND_TYPES so a typo degrades to inference instead of
        registering an unservable model id.
        """
        register_config = job.register_config or {}
        default_backend = _rc_get(register_config, "default_backend")
        if isinstance(default_backend, str) and default_backend in KNOWN_BACKEND_TYPES:
            return default_backend
        requested_backend = _rc_get(register_config, "backend_type")
        if isinstance(requested_backend, str) and requested_backend in KNOWN_BACKEND_TYPES:
            return requested_backend
        if job.source == "ollama":
            # Ollama is the distribution channel; serving goes to the
            # production llama.cpp when it is installed (user, 2026-11-07) —
            # but only for tags it can actually serve. A ternary/1-bit GGUF
            # (bonsai, BitNet, i2_s, q1_0, ...) runs on the bitnet backend
            # and nowhere else, and ``add_model`` refuses the mismatch, so
            # choosing llamacpp_mks blindly ended with the weights downloaded
            # and no model registered: "Backend 'llamacpp_mks' cannot serve
            # this artifact (ollama_tag); compatible: bitnet". Reproduced
            # 2026-11-09 pulling ``bonsai-2:27b``.
            #
            # Asking the same compatibility table ``add_model`` validates
            # against is what keeps the two from disagreeing.
            installed = self._installed_backends()
            compatibles = backends_for_artifact(
                {"kind": "ollama_tag", "source": "ollama", "ref": job.model_ref}, installed
            )
            instalados = [c["backend"] for c in compatibles if c["installed"]]
            if "llamacpp_mks" in instalados:
                return "llamacpp_mks"
            if instalados:
                return instalados[0]
            if compatibles:
                # Nothing compatible is installed: register on the backend
                # that could serve it anyway. "Backend not installed" at load
                # time is a state an operator can act on; a download that
                # vanishes is not.
                return compatibles[0]["backend"]
            return "ollama"
        if job.source == "bitnet":
            return "bitnet"
        backend_type = await self._hf_registry.infer_backend_for_repo(
            job.model_ref, artifact=job.artifact
        )
        if isinstance(requested_backend, str) and requested_backend:
            logger.warning(
                "download_register_unknown_backend_requested",
                requested=requested_backend,
                fell_back_to=backend_type,
            )
        return backend_type

    async def _refresh_registry_metadata(self, job: DownloadJob) -> None:
        """Fetch upstream release / last-modified dates and persist them on the model.

        Runs after a successful download (initial install or update). Skips
        silently on any failure — metadata is best-effort.
        """
        if not self._app:
            return
        try:
            from ocabra.registry.metadata import fetch_registry_metadata

            mm = self._app.state.model_manager
            backend_model_id = self._job_model_id(job)
            backend_type = await self._resolve_job_backend(job)

            model_id = build_model_ref(backend_type, self._job_model_key(job))
            metadata = await fetch_registry_metadata(
                "ollama" if job.source == "ollama" else backend_type, backend_model_id
            )
            if metadata is None:
                return
            await mm.set_registry_metadata(model_id, metadata)
        except Exception:
            pass  # Non-fatal: metadata can be backfilled later.

    def _installed_backends(self) -> set[str] | None:
        if not self._app:
            return None
        from ocabra.core.model_deployments import installed_backends

        return installed_backends(self._app.state)

    def _job_model_key(self, job: DownloadJob) -> str:
        """Public name of the downloaded model: ``register_config.model_key``,
        else the Ollama tag / repo reference (the pre-unification id)."""
        raw = _rc_get(job.register_config or {}, "model_key")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        return self._job_model_id(job)

    def _job_extra_backends(self, job: DownloadJob, primary: str) -> list[str]:
        """Backends to deploy besides the primary one.

        ``register_config.backends`` when given; otherwise an Ollama pull
        served by llama.cpp also keeps its Ollama deployment as fallback.
        """
        raw = _rc_get(job.register_config or {}, "backends")
        if isinstance(raw, list):
            wanted = [str(b) for b in raw if str(b) in KNOWN_BACKEND_TYPES]
        elif job.source == "ollama" and primary != "ollama":
            wanted = ["ollama"]
        else:
            wanted = []
        installed = self._installed_backends()
        out = []
        for backend in wanted:
            if backend == primary or backend in out:
                continue
            if installed is not None and backend not in installed:
                continue
            out.append(backend)
        return out

    def _job_model_id(self, job: DownloadJob) -> str:
        if job.source not in {"huggingface", "bitnet"} or not job.artifact:
            return job.model_ref
        stem = Path(job.artifact).stem
        return f"{job.model_ref}::{stem}"

    def _hf_download_dir(self, job: DownloadJob) -> Path:
        base = Path(settings.models_dir) / "huggingface"
        suffix = ""
        if job.artifact:
            suffix = f"--{Path(job.artifact).stem.replace('/', '_')}"
        return base / f"{job.model_ref.replace('/', '--')}{suffix}"

    def _find_downloaded_nemo_path(self, job: DownloadJob) -> Path | None:
        download_dir = self._hf_download_dir(job)
        if not download_dir.exists() or not download_dir.is_dir():
            return None

        if job.artifact and job.artifact.lower().endswith(".nemo"):
            candidate = download_dir / job.artifact
            if candidate.exists() and candidate.is_file():
                return candidate

        nemo_files = sorted(download_dir.rglob("*.nemo"))
        if not nemo_files:
            return None
        return nemo_files[0]

    async def clear_jobs(self, statuses: set[str] | None = None) -> int:
        """Delete jobs by status from Redis. Returns count deleted."""
        redis = get_redis_safe()
        keys = await redis.keys("download:job:*")
        deleted = 0
        for key in keys:
            payload = await get_key(key)
            if not payload:
                continue
            job_status = payload.get("status", "")
            if statuses is None or job_status in statuses:
                await redis.delete(key)
                deleted += 1
        return deleted

    async def _save_and_publish(self, job: DownloadJob) -> None:
        await set_key(f"download:job:{job.job_id}", job.model_dump(mode="json"))
        await self._publish_job_update(job)

    async def _publish_job_update(self, job: DownloadJob) -> None:
        payload = job.model_dump(mode="json")
        await publish(DOWNLOAD_PROGRESS_CHANNEL, payload)
        await publish(f"{DOWNLOAD_PROGRESS_CHANNEL}:{job.job_id}", payload)


def get_redis_safe():
    from ocabra.redis_client import get_redis

    return get_redis()


download_manager = DownloadManager()


async def _lifespan(_app) -> AsyncGenerator[None, None]:
    await download_manager.start(app=_app)
    yield
    await download_manager.stop()


router = APIRouter(tags=["downloads"], lifespan=_lifespan)


@router.get(
    "/downloads",
    response_model=list[DownloadJob],
    summary="List download jobs",
    description="Return all download jobs (active, queued, completed, failed) ordered by most recent first.",
)
async def list_downloads(
    # Lectura abierta para el indicador de descargas de la cabecera
    # (2026-11-09), igual que el detalle y el stream de un trabajo, que dan
    # la misma información. Lanzar, cancelar o borrar sigue pidiendo
    # model_manager.
    _user: UserContext = Depends(require_role("user")),
) -> list[DownloadJob]:
    """List every download job, most recent first.

    Open to any authenticated user (role ``user``) for the header's download
    indicator, like the job detail and its progress stream; enqueueing,
    cancelling and clearing history still require ``model_manager``.

    Returns:
        A list of ``DownloadJob`` (queued, downloading, completed, failed,
        cancelled).
    """
    return await download_manager.list_jobs()


@router.post(
    "/downloads",
    response_model=DownloadJob,
    summary="Enqueue a download",
    description=(
        "Queue a model download from HuggingFace, Ollama, or BitNet. "
        "The model is auto-registered on completion if register_config is provided."
    ),
    responses={400: {"description": "Invalid source or missing artifact for bitnet"}},
)
async def enqueue_download(
    request: DownloadCreateRequest,
    _user: UserContext = Depends(require_role("model_manager")),
) -> DownloadJob:
    """Queue a model download from HuggingFace, Ollama or BitNet.

    Requires the ``model_manager`` role. With ``register``/``register_config`` the
    model is registered automatically when the download completes.

    Args:
        request: ``DownloadCreateRequest`` (``source``, ``model_ref``, ``artifact``,
            ``companion_files``, ``register_config``, ``allow_patterns``,
            ``local_dir``, ``revision``, ``register``). ``companion_files`` are
            extra repo files fetched with ``artifact`` (a variant's
            ``companion_files``, e.g. the n-gram table a split GGUF needs).

    Returns:
        The queued ``DownloadJob``.

    Raises:
        HTTPException 400: invalid source, or missing artifact for ``bitnet``.
    """
    try:
        return await download_manager.enqueue(
            source=request.source,
            model_ref=request.model_ref,
            artifact=request.artifact,
            register_config=request.register_config,
            allow_patterns=request.allow_patterns,
            local_dir=request.local_dir,
            revision=request.revision,
            register=request.register,
            companion_files=request.companion_files,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get(
    "/downloads/{job_id}",
    response_model=DownloadJob,
    summary="Get download job",
    description="Return the current state of a single download job by its ID.",
    responses={404: {"description": "Download job not found"}},
)
async def get_download(
    job_id: str,
    _user: UserContext = Depends(require_role("user")),
) -> DownloadJob:
    """Get a single download job by ID.

    Open to any authenticated user (role ``user``), like ``GET /downloads``,
    which already returns this same job; enqueueing, cancelling and clearing
    history still require ``model_manager``.

    Args:
        job_id: Download job id.

    Returns:
        The ``DownloadJob``.

    Raises:
        HTTPException 404: unknown job.
    """
    job = await download_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Download job not found")
    return job


@router.delete(
    "/downloads",
    summary="Clear download history",
    description=(
        "Delete historical download jobs by status (comma-separated). "
        "Active jobs (queued, downloading) are never deleted."
    ),
)
async def clear_downloads(
    status: str = "failed,cancelled,completed",
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, int]:
    """Delete historical download jobs by status (comma-separated). Active jobs are not affected."""
    requested = {s.strip() for s in status.split(",")}
    safe = requested - {"queued", "downloading"}  # never delete active jobs
    deleted = await download_manager.clear_jobs(statuses=safe)
    return {"deleted": deleted}


@router.delete(
    "/downloads/{job_id}",
    summary="Cancel a download",
    description="Cancel an active or queued download job. Already-completed jobs are left unchanged.",
    responses={404: {"description": "Download job not found"}},
)
async def cancel_download(
    job_id: str,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, bool]:
    """Cancel a queued or running download job.

    Requires the ``model_manager`` role. Finished jobs are left unchanged.

    Args:
        job_id: Download job id.

    Returns:
        ``{"ok": True}``.

    Raises:
        HTTPException 404: unknown job.
    """
    try:
        await download_manager.cancel(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Download job not found") from exc
    return {"ok": True}


@router.get(
    "/downloads/{job_id}/stream",
    summary="Stream download progress",
    description=(
        "Subscribe to real-time Server-Sent Events for download progress updates. "
        "The stream ends by itself once the job reaches a terminal status "
        "(completed, failed, cancelled); the last event carries that status."
    ),
    responses={404: {"description": "Download job not found"}},
)
async def stream_download_progress(
    job_id: str,
    _user: UserContext = Depends(require_role("user")),
) -> StreamingResponse:
    """Stream a download job's progress as Server-Sent Events.

    Open to any authenticated user (role ``user``), like ``GET /downloads``:
    the global download panel follows active jobs for everyone. Relays the
    Redis channel ``download:progress:{job_id}``; each event is a ``data:``
    line with the job JSON. The first event is the job's current state, so a
    job that finished before the client subscribed is not missed. The stream
    ends after the first event whose ``status`` is terminal.

    Args:
        job_id: Download job id.

    Returns:
        ``text/event-stream``.

    Raises:
        HTTPException 404: unknown job.
    """
    if await download_manager.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail="Download job not found")

    channel = f"{DOWNLOAD_PROGRESS_CHANNEL}:{job_id}"
    return StreamingResponse(
        _download_event_stream(job_id, channel),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


_TERMINAL_DOWNLOAD_STATUSES = frozenset({"completed", "failed", "cancelled"})
# Ticks of ``get_message(timeout=1.0)`` between re-reads of the stored job: a
# terminal update published while the subscriber was busy (or dropped by
# Redis) would otherwise leave the stream open forever.
_STREAM_RECHECK_TICKS = 15


async def _download_event_stream(job_id: str, channel: str) -> AsyncGenerator[str, None]:
    """SSE events for one job until it reaches a terminal status."""
    async with subscribe(channel) as pubsub:
        # Subscribed first, then the snapshot: an update published in between
        # is seen twice at worst, never lost.
        job = await download_manager.get_job(job_id)
        if job is None:
            return
        yield f"data: {job.model_dump_json()}\n\n"
        if job.status in _TERMINAL_DOWNLOAD_STATUSES:
            return
        idle_ticks = 0
        while True:
            message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if message is None:
                idle_ticks += 1
                if idle_ticks >= _STREAM_RECHECK_TICKS:
                    idle_ticks = 0
                    job = await download_manager.get_job(job_id)
                    if job is None:
                        return
                    if job.status in _TERMINAL_DOWNLOAD_STATUSES:
                        yield f"data: {job.model_dump_json()}\n\n"
                        return
                continue
            data = message.get("data")
            if isinstance(data, bytes):
                data = data.decode("utf-8", errors="replace")
            if not isinstance(data, str):
                continue
            idle_ticks = 0
            yield f"data: {data}\n\n"
            if _status_of(data) in _TERMINAL_DOWNLOAD_STATUSES:
                return


def _status_of(data: str) -> str | None:
    """``status`` of a published job payload, ``None`` if it is not one."""
    try:
        payload = json.loads(data)
    except ValueError:
        return None
    status = payload.get("status") if isinstance(payload, dict) else None
    return status if isinstance(status, str) else None
