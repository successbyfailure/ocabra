"""One click on a «Get models» recommendation: backend(s), download, registration.

Each run goes through the same steps and every step first looks at what is
already there, so retrying after a failure redoes only what is missing:

1. **Backends** (``also_needs`` first, then the serving one): installed →
   skipped; being installed by someone else → wait for it; else
   ``BackendInstaller.install`` with the row's flavor (``auto`` lets the
   installer choose; a CPU-only node then builds the CPU version).
2. **Download**: the model already registered → skipped; a download of the
   same file for the same backend queued or running → follow it; else a new
   job in the download queue (``DownloadManager.enqueue``): from Hugging
   Face (resumes a failed job's partial files) or an Ollama library tag,
   which oCabra pulls itself into the Ollama store (blobs already complete
   are skipped) and registers for llama.cpp (v0.164). The job registers the
   model when it ends.
3. **Registration**: the job registers the model and runs the automatic
   configuration (``auto_setup.auto_configure`` for llama.cpp; RustingStrata
   sizes its budget at load time). This step checks the model is there and
   collects the job's warnings. The model is left unloaded, ready to load.

Runs live in memory (one per recommendation). After an api restart the list
is empty, and a new click finds the finished steps again from the facts.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import structlog

from ocabra.core.model_recommendations import needed_backends, row_model_id
from ocabra.schemas.recommendations import (
    DownloadProgressOut,
    InstallRunOut,
    InstallStepOut,
    TableBackend,
    TableRow,
)

logger = structlog.get_logger(__name__)

POLL_S = 1.0
_ACTIVE_JOB = {"queued", "downloading"}


class RecommendationInstaller:
    """Runs and remembers the install chains started from «Get models»."""

    def __init__(
        self,
        app_state: Any,
        backend_installer: Any,
        download_manager: Any,
        *,
        poll_s: float = POLL_S,
    ) -> None:
        self._app_state = app_state
        self._installer = backend_installer
        self._downloads = download_manager
        self._poll_s = poll_s
        self._runs: dict[str, InstallRunOut] = {}
        self._tasks: dict[str, asyncio.Task] = {}

    # ── public ───────────────────────────────────────────────────────────

    def list_runs(self) -> list[InstallRunOut]:
        return sorted(self._runs.values(), key=lambda r: r.started_at, reverse=True)

    def get_run(self, recommendation_id: str) -> InstallRunOut | None:
        return self._runs.get(recommendation_id)

    def start(self, row: TableRow) -> InstallRunOut:
        """Start (or, while one is running, return) the chain for ``row``."""
        task = self._tasks.get(row.id)
        if task is not None and not task.done():
            return self._runs[row.id]
        steps = [
            InstallStepOut(
                key=f"backend:{need.type}",
                label=_backend_label(need),
            )
            for need in needed_backends(row)
        ]
        steps += [
            InstallStepOut(key="download", label=f"Descargar {_download_name(row)}"),
            InstallStepOut(key="register", label="Dar de alta con la configuración automática"),
        ]
        run = InstallRunOut(
            recommendation_id=row.id,
            model_id=row_model_id(row),
            model_key=row.model.model_key,
            status="running",
            steps=steps,
            started_at=datetime.now(UTC),
        )
        self._runs[row.id] = run
        self._tasks[row.id] = asyncio.create_task(
            self._run(row, run), name=f"recommendation-install-{row.id}"
        )
        return run

    async def wait(self, recommendation_id: str) -> InstallRunOut | None:
        """Wait for a run to end (tests and callers that want the result)."""
        task = self._tasks.get(recommendation_id)
        if task is not None:
            await asyncio.shield(task)
        return self._runs.get(recommendation_id)

    # ── the chain ────────────────────────────────────────────────────────

    async def _run(self, row: TableRow, run: InstallRunOut) -> None:
        step = None
        try:
            for need in needed_backends(row):
                step = _step(run, f"backend:{need.type}")
                await self._backend_step(need, step)
            step = _step(run, "download")
            job = await self._download_step(row, run, step)
            step = _step(run, "register")
            await self._register_step(row, run, step, job)
            run.status = "done"
        except _StepFailed as exc:
            run.status = "failed"
            run.error = str(exc)
            if step is not None:
                step.status = "failed"
                step.error = str(exc)
        except Exception as exc:  # noqa: BLE001 — the panel must see it, not the log only
            logger.warning("recommendation_install_failed", id=row.id, exc_info=True)
            run.status = "failed"
            run.error = f"{type(exc).__name__}: {exc}"
            if step is not None:
                step.status = "failed"
                step.error = run.error
        finally:
            run.finished_at = datetime.now(UTC)
            logger.info(
                "recommendation_install_finished",
                id=row.id,
                status=run.status,
                error=run.error,
            )

    async def _backend_step(self, need: TableBackend, step: InstallStepOut) -> None:
        from ocabra.core.backend_installer import (
            BackendAlreadyInstallingError,
            BackendInstallStatus,
        )

        if self._installer is None:
            raise _StepFailed(
                "El instalador de backends no está listo; reinténtalo en unos segundos."
            )
        try:
            state = self._installer.get_state(need.type)
        except KeyError as exc:
            raise _StepFailed(f"Backend «{need.type}» desconocido en este servidor.") from exc
        if state.install_status == BackendInstallStatus.INSTALLED:
            step.status = "skipped"
            step.detail = "Ya instalado"
            return
        step.status = "running"
        if state.install_status != BackendInstallStatus.INSTALLING:
            flavor = None if need.flavor in (None, "auto") else need.flavor
            try:
                async for update in self._installer.install(
                    need.type, method="auto", flavor=flavor
                ):
                    step.progress = update.install_progress
                    step.detail = update.install_detail
            except BackendAlreadyInstallingError:
                pass  # someone else started it in between: wait for that one below
            except (RuntimeError, ValueError, NotImplementedError) as exc:
                raise _StepFailed(f"No se pudo instalar {need.type}: {exc}") from exc
        # Another install (the Backends page, a previous click) may still run.
        state = self._installer.get_state(need.type)
        while state.install_status == BackendInstallStatus.INSTALLING:
            step.progress = state.install_progress
            step.detail = state.install_detail or "Instalándose desde otra petición"
            await asyncio.sleep(self._poll_s)
            state = self._installer.get_state(need.type)
        if state.install_status != BackendInstallStatus.INSTALLED:
            raise _StepFailed(
                f"No se pudo instalar {need.type}: {state.error or state.install_status}"
            )
        step.status = "done"
        step.progress = 100.0
        step.detail = "Instalado"

    async def _download_step(self, row: TableRow, run: InstallRunOut, step: InstallStepOut) -> Any:
        mm = getattr(self._app_state, "model_manager", None)
        if mm is not None and await mm.get_state(run.model_id) is not None:
            step.status = "skipped"
            step.detail = "Ya descargado y dado de alta"
            return None
        step.status = "running"
        job = await self._active_job(row)
        if job is None:
            job = await self._downloads.enqueue(
                source=row.model.source,
                model_ref=row.model.repo,
                artifact=row.model.artifact,
                companion_files=list(row.model.companion_files) or None,
                register_config={
                    "default_backend": row.backend.type,
                    "model_key": row.model.model_key,
                    "display_name": row.title,
                    "load_policy": "on_demand",
                    "recommendation_id": row.id,
                },
            )
        else:
            step.detail = "Siguiendo una descarga que ya estaba en marcha"
        while True:
            run.download = _progress(job)
            step.progress = float(job.progress_pct or 0.0)
            if job.status == "completed":
                break
            if job.status in {"failed", "cancelled"}:
                what = "cancelada" if job.status == "cancelled" else "fallida"
                raise _StepFailed(
                    f"Descarga {what}: {job.error or 'sin detalle'}. «Reintentar» la retoma "
                    "desde lo ya descargado."
                )
            await asyncio.sleep(self._poll_s)
            job = await self._downloads.get_job(job.job_id) or job
        step.status = "done"
        step.progress = 100.0
        step.detail = "Descargado"
        return job

    async def _register_step(
        self, row: TableRow, run: InstallRunOut, step: InstallStepOut, job: Any
    ) -> None:
        step.status = "running"
        warnings = list(getattr(job, "setup_warnings", None) or [])
        mm = getattr(self._app_state, "model_manager", None)
        state = await mm.get_state(run.model_id) if mm is not None else None
        if state is None:
            raise _StepFailed(
                "La descarga terminó pero el modelo no quedó dado de alta"
                + (f": {' '.join(warnings)}" if warnings else ".")
            )
        run.warnings = warnings
        step.status = "done" if job is not None else "skipped"
        step.detail = "Listo para cargar" if job is not None else "Ya estaba dado de alta"

    async def _active_job(self, row: TableRow) -> Any:
        """A queued or running download of this file for this backend, if any."""
        for job in await self._downloads.list_jobs():
            if job.status not in _ACTIVE_JOB:
                continue
            if job.model_ref != row.model.repo or job.artifact != row.model.artifact:
                continue
            config = job.register_config or {}
            backend = config.get("default_backend") or config.get("defaultBackend")
            if backend in (None, row.backend.type):
                return job
        return None


class _StepFailed(Exception):
    """A step failed with a message for the panel."""


def _step(run: InstallRunOut, key: str) -> InstallStepOut:
    return next(s for s in run.steps if s.key == key)


def _download_name(row: TableRow) -> str:
    if row.model.source == "ollama":
        return f"{row.model.repo} de la biblioteca de Ollama"
    return str(row.model.artifact)


def _backend_label(need: TableBackend) -> str:
    flavor = f" ({need.flavor})" if need.flavor and need.flavor != "auto" else ""
    return f"Instalar el backend {need.type}{flavor}"


def _progress(job: Any) -> DownloadProgressOut:
    return DownloadProgressOut(
        job_id=job.job_id,
        status=job.status,
        progress_pct=float(job.progress_pct or 0.0),
        speed_mb_s=job.speed_mb_s,
        eta_seconds=job.eta_seconds,
        error=job.error,
    )
