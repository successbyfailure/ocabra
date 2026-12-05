"""Cola de trabajos del Playground con resultado guardado (``/ocabra/jobs``).

La música, el 3D y el escalado tardan minutos. Antes el navegador esperaba
la respuesta: recargar la página o cerrarla perdía el resultado aunque el
servidor terminara el trabajo. Ahora se encolan aquí, como los vídeos:

* El trabajo llama al endpoint de siempre (``/v1/audio/generate``,
  ``/ocabra/3d/generate``…) dentro del mismo proceso, como el usuario que lo
  pidió (token interno, igual que Batches). Permisos, routers, federación y
  estadísticas son los de ese endpoint; aquí no se duplica nada.
* La entrada (prompt, imagen, vídeo) vive solo en memoria mientras el trabajo
  espera o corre; la base de datos guarda el estado y unas cabeceras de la
  respuesta. Si el api se reinicia, lo pendiente se marca como fallido.
* El resultado va a ``<openai_files_dir>/media_jobs`` y se borra a las
  ``media_job_retention_hours`` (24 h por defecto).
* Un trabajo a la vez por tipo: dos músicas o dos 3D a la vez solo se
  pisarían la GPU.
* En modo ``zero_data`` no hay trabajos (guardan resultados): el endpoint
  contesta 403 y el Playground llama al endpoint directamente.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import structlog
from sqlalchemy import select, update

from ocabra.config import settings
from ocabra.db.media_jobs import MediaJob

logger = structlog.get_logger(__name__)

#: Tipo de trabajo → endpoint que lo hace.
KIND_PATHS: dict[str, str] = {
    "music": "/v1/audio/generate",
    "3d": "/ocabra/3d/generate",
    "upscale_image": "/v1/images/upscale",
    "upscale_video": "/ocabra/video/upscale",
}
_CLEANUP_INTERVAL_S = 600.0
_FORWARDED_HEADERS = ("content-type", "x-ocabra-node", "authorization", "cookie")


def media_jobs_dir() -> Path:
    return Path(settings.openai_files_dir) / "media_jobs"


@dataclass
class PendingMedia:
    job_id: uuid.UUID
    kind: str
    body: bytes
    headers: dict[str, str]
    user_id: str | None
    submitted_at: float = field(default_factory=time.monotonic)


class MediaJobManager:
    def __init__(self, app: Any, session_factory: Any) -> None:
        self._app = app
        self._session_factory = session_factory
        self._queues: dict[str, asyncio.Queue[PendingMedia]] = {k: asyncio.Queue() for k in KIND_PATHS}
        self._current: dict[str, tuple[uuid.UUID, asyncio.Task] | None] = {k: None for k in KIND_PATHS}
        self._cancelled: set[uuid.UUID] = set()
        self._tasks: list[asyncio.Task] = []

    # ── Ciclo de vida ───────────────────────────────────────────────────
    async def start(self) -> None:
        try:
            media_jobs_dir().mkdir(parents=True, exist_ok=True)
            await self._fail_orphans()
        except Exception as exc:  # noqa: BLE001 - nunca impide arrancar el api
            logger.warning("media_jobs_start_failed", error=str(exc))
        self._tasks = [asyncio.create_task(self._runner(kind), name=f"media_jobs_{kind}") for kind in KIND_PATHS]
        self._tasks.append(asyncio.create_task(self._cleanup_loop(), name="media_jobs_cleanup"))

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._tasks = []

    async def _fail_orphans(self) -> None:
        async with self._session_factory() as session:
            await session.execute(
                update(MediaJob)
                .where(MediaJob.status.in_(("queued", "in_progress")))
                .values(
                    status="failed",
                    completed_at=datetime.now(UTC),
                    error="El servidor se reinició antes de terminar: vuelve a lanzarlo.",
                )
            )
            await session.commit()

    # ── API ─────────────────────────────────────────────────────────────
    async def create(
        self, *, kind: str, model: str | None, label: str | None, user_id: str | None, body: bytes, headers: dict[str, str]
    ) -> MediaJob:
        job = MediaJob(
            id=uuid.uuid4(),
            user_id=uuid.UUID(user_id) if user_id else None,
            kind=kind,
            model=model,
            label=(label or "")[:300] or None,
            status="queued",
        )
        async with self._session_factory() as session:
            session.add(job)
            await session.commit()
            await session.refresh(job)
        kept = {k: v for k, v in headers.items() if k.lower() in _FORWARDED_HEADERS}
        await self._queues[kind].put(PendingMedia(job.id, kind, body, kept, user_id))
        return job

    def queue_position(self, job: MediaJob) -> int | None:
        current = self._current.get(job.kind)
        if current and current[0] == job.id:
            return 0
        queue = self._queues.get(job.kind)
        for index, pending in enumerate(list(queue._queue) if queue else []):  # noqa: SLF001
            if pending.job_id == job.id:
                return index + 1
        return None

    async def cancel(self, job_id: uuid.UUID, kind: str) -> None:
        """Corta un trabajo en curso o lo saca de la cola."""
        self._cancelled.add(job_id)
        current = self._current.get(kind)
        if current and current[0] == job_id:
            current[1].cancel()

    async def delete(self, job: MediaJob) -> None:
        if job.status in ("queued", "in_progress"):
            await self.cancel(job.id, job.kind)
        if job.storage_path:
            with contextlib.suppress(OSError):
                await asyncio.to_thread(Path(job.storage_path).unlink)
        async with self._session_factory() as session:
            row = await session.get(MediaJob, job.id)
            if row is not None:
                await session.delete(row)
                await session.commit()

    # ── Ejecución ───────────────────────────────────────────────────────
    async def _set(self, job_id: uuid.UUID, **values: Any) -> None:
        async with self._session_factory() as session:
            await session.execute(update(MediaJob).where(MediaJob.id == job_id).values(**values))
            await session.commit()

    async def _runner(self, kind: str) -> None:
        queue = self._queues[kind]
        while True:
            pending = await queue.get()
            if pending.job_id in self._cancelled:
                self._cancelled.discard(pending.job_id)
                await self._set(pending.job_id, status="cancelled", completed_at=datetime.now(UTC))
                continue
            task = asyncio.create_task(self._run(pending))
            self._current[kind] = (pending.job_id, task)
            try:
                await task
            except asyncio.CancelledError:
                if not task.cancelled():
                    raise
                await self._set(pending.job_id, status="cancelled", completed_at=datetime.now(UTC))
            except Exception as exc:  # noqa: BLE001 - un trabajo no tumba la cola
                logger.warning("media_job_crashed", job_id=str(pending.job_id), error=str(exc))
                await self._set(pending.job_id, status="failed", completed_at=datetime.now(UTC), error=str(exc)[:500])
            finally:
                self._current[kind] = None
                self._cancelled.discard(pending.job_id)

    def _headers(self, pending: PendingMedia) -> dict[str, str]:
        from ocabra.api._deps_auth import INTERNAL_TOKEN, INTERNAL_TOKEN_HEADER

        headers = {k: v for k, v in pending.headers.items() if k.lower() in ("content-type", "x-ocabra-node")}
        if pending.user_id:
            # Como el usuario que lo pidió, sin guardar sus credenciales.
            headers[INTERNAL_TOKEN_HEADER] = INTERNAL_TOKEN
            headers["X-Internal-User-Id"] = pending.user_id
            headers["X-Internal-Request-Origin"] = "playground_job"
        else:
            # Sin usuario (autenticación desactivada o clave sin dueño): lo
            # que mandó el cliente, solo en memoria.
            headers.update({k: v for k, v in pending.headers.items() if k.lower() in ("authorization", "cookie")})
        return headers

    async def _run(self, pending: PendingMedia) -> None:
        started = time.monotonic()
        await self._set(pending.job_id, status="in_progress", started_at=datetime.now(UTC))
        path = media_jobs_dir() / pending.job_id.hex
        transport = httpx.ASGITransport(app=self._app)
        async with httpx.AsyncClient(transport=transport, base_url="http://ocabra.internal", timeout=None) as client:
            async with client.stream("POST", KIND_PATHS[pending.kind], content=pending.body, headers=self._headers(pending)) as response:
                if response.status_code >= 400:
                    raw = await response.aread()
                    await self._set(
                        pending.job_id,
                        status="failed",
                        completed_at=datetime.now(UTC),
                        error=_error_text(raw, response.status_code),
                        meta={"status": response.status_code},
                    )
                    return
                size = 0
                with path.open("wb") as out:
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        await asyncio.to_thread(out.write, chunk)
                meta = {k.lower(): v for k, v in response.headers.items() if k.lower().startswith("x-ocabra-")}
                meta["elapsed_s"] = round(time.monotonic() - started, 1)
                now = datetime.now(UTC)
                await self._set(
                    pending.job_id,
                    status="completed",
                    completed_at=now,
                    expires_at=now + timedelta(hours=max(1, int(settings.media_job_retention_hours))),
                    mime=response.headers.get("content-type", "application/octet-stream").split(";")[0],
                    storage_path=str(path),
                    bytes=size,
                    meta=meta,
                )
        logger.info("media_job_completed", job_id=str(pending.job_id), kind=pending.kind)

    async def _cleanup_loop(self) -> None:
        while True:
            try:
                await self.purge_expired()
            except Exception as exc:  # noqa: BLE001
                logger.warning("media_jobs_cleanup_failed", error=str(exc))
            await asyncio.sleep(_CLEANUP_INTERVAL_S)

    async def purge_expired(self) -> int:
        now = datetime.now(UTC)
        async with self._session_factory() as session:
            rows = (
                await session.execute(select(MediaJob).where(MediaJob.expires_at.is_not(None), MediaJob.expires_at < now))
            ).scalars().all()
            for row in rows:
                if row.storage_path:
                    with contextlib.suppress(OSError):
                        await asyncio.to_thread(Path(row.storage_path).unlink)
                await session.delete(row)
            await session.commit()
        return len(rows)


def _error_text(raw: bytes, status: int) -> str:
    import json

    try:
        body = json.loads(raw)
    except ValueError:
        return f"HTTP {status}: {raw[:300].decode(errors='replace')}"
    detail = body.get("error", {}).get("message") if isinstance(body.get("error"), dict) else None
    detail = detail or body.get("detail")
    if isinstance(detail, dict):
        detail = detail.get("error", {}).get("message") or str(detail)
    return f"HTTP {status}: {detail or raw[:300].decode(errors='replace')}"[:500]
