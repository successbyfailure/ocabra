"""Vídeos generados en otro nodo de la federación (``/v1/videos``).

El hub guarda su propia fila con el peer y el id remoto. ``sync_remote`` la
pone al día preguntando al nodo y, cuando acaba, se trae el MP4 a su disco: el
pod es desechable y el cliente sigue usando el id del hub. Lo llaman las
consultas del cliente y, para que el vídeo llegue aunque nadie pregunte (y
antes de que el pod se apague), el bucle de ``VideoJobManager`` cada pocos
segundos.

Al terminar se anota la petición en las estadísticas, como hace el trabajo
local al acabar: la respuesta del POST sale en cuanto el nodo acepta el
vídeo, y por eso un vídeo federado no aparecía en el historial.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import structlog

from ocabra.config import settings
from ocabra.db.videos import VideoJob

logger = structlog.get_logger(__name__)

FINAL = ("completed", "failed")
_locks: dict[uuid.UUID, asyncio.Lock] = {}


@dataclass
class _Pending:
    """La petición original, para anotarla en las estadísticas al acabar.

    Solo en memoria, como ``PendingVideo`` del camino local: si el api se
    reinicia, el vídeo sigue llegando pero esa petición ya no se anota.
    """

    request: Any
    model: str
    submitted_wall: datetime
    submitted_at: float
    work: dict[str, Any]


_pending: dict[uuid.UUID, _Pending] = {}


def track(job_id: uuid.UUID, request: Any, model: str, params: dict[str, Any]) -> None:
    """Remember the request that created a federated video (see ``_record``)."""
    _pending[job_id] = _Pending(
        request=request,
        model=model,
        submitted_wall=datetime.now(UTC),
        submitted_at=time.monotonic(),
        work={
            "output_w": params["width"],
            "output_h": params["height"],
            "seconds": params["seconds"],
            "mode": params.get("mode", "t2v"),
            "input_frames": params["seconds"] * params.get("fps", 24) + 1,
        },
    )


async def _record(job: VideoJob) -> None:
    pending = _pending.pop(job.id, None)
    if pending is None or pending.request is None:
        return
    from ocabra.stats.collector import record_direct_request

    failed = job.status != "completed"
    error = (job.error or {}).get("message") if failed else None
    work = dict(pending.work)
    if not failed and job.bytes:
        work["output_bytes"] = int(job.bytes)
    try:
        await record_direct_request(
            pending.request,
            model_id=pending.model,
            started_at=pending.submitted_wall,
            duration_ms=(time.monotonic() - pending.submitted_at) * 1000,
            endpoint_path="/v1/videos",
            request_kind="video_generation",
            status_code=500 if failed else 200,
            error_message=error,
            work_size_meta=work,
        )
    except Exception:  # noqa: BLE001 — las estadísticas no pueden romper el vídeo
        logger.warning("video_federation_stat_failed", job_id=str(job.id), exc_info=True)


async def _save(session_factory: Callable[[], Any], job: VideoJob, **values: Any) -> None:
    async with session_factory() as session:
        row = await session.get(VideoJob, job.id)
        if row is None:
            return
        for key, value in values.items():
            setattr(row, key, value)
            setattr(job, key, value)
        await session.commit()


async def sync_remote(
    federation_manager: Any,
    job: VideoJob,
    *,
    session_factory: Callable[[], Any],
    videos_dir: Callable[[], Path],
) -> dict[str, Any]:
    """Bring a federated job up to date; returns extra fields for the reply.

    When the peer reports it ``completed``, the MP4 is copied here before the
    job says so, so the content is served from this node from then on.
    """
    if not job.remote_peer_id or job.status in FINAL:
        return {}
    lock = _locks.setdefault(job.id, asyncio.Lock())
    async with lock:
        async with session_factory() as session:
            fresh = await session.get(VideoJob, job.id)
        if fresh is None or fresh.status in FINAL:
            if fresh is not None:
                for key in (
                    "status", "progress", "storage_path", "bytes", "error", "seed",
                    "completed_at", "expires_at", "started_at",
                ):  # fmt: skip
                    setattr(job, key, getattr(fresh, key))
            return {}
        peer = None
        if federation_manager is not None:
            peer = next(
                (p for p in federation_manager.get_all_peers() if p.peer_id == job.remote_peer_id),
                None,
            )
        if peer is None:
            await _save(
                session_factory,
                job,
                status="failed",
                completed_at=datetime.now(UTC),
                error={
                    "code": "node_gone",
                    "message": "The node generating this video left the federation.",
                },
            )
            await _finish(job)
            return {}
        if not getattr(peer, "online", False):
            return {}  # sin conexión ahora: se vuelve a mirar en la siguiente vuelta
        try:
            resp = await federation_manager.proxy_get(peer, f"/v1/videos/{job.remote_video_id}")
        except Exception as exc:  # noqa: BLE001
            logger.warning("video_federation_poll_failed", job_id=str(job.id), error=str(exc))
            return {}
        if resp.status_code == 404:
            await _save(
                session_factory,
                job,
                status="failed",
                completed_at=datetime.now(UTC),
                error={"code": "node_lost_video", "message": "The node lost this video."},
            )
            await _finish(job)
            return {}
        if resp.status_code >= 400:
            return {}
        remote = resp.json()
        status = str(remote.get("status") or job.status)
        values: dict[str, Any] = {"progress": int(remote.get("progress") or 0)}
        if remote.get("seed") is not None:
            values["seed"] = int(remote["seed"])
        if status == "failed":
            values.update(
                status="failed",
                completed_at=datetime.now(UTC),
                error=remote.get("error") or {"code": "node_failed", "message": "Failed."},
            )
        elif status == "completed":
            try:
                content = await federation_manager.proxy_get(
                    peer, f"/v1/videos/{job.remote_video_id}/content", timeout=300.0
                )
            except Exception as exc:  # noqa: BLE001 — se reintenta en la siguiente vuelta
                logger.warning("video_federation_fetch_failed", job_id=str(job.id), error=str(exc))
                content = None
            if content is None or content.status_code != 200:
                values["progress"] = 99
            else:
                path = videos_dir() / f"{job.id.hex}.mp4"
                await asyncio.to_thread(path.parent.mkdir, parents=True, exist_ok=True)
                await asyncio.to_thread(path.write_bytes, content.content)
                now = datetime.now(UTC)
                values.update(
                    status="completed",
                    progress=100,
                    completed_at=now,
                    expires_at=now + timedelta(hours=max(1, int(settings.video_retention_hours))),
                    storage_path=str(path),
                    bytes=len(content.content),
                )
                logger.info(
                    "video_federation_fetched", job_id=str(job.id), bytes=len(content.content)
                )
        else:
            values["status"] = status
        await _save(session_factory, job, **values)
        if job.status in FINAL:
            await _finish(job)
            return {}
        if remote.get("queue_position") is not None:
            return {"queue_position": remote["queue_position"]}
        return {}


async def _finish(job: VideoJob) -> None:
    _locks.pop(job.id, None)
    await _record(job)
