"""``/ocabra/jobs`` — trabajos del Playground con historial (música, 3D, escalado).

El cuerpo de ``POST /ocabra/jobs/{kind}`` es exactamente el que se mandaría al
endpoint de ese tipo (JSON para la música, multipart para el resto): el trabajo
lo reenvía tal cual. Ver ``ocabra.core.media_jobs``.
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from sqlalchemy import select

from ocabra.api._deps_auth import UserContext, require_role
from ocabra.config import settings
from ocabra.core.media_jobs import KIND_PATHS
from ocabra.core.privacy import require_storage_allowed
from ocabra.database import AsyncSessionLocal
from ocabra.db.media_jobs import MediaJob

router = APIRouter(tags=["jobs"])


def _manager(request: Request):
    manager = getattr(request.app.state, "media_job_manager", None)
    if manager is None:
        raise HTTPException(status_code=503, detail="Media jobs are not available", headers={"Retry-After": "10"})
    return manager


async def _own(job_id: str, user: UserContext) -> MediaJob:
    try:
        uid = uuid.UUID(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc
    async with AsyncSessionLocal() as session:
        job = await session.get(MediaJob, uid)
    owner = str(job.user_id) if job is not None and job.user_id else None
    if job is None or owner != user.user_id:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.post(
    "/jobs/{kind}",
    status_code=202,
    summary="Queue a long generation (music, 3D, upscale) and keep its result",
    dependencies=[Depends(require_storage_allowed)],
    responses={
        403: {"description": "Zero-data node: nothing is stored, call the endpoint directly"},
        404: {"description": "Unknown kind"},
        413: {"description": "Body too large"},
    },
)
async def create_job(
    kind: str,
    request: Request,
    model: Annotated[str | None, Query(description="Model id, for the history")] = None,
    label: Annotated[str | None, Query(description="Short text for the history (not the prompt)")] = None,
    user: UserContext = Depends(require_role("user")),
) -> dict:
    """Queue a generation that keeps running if the browser goes away.

    ``kind``: ``music`` (body as ``POST /v1/audio/generate``), ``3d``
    (``POST /ocabra/3d/generate``), ``upscale_image`` (``POST
    /v1/images/upscale``) or ``upscale_video`` (``POST /ocabra/video/upscale``).
    The body and its ``Content-Type`` are forwarded unchanged to that endpoint,
    run as the caller. Only the status and a few response headers go to the
    database; the input lives in memory until it runs. The result is kept for
    ``MEDIA_JOB_RETENTION_HOURS`` (24 h).

    Returns the job (``id``, ``status`` queued, ``queuePosition``).
    """
    if kind not in KIND_PATHS:
        raise HTTPException(status_code=404, detail=f"Unknown job kind '{kind}'")
    limit = max(1, int(settings.video_upscale_max_upload_mb)) * 1024 * 1024
    declared = int(request.headers.get("content-length") or 0)
    if declared > limit:
        raise HTTPException(status_code=413, detail="Body too large")
    body = await request.body()
    if len(body) > limit:
        raise HTTPException(status_code=413, detail="Body too large")
    manager = _manager(request)
    job = await manager.create(
        kind=kind, model=model, label=label, user_id=user.user_id, body=body, headers=dict(request.headers)
    )
    return job.to_dict(manager.queue_position(job))


@router.get("/jobs", summary="List my Playground jobs")
async def list_jobs(
    request: Request,
    kind: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    user: UserContext = Depends(require_role("user")),
) -> dict:
    """The caller's jobs, newest first (``kind`` filters by type).

    Returns ``{"jobs": [...]}`` with status, queue position, result size and
    the response headers worth showing (``meta``).
    """
    manager = getattr(request.app.state, "media_job_manager", None)
    if not user.user_id:
        return {"jobs": []}
    query = select(MediaJob).where(MediaJob.user_id == uuid.UUID(user.user_id))
    if kind:
        query = query.where(MediaJob.kind == kind)
    async with AsyncSessionLocal() as session:
        rows = (await session.execute(query.order_by(MediaJob.created_at.desc()).limit(limit))).scalars().all()
    return {"jobs": [r.to_dict(manager.queue_position(r) if manager else None) for r in rows]}


@router.get("/jobs/{job_id}", summary="Get one Playground job")
async def get_job(job_id: str, request: Request, user: UserContext = Depends(require_role("user"))) -> dict:
    """One of the caller's jobs (404 if it is someone else's)."""
    job = await _own(job_id, user)
    manager = getattr(request.app.state, "media_job_manager", None)
    return job.to_dict(manager.queue_position(job) if manager else None)


@router.get("/jobs/{job_id}/content", summary="Download a Playground job's result")
async def job_content(job_id: str, user: UserContext = Depends(require_role("user"))) -> FileResponse:
    """The result file with its original ``Content-Type`` (404 until it is done or after it expires)."""
    job = await _own(job_id, user)
    if job.status != "completed" or not job.storage_path or not await asyncio.to_thread(Path(job.storage_path).exists):
        raise HTTPException(status_code=404, detail="No result for this job")
    return FileResponse(job.storage_path, media_type=job.mime or "application/octet-stream")


@router.delete("/jobs/{job_id}", status_code=204, summary="Cancel or delete a Playground job")
async def delete_job(job_id: str, request: Request, user: UserContext = Depends(require_role("user"))) -> None:
    """Cancels it if queued or running, deletes the row and the result."""
    job = await _own(job_id, user)
    await _manager(request).delete(job)
