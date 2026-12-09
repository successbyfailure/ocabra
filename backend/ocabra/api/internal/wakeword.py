"""Palabras de activación (microWakeWord → ESPHome): recursos, muestras y trabajos.

Ver ``docs/tasks/wakeword-training-plan.md``. Todo bajo
``/ocabra/training/wakeword/*`` requiere ``model_manager``. Aparte,
``public_router`` sirve el resultado a ESPHome sin auth en
``/wakewords/{id}/{token}/{slug}.json|.tflite`` (ESPHome no manda cabeceras;
el token de la ruta, que solo da la api, la hace no adivinable).
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from ocabra.api._deps_auth import UserContext, require_role
from ocabra.database import AsyncSessionLocal
from ocabra.db.wakeword import WakewordJob, WakewordSampleSet

router = APIRouter(tags=["wakeword"])
public_router = APIRouter(tags=["wakeword"])

_LANGUAGE = Annotated[
    str, Field(min_length=2, max_length=16, pattern=r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})?$")
]
_UPLOAD_CHUNK = 1 << 20


def _manager(request: Request):
    manager = getattr(request.app.state, "wakeword_manager", None)
    if manager is None:
        raise HTTPException(
            503, "Palabras de activación no disponibles", headers={"Retry-After": "5"}
        )
    return manager


def _err(exc: Exception) -> HTTPException:
    from ocabra.core.wakeword_manager import WakewordError

    if isinstance(exc, WakewordError):
        return HTTPException(exc.status, str(exc))
    raise exc


def _iso(value: Any) -> str | None:
    return value.isoformat() if value else None


def public_base(request: Request) -> str:
    """Base de las URL públicas para ESPHome: ``WAKEWORD_PUBLIC_BASE_URL``, si
    no la ``PUBLIC_URL`` del servidor y, en último caso, la que usó quien
    pregunta (07/12: sin esto salía ``http://localhost:8484/…``, inservible
    para un dispositivo)."""
    from ocabra.config import settings

    configured = (
        (settings.wakeword_public_base_url or settings.public_url or "").strip().rstrip("/")
    )
    if configured:
        return configured
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = request.headers.get("x-forwarded-host") or request.headers.get("host")
    if host:
        return f"{proto.split(',')[0].strip()}://{host.split(',')[0].strip()}"
    return str(request.base_url).rstrip("/")


def _set_dict(row: WakewordSampleSet) -> dict[str, Any]:
    return {
        "id": str(row.id),
        "name": row.name,
        "kind": row.kind,
        "language": row.language,
        "phrase": row.phrase,
        "sample_count": row.sample_count,
        "total_seconds": row.total_seconds,
        "speakers": row.speakers or [],
        "created_at": _iso(row.created_at),
        "updated_at": _iso(row.updated_at),
    }


def job_dict(row: WakewordJob, base: str | None, *, full: bool = True) -> dict[str, Any]:
    """Un trabajo para la UI; ``full=False`` quita la curva ROC del informe."""
    report = row.report
    if report is not None and not full:
        report = {k: v for k, v in report.items() if k != "roc"}
    if report is not None and "target_faph" not in report and "target_faph" in (row.config or {}):
        report = {**report, "target_faph": row.config["target_faph"]}
    slug = (row.artifacts or {}).get("slug")
    public_path = (
        f"/wakewords/{row.id}/{row.public_token}/{slug}.json"
        if row.status == "completed" and slug and row.public_token
        else None
    )
    public_url = f"{base}{public_path}" if (public_path and base) else public_path
    from ocabra.core.wakeword_manager import TRAINER_VERSION, esphome_yaml, trainer_updates

    return {
        "id": str(row.id),
        "name": row.name,
        "wake_word": row.wake_word,
        "language": row.language,
        "config": row.config,
        "gpu": row.gpu,
        "parent_id": str(row.parent_id) if row.parent_id else None,
        "status": row.status,
        "phase": row.phase,
        "progress": row.progress,
        "curve": row.curve,
        "report": report,
        "artifacts": row.artifacts,
        "slug": slug,
        "public_token": row.public_token if public_path else None,
        "public_url": public_url,
        "esphome_yaml": esphome_yaml(public_url) if public_url else None,
        "error": row.error,
        "trainer_version": int((row.config or {}).get("_trainer") or 1),
        "trainer_current": TRAINER_VERSION,
        # Lo que ha mejorado el entrenador desde este trabajo (aviso de reentrenar).
        "trainer_updates": trainer_updates(row.config),
        "created_at": _iso(row.created_at),
        "started_at": _iso(row.started_at),
        "finished_at": _iso(row.finished_at),
    }


# ── recursos y escucha previa ──


@router.get("/training/wakeword/resources", summary="Wake-word training resources")
async def resources(
    request: Request,
    language: str = Query("es", min_length=2, max_length=16),
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Catalogue of what a wake-word job can use, for one language.

    Parameters:
        language: Language code (``es``…).

    Returns:
        ``{piper: {voices, installed}, libritts, corpora, negatives, clone_engines}``.
        Known-broken Piper voices are left out. ``cached`` is ``true``/``false``
        when the api can see the resource cache, ``null`` when it cannot.
        ``clone_engines`` are the installed Qwen3-TTS Base / Chatterbox
        multilingual profiles (``model_id`` is the oCabra profile id).
    """
    return await _manager(request).resources(language.split("-")[0].lower())


class Reference(BaseModel):
    set_id: uuid.UUID
    name: Annotated[str, Field(min_length=5, max_length=130)]


class PreviewBody(BaseModel):
    phrase: Annotated[str, Field(min_length=1, max_length=120)]
    language: _LANGUAGE = "es"
    source: Literal["piper", "libritts", "clone", "engine"]
    voice: str | None = Field(default=None, max_length=200)
    engine: str | None = Field(default=None, max_length=200)
    corpus: str | None = Field(default=None, max_length=40)
    reference: Reference | None = None
    count: int = Field(default=4, ge=1, le=6)


def _caller_auth(request: Request) -> dict[str, str]:
    """Las credenciales de quien pide la escucha previa (su clave o su sesión):
    los clips se sintetizan con sus permisos, no con una identidad aparte."""
    headers = {}
    for name in ("authorization", "cookie"):
        value = request.headers.get(name)
        if value:
            headers[name] = value
    return headers


@router.post("/training/wakeword/preview", summary="Listen to the wake word before training")
async def preview(
    body: PreviewBody,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Synthesize up to 6 short clips of the phrase through oCabra's own TTS.

    Parameters:
        body: ``phrase``, ``language``, ``source`` (``piper`` uses an installed
            Piper profile, ``voice`` picks one; ``clone``/``engine`` uses the
            clone engine ``engine``, optionally cloning ``reference`` — a file
            of a sample set), ``count`` ≤ 6.

    Returns:
        ``{clips: [{label, audio_b64, mime}]}``; a clip that failed has
        ``error`` instead of audio. 409 when the source has nothing installed
        to synthesize with (LibriTTS only runs inside the trainer).
    """
    try:
        clips = await _manager(request).preview(
            phrase=body.phrase,
            language=body.language,
            source=body.source,
            voice=body.voice,
            engine=body.engine,
            reference=(
                {"set_id": str(body.reference.set_id), "name": body.reference.name}
                if body.reference
                else None
            ),
            count=body.count,
            auth_headers=_caller_auth(request),
        )
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return {"clips": clips}


# ── conjuntos de muestras ──


class SampleSetCreate(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=120)]
    kind: Literal["positive", "ambient", "near_miss"]
    language: _LANGUAGE | None = None
    phrase: str | None = Field(default=None, max_length=120)


@router.get("/training/wakeword/sample-sets", summary="List wake-word sample sets")
async def list_sample_sets(
    kind: Literal["positive", "ambient", "near_miss"] | None = None,
    _user: UserContext = Depends(require_role("model_manager")),
) -> list[dict[str, Any]]:
    """List the user's reusable recording sets.

    Parameters:
        kind: Only ``positive`` (they say the word) or ``ambient`` (house audio).

    Returns:
        ``[{id, name, kind, language, phrase, sample_count, total_seconds, speakers, created_at}]``.
    """
    from sqlalchemy import select

    query = select(WakewordSampleSet).order_by(WakewordSampleSet.created_at.desc())
    if kind:
        query = query.where(WakewordSampleSet.kind == kind)
    async with AsyncSessionLocal() as session:
        return [_set_dict(r) for r in (await session.execute(query)).scalars()]


@router.post("/training/wakeword/sample-sets", status_code=201, summary="Create a sample set")
async def create_sample_set(
    body: SampleSetCreate,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Create an empty sample set.

    Parameters:
        body: ``name``, ``kind`` (``positive``|``ambient``), ``language``, ``phrase``.

    Returns:
        The set.
    """
    try:
        row = await _manager(request).create_sample_set(body.model_dump(), user.user_id)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return _set_dict(row)


@router.get("/training/wakeword/sample-sets/{set_id}", summary="Get a sample set")
async def get_sample_set(
    set_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Return one sample set (counts and speakers).

    Returns:
        The set; 404 if it does not exist.
    """
    try:
        return _set_dict(await _manager(request).get_sample_set(set_id))
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


class RenameBody(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=120)]


@router.patch("/training/wakeword/sample-sets/{set_id}", summary="Rename a sample set")
async def rename_sample_set(
    set_id: uuid.UUID,
    body: RenameBody,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Rename a sample set.

    Parameters:
        body: ``name`` (1–120 characters; surrounding spaces are trimmed).

    Returns:
        The set; 400 if the name is empty after trimming, 404 if it does not exist.
    """
    try:
        return _set_dict(await _manager(request).rename_sample_set(set_id, body.name))
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


@router.delete(
    "/training/wakeword/sample-sets/{set_id}", status_code=204, summary="Delete a sample set"
)
async def delete_sample_set(
    set_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> None:
    """Delete a set and all its recordings (jobs keep their own copy).

    Returns:
        204; 409 while a running job uses it.
    """
    try:
        await _manager(request).delete_sample_set(set_id)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


async def _save_upload(
    upload: UploadFile, folder: Path, index: int, limit: int
) -> tuple[str, Path, int]:
    """Copia una subida a disco con tope de tamaño; devuelve (nombre, ruta, bytes)."""
    original = upload.filename or f"toma-{index}.wav"
    suffix = "." + original.rsplit(".", 1)[-1].lower() if "." in original else ""
    target = folder / f"{index:05d}{suffix[:8]}"
    written = 0
    with target.open("wb") as handle:
        while chunk := await upload.read(_UPLOAD_CHUNK):
            written += len(chunk)
            if written > limit:
                raise HTTPException(413, "La subida es demasiado grande")
            handle.write(chunk)
    return original, target, written


@router.post("/training/wakeword/sample-sets/{set_id}/files", summary="Upload recordings")
async def upload_files(
    set_id: uuid.UUID,
    request: Request,
    files: Annotated[list[UploadFile] | None, File()] = None,
    file: Annotated[list[UploadFile] | None, File()] = None,
    speaker: Annotated[str | None, Form(max_length=80)] = None,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Add recordings to a set: WAV/MP3/OGG/WEBM/M4A/FLAC files or a ZIP of them.

    Each file is converted to 16 kHz mono 16-bit WAV with a safe name. Positive
    sets reject takes longer than 30 s. The browser recorder sends its take
    the same way.

    Parameters:
        files: One or more files (multipart field ``files`` or ``file``, repeated).
        speaker: Optional name of who is speaking, applied to every file.

    Returns:
        ``{added: [{name, seconds, size, speaker, created_at}], rejected: [{name, reason}], set}``.
    """
    from ocabra.core.wakeword_manager import MAX_UPLOAD_BYTES, _mkdtemp

    manager = _manager(request)
    # El navegador repite el campo ``file`` por cada fichero: antes solo
    # entraba el primero (06/12, 12 subidos → 1 añadido).
    uploads = [*(files or []), *(file or [])]
    if not uploads:
        raise HTTPException(400, "No llegó ningún fichero")
    try:
        await manager.get_sample_set(set_id)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    import asyncio

    tmp = Path(await asyncio.to_thread(_mkdtemp, manager.root / "tmp"))
    try:
        saved: list[tuple[str, Path]] = []
        budget = MAX_UPLOAD_BYTES
        for i, upload in enumerate(uploads):
            original, path, size = await _save_upload(upload, tmp, i, budget)
            budget -= size
            saved.append((original, path))
        result = await manager.add_files(set_id, saved, speaker)
        result["set"] = _set_dict(await manager.get_sample_set(set_id))
        return result
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    finally:
        await asyncio.to_thread(shutil.rmtree, tmp, True)


@router.get("/training/wakeword/sample-sets/{set_id}/files", summary="List recordings")
async def list_files(
    set_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """List the recordings of a set.

    Returns:
        ``{files: [{name, seconds, size, speaker, created_at}]}``.
    """
    try:
        return {"files": await _manager(request).list_files(set_id)}
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


@router.get("/training/wakeword/sample-sets/{set_id}/files/{name}", summary="Listen to a recording")
async def get_file(
    set_id: uuid.UUID,
    name: str,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> FileResponse:
    """Return one recording (``audio/wav``).

    Parameters:
        name: File name as listed (``*.wav``, no paths).

    Returns:
        The WAV; 400 for an invalid name, 404 if missing.
    """
    try:
        path = await _manager(request).sample_file(set_id, name)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return FileResponse(path, media_type="audio/wav", filename=path.name)


@router.delete(
    "/training/wakeword/sample-sets/{set_id}/files/{name}",
    status_code=204,
    summary="Delete a recording",
)
async def delete_file(
    set_id: uuid.UUID,
    name: str,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> None:
    """Delete one recording from a set and update its counts.

    Returns:
        204; 400 for an invalid name, 404 if missing.
    """
    try:
        await _manager(request).delete_file(set_id, name)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


# ── trabajos ──


class JobCreate(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    wake_word: Annotated[str, Field(min_length=2, max_length=80)]
    language: _LANGUAGE
    config: dict[str, Any] = Field(default_factory=dict)
    gpu: int = Field(ge=0, lt=64)


class JobIterate(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    wake_word: str | None = Field(default=None, min_length=2, max_length=80)
    language: _LANGUAGE | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    gpu: int | None = Field(default=None, ge=0, lt=64)


@router.get("/training/wakeword/jobs", summary="List wake-word jobs")
async def list_jobs(
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> list[dict[str, Any]]:
    """List jobs, newest first (the report comes without its ROC curve).

    Returns:
        ``[job]`` — see ``GET jobs/{id}``.
    """
    from sqlalchemy import select

    base = public_base(request)
    async with AsyncSessionLocal() as session:
        rows = (
            await session.execute(select(WakewordJob).order_by(WakewordJob.created_at.desc()))
        ).scalars()
        return [job_dict(r, base, full=False) for r in rows]


@router.post("/training/wakeword/jobs", status_code=201, summary="Train a wake word")
async def create_job(
    body: JobCreate,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Queue a wake-word job (one runs at a time).

    Parameters:
        body: ``wake_word``, ``language``, ``gpu`` (local index), ``config``
            (phrases, sources, negatives, stt_filter, train, target_faph — see
            the plan) and an optional ``name``.

    Returns:
        The job, in status ``queued``.
    """
    try:
        row = await _manager(request).create_job(body.model_dump(), user.user_id, owner=user)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return job_dict(row, public_base(request))


@router.get("/training/wakeword/jobs/{job_id}", summary="Get a wake-word job")
async def get_job(
    job_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Return one job with progress, curve and full report (including ``roc``).

    Returns:
        ``{id, name, wake_word, language, config, gpu, parent_id, status, phase,
        progress, curve, report, artifacts, slug, public_token, public_url,
        esphome_yaml, error, created_at, started_at, finished_at}``.
    """
    try:
        row = await _manager(request).get_job(job_id)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return job_dict(row, public_base(request))


@router.patch("/training/wakeword/jobs/{job_id}", summary="Rename a wake-word job")
async def rename_job(
    job_id: uuid.UUID,
    body: RenameBody,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Rename a job (any status; the served files and public URL do not change).

    Parameters:
        body: ``name`` (1–120 characters; surrounding spaces are trimmed).

    Returns:
        The job; 400 if the name is empty after trimming, 404 if it does not exist.
    """
    try:
        row = await _manager(request).rename_job(job_id, body.name)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return job_dict(row, public_base(request))


@router.get(
    "/training/wakeword/jobs/{job_id}/samples/{folder}/{name}",
    summary="Listen to a job's training/evaluation clip",
)
async def job_sample(
    job_id: uuid.UUID,
    folder: Literal["seen", "holdout", "adversarial"],
    name: str,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> FileResponse:
    """Return one clip the job generated (``audio/wav``).

    The report lists the worst cases of the evaluation per source in
    ``report.by_source.<source>.examples`` as ``{file: "<folder>/<name>", score}``.

    Parameters:
        folder: ``seen`` (training), ``holdout`` (unseen voices) or
            ``adversarial`` (near misses).
        name: File name (``*.wav``, no paths).

    Returns:
        The WAV; 400 for an invalid name, 404 if the job or the file is missing.
    """
    try:
        path = await _manager(request).job_sample(job_id, folder, name)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return FileResponse(path, media_type="audio/wav", filename=path.name)


@router.post("/training/wakeword/jobs/{job_id}/cancel", summary="Cancel a wake-word job")
async def cancel_job(
    job_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Cancel a queued or running job (its container is stopped).

    Returns:
        The job, ``cancelled``; 409 if it already finished.
    """
    try:
        row = await _manager(request).cancel_job(job_id)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return job_dict(row, public_base(request))


@router.delete("/training/wakeword/jobs/{job_id}", status_code=204, summary="Delete a job")
async def delete_job(
    job_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> None:
    """Delete a finished job, its folder and its served files (the public URL stops working).

    Returns:
        204; 409 while it runs.
    """
    try:
        await _manager(request).delete_job(job_id)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


@router.get("/training/wakeword/jobs/{job_id}/log", summary="Wake-word job log")
async def job_log(
    job_id: uuid.UUID,
    request: Request,
    tail: int = Query(200, ge=1, le=5000),
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Return the last ``tail`` lines of the trainer's output.

    Returns:
        ``{lines: [...]}``.
    """
    return {"lines": _manager(request).job_log(job_id, tail)}


@router.post("/training/wakeword/jobs/{job_id}/iterate", status_code=201, summary="Improve a job")
async def iterate_job(
    job_id: uuid.UUID,
    body: JobIterate,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Queue a new job from another one with changes (``parent_id`` points back).

    Parameters:
        body: Optional ``name``, ``wake_word``, ``language``, ``gpu`` and
            ``config`` (deep-merged over the parent's).

    Returns:
        The new job, ``queued``.
    """
    try:
        row = await _manager(request).iterate_job(
            job_id, body.model_dump(exclude_none=True), user.user_id, owner=user
        )
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return job_dict(row, public_base(request))


@router.get(
    "/training/wakeword/jobs/{job_id}/download/{what}", summary="Download the trained model"
)
async def download(
    job_id: uuid.UUID,
    what: Literal["tflite", "json", "zip"],
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> Response:
    """Download the ``.tflite``, the ESPHome manifest ``.json`` or a ``.zip`` with both and the report.

    Returns:
        The file; 404 if the job did not finish well.
    """
    manager = _manager(request)
    try:
        row = await manager.get_job(job_id)
        if what == "zip":
            import asyncio

            data = await asyncio.to_thread(manager.artifacts_zip, row)
            slug = row.artifacts["slug"]
            return Response(
                data,
                media_type="application/zip",
                headers={"Content-Disposition": f'attachment; filename="{slug}.zip"'},
            )
        path = manager.artifact(row, what)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    media = "application/json" if what == "json" else "application/octet-stream"
    return FileResponse(path, media_type=media, filename=path.name)


# ── segunda tanda: casi palabras, estimación, umbral servido y prueba ──


class NearMissBody(BaseModel):
    phrase: Annotated[str, Field(min_length=1, max_length=120)]
    language: _LANGUAGE = "es"
    variants: list[Annotated[str, Field(max_length=120)]] = Field(
        default_factory=list, max_length=20
    )


@router.post("/training/wakeword/near-misses", summary="Suggest near-miss phrases")
async def near_misses(
    body: NearMissBody,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Ask one of oCabra's chat models for phrases that sound like the wake word.

    The request goes to ``/v1/chat/completions`` with the caller's own
    credentials (their key or session), so it counts and is authorized as
    theirs. The model is ``wakeword_suggest_model`` or, when empty, the first
    enabled chat router (``recomendado-*`` first) the caller can use.

    Parameters:
        body: ``phrase``, ``language`` and optional pronunciation ``variants``
            (they are filtered out of the answer, like the phrase itself).

    Returns:
        ``{suggestions: [str], model}`` — up to 12 phrases of 1–4 words, no
        duplicates. 503 when there is no chat model, 502/504 when it fails or
        does not answer in time.
    """
    try:
        return await _manager(request).near_misses(
            phrase=body.phrase,
            language=body.language,
            variants=body.variants,
            auth_headers=_caller_auth(request),
            owner=user,
        )
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


class EstimateBody(BaseModel):
    config: dict[str, Any] = Field(default_factory=dict)
    gpu: int | None = Field(default=None, ge=0, lt=64)
    language: _LANGUAGE = "es"


@router.post("/training/wakeword/estimate", summary="Estimate a wake-word job's duration")
async def estimate(
    body: EstimateBody,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Expected seconds per stage for a job config on a GPU.

    Uses the rates measured in previous jobs (``report.stage_seconds``; the
    training rate only from the same GPU) and falls back to defaults measured
    on 06–07/12. Stages that ``config.reuse_samples_from`` would skip count 0.

    Parameters:
        body: ``config`` (as in ``POST jobs``), ``gpu`` (local index),
            ``language``.

    Returns:
        ``{stages: [{stage, seconds, basis}], total_seconds, basis}`` with
        ``basis`` = ``measured`` | ``defaults`` | ``mixed``.
    """
    try:
        return await _manager(request).estimate(body.config, body.gpu, body.language)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


class CutoffBody(BaseModel):
    probability_cutoff: float = Field(ge=0.5, le=0.99)
    sliding_window_size: int | None = Field(default=None, ge=1, le=10)


@router.patch("/training/wakeword/jobs/{job_id}/cutoff", summary="Save the served threshold")
async def set_cutoff(
    job_id: uuid.UUID,
    body: CutoffBody,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Rewrite the ESPHome manifest with another threshold (and window).

    The public URL and the ``json``/``zip`` downloads serve it from then on;
    ESPHome picks it up on its next build. The job records it in
    ``report.served_cutoff`` with the FA/h and rejection rate the ROC curve
    expects at that threshold.

    Parameters:
        body: ``probability_cutoff`` (0.5–0.99), optional
            ``sliding_window_size`` (1–10).

    Returns:
        The job; 409 if it is not completed.
    """
    manager = _manager(request)
    try:
        row = await manager.set_cutoff(job_id, body.probability_cutoff, body.sliding_window_size)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return job_dict(row, public_base(request))


_TEST_UPLOAD_BYTES = 20 * 2**20


@router.post("/training/wakeword/jobs/{job_id}/test", summary="Try the trained model on audio")
async def test_model(
    job_id: uuid.UUID,
    request: Request,
    file: Annotated[UploadFile, File()],
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Run the trained streaming ``.tflite`` on a short recording, as ESPHome would.

    Same inference as the trainer's evaluation (40 features every 10 ms,
    stride 3, quantized input/output), with the served threshold and window:
    the moving average of ``window`` probabilities triggers when it reaches
    ``cutoff``, with a 1 s refractory period.

    Parameters:
        file: Audio of at most 15 s in any format ffmpeg reads (multipart).

    Returns:
        ``{probabilities: [[t_s, p]], smoothed: [[t_s, mean]], detections: [t_s],
        cutoff, window, max_probability, max_smoothed, seconds}``. 400 for
        unreadable or too long audio, 404 if the job has no model, 503 if this
        api image lacks the inference libraries.
    """
    import asyncio

    from ocabra.core.wakeword_manager import _mkdtemp

    manager = _manager(request)
    tmp = Path(await asyncio.to_thread(_mkdtemp, manager.root / "tmp"))
    try:
        _original, path, _size = await _save_upload(file, tmp, 0, _TEST_UPLOAD_BYTES)
        return await manager.test_model(job_id, path)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    finally:
        await asyncio.to_thread(shutil.rmtree, tmp, True)


# ── público (ESPHome) ──


@public_router.get("/wakewords/{job_id}/{token}/{filename}", include_in_schema=False)
async def public_wakeword(job_id: str, token: str, filename: str, request: Request) -> FileResponse:
    """Serve a trained wake word to ESPHome without auth.

    Parameters:
        job_id: Job id.
        token: The job's public token (compared in constant time).
        filename: ``<slug>.json`` (manifest, whose ``model`` points to the
            ``.tflite`` next to it) or ``<slug>.tflite``.

    Returns:
        The file; 404 for anything else (no hint of which part was wrong).
    """
    try:
        ident = uuid.UUID(job_id)
    except ValueError as exc:
        raise HTTPException(404, "No encontrado") from exc
    try:
        path = await _manager(request).public_file(ident, token, filename)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    media = "application/json" if filename.endswith(".json") else "application/octet-stream"
    return FileResponse(path, media_type=media)
