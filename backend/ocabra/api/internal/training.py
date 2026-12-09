"""Entrenamientos LoRA/QLoRA: datasets, trabajos (local o en pod) y el canal del pod.

Ver ``docs/tasks/training-plan.md``. La gestión requiere ``model_manager``.
Las rutas ``/training/pod/{id}/*`` no llevan sesión de usuario: las usa el pod
con el token de un solo uso de su trabajo (``Authorization: Bearer``).
"""

from __future__ import annotations

import json
import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from ocabra.api._deps_auth import UserContext, require_role
from ocabra.database import AsyncSessionLocal
from ocabra.db.training import TrainingDataset, TrainingJob

router = APIRouter(tags=["training"])

# Modelos servidos que sabemos entrenar, con su repo de Hugging Face (los pesos
# originales: el LoRA se entrena sobre ellos y se aplica sobre el GGUF servido).
BASE_MODELS: list[dict[str, Any]] = [
    {
        "served_model_id": "llamacpp_mks/gemma4:12b",
        "base_model": "unsloth/gemma-4-12b-it",
        "chat_template": "gemma-4",
        "notes": "Densa: el ciclo LoRA → GGUF → perfil está validado (E2B, 27/11).",
        # Medido (QLoRA + gradient checkpointing, 03/12): fijo + por 1000 tokens
        # del batch (batch por GPU × longitud). Sin 4 bits o sin checkpointing
        # no está medido: lo decide el batch automático al empezar.
        "memory": {"qlora_gc": {"fixed_gib": 7.6, "per_1k_tokens_gib": 0.37}},
    },
    {
        "served_model_id": "llamacpp_mks/gemma4:26b",
        "base_model": "unsloth/gemma-4-26B-A4B-it",
        "chat_template": "gemma-4",
        "lora": {"experts": False},
        "memory": {"qlora_gc": {"fixed_gib": 18.0, "per_1k_tokens_gib": 0.4}},
        "notes": "MoE: el LoRA de los expertos aún no convierte a GGUF; por defecto solo "
        "atención y la parte densa (pico medido 18,7 GiB: cabe en la 3090).",
    },
    {
        "served_model_id": "llamacpp_mks/gemma4-e2b-smoke",
        "base_model": "unsloth/gemma-4-E2B-it-unsloth-bnb-4bit",
        "chat_template": "gemma-4",
        "notes": "Pequeña: para probar el circuito en minutos.",
        "memory": {"qlora_gc": {"fixed_gib": 11.7, "per_1k_tokens_gib": 0.12}},
    },
]

DEFAULT_PARAMS: dict[str, Any] = {
    "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "mlp": True, "load_in_4bit": True},
    "train": {
        "epochs": 1,
        "max_steps": -1,
        "learning_rate": 2e-4,
        # «auto»: el entrenador prueba al empezar el mayor batch por GPU que cabe
        # y ajusta la acumulación para mantener effective_batch.
        "batch_size": "auto",
        "effective_batch": 8,
        "grad_accum": 1,
        "max_seq_len": 4096,
        "warmup_ratio": 0.03,
        "scheduler": "cosine",
        "eval_steps": 200,
        "eval_max_examples": 300,
        "logging_steps": 10,
        "checkpoint_steps": 200,
        "seed": 3407,
    },
    "gguf": {"convert": True},
}


def _manager(request: Request):
    manager = getattr(request.app.state, "training_manager", None)
    if manager is None:
        raise HTTPException(503, "Entrenamientos no disponibles", headers={"Retry-After": "5"})
    return manager


def _err(exc: Exception) -> HTTPException:
    from ocabra.core.training_manager import TrainingError

    if isinstance(exc, TrainingError):
        return HTTPException(exc.status, str(exc))
    raise exc


def _dataset_dict(row: TrainingDataset) -> dict[str, Any]:
    return {
        "id": str(row.id),
        "name": row.name,
        "description": row.description,
        "recipe": row.recipe,
        "status": row.status,
        "stats": row.stats,
        "progress": row.progress,
        "trainExamples": row.train_examples,
        "evalExamples": row.eval_examples,
        "error": row.error,
        "createdAt": row.created_at.isoformat() if row.created_at else None,
        "builtAt": row.built_at.isoformat() if row.built_at else None,
    }


def _job_dict(row: TrainingJob) -> dict[str, Any]:
    return {
        "id": str(row.id),
        "name": row.name,
        "datasetId": str(row.dataset_id) if row.dataset_id else None,
        "baseModel": row.base_model,
        "servedModelId": row.served_model_id,
        "params": row.params,
        "target": row.target,
        "targetSpec": row.target_spec,
        "status": row.status,
        "phase": row.phase,
        "progress": row.progress,
        "curve": row.curve,
        "report": row.report,
        "artifacts": row.artifacts,
        "profileId": row.profile_id,
        "podId": row.pod_id,
        "costPerHr": row.cost_per_hr,
        "error": row.error,
        "createdAt": row.created_at.isoformat() if row.created_at else None,
        "startedAt": row.started_at.isoformat() if row.started_at else None,
        "finishedAt": row.finished_at.isoformat() if row.finished_at else None,
    }


# ── opciones y recetas ──


@router.get("/training/options", summary="What can be trained and where")
async def training_options(
    request: Request, _user: UserContext = Depends(require_role("model_manager"))
) -> dict[str, Any]:
    """Local GPUs, known base models, default hyperparameters and whether pods are available.

    Returns:
        ``{gpus, baseModels, defaults, image, pods: {available, reason}}``.
    """
    from ocabra.config import settings

    gm = getattr(request.app.state, "gpu_manager", None)
    gpus = [
        {
            "index": s.index,
            "name": s.name,
            "totalVramMb": s.total_vram_mb,
            "freeVramMb": s.free_vram_mb,
        }
        for s in (await gm.get_all_states() if gm else [])
    ]
    pods: dict[str, Any] = {"available": True, "reason": None}
    try:
        await _manager(request)._hub_url()
    except Exception as exc:  # noqa: BLE001 — se explica en la UI
        pods = {"available": False, "reason": str(exc)}
    return {
        "gpus": gpus,
        "baseModels": BASE_MODELS,
        "defaults": DEFAULT_PARAMS,
        "image": settings.training_image,
        "pods": pods,
    }


@router.get("/training/recipes", summary="Built-in dataset recipes")
async def training_recipes(
    _user: UserContext = Depends(require_role("model_manager")),
) -> list[dict[str, Any]]:
    """Dataset recipes shipped with oCabra (``backend/training/recipes/*.json``).

    Returns:
        ``[{key, recipe}]``.
    """
    from ocabra.core.training_manager import SCRIPTS_DIR

    out = []
    for path in sorted((SCRIPTS_DIR / "recipes").glob("*.json")):
        try:
            out.append({"key": path.stem, "recipe": json.loads(path.read_text(encoding="utf-8"))})
        except ValueError:
            continue
    return out


# ── datasets ──


class DatasetCreate(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=120)]
    description: str | None = Field(default=None, max_length=2000)
    recipe: dict[str, Any]


@router.get("/training/datasets", summary="List training datasets")
async def list_datasets(
    _user: UserContext = Depends(require_role("model_manager")),
) -> list[dict[str, Any]]:
    """List datasets with their build status and statistics."""
    from sqlalchemy import select

    async with AsyncSessionLocal() as session:
        rows = (
            await session.execute(
                select(TrainingDataset).order_by(TrainingDataset.created_at.desc())
            )
        ).scalars()
        return [_dataset_dict(r) for r in rows]


@router.post("/training/datasets", status_code=201, summary="Create a dataset from a recipe")
async def create_dataset(
    body: DatasetCreate,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Create a dataset (not built yet).

    Parameters:
        body: Unique name, optional description and the ``build_mix.py`` recipe.

    Returns:
        The dataset, in status ``draft``.
    """
    try:
        row = await _manager(request).create_dataset(
            body.name, body.recipe, body.description, user.user_id
        )
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return _dataset_dict(row)


@router.post("/training/datasets/{dataset_id}/build", summary="Build a dataset")
async def build_dataset(
    dataset_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Download the sources, normalise, deduplicate, decontaminate and write the dataset.

    Runs ``build_mix.py`` in the training image (CPU only).

    Returns:
        The dataset, in status ``building``.
    """
    try:
        row = await _manager(request).build_dataset(dataset_id)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return _dataset_dict(row)


@router.get("/training/datasets/{dataset_id}", summary="Get a dataset")
async def get_dataset(
    dataset_id: uuid.UUID, _user: UserContext = Depends(require_role("model_manager"))
) -> dict[str, Any]:
    """Return one dataset with its recipe and statistics."""
    async with AsyncSessionLocal() as session:
        row = await session.get(TrainingDataset, dataset_id)
        if row is None:
            raise HTTPException(404, "Dataset no encontrado")
        return _dataset_dict(row)


@router.get("/training/datasets/{dataset_id}/log", summary="Dataset build log")
async def dataset_log(
    dataset_id: uuid.UUID,
    request: Request,
    tail: int = Query(200, ge=1, le=5000),
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Return the last ``tail`` lines of the build log."""
    return {"lines": _manager(request).dataset_log(dataset_id, tail)}


@router.get("/training/datasets/{dataset_id}/sample", summary="Sample dataset examples")
async def dataset_sample(
    dataset_id: uuid.UUID,
    request: Request,
    count: int = Query(5, ge=1, le=50),
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Return the first ``count`` training examples, to check the format by eye."""
    return {"examples": _manager(request).dataset_sample(dataset_id, count)}


@router.delete("/training/datasets/{dataset_id}", status_code=204, summary="Delete a dataset")
async def delete_dataset(
    dataset_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> None:
    """Delete a dataset and its files (jobs that used it keep their own copy)."""
    import shutil

    manager = _manager(request)
    async with AsyncSessionLocal() as session:
        row = await session.get(TrainingDataset, dataset_id)
        if row is None:
            raise HTTPException(404, "Dataset no encontrado")
        if row.status == "building":
            raise HTTPException(409, "Se está construyendo")
        await session.delete(row)
        await session.commit()
    shutil.rmtree(manager.root / "datasets" / str(dataset_id), ignore_errors=True)


# ── trabajos ──


class JobCreate(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=120)]
    dataset_id: uuid.UUID
    base_model: Annotated[
        str,
        Field(
            min_length=3, max_length=200, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9._-]+$"
        ),
    ]
    served_model_id: str | None = Field(default=None, max_length=300)
    params: dict[str, Any] = Field(default_factory=dict)
    target: Literal["local", "pod"]
    target_spec: dict[str, Any] = Field(default_factory=dict)

    @field_validator("target_spec")
    @classmethod
    def _spec(cls, value: dict[str, Any]) -> dict[str, Any]:
        allowed = {"gpu", "gpu_type_id", "gpu_count", "cloud", "disk_gb", "max_hours"}
        extra = set(value) - allowed
        if extra:
            raise ValueError(f"target_spec no admite {sorted(extra)}")
        if "cloud" in value and value["cloud"] not in ("SECURE", "COMMUNITY"):
            raise ValueError("cloud debe ser SECURE o COMMUNITY")
        return value


class ProfileCreate(BaseModel):
    profile_id: Annotated[
        str, Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    ]
    display_name: str | None = Field(default=None, max_length=200)


@router.get("/training/jobs", summary="List training jobs")
async def list_jobs(
    _user: UserContext = Depends(require_role("model_manager")),
) -> list[dict[str, Any]]:
    """List jobs, newest first, with their progress."""
    from sqlalchemy import select

    async with AsyncSessionLocal() as session:
        rows = (
            await session.execute(select(TrainingJob).order_by(TrainingJob.created_at.desc()))
        ).scalars()
        return [_job_dict(r) for r in rows]


@router.post("/training/jobs", status_code=201, summary="Queue a training job")
async def create_job(
    body: JobCreate, request: Request, user: UserContext = Depends(require_role("model_manager"))
) -> dict[str, Any]:
    """Queue a LoRA/QLoRA job on a local GPU or a RunPod pod.

    Parameters:
        body: Name, built dataset, Hugging Face base model, oCabra model the LoRA
            will be served on, hyperparameters and destination
            (``local`` with ``{gpu}``, or ``pod`` with ``{gpu_type_id, cloud,
            disk_gb, max_hours}``).

    Returns:
        The job, in status ``queued``. Local jobs run one at a time and evict
        the models on their GPU; pods start straight away.
    """
    try:
        row = await _manager(request).create_job(body.model_dump(), user.user_id)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return _job_dict(row)


@router.get("/training/jobs/{job_id}", summary="Get a training job")
async def get_job(
    job_id: uuid.UUID, request: Request, _user: UserContext = Depends(require_role("model_manager"))
) -> dict[str, Any]:
    """Return one job with its loss curve, report and artifacts."""
    try:
        return _job_dict(await _manager(request).get_job(job_id))
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


@router.get("/training/jobs/{job_id}/log", summary="Training job log")
async def job_log(
    job_id: uuid.UUID,
    request: Request,
    tail: int = Query(300, ge=1, le=5000),
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Return the last ``tail`` lines of the trainer output."""
    return {"lines": _manager(request).job_log(job_id, tail)}


@router.post("/training/jobs/{job_id}/cancel", summary="Cancel a training job")
async def cancel_job(
    job_id: uuid.UUID, request: Request, _user: UserContext = Depends(require_role("model_manager"))
) -> dict[str, Any]:
    """Stop a queued or running job (a pod is terminated)."""
    try:
        return _job_dict(await _manager(request).cancel_job(job_id))
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


class ResumeIn(BaseModel):
    target: Literal["local", "pod"] | None = None
    target_spec: dict[str, Any] | None = None

    @field_validator("target_spec")
    @classmethod
    def _spec(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        return JobCreate._spec(value) if value is not None else value


@router.post(
    "/training/jobs/{job_id}/resume", status_code=201, summary="Resume from the last checkpoint"
)
async def resume_job(
    job_id: uuid.UUID,
    request: Request,
    body: ResumeIn | None = None,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Queue a new job that continues a failed or cancelled one from its last checkpoint.

    Parameters:
        body: Optional new destination (``target``/``target_spec``); by default the same.

    Returns:
        The new job, in status ``queued``.
    """
    body = body or ResumeIn()
    try:
        row = await _manager(request).resume_job(
            job_id, body.target, body.target_spec, user.user_id
        )
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return _job_dict(row)


@router.post("/training/jobs/{job_id}/profile", status_code=201, summary="Serve the trained LoRA")
async def create_job_profile(
    job_id: uuid.UUID,
    body: ProfileCreate,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Create an oCabra profile that loads the job's GGUF LoRA on its served model.

    Returns:
        ``{profileId}``. Give the profile access in Grupos to use it without admin.
    """
    try:
        profile_id = await _manager(request).create_profile(
            job_id, body.profile_id, body.display_name
        )
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return {"profileId": profile_id}


@router.delete("/training/jobs/{job_id}", status_code=204, summary="Delete a finished job")
async def delete_job(
    job_id: uuid.UUID, request: Request, _user: UserContext = Depends(require_role("model_manager"))
) -> None:
    """Delete a finished job and its folder (the LoRA copied to models/loras stays)."""
    import shutil

    manager = _manager(request)
    async with AsyncSessionLocal() as session:
        row = await session.get(TrainingJob, job_id)
        if row is None:
            raise HTTPException(404, "Trabajo no encontrado")
        if row.status in ("queued", "launching", "running", "uploading"):
            raise HTTPException(409, "Cancélalo antes de borrarlo")
        await session.delete(row)
        await session.commit()
    shutil.rmtree(manager.root / "jobs" / str(job_id), ignore_errors=True)


# ── canal del pod (token del trabajo, sin sesión) ──


async def _pod_job(request: Request, job_id: uuid.UUID) -> TrainingJob:
    auth = request.headers.get("Authorization", "")
    token = auth[7:] if auth.startswith("Bearer ") else ""
    try:
        return await _manager(request).pod_job(job_id, token)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


@router.get("/training/pod/{job_id}/bundle", include_in_schema=False)
async def pod_bundle(job_id: uuid.UUID, request: Request) -> FileResponse:
    """The job package (job.json, train.py and data) for the pod that runs it."""
    job = await _pod_job(request, job_id)
    try:
        path = _manager(request).pod_bundle(job)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return FileResponse(path, media_type="application/gzip", filename="bundle.tgz")


@router.get("/training/pod/{job_id}/secrets", include_in_schema=False)
async def pod_secrets(job_id: uuid.UUID, request: Request) -> dict[str, str]:
    """Secrets the pod keeps in memory only (the hub's Hugging Face token)."""
    job = await _pod_job(request, job_id)
    try:
        return _manager(request).pod_secrets(job)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


class PodEvents(BaseModel):
    events: list[dict[str, Any]] = Field(default_factory=list, max_length=5000)
    log: list[str] = Field(default_factory=list, max_length=20000)


@router.post("/training/pod/{job_id}/events", include_in_schema=False)
async def pod_events(job_id: uuid.UUID, body: PodEvents, request: Request) -> dict[str, str]:
    """Trainer events and log lines sent by the pod."""
    job = await _pod_job(request, job_id)
    try:
        await _manager(request).pod_events(job, body.events, body.log)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return {"status": "ok"}


@router.put("/training/pod/{job_id}/artifacts/{rel:path}", include_in_schema=False)
async def pod_artifact(
    job_id: uuid.UUID,
    rel: str,
    request: Request,
    offset: int = Query(0, ge=0),
    final: bool = Query(False),
    step: int = Query(0, ge=0),
) -> dict[str, int]:
    """One chunk of an artifact (report, GGUF LoRA, adapter) uploaded by the pod."""
    job = await _pod_job(request, job_id)
    data = await request.body()
    if len(data) > 64 * 2**20:
        raise HTTPException(413, "Trozo demasiado grande (máximo 64 MiB)")
    try:
        size = await _manager(request).pod_artifact(job, rel, data, offset, final, step)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return {"size": size}


class PodFinish(BaseModel):
    exit_code: int
    error: str | None = Field(default=None, max_length=4000)


@router.post("/training/pod/{job_id}/finish", include_in_schema=False)
async def pod_finish(job_id: uuid.UUID, body: PodFinish, request: Request) -> dict[str, str]:
    """The pod is done: finalize the job and terminate the pod."""
    job = await _pod_job(request, job_id)
    await _manager(request).pod_finish(job, body.exit_code, body.error)
    return {"status": "ok"}


@router.get("/training/storage", summary="Disk space used by training")
async def training_storage(
    refresh: bool = False,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Disk space of the training data volume and what takes it: LoRA jobs
    and datasets, wake-word jobs, recordings, served models, firmware and the
    resource cache (its last size measured by the trainer).

    Parameters:
        refresh: Measure again now instead of the result of the last minute.

    Returns:
        ``{disk: {total, used, free}, groups: [{id, label, bytes, items:
        [{id, label, bytes, children: [{label, bytes}]}]}], measured_at}``.
    """
    from ocabra.core.training_storage import storage_summary

    return await storage_summary(force=refresh)
