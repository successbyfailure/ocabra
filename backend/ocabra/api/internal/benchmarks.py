"""Administration API for application-owned benchmark runs."""

from __future__ import annotations

import asyncio
import json
import secrets
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import AnyHttpUrl, BaseModel, Field, SecretStr, field_validator, model_validator
from sqlalchemy import and_, or_, select
from sqlalchemy.orm import selectinload

from ocabra.api._deps_auth import UserContext, require_role
from ocabra.benchmarks.catalog import (
    APPS,
    attempt_issue,
    benchmark_version,
    catalog_payload,
    scoring_issue,
    supports_api,
)
from ocabra.benchmarks.manager import list_runs, load_run, next_schedule_occurrence
from ocabra.benchmarks.models import normalize_models
from ocabra.benchmarks.models import validate_models as validate_bench_models
from ocabra.benchmarks.providers import (
    ENVIRONMENT_PROVIDER_ID,
    legacy_provider_available,
    provider_connection,
    provider_models,
)
from ocabra.config import settings
from ocabra.core.secrets_box import fernet
from ocabra.database import AsyncSessionLocal
from ocabra.db.benchmarks import (
    BenchmarkAttempt,
    BenchmarkProvider,
    BenchmarkRun,
    BenchmarkSchedule,
)

router = APIRouter(prefix="/benchmarks", tags=["benchmarks"])

_RESERVED_SUITE_ARGS = {
    "--api-key-env",
    "--base-url",
    "--database-url",
    "--model",
    "--models",
    "--output",
    "--report",
    "--results-dir",
    "--summary-json",
}


class BenchmarkCloudSpec(BaseModel):
    """Pod propio para medir: se pide, se prepara, se mide y (si se quiere) se apaga."""

    gpu_type_ids: list[str] = Field(
        ..., min_length=1, max_length=8, description="GPUs aceptables, por orden de preferencia"
    )
    gpu_count: int = Field(default=1, ge=1, le=8)
    cloud_type: Literal["COMMUNITY", "SECURE", "BOTH"] | None = None
    backends: list[str] = Field(default_factory=list, max_length=20)
    recipes: list[str] = Field(default_factory=list, max_length=10)
    volume_id: str | None = Field(default=None, max_length=64)
    privacy_mode: Literal["functional", "zero_data"] = "functional"
    wait_minutes: int = Field(default=360, ge=1, le=7 * 24 * 60, description="Espera de capacidad")
    ready_timeout_minutes: int = Field(
        default=90, ge=5, le=24 * 60, description="Tope desde que sale el pod hasta que está listo"
    )
    max_runtime_minutes: int = Field(default=480, ge=30, le=7 * 24 * 60)
    container_disk_gb: int | None = Field(
        default=None, ge=20, le=2000, description="Disco del pod en GB; None = el de los ajustes"
    )
    terminate_after: bool = True


def _check_suite_args(value: list[str]) -> list[str]:
    for item in value:
        if not item or "\x00" in item or len(item) > 500:
            raise ValueError("Argumento de suite no válido")
        if item.split("=", 1)[0] in _RESERVED_SUITE_ARGS:
            raise ValueError(f"oCabra controla el argumento {item.split('=', 1)[0]}")
    return value


class BenchmarkBatteryItem(BaseModel):
    """Otra prueba de la misma batería (mismos modelos, nodo o pod)."""

    app: str
    suite: str
    suite_args: list[str] = Field(default_factory=list, max_length=32)

    @field_validator("suite_args")
    @classmethod
    def validate_suite_args(cls, value: list[str]) -> list[str]:
        return _check_suite_args(value)


class BenchmarkRunCreate(BaseModel):
    app: str
    suite: str
    models: Annotated[list[str], Field(min_length=1, max_length=64)]
    revision: str | None = None
    suite_args: list[str] = Field(default_factory=list, max_length=32)
    auto_pause: bool = True
    # Nodo de la federación donde medir (nombre del peer); None = este nodo.
    node: str | None = Field(default=None, max_length=64)
    # "benchmark": el muestreo que mande cada runner; "recommended": el del
    # fabricante (ficha de HF), aplicado en el servidor a las peticiones del runner.
    sampling: Literal["benchmark", "recommended"] = "benchmark"
    # Lanzar un pod propio para medir (en vez de un nodo que ya existe).
    cloud: BenchmarkCloudSpec | None = None
    # Más pruebas en el mismo pedido: se crea una ejecución por prueba y, con
    # pod propio, comparten la máquina.
    battery: list[BenchmarkBatteryItem] = Field(default_factory=list, max_length=24)
    provider_id: uuid.UUID | None = None

    @model_validator(mode="after")
    def validate_sampling_node(self):
        if self.sampling == "recommended" and (self.node or self.cloud):
            raise ValueError("El muestreo del fabricante solo se aplica en este nodo")
        if self.cloud and self.node:
            raise ValueError("Elige un nodo existente o un pod nuevo, no los dos")
        return self

    @field_validator("node")
    @classmethod
    def validate_node(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value or value.lower() in ("local", "hub"):
            return None
        return value

    @field_validator("models")
    @classmethod
    def validate_models(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError("Selecciona al menos un modelo")
        if any(
            len(item) > 200 or item.startswith("-") or any(ord(char) < 32 for char in item)
            for item in cleaned
        ):
            raise ValueError("Identificador de modelo no válido")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("No repitas modelos")
        return cleaned

    @field_validator("revision")
    @classmethod
    def validate_revision(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value or len(value) > 200 or value.startswith("-"):
            raise ValueError("Revisión Git no válida")
        return value

    @field_validator("suite_args")
    @classmethod
    def validate_suite_args(cls, value: list[str]) -> list[str]:
        return _check_suite_args(value)

    def battery_items(self) -> list[tuple[str, str, list[str]]]:
        """La prueba principal y las de la batería, sin repetir."""
        items = [(self.app, self.suite, list(self.suite_args))]
        for extra in self.battery:
            entry = (extra.app, extra.suite, list(extra.suite_args))
            if entry not in items:
                items.append(entry)
        return items


class BenchmarkScheduleCreate(BenchmarkRunCreate):
    name: str = Field(min_length=1, max_length=120)
    enabled: bool = False
    weekdays: Annotated[list[int], Field(min_length=1, max_length=7)] = Field(
        default_factory=lambda: [0]
    )
    time_of_day: str = "02:00"
    timezone: str = "Europe/Madrid"

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("El plan necesita un nombre")
        return value

    @field_validator("weekdays")
    @classmethod
    def validate_weekdays(cls, value: list[int]) -> list[int]:
        if any(day < 0 or day > 6 for day in value):
            raise ValueError("Los días deben estar entre 0 y 6")
        return sorted(set(value))

    @field_validator("time_of_day")
    @classmethod
    def validate_time(cls, value: str) -> str:
        try:
            hour, minute = (int(part) for part in value.split(":"))
        except (ValueError, TypeError) as exc:
            raise ValueError("La hora debe tener formato HH:MM") from exc
        if not 0 <= hour <= 23 or not 0 <= minute <= 59:
            raise ValueError("La hora debe tener formato HH:MM")
        return f"{hour:02d}:{minute:02d}"

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("Zona horaria desconocida") from exc
        return value


def _attempt_payload(attempt, run: BenchmarkRun | None = None) -> dict[str, object]:
    issue = (
        attempt_issue(run.app, run.suite, attempt.model, attempt.result)
        if run is not None and attempt.status == "completed"
        else None
    )
    return {
        "id": str(attempt.id),
        "model": attempt.model,
        "attemptNumber": attempt.attempt_number,
        "status": attempt.status,
        "environment": attempt.environment or {},
        "returnCode": attempt.return_code,
        "externalRequests": attempt.external_requests,
        "error": attempt.error,
        "startedAt": attempt.started_at.isoformat(),
        "finishedAt": attempt.finished_at.isoformat() if attempt.finished_at else None,
        "result": attempt.result,
        "scoringIssue": issue,
        "benchmarkVersion": benchmark_version(attempt.result),
    }


def _test_progress_payload(run: BenchmarkRun) -> dict[str, object] | None:
    """Read the bounded runner progress contract from the current attempt workspace."""
    if not run.current_model:
        return None
    attempt = next(
        (item for item in reversed(run.attempts) if item.model == run.current_model),
        None,
    )
    if attempt is None:
        return None
    try:
        root = Path(settings.benchmark_dir).resolve()
        workspace = Path(attempt.workspace_path).resolve()
        if not workspace.is_relative_to(root):
            return None
        path = workspace / "progress.json"
        if not path.is_file() or path.stat().st_size > 4096:
            return None
        progress = json.loads(path.read_text(encoding="utf-8"))
        completed = progress.get("completed")
        total = progress.get("total")
        unit = progress.get("unit")
        stage = progress.get("stage")
        if (
            not isinstance(completed, int)
            or isinstance(completed, bool)
            or not isinstance(total, int)
            or isinstance(total, bool)
            or total <= 0
            or completed < 0
            or completed > total
            or not isinstance(unit, str)
            or not 0 < len(unit) <= 30
            or not isinstance(stage, str)
            or not 0 < len(stage) <= 40
        ):
            return None
        return {
            "completed": completed,
            "total": total,
            "unit": unit,
            "stage": stage,
            "updatedAt": datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
        }
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _run_payload(run: BenchmarkRun, *, include_attempts: bool = True) -> dict[str, object]:
    return {
        "id": str(run.id),
        "app": run.app,
        "suite": run.suite,
        "revision": run.revision or APPS[run.app].default_revision,
        "models": run.models,
        "suiteArgs": run.suite_args,
        "status": run.status,
        "phase": run.phase,
        "scheduleId": str(run.schedule_id) if run.schedule_id else None,
        "isBaseline": run.is_baseline,
        "autoPause": run.auto_pause,
        "node": getattr(run, "node", None),
        "providerId": str(run.provider_id) if getattr(run, "provider_id", None) else None,
        "sampling": getattr(run, "sampling", None) or "benchmark",
        "cloud": getattr(run, "cloud", None),
        "batchId": str(run.batch_id) if getattr(run, "batch_id", None) else None,
        "cloudRequestId": str(run.cloud_request_id)
        if getattr(run, "cloud_request_id", None)
        else None,
        "cloudNodeId": str(run.cloud_node_id) if getattr(run, "cloud_node_id", None) else None,
        "pauseReason": run.pause_reason,
        "currentModelIndex": run.current_model_index,
        "currentModel": run.current_model,
        "testProgress": _test_progress_payload(run) if include_attempts else None,
        "result": run.result,
        "contaminatedAttempts": run.contaminated_attempts,
        "error": run.error,
        "externalActivityAt": (
            run.external_activity_at.isoformat() if run.external_activity_at else None
        ),
        "createdAt": run.created_at.isoformat(),
        "startedAt": run.started_at.isoformat() if run.started_at else None,
        "finishedAt": run.finished_at.isoformat() if run.finished_at else None,
        "attempts": [_attempt_payload(item, run) for item in run.attempts]
        if include_attempts
        else [],
        "scoringIssue": _run_scoring_issue(run, include_attempts),
    }


def _run_scoring_issue(run: BenchmarkRun, include_attempts: bool) -> dict[str, str] | None:
    versions: list[str | None] = []
    if include_attempts:
        for attempt in run.attempts:
            if attempt.status == "completed":
                software = (attempt.environment or {}).get("software") or {}
                versions.append(software.get("ocabra") if isinstance(software, dict) else None)
    return scoring_issue(run.app, run.suite, versions, run.created_at)


def _schedule_payload(schedule: BenchmarkSchedule) -> dict[str, object]:
    return {
        "id": str(schedule.id),
        "name": schedule.name,
        "app": schedule.app,
        "suite": schedule.suite,
        "revision": schedule.revision or APPS[schedule.app].default_revision,
        "models": schedule.models,
        "suiteArgs": schedule.suite_args,
        "autoPause": schedule.auto_pause,
        "node": getattr(schedule, "node", None),
        "providerId": str(schedule.provider_id) if getattr(schedule, "provider_id", None) else None,
        "sampling": getattr(schedule, "sampling", None) or "benchmark",
        "cloud": getattr(schedule, "cloud", None),
        "battery": getattr(schedule, "battery", None) or [],
        "enabled": schedule.enabled,
        "weekdays": schedule.weekdays,
        "timeOfDay": schedule.time_of_day,
        "timezone": schedule.timezone,
        "nextRunAt": schedule.next_run_at.isoformat() if schedule.next_run_at else None,
        "lastRunAt": schedule.last_run_at.isoformat() if schedule.last_run_at else None,
        "lastRunId": str(schedule.last_run_id) if schedule.last_run_id else None,
        "createdAt": schedule.created_at.isoformat(),
        "updatedAt": schedule.updated_at.isoformat(),
    }


def _validate_catalog(app_name: str, suite_name: str) -> None:
    app = APPS.get(app_name)
    if app is None:
        raise HTTPException(status_code=400, detail="Aplicación de benchmark desconocida")
    if suite_name not in app.suites:
        raise HTTPException(status_code=400, detail="Suite de benchmark desconocida")


def _external_battery(body: BenchmarkRunCreate) -> bool:
    items = body.battery_items()
    if body.provider_id is None and all(app != "api" for app, _, _ in items):
        return False
    if (
        body.node
        or body.cloud
        or body.sampling != "benchmark"
        or any(not supports_api(app, suite) for app, suite, _ in items)
    ):
        raise HTTPException(400, "El proveedor externo solo admite las suites de chat compatibles")
    if body.provider_id in (None, ENVIRONMENT_PROVIDER_ID) and not legacy_provider_available():
        raise HTTPException(400, "Selecciona un proveedor API configurado")
    if body.provider_id is None and any(app != "api" for app, _, _ in items):
        raise HTTPException(400, "Indica el proveedor para todas las suites de la batería")
    return True


async def _check_provider(session, provider_id: uuid.UUID | None) -> None:
    if (
        provider_id not in (None, ENVIRONMENT_PROVIDER_ID)
        and await session.get(BenchmarkProvider, provider_id, with_for_update=True) is None
    ):
        raise HTTPException(404, "Proveedor API no encontrado")


async def _bench_models(request: Request, models: list[str], node: str | None) -> list[str]:
    """Modelos tal como se van a pedir: ids de despliegue en vez de nombres derivados.

    Aquí o en un pod, un backend concreto que aún no está desplegado vale si
    puede leer el fichero del modelo (se crea o se replica al medir); en un
    nodo de la federación se mide lo que él anuncia, tal cual.
    """
    if node is not None:
        return models
    registry = getattr(request.app.state, "profile_registry", None)
    if registry is None:
        return models
    cleaned = await normalize_models(registry, models)
    try:
        await validate_bench_models(cleaned)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return cleaned


def _canonical_node(request: Request, node: str | None) -> str | None:
    """Nombre del peer tal como lo conoce la federación, o 400 si no existe.

    El benchmark fuerza las peticiones a ese nodo; un nombre que no casa con
    ningún peer haría que se sirvieran aquí y el resultado mediría otro
    hardware.
    """
    if node is None:
        return None
    manager = getattr(request.app.state, "federation_manager", None)
    peers = manager.get_all_peers() if manager is not None else []
    wanted = node.lower()
    for peer in peers:
        if wanted in {peer.name.lower(), str(peer.peer_id)}:
            if not peer.enabled:
                raise HTTPException(
                    status_code=400, detail=f"El nodo '{peer.name}' está desactivado"
                )
            return peer.name
    raise HTTPException(status_code=400, detail=f"No hay ningún nodo federado llamado '{node}'")


def _user_uuid(user: UserContext) -> uuid.UUID | None:
    try:
        return uuid.UUID(str(user.user_id))
    except (TypeError, ValueError, AttributeError):
        return None


def _manager(request: Request):
    manager = getattr(request.app.state, "benchmark_manager", None)
    if manager is None:
        raise HTTPException(status_code=503, detail="El ejecutor de benchmarks no está disponible")
    return manager


@router.get("/catalog", summary="List benchmark applications and suites")
async def get_benchmark_catalog(
    _user: UserContext = Depends(require_role("model_manager")),
) -> list[dict[str, object]]:
    """Return the trusted application suites that can be queued from the UI.

    Returns:
        Applications, their suites and resume/preparation capabilities.
    """
    return catalog_payload(external_enabled=True)


class BenchmarkProviderInput(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    chat_url: AnyHttpUrl
    api_key: SecretStr | None = None

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("El nombre del proveedor es obligatorio")
        return value.strip()

    @field_validator("chat_url")
    @classmethod
    def validate_url(cls, value: AnyHttpUrl) -> AnyHttpUrl:
        if value.username or value.password or value.fragment:
            raise HTTPException(400, "Usa un endpoint HTTP sin credenciales ni fragmento en la URL")
        return value

    @field_validator("api_key")
    @classmethod
    def validate_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        raw = value.get_secret_value().strip()
        if not raw or len(raw) > 4096 or any(not 32 <= ord(char) < 127 for char in raw):
            raise HTTPException(400, "API key no válida")
        return SecretStr(raw)


def _provider_payload(provider: BenchmarkProvider, *, include_url: bool) -> dict[str, object]:
    return {
        "id": str(provider.id),
        "name": provider.name,
        "chatUrl": provider.chat_url if include_url else None,
    }


@router.get("/providers", summary="List benchmark API providers")
async def list_benchmark_providers(
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Return saved provider choices and whether the environment default is available."""
    async with AsyncSessionLocal() as session:
        providers = (
            await session.scalars(
                select(BenchmarkProvider).order_by(BenchmarkProvider.name, BenchmarkProvider.id)
            )
        ).all()
        return {
            "providers": [
                _provider_payload(provider, include_url=user.is_admin) for provider in providers
            ],
            "environmentProvider": legacy_provider_available(),
        }


@router.get("/providers/{provider}/models", summary="Discover benchmark models")
async def discover_benchmark_models(
    provider: str,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, list[str]]:
    """Return model IDs from a saved provider UUID, or the environment provider."""
    try:
        provider_id = None if provider == "environment" else uuid.UUID(provider)
    except ValueError as exc:
        raise HTTPException(404, "Proveedor API no encontrado") from exc
    try:
        connection = await provider_connection(provider_id)
        return {"models": await provider_models(connection)}
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(502, str(exc)) from exc


@router.post("/providers", status_code=201, summary="Create a benchmark API provider")
async def create_benchmark_provider(
    body: BenchmarkProviderInput,
    _user: UserContext = Depends(require_role("system_admin")),
) -> dict[str, object]:
    """Store an endpoint and its encrypted API key. Return the provider metadata."""
    if body.api_key is None:
        raise HTTPException(400, "Introduce la API key del proveedor")
    provider = BenchmarkProvider(
        name=body.name,
        chat_url=str(body.chat_url),
        api_key_encrypted=fernet().encrypt(body.api_key.get_secret_value().encode()).decode(),
    )
    async with AsyncSessionLocal() as session:
        session.add(provider)
        await session.commit()
        return _provider_payload(provider, include_url=True)


@router.put("/providers/{provider_id}", summary="Update a benchmark API provider")
async def update_benchmark_provider(
    provider_id: uuid.UUID,
    body: BenchmarkProviderInput,
    _user: UserContext = Depends(require_role("system_admin")),
) -> dict[str, object]:
    """Update a provider by id. Omit the key to retain it for the same endpoint."""
    async with AsyncSessionLocal() as session:
        provider = await session.get(BenchmarkProvider, provider_id, with_for_update=True)
        if provider is None:
            raise HTTPException(404, "Proveedor API no encontrado")
        if body.api_key is None and provider.chat_url != str(body.chat_url):
            raise HTTPException(400, "Introduce una API key para el nuevo endpoint")
        if body.api_key is not None:
            provider.api_key_encrypted = (
                fernet().encrypt(body.api_key.get_secret_value().encode()).decode()
            )
        provider.name = body.name
        provider.chat_url = str(body.chat_url)
        await session.commit()
        return _provider_payload(provider, include_url=True)


@router.delete(
    "/providers/{provider_id}", status_code=204, summary="Delete a benchmark API provider"
)
async def delete_benchmark_provider(
    provider_id: uuid.UUID,
    _user: UserContext = Depends(require_role("system_admin")),
) -> None:
    """Delete provider credentials by id when no live run or saved plan uses them."""
    async with AsyncSessionLocal() as session:
        provider = await session.get(BenchmarkProvider, provider_id, with_for_update=True)
        if provider is None:
            raise HTTPException(404, "Proveedor API no encontrado")
        plan = await session.scalar(
            select(BenchmarkSchedule.id)
            .where(BenchmarkSchedule.provider_id == provider_id)
            .limit(1)
        )
        live = await session.scalar(
            select(BenchmarkRun.id)
            .where(
                BenchmarkRun.provider_id == provider_id,
                BenchmarkRun.status.not_in(("completed", "failed", "cancelled")),
            )
            .limit(1)
        )
        if plan or live:
            raise HTTPException(
                409, "El proveedor está asignado a un plan o a una ejecución activa"
            )
        await session.delete(provider)
        await session.commit()


@router.get("/inference/{run_id}/health", include_in_schema=False)
async def benchmark_inference_health(run_id: uuid.UUID, request: Request) -> dict[str, str]:
    """Report the hub version to runners of active provider benchmarks."""
    if run_id not in _manager(request).provider_inference:
        raise HTTPException(404)
    from ocabra.config import APP_VERSION

    return {"version": APP_VERSION}


@router.post("/inference/{run_id}/v1/{endpoint:path}", include_in_schema=False)
async def benchmark_inference(run_id: uuid.UUID, endpoint: str, request: Request):
    """Pass a runner request to the selected provider or the hub auxiliary service."""
    manager = _manager(request)
    inference = manager.provider_inference.get(run_id)
    auth = request.headers.get("Authorization", "").encode()
    if inference is None or not secrets.compare_digest(auth, f"Bearer {inference.token}".encode()):
        raise HTTPException(404)
    return await inference.forward(endpoint, await request.body(), manager)


@router.post("/runs", status_code=202, summary="Queue a benchmark run")
async def create_benchmark_run(
    body: BenchmarkRunCreate,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Queue models for one application suite.

    Parameters:
        body: Application, suite, models, optional revision and runner arguments.

    Returns:
        Persisted run state. Models execute sequentially and can be resumed.
    """
    items = body.battery_items()
    for app_name, suite_name, _args in items:
        _validate_catalog(app_name, suite_name)
    node = _canonical_node(request, body.node)
    models = (
        body.models if _external_battery(body) else await _bench_models(request, body.models, node)
    )
    batch_id = uuid.uuid4() if len(items) > 1 else None
    root = Path(settings.benchmark_dir).resolve()  # noqa: ASYNC240 — cálculo local de ruta
    runs = []
    for app_name, suite_name, suite_args in items:
        run_id = uuid.uuid4()
        runs.append(
            BenchmarkRun(
                id=run_id,
                app=app_name,
                suite=suite_name,
                # La revisión fijada solo vale para la app principal.
                revision=body.revision if app_name == body.app else None,
                models=models,
                provider_id=body.provider_id,
                suite_args=suite_args,
                auto_pause=body.auto_pause,
                node=node,
                sampling=None if body.sampling == "benchmark" else body.sampling,
                cloud=body.cloud.model_dump() if body.cloud else None,
                batch_id=batch_id,
                phase="queued",
                workspace_path=str(root / "runs" / str(run_id)),
                created_by=_user_uuid(user),
            )
        )
    async with AsyncSessionLocal() as session:
        await _check_provider(session, body.provider_id)
        session.add_all(runs)
        await session.commit()
        for run in runs:
            await session.refresh(run)
    _manager(request).notify()
    payload = _run_payload(runs[0], include_attempts=False)
    payload["batchRuns"] = [str(run.id) for run in runs]
    return payload


@router.get("/schedules", summary="List reusable benchmark plans")
async def get_benchmark_schedules(
    _user: UserContext = Depends(require_role("model_manager")),
) -> list[dict[str, object]]:
    """Return templates and their next/last scheduled executions."""
    async with AsyncSessionLocal() as session:
        rows = (
            (
                await session.execute(
                    select(BenchmarkSchedule).order_by(BenchmarkSchedule.created_at.desc())
                )
            )
            .scalars()
            .all()
        )
    return [_schedule_payload(row) for row in rows]


@router.post("/schedules", status_code=201, summary="Create a benchmark plan")
async def create_benchmark_schedule(
    body: BenchmarkScheduleCreate,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Create a reusable template and optionally enable its weekly schedule."""
    for app_name, suite_name, _args in body.battery_items():
        _validate_catalog(app_name, suite_name)
    now = datetime.now(UTC)
    node = _canonical_node(request, body.node)
    models = (
        body.models if _external_battery(body) else await _bench_models(request, body.models, node)
    )
    schedule = BenchmarkSchedule(
        name=body.name,
        app=body.app,
        suite=body.suite,
        revision=body.revision,
        models=models,
        provider_id=body.provider_id,
        suite_args=body.suite_args,
        auto_pause=body.auto_pause,
        node=node,
        sampling=None if body.sampling == "benchmark" else body.sampling,
        cloud=body.cloud.model_dump() if body.cloud else None,
        battery=[item.model_dump() for item in body.battery] or None,
        enabled=body.enabled,
        weekdays=body.weekdays,
        time_of_day=body.time_of_day,
        timezone=body.timezone,
        next_run_at=(
            next_schedule_occurrence(body.weekdays, body.time_of_day, body.timezone, now)
            if body.enabled
            else None
        ),
        created_by=_user_uuid(user),
    )
    async with AsyncSessionLocal() as session:
        await _check_provider(session, body.provider_id)
        session.add(schedule)
        await session.commit()
        await session.refresh(schedule)
    _manager(request).notify()
    return _schedule_payload(schedule)


@router.put("/schedules/{schedule_id}", summary="Replace a benchmark plan")
async def update_benchmark_schedule(
    schedule_id: uuid.UUID,
    body: BenchmarkScheduleCreate,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Replace a plan definition and recalculate its next occurrence."""
    for app_name, suite_name, _args in body.battery_items():
        _validate_catalog(app_name, suite_name)
    node = _canonical_node(request, body.node)
    models = (
        body.models if _external_battery(body) else await _bench_models(request, body.models, node)
    )
    async with AsyncSessionLocal() as session:
        schedule = await session.get(BenchmarkSchedule, schedule_id)
        if schedule is None:
            raise HTTPException(status_code=404, detail="Plan de benchmark no encontrado")
        for field in (
            "name",
            "app",
            "suite",
            "revision",
            "suite_args",
            "auto_pause",
            "enabled",
            "weekdays",
            "time_of_day",
            "timezone",
        ):
            setattr(schedule, field, getattr(body, field))
        await _check_provider(session, body.provider_id)
        schedule.provider_id = body.provider_id
        schedule.node = node
        schedule.models = models
        schedule.sampling = None if body.sampling == "benchmark" else body.sampling
        schedule.cloud = body.cloud.model_dump() if body.cloud else None
        schedule.battery = [item.model_dump() for item in body.battery] or None
        schedule.next_run_at = (
            next_schedule_occurrence(
                body.weekdays, body.time_of_day, body.timezone, datetime.now(UTC)
            )
            if body.enabled
            else None
        )
        await session.commit()
        await session.refresh(schedule)
    _manager(request).notify()
    return _schedule_payload(schedule)


@router.delete("/schedules/{schedule_id}", status_code=204, summary="Delete a benchmark plan")
async def delete_benchmark_schedule(
    schedule_id: uuid.UUID,
    _user: UserContext = Depends(require_role("model_manager")),
) -> None:
    """Delete a plan without deleting its historical runs."""
    async with AsyncSessionLocal() as session:
        schedule = await session.get(BenchmarkSchedule, schedule_id)
        if schedule is None:
            raise HTTPException(status_code=404, detail="Plan de benchmark no encontrado")
        await session.delete(schedule)
        await session.commit()


@router.post("/schedules/{schedule_id}/run", status_code=202, summary="Run a benchmark plan now")
async def run_benchmark_schedule(
    schedule_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Queue a template immediately, rejecting overlap with its active run."""
    manager = _manager(request)
    try:
        run = await manager.request_schedule_run(schedule_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _run_payload(run, include_attempts=False)


@router.get("/speed", summary="List benchmark speed history")
async def get_benchmark_speed(
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
    offset: Annotated[int, Query(ge=0)] = 0,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Return up to limit batches with accepted speed attempts, starting at offset."""
    async with AsyncSessionLocal() as session:
        query = (
            select(BenchmarkRun)
            .options(selectinload(BenchmarkRun.attempts))
            .where(
                or_(
                    and_(
                        BenchmarkRun.app.in_(("ocabra", "api")),
                        BenchmarkRun.suite.in_(("velocidad", "velocidad_embeddings")),
                    ),
                    and_(BenchmarkRun.app.in_(("corrala", "escriba")), BenchmarkRun.suite == "llm"),
                ),
                BenchmarkRun.attempts.any(BenchmarkAttempt.status == "completed"),
            )
            .order_by(BenchmarkRun.created_at.desc(), BenchmarkRun.id.desc())
            .offset(offset)
            .limit(limit + 1)
        )
        runs = (await session.scalars(query)).all()
        return {"runs": [_run_payload(run) for run in runs[:limit]], "hasMore": len(runs) > limit}


@router.get("/runs", summary="List benchmark runs")
async def get_benchmark_runs(
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    _user: UserContext = Depends(require_role("model_manager")),
) -> list[dict[str, object]]:
    """Return newest benchmark runs with attempts and summarized results."""
    return [_run_payload(run) for run in await list_runs(limit)]


@router.get("/runs/{run_id}", summary="Get one benchmark run")
async def get_benchmark_run(
    run_id: uuid.UUID,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Return one benchmark run, every attempt and its raw result."""
    run = await load_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Ejecución no encontrada")
    return _run_payload(run)


@router.get("/runs/{run_id}/log", summary="Read the current benchmark log")
async def get_benchmark_log(
    run_id: uuid.UUID,
    lines: Annotated[int, Query(ge=10, le=5000)] = 500,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Return the tail of the newest attempt log without exposing its path."""
    run = await load_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Ejecución no encontrada")
    if not run.attempts:
        return {"lines": [], "attemptId": None}
    attempt = run.attempts[-1]
    path = Path(attempt.log_path)
    if not path.is_file():  # noqa: ASYNC240 — stat local mínimo antes de to_thread
        return {"lines": [], "attemptId": str(attempt.id)}
    content = await asyncio.to_thread(path.read_text, encoding="utf-8", errors="replace")
    return {"lines": content.splitlines()[-lines:], "attemptId": str(attempt.id)}


async def _control_run(run_id: uuid.UUID, request: Request, action: str) -> dict[str, object]:
    manager = _manager(request)
    try:
        run = await getattr(manager, f"request_{action}")(run_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _run_payload(run, include_attempts=False)


@router.post("/runs/{run_id}/retry", summary="Retry a failed benchmark from its current model")
async def retry_benchmark_run(
    run_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Requeue a failed run without repeating models already accepted.

    Parameters:
        run_id: Failed benchmark execution identifier.

    Returns:
        Requeued run, positioned at the failed model and retaining its checkpoint.
    """
    return await _control_run(run_id, request, "retry")


@router.post("/runs/{run_id}/baseline", summary="Set a completed run as suite baseline")
async def baseline_benchmark_run(
    run_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Make this run the unique historical reference for its application suite."""
    return await _control_run(run_id, request, "baseline")


@router.post("/runs/{run_id}/pause", summary="Pause a benchmark run")
async def pause_benchmark_run(
    run_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Stop the current runner safely and keep its workspace for resume."""
    return await _control_run(run_id, request, "pause")


@router.post("/runs/{run_id}/resume", summary="Resume a benchmark run")
async def resume_benchmark_run(
    run_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Put a manually or automatically paused run back in the queue."""
    return await _control_run(run_id, request, "resume")


@router.post("/runs/{run_id}/cancel", summary="Cancel a benchmark run")
async def cancel_benchmark_run(
    run_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Cancel queued work or terminate the current benchmark subprocess."""
    return await _control_run(run_id, request, "cancel")


# ── Diagnóstico de fallos ────────────────────────────────────────────────

_DIAGNOSIS_FILES = {
    "report.md": "text/markdown; charset=utf-8",
    "candidates.train.jsonl": "application/x-ndjson",
    "candidates.eval.jsonl": "application/x-ndjson",
    "replays.jsonl": "application/x-ndjson",
}


class BenchmarkDiagnosisCreate(BaseModel):
    """Opciones de un diagnóstico «¿es el modelo o es cómo lo servimos?»."""

    repeats: int = Field(default=3, ge=1, le=10)
    max_cases: int = Field(default=30, ge=1, le=500)
    compare_model: str | None = Field(default=None, max_length=200)
    reference_repo: str | None = Field(default=None, max_length=200)
    allow_load: bool = False

    @field_validator("compare_model", "reference_repo")
    @classmethod
    def strip_optional(cls, value: str | None) -> str | None:
        value = (value or "").strip()
        return value or None


def _diagnosis_payload(job: dict[str, object], report: dict | None = None) -> dict[str, object]:
    request = job.get("request") or {}
    payload: dict[str, object] = {
        "id": job["id"],
        "status": job["status"],
        "phase": job.get("phase"),
        "progress": job.get("progress"),
        "error": job.get("error"),
        "createdAt": job.get("created_at"),
        "startedAt": job.get("started_at"),
        "finishedAt": job.get("finished_at"),
        "attemptId": request.get("attempt_id"),
        "runId": request.get("run_id"),
        "app": request.get("app"),
        "suite": request.get("suite"),
        "model": request.get("model"),
        "options": {
            key: request.get(key)
            for key in ("repeats", "max_cases", "compare_model", "reference_repo", "allow_load")
        },
    }
    if report is not None:
        payload["report"] = report
    return payload


@router.post(
    "/attempts/{attempt_id}/diagnoses",
    status_code=202,
    summary="Diagnose why a benchmark attempt's cases failed",
)
async def create_benchmark_diagnosis(
    attempt_id: uuid.UUID,
    request: Request,
    body: BenchmarkDiagnosisCreate | None = None,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Encola el diagnóstico de los casos fallidos de un intento completado.

    Clasifica cada fallo en plantilla, sampling, límites, cuantización/servido o
    modelo. Lo ejecuta la cola de benchmarks cuando no hay ninguno pendiente, y
    sus repeticiones entran por la cola normal de oCabra.

    Args:
        attempt_id: intento completado (``attempts[].id`` de una ejecución).
        body: ``repeats`` (repeticiones con el muestreo recomendado, 3),
            ``max_cases`` (casos repetidos como máximo, muestra estratificada,
            30), ``compare_model`` (perfil con otra cuantización para comparar),
            ``reference_repo`` (repo de HF de la ficha oficial si no se deduce)
            y ``allow_load`` (repetir aunque el modelo no esté cargado; puede
            expulsar otros modelos).

    Returns:
        El diagnóstico encolado (``status: queued``).
    """
    options = (body or BenchmarkDiagnosisCreate()).model_dump()
    try:
        job = await _manager(request).request_diagnosis(attempt_id, options)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _diagnosis_payload(job)


@router.get("/diagnoses", summary="List benchmark failure diagnoses")
async def list_benchmark_diagnoses(
    request: Request,
    attempt_id: uuid.UUID | None = None,
    _user: UserContext = Depends(require_role("model_manager")),
) -> list[dict[str, object]]:
    """Lista los diagnósticos, los más recientes primero.

    Args:
        attempt_id: solo los de ese intento.

    Returns:
        Diagnósticos sin el informe (pídelo en ``GET /diagnoses/{id}``).
    """
    jobs = await asyncio.to_thread(_manager(request).diagnoses.all)
    if attempt_id is not None:
        jobs = [
            job for job in jobs if (job.get("request") or {}).get("attempt_id") == str(attempt_id)
        ]
    return [_diagnosis_payload(job) for job in jobs]


@router.get("/diagnoses/{diagnosis_id}", summary="Read a benchmark failure diagnosis")
async def get_benchmark_diagnosis(
    diagnosis_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Devuelve el estado de un diagnóstico y, si terminó, su informe completo.

    Args:
        diagnosis_id: id del diagnóstico.

    Returns:
        Estado, progreso y ``report`` (resumen por categoría, parámetros
        efectivos frente a recomendados, sondas de plantilla y la tabla de
        casos con su evidencia).
    """
    store = _manager(request).diagnoses
    job = await asyncio.to_thread(store.load, str(diagnosis_id))
    if job is None:
        raise HTTPException(status_code=404, detail="Diagnóstico no encontrado")
    report = await asyncio.to_thread(store.report, str(diagnosis_id))
    return _diagnosis_payload(job, report)


@router.get(
    "/diagnoses/{diagnosis_id}/files/{name}",
    summary="Download a diagnosis report or training candidates",
)
async def get_benchmark_diagnosis_file(
    diagnosis_id: uuid.UUID,
    name: str,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
):
    """Descarga un fichero del diagnóstico.

    Args:
        diagnosis_id: id del diagnóstico.
        name: ``report.md``, ``candidates.train.jsonl``,
            ``candidates.eval.jsonl`` (reservados para medir, no para entrenar)
            o ``replays.jsonl``.

    Returns:
        El fichero tal cual.
    """
    from fastapi.responses import Response

    media_type = _DIAGNOSIS_FILES.get(name)
    if media_type is None:
        raise HTTPException(status_code=404, detail="Fichero no disponible")
    path = _manager(request).diagnoses.path(str(diagnosis_id)) / name
    try:
        content = await asyncio.to_thread(path.read_bytes)
    except OSError as exc:
        raise HTTPException(status_code=404, detail="Fichero no disponible") from exc
    return Response(
        content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{diagnosis_id}-{name}"'},
    )


@router.post("/diagnoses/{diagnosis_id}/cancel", summary="Cancel a benchmark failure diagnosis")
async def cancel_benchmark_diagnosis(
    diagnosis_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """Cancela un diagnóstico en cola o en curso.

    Si está repitiendo casos, se corta el script de repetición; lo hecho hasta
    ese momento queda en disco pero no se genera informe.

    Args:
        diagnosis_id: id del diagnóstico.

    Returns:
        El diagnóstico (``cancelled`` si estaba en cola; en curso pasa a
        ``cancelled`` en cuanto se detiene).
    """
    try:
        job = await _manager(request).cancel_diagnosis(str(diagnosis_id))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _diagnosis_payload(job)


@router.delete(
    "/diagnoses/{diagnosis_id}", status_code=204, summary="Delete a benchmark failure diagnosis"
)
async def delete_benchmark_diagnosis(
    diagnosis_id: uuid.UUID,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> None:
    """Borra un diagnóstico terminado con su informe y candidatos.

    Los terminados se borran también solos pasados
    ``benchmark_diagnosis_retention_days`` días (30 por defecto).

    Args:
        diagnosis_id: id del diagnóstico.

    Returns:
        Nada (204). 409 si sigue en cola o en curso: cancélalo antes.
    """
    try:
        await _manager(request).delete_diagnosis(str(diagnosis_id))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


# ── Datos guardados de cada prueba (capturas del runner y ficheros) ──────────


@router.get("/captures/summary", summary="Size of the stored benchmark data")
async def benchmark_captures_summary(
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, object]:
    """What is stored from the benchmark runs, per run and in total.

    Returns:
        ``{"totalBytes", "rawBytes", "captures", "artifacts", "runs": {run_id:
        {"captures", "artifacts", "bytes", "rawBytes"}}}``. ``bytes`` is the
        compressed size on disk, ``rawBytes`` before compressing.
    """
    from sqlalchemy import func

    from ocabra.db.benchmarks import BenchmarkArtifact, BenchmarkCapture

    runs: dict[str, dict[str, int]] = {}
    async with AsyncSessionLocal() as session:
        for table, field in ((BenchmarkCapture, "captures"), (BenchmarkArtifact, "artifacts")):
            rows = await session.execute(
                select(
                    table.run_id,
                    func.count(),
                    func.coalesce(func.sum(table.stored_bytes), 0),
                    func.coalesce(func.sum(table.raw_bytes), 0),
                ).group_by(table.run_id)
            )
            for run_id, count, stored, raw in rows:
                entry = runs.setdefault(
                    str(run_id), {"captures": 0, "artifacts": 0, "bytes": 0, "rawBytes": 0}
                )
                entry[field] += int(count)
                entry["bytes"] += int(stored)
                entry["rawBytes"] += int(raw)
    return {
        "totalBytes": sum(item["bytes"] for item in runs.values()),
        "rawBytes": sum(item["rawBytes"] for item in runs.values()),
        "captures": sum(item["captures"] for item in runs.values()),
        "artifacts": sum(item["artifacts"] for item in runs.values()),
        "runs": runs,
    }


@router.get("/runs/{run_id}/captures/export", summary="Download a run's captured exchanges")
async def export_benchmark_captures(
    run_id: uuid.UUID,
    _user: UserContext = Depends(require_role("model_manager")),
):
    """Every request the runner made in this run and its full response, as
    gzip-compressed JSON Lines (one exchange per line, oldest first).

    Each line: ``attemptId``, ``model``, ``node``, ``path``, ``status``,
    ``durationMs``, ``streamed``, ``createdAt``, ``request``, ``response``
    (``truncated`` if it went over the size cap).
    """
    import zlib

    from fastapi.responses import StreamingResponse

    from ocabra.benchmarks.capture import unpack_exchange
    from ocabra.db.benchmarks import BenchmarkCapture

    async def lines():
        # wbits 31: salida gzip, comprimida al vuelo sin cargarlo todo en memoria.
        buffer = zlib.compressobj(6, zlib.DEFLATED, 31)
        last = None
        while True:
            async with AsyncSessionLocal() as session:
                query = select(BenchmarkCapture).where(BenchmarkCapture.run_id == run_id)
                if last is not None:
                    query = query.where(
                        (BenchmarkCapture.created_at, BenchmarkCapture.id)
                        > (last.created_at, last.id)
                    )
                batch = list(
                    (
                        await session.execute(
                            query.order_by(BenchmarkCapture.created_at, BenchmarkCapture.id).limit(
                                200
                            )
                        )
                    ).scalars()
                )
            if not batch:
                break
            for row in batch:
                document = unpack_exchange(row.data)
                line = {
                    "attemptId": str(row.attempt_id) if row.attempt_id else None,
                    "model": row.model,
                    "node": row.node or "hub",
                    "path": row.path,
                    "status": row.status_code,
                    "durationMs": row.duration_ms,
                    "streamed": row.streamed,
                    "createdAt": row.created_at.isoformat(),
                    **document,
                }
                out = buffer.compress((json.dumps(line, ensure_ascii=False) + "\n").encode())
                if out:
                    yield out
            last = batch[-1]
        yield buffer.flush()

    return StreamingResponse(
        lines(),
        media_type="application/gzip",
        headers={"Content-Disposition": f'attachment; filename="benchmark-{run_id}.jsonl.gz"'},
    )


@router.get("/attempts/{attempt_id}/artifacts", summary="Download the files of an attempt")
async def download_benchmark_artifacts(
    attempt_id: uuid.UUID,
    _user: UserContext = Depends(require_role("model_manager")),
):
    """The files the suite wrote during this attempt (per-case outputs, scores,
    reports), as the ``.tar.gz`` stored when the attempt ended."""
    from fastapi.responses import Response

    from ocabra.db.benchmarks import BenchmarkArtifact

    async with AsyncSessionLocal() as session:
        row = (
            await session.execute(
                select(BenchmarkArtifact).where(BenchmarkArtifact.attempt_id == attempt_id)
            )
        ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Este intento no tiene ficheros guardados")
    return Response(
        row.data,
        media_type="application/gzip",
        headers={
            "Content-Disposition": f'attachment; filename="benchmark-attempt-{attempt_id}.tar.gz"'
        },
    )


@router.delete("/captures", summary="Delete stored benchmark data")
async def delete_benchmark_captures(
    run_id: Annotated[uuid.UUID | None, Query(alias="runId")] = None,
    _user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, int]:
    """Delete the captured exchanges and the stored files of one run, or of
    every run when ``runId`` is omitted. Results and attempts are kept.

    Returns:
        ``{"captures": n, "artifacts": n}`` deleted.
    """
    from sqlalchemy import delete

    from ocabra.db.benchmarks import BenchmarkArtifact, BenchmarkCapture

    async with AsyncSessionLocal() as session:
        deleted = {}
        for table, field in ((BenchmarkCapture, "captures"), (BenchmarkArtifact, "artifacts")):
            statement = delete(table)
            if run_id is not None:
                statement = statement.where(table.run_id == run_id)
            result = await session.execute(statement)
            deleted[field] = int(result.rowcount or 0)
        if run_id is None:
            # Lo capturado fuera de una ejecución (diagnósticos) también.
            await session.execute(delete(BenchmarkCapture).where(BenchmarkCapture.run_id.is_(None)))
        await session.commit()
    return deleted
