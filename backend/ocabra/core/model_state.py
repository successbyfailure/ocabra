"""Estado de cada modelo que lleva ModelManager (deuda-codigo#2, paso 0).

Tipos trasladados literalmente desde ``core/model_manager.py``, que los
reexporta: ``from ocabra.core.model_manager import ModelState`` sigue valiendo.
Aquí también viven ``ManagerWiring`` (los colaboradores que comparten la
fachada y sus piezas) y ``ManagerHooks`` (lo que las piezas piden a la fachada,
resuelto al llamarse). Este módulo no importa ``model_manager``.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from ocabra.backends.base import BackendCapabilities, WorkerInfo
from ocabra.core.model_ref import parse_model_ref


def _request_attribution(user) -> dict:
    """user_id/username/api_key_name of a ``UserContext`` for in-flight rows."""
    if user is None or getattr(user, "is_anonymous", False):
        return {}
    return {
        "user_id": getattr(user, "user_id", None),
        "username": getattr(user, "username", None),
        "api_key_name": getattr(user, "api_key_name", None),
    }


class ModelStatus(str, Enum):
    CONFIGURED = "configured"
    LOADING = "loading"
    LOADED = "loaded"
    UNLOADING = "unloading"
    UNLOADED = "unloaded"
    ERROR = "error"


class LoadPolicy(str, Enum):
    PIN = "pin"
    WARM = "warm"
    ON_DEMAND = "on_demand"


@dataclass
class ModelState:
    # Canonical identifier: backend/model
    model_id: str
    display_name: str
    backend_type: str
    # Backend-native identifier (without backend prefix)
    backend_model_id: str = ""
    # Logical model this deployment belongs to (``models.model_key``) and the
    # artifact it serves (see ocabra.core.artifacts). None for in-memory
    # states with no row (Ollama tags discovered but not registered).
    model_key: str | None = None
    artifact: dict | None = None
    status: ModelStatus = ModelStatus.CONFIGURED
    load_policy: LoadPolicy = LoadPolicy.ON_DEMAND
    # Only meaningful for LoadPolicy.PIN — see ocabra.db.model_config.ModelConfig
    # for the full soft-pin/hard-pin definition.
    pin_permanent: bool = False
    preferred_gpu: int | None = None
    current_gpu: list[int] = field(default_factory=list)
    vram_used_mb: int = 0
    # Host RAM (RSS of the worker process), measured once right after a
    # CPU-only load (current_gpu == []) the same way vram_used_mb is: a
    # static snapshot, not continuously polled. Backends that run on GPU
    # leave this at 0 — vram_used_mb is the number that matters for them.
    ram_used_mb: int = 0
    # VRAM the scheduler actually reserved for this load, kept separate from
    # ``vram_used_mb`` (which is max(measured, reserved), so the reservation
    # is otherwise invisible). Exposed so the UI can show real-vs-reserved:
    # when the measured figure exceeds the reservation the model is running on
    # borrowed margin, which is what produced the gemma4 CUDA OOMs.
    vram_estimate_mb: int = 0
    capabilities: BackendCapabilities = field(default_factory=BackendCapabilities)
    last_request_at: datetime | None = None
    loaded_at: datetime | None = None
    worker_info: WorkerInfo | None = None
    error_message: str | None = None
    extra_config: dict = field(default_factory=dict)
    created_at: datetime | None = None
    updated_at: datetime | None = None
    # Set by ModelManager.ensure_vram_free (services evicting on their own
    # behalf, e.g. Hunyuan/TRELLIS.2) to hold off the pressure-eviction
    # reload watcher (PIN only, see _watch_and_reload) — otherwise a PIN
    # model evicted for a multi-minute service generation just reloads
    # itself 30s later and re-fills the GPU.
    reload_suppressed_until: datetime | None = None
    # Administrative/runtime projection fields. Canonical model entries use
    # these to describe the real derived ``::<hash>`` worker without leaking
    # that implementation detail into model identity.
    runtime_phase: str | None = None
    runtime_worker_id: str | None = None
    runtime_slots: int = 1
    can_cancel_load: bool = False
    can_downsize: bool = False
    # Context changed in place (llama.cpp fork, resize_context). ``None`` when
    # the worker runs the context it was loaded with. Holds what llama-server
    # reports now (n_ctx, n_ctx_slot, n_parallel, n_ubatch, n_batch) and the
    # loaded values under "nominal". Kept out of extra_config on purpose: that
    # one can be written back to the database, and a live change is temporary.
    live_context: dict | None = None

    def __post_init__(self) -> None:
        if self.backend_model_id:
            return
        try:
            _, backend_model_id = parse_model_ref(self.model_id)
            self.backend_model_id = backend_model_id
        except ValueError:
            # Tests and in-memory fixtures may still build non-canonical ids.
            self.backend_model_id = self.model_id

    def to_dict(self) -> dict:
        registry_meta = (
            self.extra_config.get("registry_metadata")
            if isinstance(self.extra_config, dict)
            else None
        )
        if not isinstance(registry_meta, dict):
            registry_meta = None
        return {
            "model_id": self.model_id,
            "backend_model_id": self.backend_model_id,
            "display_name": self.display_name,
            "backend_type": self.backend_type,
            "status": self.status.value,
            "load_policy": self.load_policy.value,
            "pin_permanent": self.pin_permanent,
            "preferred_gpu": self.preferred_gpu,
            "current_gpu": self.current_gpu,
            "vram_used_mb": self.vram_used_mb,
            "vram_estimate_mb": self.vram_estimate_mb,
            "ram_used_mb": self.ram_used_mb,
            "capabilities": self.capabilities.to_dict(),
            "last_request_at": (self.last_request_at.isoformat() if self.last_request_at else None),
            "loaded_at": self.loaded_at.isoformat() if self.loaded_at else None,
            "error_message": self.error_message,
            "extra_config": self.extra_config,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            # Registry-side dates (release / upstream last-modified). Populated
            # by ``registry.metadata.fetch_registry_metadata`` and stored under
            # ``extra_config["registry_metadata"]``. Surfaced top-level so the
            # UI doesn't have to dig into extra_config.
            "release_date": (registry_meta or {}).get("release_date"),
            "last_updated": (registry_meta or {}).get("last_updated"),
            "metadata_fetched_at": (registry_meta or {}).get("fetched_at"),
            "runtime_phase": self.runtime_phase or self.status.value,
            "runtime_worker_id": self.runtime_worker_id,
            "runtime_slots": max(1, int(self.runtime_slots or 1)),
            "can_cancel_load": self.can_cancel_load,
            "can_downsize": self.can_downsize,
            "live_context": self.live_context,
        }


@dataclass
class ActiveRequest:
    request_id: str
    model_id: str
    started_at: float  # time.time()
    source: str = "api"
    # Optional attribution. Populated by the stats middleware when it knows
    # the caller; left None for in-process callers (chat_glue, realtime
    # session, periodic self-tests) that don't carry a UserContext.
    user_id: str | None = None
    username: str | None = None
    api_key_name: str | None = None
    # Human-friendly identifier the UI shows above the raw worker key
    # (e.g. "qwen3.8:27b" instead of "ollama/qwen3.8:27b::2bcc9dfe6014").
    profile_id: str | None = None
    # asyncio.Task of the request handler, captured when begin_request runs
    # inside the request's own task context. Used by cancel_request to
    # abort an in-flight call: cancelling the task propagates
    # ``CancelledError`` through the ``async with httpx.AsyncClient`` scope
    # that forwards to the backend, which closes the upstream connection
    # and lets Ollama/vLLM abort the generation. Only set for middleware
    # callers; in-process begin_request paths leave it None.
    task: Any = None
    # Live progress, for the "is this hung or still working" UI signal
    # (2026-10-29). ``input_tokens_estimate`` is a word-count approximation
    # from the request body (exact prompt_tokens isn't known until the
    # backend responds) — same heuristic as ``_count_input_tokens`` in
    # stats/collector.py, computed once at admission.
    # ``output_tokens_estimate``/``last_activity_at`` are updated by the
    # streaming tee in stats/collector.py (``tee_and_record``) as chunks
    # arrive, throttled to ~2/s — NOT updated for non-streaming requests
    # (there's nothing to tee until the single response body is complete).
    # A ``last_activity_at`` that stops advancing while ``started_at`` keeps
    # aging is the actual "hung" signal; the token count alone can't tell
    # the difference between "slow" and "stuck".
    input_tokens_estimate: int | None = None
    output_tokens_estimate: int | None = None
    last_activity_at: float = 0.0
    # Dashboard en vivo (2026-11-09). ``request_kind`` lo da el middleware
    # (chat, embeddings, transcripcion...); antes la fila en vuelo salia con
    # ``requestKind: null`` aunque se supiera desde la admision.
    request_kind: str | None = None
    # Del cuerpo de la peticion. Sin streaming no hay primer token ni progreso
    # que observar: la UI debe decir "procesando (estimado)" en vez de dejarla
    # eternamente en prefill. ``max_output_tokens`` alimenta la estimacion.
    streaming: bool | None = None
    max_output_tokens: int | None = None
    # The request's federation record (``request.state.federation_info``),
    # shared by reference: once routing decides, the live view shows the node.
    federation_info: dict | None = None
    # «interactive», «background» (clave de fondo, core/background_requests.py)
    # o «batch» (lotes y peers «me first»). Solo las interactivas hacen esperar
    # a las de fondo.
    request_class: str = "interactive"
    # Primer token visible (contenido o razonamiento) del stream: separa la
    # fase de prefill de la de generacion y es la base del t/s de generacion
    # en vivo. ``None`` mientras no haya llegado o si no hay streaming.
    first_token_at: float | None = None
    # Progreso real de prefill, solo para llama.cpp (``return_progress``):
    # tokens del prompt, cuantos venian de cache y cuantos lleva procesados,
    # y el tiempo que lleva el servidor con ellos. Ver
    # ``WorkerPool._strip_prompt_progress_stream``.
    prompt_tokens_total: int | None = None
    prompt_tokens_cached: int | None = None
    prompt_tokens_processed: int | None = None
    prompt_progress_ms: int | None = None
    # Se pidio progreso al backend. Si es True y aun no ha llegado ningun
    # evento, la peticion espera DENTRO del backend: llama.cpp manda un 0 % en
    # cuanto un slot empieza con el prompt, y procesa los prompts de uno en
    # uno, asi que las demas admitidas no estan en prefill aunque lo parezca
    # (visto en produccion 2026-11-09: dos peticiones "en prefill" 100 y 200 s
    # sin haber empezado).
    prompt_progress_tracked: bool = False


@dataclass
class ManagerWiring:
    """Colaboradores de ModelManager, compartidos con sus piezas.

    Un solo objeto: la fachada los expone como propiedades (``mm._gpu_manager``
    lee y escribe aquí), así que los ``set_*`` de arranque y los tests que los
    reasignan en caliente llegan a todas las piezas. Ninguna pieza debe
    guardarse una copia: se lee ``wiring.x`` en cada uso.
    """

    worker_pool: Any = None
    gpu_manager: Any = None
    gpu_scheduler: Any = None
    service_manager: Any = None
    session_registry: Any = None
    duration_estimator: Any = None
    batch_priority: Any = None


@dataclass(frozen=True)
class ManagerHooks:
    """Lo que las piezas piden a la fachada.

    Cada hook lo construye ModelManager y resuelve su destino al llamarse
    (``lambda *a, **k: self.unload(*a, **k)``): un test que sustituye
    ``mm.unload`` o parchea ``ocabra.core.model_manager.publish`` sigue
    interceptando la llamada aunque la haga otra pieza. Devuelven lo mismo que
    el destino (la misma corrutina, sin ``await`` nuevo).
    """

    unload: Callable[..., Awaitable[None]]
    publish_event: Callable[..., Awaitable[None]]
    persist_state: Callable[..., Awaitable[None]]
    alert: Callable[..., Awaitable[Any]]
    notify_listeners: Callable[..., None]
    forget_worker_pid: Callable[..., None]
    reconcile_ollama: Callable[..., Awaitable[None]]
    estimate_load_footprint: Callable[..., Awaitable[tuple[int, bool]]]
    expected_load_seconds: Callable[..., Awaitable[int | None]]
    spawn: Callable[..., Any]
    delete_keys_with_prefix: Callable[..., Awaitable[Any]]
