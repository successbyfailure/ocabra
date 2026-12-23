import asyncio
import inspect
import math
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import Enum
from threading import Lock
from typing import Any
from urllib.parse import urlparse

import psutil
import sqlalchemy as sa
import structlog

import ocabra.database as database
from ocabra.backends.base import BackendCapabilities, WorkerInfo
from ocabra.backends.llama_cpp_backend import LiveContextUnsupported
from ocabra.config import settings
from ocabra.core import artifacts as model_artifacts
from ocabra.core import observed_vram
from ocabra.core.backend_options import (
    resolve_vllm_gpu_memory_utilization,
    resolve_vllm_option,
)
from ocabra.core.background_tasks import spawn
from ocabra.core.capabilities import (
    capabilities_populated,
    configured_reasoning_default,  # noqa: F401 - re-exported for backward compatibility
    declared_capabilities,
    heal_cached_capabilities,
    resolve_context_length_fallback,
)
from ocabra.core.config_keys import normalize_case
from ocabra.core.model_manager_helpers import (
    estimate_bitnet_vram_from_config,
    estimate_llama_cpp_vram_from_config,
    estimate_vllm_vram_from_config,
    is_derived_worker_key,
    promoted_columns_from_extra_config,
    resolve_bitnet_gpu_layers,
    resolve_llama_cpp_allowed_gpus,
    resolve_llama_cpp_gpu_layers,
    resolve_llama_cpp_split_policy,
    resolve_worker_slots,
    strip_worker_suffix,
)
from ocabra.core.model_ref import (
    LLAMA_CPP_FAMILY,
    build_model_ref,
    is_llama_cpp_family,
    normalize_model_ref,
    parse_model_ref,
)
from ocabra.core.vram_arbiter import (
    LoadGateTimeoutError,
    VramArbiter,
    acquire_lock_unless,
    rank_pressure_candidates,
    wait_for_reading,
)
from ocabra.db.model_config import LogicalModel, ModelConfig
from ocabra.db.stats import ModelLoadStat
from ocabra.redis_client import (
    delete_keys_with_prefix,
    get_key,
    publish,
    publish_system_alert,
    set_key,
)

logger = structlog.get_logger(__name__)

# Slack when checking that the GPU's free figure shows what a shrink released.
_GROW_MARGIN_MB = 256
# Longest wait for an evicted worker's memory to show as free (it ends as soon
# as the reading shows it; see vram_arbiter.wait_for_reading).
_VRAM_RELEASE_MAX_S = 12.0
# Longest a whisper growth reservation stands when its growth never shows (it
# goes earlier: once the card shows the growth or the requests end).
_WHISPER_RESERVATION_TTL_S = 120.0


def _whisper_reservation_key(model_id: str) -> str:
    """GPU lock key of a whisper request's growth reservation."""
    return f"reserve:whisper:{model_id}"


def _deep_merge_dicts(base: dict, patch: dict) -> dict:
    """Recursively merge ``patch`` into a copy of ``base``.

    A nested dict value is merged key-by-key rather than replaced wholesale;
    any other value (scalar, list, None) overwrites. Keys present in
    ``base`` but absent from ``patch`` are preserved. This is what keeps a
    partial ``extra_config`` PATCH (e.g. the Models UI, which only knows
    about its own form fields) from wiping backend-managed nested fields
    like ``llama_cpp.model_path`` that were never part of the payload —
    reproduced live 2026-10-29: saving qwen3.8:27b's config from the UI
    silently dropped ``model_path``, breaking context-capacity planning for
    every subsequent request until a worker reload.

    A ``None`` value **removes** the key (JSON Merge Patch, RFC 7386): it is
    how the UI clears a field. Storing the ``null`` instead left the option
    "set to None", and every option reader (``_get_option`` & co.) returns a
    present key as-is — so clearing ``ctx_size`` in the form either kept the
    old value (when the key was omitted) or handed ``None`` to ``int()``.
    Every option currently stored as ``null`` defaults to ``None``, so this
    changes nothing for existing configs.
    """
    merged = dict(base)
    for key, value in patch.items():
        if value is None:
            merged.pop(key, None)
            continue
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = _deep_merge_dicts(existing, value)
        else:
            merged[key] = value
    return merged


# Request kinds served by single-pass encoder models (see
# ``ocabra.stats.collector._classify_request_kind``). They have no per-slot KV
# cache to exhaust, so the low-concurrency slot scaling in
# ``effective_inflight_cap`` must never apply to them. This is keyed off the
# *endpoint* rather than the model's capabilities because the endpoint is known
# with certainty at admission time, while ``ModelState.capabilities`` is only
# populated after a local load (see that method's docstring).
ENCODER_REQUEST_KINDS = frozenset(
    {"embedding", "ollama_embedding", "rerank", "pooling", "score", "classify"}
)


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


async def _measure_process_ram_mb(pid: int) -> int:
    """Best-effort RSS (resident set size) of a worker process, in MB.

    Used for CPU-only backends (no GPU VRAM to report) — mirrors how
    ``vram_used_mb`` is a one-time snapshot taken right after load, not a
    continuously live value. Never raises: a dead/inaccessible PID just
    means "unknown" (0), not a load failure.
    """

    def _read() -> int:
        try:
            return int(psutil.Process(pid).memory_info().rss / (1024 * 1024))
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            return 0

    return await asyncio.to_thread(_read)


@dataclass(frozen=True)
class RustingStrataBudget:
    gpu: int
    budget_mb: int
    free_mb: int
    releasable_mb: int
    minimum_mb: int


def rustingstrata_budget(
    gpu: int, *, free: int, releasable: int, minimum: int, most: int | None
) -> RustingStrataBudget:
    """Budget of a RustingStrata model without one set by hand, on one GPU.

    ``free``: what is free now; ``releasable``: what evicting oCabra's models
    would leave (both with the buffer and foreign processes out). It takes
    what is already free and evicts only to reach the 6144 MB it declared
    before (or its ``minimum``, when that is bigger and fits), never to fill
    the card: asking for everything releasable emptied a 24 GB GPU for any
    such model (review of backends#51). ``most`` (fixed part plus every
    expert) caps it when known: more than that the engine cannot use.
    """
    from ocabra.backends.rustingstrata_backend import FALLBACK_ESTIMATE_MB

    budget = max(free, min(FALLBACK_ESTIMATE_MB, releasable))
    if budget < minimum <= releasable:
        budget = minimum
    if most is not None:
        budget = min(budget, max(most, minimum))
    return RustingStrataBudget(
        gpu=gpu,
        budget_mb=max(0, budget),
        free_mb=free,
        releasable_mb=releasable,
        minimum_mb=minimum,
    )


@dataclass
class _LoadPlacement:
    """Placement resolved inside the load gate, before admission (REF-05).

    Named seam carved out of :meth:`ModelManager._load_model` with no change in
    behaviour: carries the forced-GPU constraints, the base-placement
    allowances and the observed-VRAM fingerprint between
    ``_resolve_load_placement`` and the rest of the load. ``vram_needed`` may
    have been raised to a measured footprint (``observed_vram``)."""

    vram_needed: int
    required_gpu_indices: list[int] | None
    required_gpu_vram_mb: dict[int, int] | None
    base_allowed_gpus: list[int] | None
    base_allow_split: bool
    observed_fingerprint: str | None
    # Automatic multi-GPU split (preset ``placement.auto``) that admission may
    # adapt to the free VRAM: {"order": [...], "ratios": [...]}.
    split_rebalance: dict | None = None
    # ``vram_needed`` was raised to what this exact configuration was measured
    # to hold (``observed_vram``), so it is a reading, not the formula.
    raised_to_observed: bool = False


#: Headroom on top of the vision projector's cost when making room for it:
#: the encoder's compute buffers for the first image.
_VISION_ROOM_MARGIN_MB = 512


class ModelManager:
    def __init__(self, worker_pool, gpu_manager=None, gpu_scheduler=None) -> None:
        self._worker_pool = worker_pool
        # Automatic multi-GPU splits adapted to the free VRAM, per model
        # (core/split_rebalance): reused by the next loads for a while.
        self._rebalanced_splits: dict[str, dict] = {}
        self._gpu_manager = gpu_manager
        self._gpu_scheduler = gpu_scheduler
        self._service_manager = None
        self._states: dict[str, ModelState] = {}
        self._load_locks: dict[str, asyncio.Lock] = {}
        # Global gate around GPU admission and ``backend.load()`` to serialise
        # cross-backend starts. Ollama's ``llama-server`` GPU discovery has a
        # hardcoded
        # watchdog that trips when other CUDA processes are booting in
        # parallel (torch/diffusers workers); the failure surfaces as
        # ``context deadline exceeded`` and the load hangs for minutes. A
        # single mutex from admission through the final LOADED transition keeps
        # parallel starts from stepping on each other and prevents stale VRAM
        # decisions. The per-model lock above still covers concurrent requests
        # for the same model.
        # The gate is the VRAM arbiter's mutex (core/vram_arbiter.py): every
        # other VRAM-changing operation outside a load (manual unload,
        # ensure_vram_free, the shrinks of make_room_for_whisper/vision, the
        # VRAM watchdog) takes it too. See docs/tasks/vram-arbiter-plan.md.
        self._arbiter = VramArbiter()
        self._backend_load_gate: asyncio.Lock = self._arbiter.lock
        # Counters exposed to clients so they can render meaningful hints
        # instead of a spinner during cold starts.
        # ``_load_queue_waiters``: how many loads are currently blocked
        # behind the backend gate (excluding the one holding it).
        # ``_load_in_progress``: model_id set of loads currently active.
        self._load_queue_waiters: int = 0
        self._load_in_progress: set[str] = set()
        # Instante (time.time()) en que empezó cada carga en curso: para el
        # "cargando · 32 s de ~45 s" del dashboard.
        self._load_started_at: dict[str, float] = {}
        # model_id -> epoch of the last preferred-GPU move (cooldown).
        self._preferred_gpu_move_at: dict[str, float] = {}
        # model_id -> monotonic time a background load gave up for lack of free
        # VRAM (core/background_requests.py); see background_load_gave_up.
        self._background_gave_up_at: dict[str, float] = {}
        # Exact task owning each load, so an administrator can cancel a cold
        # start without guessing which user request triggered the derived
        # runtime. Entries are removed in _load_model's finally block.
        self._load_tasks: dict[str, asyncio.Task] = {}
        # Canonical model id -> capacity transition. Loading/unloading remain
        # represented by ModelStatus; only elastic changes need a distinct
        # phase for the UI.
        self._runtime_transitions: dict[str, str] = {}
        # Modelos con un vigilante de recarga de PIN en marcha, para no
        # arrancar dos (un unload puede notificarse por dos vias).
        self._pin_reload_watchers: set[str] = set()
        self._persisted_model_ids: set[str] = set()
        # model_key → default backend (``models.default_backend``); kept in sync
        # by set_default_backend().
        self._default_backends: dict[str, str] = {}
        self._event_listeners: list[Callable[[dict], Awaitable[None]]] = []
        # In-flight request tracking
        self._in_flight: dict[str, int] = {}
        self._in_flight_lock = Lock()
        # Models a background load brought in and that no other class of
        # request has used since: a later background load may unload them
        # when idle (``_make_room_for_background``). Anything else touching
        # them (an interactive request, a batch, an interactive load) takes
        # them out for good.
        self._background_only: set[str] = set()
        # Models an eviction has claimed (see ``claim_for_eviction``): taken
        # under ``_in_flight_lock`` only when nothing is in flight, so requests
        # admitted afterwards wait for the unload instead of reaching a worker
        # that is about to be killed.
        self._eviction_claims: set[str] = set()
        # Requests admitted on a claimed model that wait in ``ensure_loaded``
        # for the unload (``begin_claim_wait``): in flight but not on the
        # worker. A context change made under the claim must not wait for
        # them, or both wait for each other until the drain timeout (30 s per
        # cycle in the gemma4/ornith ping-pong of 2026-11-19).
        self._claim_waiters: dict[str, int] = {}
        # model_id -> time.monotonic() when its last request ended; the
        # follow-up grace (``_followup_grace``) counts from there.
        self._went_idle_at: dict[str, float] = {}
        # A model just loaded, until its first request arrives or
        # ``eviction_fresh_load_grace_s`` pass: not claimable for eviction.
        self._fresh_until: dict[str, float] = {}
        # Model churn statistics (core/model_churn.py): requests served since
        # the model loaded, and the model an eviction made room for.
        self._served_since_load: dict[str, int] = {}
        self._evicted_for: dict[str, str] = {}
        self._active_requests: dict[str, ActiveRequest] = {}  # request_id -> ActiveRequest
        # model_id -> blocking service_id, for requests parked in
        # _wait_for_service_gpu_and_retry_load (see _deps.py). Surfaced via
        # /ocabra/status so the frontend badge can show "esperando a que
        # <service> termine" instead of those requests looking like nothing
        # is happening for minutes at a time.
        self._service_gpu_waiters: dict[str, str] = {}
        # model_id -> model_id it's currently drain-waiting to evict (see
        # _assign_gpus_for_load's pressure_eviction_drain_wait). Surfaced via
        # /ocabra/models/activity so the live-progress card can say "esperando
        # a que <X> libere la GPU" instead of an undifferentiated "esperando
        # salida" that looks identical to a genuine hang. 2026-10-29 — added
        # after repeatedly having to grep docker logs by hand to tell apart
        # cold-load / prompt-eval / GPU-eviction-wait during gemma4<->qwen3.8
        # contention investigations that day.
        self._eviction_wait_for: dict[str, str] = {}
        self._timeout_counts: dict[str, int] = {}  # model_id -> timeout count
        self._busy_watchdog_task: asyncio.Task | None = None
        self._pin_autoload_task: asyncio.Task | None = None
        # Resolves a PIN model to the worker its requests actually use (the
        # default runtime preset's ``model::hash``), preparing that derived
        # state. Set at startup once the profile registry exists (main.py);
        # None means "load the model itself".
        self.pin_worker_resolver: Callable[[str], Awaitable[str]] | None = None
        self._vram_watchdog_task: asyncio.Task | None = None
        self._stopped: bool = False
        # Cache of expected load times (seconds) keyed by model_id.
        # Value is (cached_at_monotonic, seconds | None). TTL: 5 minutes.
        self._expected_load_cache: dict[str, tuple[float, int | None]] = {}
        self._expected_load_cache_ttl_s: float = 300.0
        # model_id -> (resolved_at, num_ctx cap) for Ollama use-case clamping
        self._ollama_ctx_cap_cache: dict[str, tuple[float, int | None]] = {}
        # Canonical model_ids (no ``::<hash>`` suffix) currently under
        # maintenance — see set_maintenance(). In-memory only: a maintenance
        # window is a short-lived operational state, not configuration worth
        # persisting across a restart.
        self._maintenance_models: set[str] = set()
        # Last llama-fit projection per model, for _calibrate_after_load.
        self._last_projection: dict[str, dict] = {}
        # Shrunk llama.cpp workers with an idle regrow check in flight.
        self._regrow_pending: set[str] = set()
        # Loaded workers that answered "not supported" (started without
        # --props, e.g. embeddings); forgotten when they unload.
        self._live_context_unsupported: set[str] = set()
        # (model_id, gpu) -> MB shrinking that worker to the floor would free
        # there, measured by the last _try_shrink_for_space that fell short.
        self._shrink_capacity: dict[tuple[str, int], int] = {}
        # Last time each whisper worker was asked to diarize (time.monotonic()).
        # Its diarizer stays loaded until whisper_diarizer_idle_unload_s
        # without use, so within that window its memory is already taken.
        self._whisper_diarized_at: dict[str, float] = {}
        # Late-bound collaborators (set_session_registry, set_duration_estimator,
        # set_batch_priority). Declared here so a manager they were never wired
        # into (tests, degraded startup) reads None instead of relying on
        # getattr defaults at every use.
        self._session_registry = None
        self._duration_estimator = None
        self._batch_priority = None
        # Task currently holding each model's load lock (the gate's owner is
        # tracked by the arbiter). Lets a path that already holds one re-enter
        # it (an eviction inside a load calling unload() or evict_for_whisper)
        # instead of deadlocking on a non-reentrant asyncio.Lock.
        self._load_lock_owners: dict[str, asyncio.Task] = {}
        # model_id -> loop time by which the load of that model must stop
        # waiting for busy eviction candidates to drain. One budget for the
        # whole load, not one per candidate (see _drain_wait_budget_s).
        self._drain_deadlines: dict[str, float] = {}
        # whisper model_id -> growth reservation made by make_room_for_whisper
        # ({"gpu", "mb", "used_at", "deadline"}), written as the GPU lock
        # ``reserve:whisper:<model_id>`` until the growth shows up.
        self._whisper_reservations: dict[str, dict[str, Any]] = {}

    @asynccontextmanager
    async def _acquire_load_gate(self, purpose: str = "load"):
        """Acquire ``_backend_load_gate`` with a bounded wait.

        The gate is held for the full admission+eviction+start sequence of
        one model load (see ``_load_model``). If the load currently holding
        it is stuck evicting a wedged backend (e.g. an Ollama runner that
        stopped responding but never freed its VRAM), every other model's
        load used to wait on this lock forever — no error, no 503, just an
        in-flight request that never resolves. Bound the wait to the same
        budget the eviction cascade itself already uses
        (``max_drain_timeout_s``) so a stuck neighbour surfaces as a clear,
        catchable timeout instead of an invisible hang.

        Reentrant for the task that already holds it: evictions running inside
        a load (and ``evict_for_whisper``, which takes the gate itself) must not
        deadlock against their own caller.

        Raises:
            LoadGateTimeoutError: the wait ran out (retryable).
        """
        async with self._arbiter.hold(
            timeout_s=max(1, int(settings.max_drain_timeout_s)), purpose=purpose
        ):
            yield

    @asynccontextmanager
    async def _try_load_gate(self, purpose: str = "evict"):
        """Take the load gate only if no load is running; yields whether held.

        For request-path evictions (``evict_for_whisper``) that must not run
        while a load is evicting/admitting with its own VRAM figures, but also
        must not queue behind it: the request is in flight while it waits, and
        a load draining that very model would wait on it in turn.
        """
        async with self._arbiter.try_hold(purpose=purpose) as held:
            yield held

    @asynccontextmanager
    async def _arbiter_for_request(self, model_id: str, purpose: str):
        """The gate for a VRAM change made on behalf of a request in flight on
        ``model_id`` (vision projector, whisper growth). Yields whether held.

        Waits like a load would, except when the gate's owner is waiting for
        ``model_id``'s requests to drain: this request is one of them, so
        waiting on would only hold both until the timeouts. If that drain is
        the one before evicting ``model_id``, the request borrows the arbiter
        (``VramArbiter.lend``) and goes ahead: the owner measures nothing
        while it drains and the eviction gives back whatever this took. Any
        other drain (a live resize of this same worker) still yields
        ``False``. The wait is bounded by ``pressure_eviction_drain_timeout_s``
        — no longer than a load would wait for this request — and running out
        also yields ``False``.
        """
        if self._holds_load_gate():
            yield True
            return
        async with self._arbiter.hold(
            timeout_s=max(1, int(settings.pressure_eviction_drain_timeout_s)),
            purpose=purpose,
            abort_if=lambda: self._arbiter.is_waiting_on(model_id),
            timeout_yields_false=True,
        ) as held:
            if held:
                yield True
                return
        with self._arbiter.lend(model_id) as lent:
            if lent:
                logger.info("vram_arbiter_lent", model_id=model_id, purpose=purpose)
            yield lent

    def _holds_load_gate(self) -> bool:
        return self._arbiter.held_by_current()

    def _load_gate_busy(self) -> bool:
        """Some *other* task holds the load gate (a load/eviction is running)."""
        return self._arbiter.busy()

    @asynccontextmanager
    async def _acquire_model_load_lock(
        self, model_id: str, *, abort_if: Callable[[], bool] | None = None
    ):
        """Acquire this model's own load lock with the same bounded wait
        ``_acquire_load_gate`` already has for the cross-backend gate — see
        that docstring for the failure mode this prevents.

        Confirmed live 2026-10-30: a llama.cpp worker process came up and
        grabbed VRAM but never answered its own health check, past every
        bounded sub-step inside the load sequence (the backend's own
        ``_wait_for_startup`` timeout, ``_acquire_load_gate``'s bound) —
        something left the coroutine holding THIS model's lock stuck
        regardless. Every subsequent load of the SAME model then queued on
        a bare ``asyncio.Lock()`` with no timeout at all, forever — no
        error, no 503, nothing logged. Only a full process restart (which
        resets every in-memory asyncio lock) cleared it. Bounding this one
        the same way turns that into a catchable, retryable timeout instead.

        Reentrant for the task that already holds it. ``abort_if`` is polled
        while waiting: when it turns true the wait is abandoned and the
        context yields ``False`` without holding the lock (``unload`` uses it to
        give up once the model is LOADING/UNLOADING under someone else — the
        same no-op it always was for those states, and what keeps an eviction
        inside the gate from waiting on a load that is itself waiting for the
        gate). Otherwise yields ``True``.

        Raises:
            LoadGateTimeoutError: the wait ran out (retryable).
        """
        current = asyncio.current_task()
        if current is not None and self._load_lock_owners.get(model_id) is current:
            yield True
            return
        lock = self._load_locks.setdefault(model_id, asyncio.Lock())
        timeout_s = max(1, int(settings.max_drain_timeout_s))
        if abort_if is None:
            try:
                await asyncio.wait_for(lock.acquire(), timeout=timeout_s)
            except TimeoutError as exc:
                raise LoadGateTimeoutError(
                    f"Timed out waiting for '{model_id}'s own load lock — a previous "
                    "load/unload of this model is still holding it"
                ) from exc
        else:
            acquired = await self._acquire_lock_unless(lock, abort_if, timeout_s)
            if acquired is None:
                raise LoadGateTimeoutError(
                    f"Timed out waiting for '{model_id}'s own load lock — a previous "
                    "load/unload of this model is still holding it"
                )
            if not acquired:
                yield False
                return
        if current is not None:
            self._load_lock_owners[model_id] = current
        try:
            yield True
        finally:
            if self._load_lock_owners.get(model_id) is current:
                self._load_lock_owners.pop(model_id, None)
            lock.release()

    @staticmethod
    async def _acquire_lock_unless(
        lock: asyncio.Lock, abort_if: Callable[[], bool], timeout_s: float
    ) -> bool | None:
        """See :func:`ocabra.core.vram_arbiter.acquire_lock_unless`."""
        return await acquire_lock_unless(lock, abort_if, timeout_s)

    def begin_request(self, model_id: str, *, source: str = "api", user=None) -> str:
        """Mark one request as in-flight. Returns request_id.

        ``user`` (a ``UserContext``) attributes the request, so the dashboard's
        live requests show who is behind it. The handlers that call this
        directly (audio, images, video, realtime, agent runs) are the ones the
        stats middleware does not admit itself, and without it their rows
        showed up as "anónimo".
        """
        # La clase de la clave viaja también por aquí: transcripciones
        # multipart, imágenes, vídeo… no pasan por la admisión del middleware, y
        # sin esto una petición «de fondo» contaba como interactiva y frenaba a
        # las demás de fondo (07/12: el filtro STT de un trabajo de palabras de
        # activación paraba sus propios clones de la misma GPU).
        request_class = getattr(user, "request_class", None) if user is not None else None
        request_id = self.try_begin_request(
            model_id,
            max_inflight=0,
            source=source,
            request_class=request_class if request_class == "background" else "interactive",
            **_request_attribution(user),
        )
        assert request_id is not None  # max_inflight<=0 never rejects
        return request_id

    def annotate_request(self, request_id: str, user) -> None:
        """Attribute an admitted request to ``user`` if it has no owner yet.

        Admission only identifies API keys; a browser-session upload reaches
        the handler with its ``UserContext`` but was admitted anonymously, so
        the dashboard showed it as "anónimo" (REF-08 follow-up).
        """
        fields = _request_attribution(user)
        if not request_id or not fields:
            return
        with self._in_flight_lock:
            active = self._active_requests.get(request_id)
            if active is None or active.user_id or active.username:
                return
            for name, value in fields.items():
                setattr(active, name, value)

    def rebind_request(self, request_id: str, old_model_id: str, new_model_id: str) -> None:
        """Move an admitted request from its public key to the resolved runtime."""

        if not request_id or old_model_id == new_model_id:
            return
        with self._in_flight_lock:
            active = self._active_requests.get(request_id)
            if active is None or active.model_id != old_model_id:
                return
            old_count = self._in_flight.get(old_model_id, 0)
            if old_count <= 1:
                self._in_flight.pop(old_model_id, None)
            else:
                self._in_flight[old_model_id] = old_count - 1
            self._in_flight[new_model_id] = self._in_flight.get(new_model_id, 0) + 1
            self._fresh_until.pop(new_model_id, None)
            if new_model_id in self._served_since_load:
                self._served_since_load[new_model_id] += 1
            active.model_id = new_model_id

    def cancel_request(self, request_id: str) -> dict | None:
        """Cancel an in-flight request by its id.

        Returns a dict with the cancelled request's metadata (for audit
        logs) or ``None`` if the id is unknown. The actual cancellation is
        best-effort: it schedules ``task.cancel()`` on the handler, which
        propagates ``CancelledError`` through the request's own
        ``async with`` scopes. If the task hasn't captured a handler
        (in-process callers), we still clear the in-flight slot so the
        counter doesn't leak.
        """
        with self._in_flight_lock:
            active = self._active_requests.get(request_id)
            if active is None:
                return None
            task = active.task
            audit = {
                "request_id": request_id,
                "model_id": active.model_id,
                "profile_id": active.profile_id,
                "user_id": active.user_id,
                "username": active.username,
                "api_key_name": active.api_key_name,
                "started_at": active.started_at,
                "had_task": task is not None,
            }
        if task is not None:
            try:
                task.cancel()
            except Exception:  # noqa: BLE001 — never raise from cancel
                pass
        return audit

    def effective_inflight_cap(
        self,
        model_id: str,
        max_inflight: int,
        *,
        request_kind: str | None = None,
        remote_bound: bool = False,
    ) -> int:
        """Scale ``max_inflight`` down for models with few concurrency slots.

        ``max_inflight`` is a flat ceiling shared by every model regardless of
        how many requests its worker can actually run at once. A single-slot
        worker (most Ollama models) would otherwise accept requests up to
        that flat number, each just adding to a serial queue with no
        rejection — a burst promises everyone several minutes of silent
        waiting instead of a prompt 429. Looks up the same
        ``_runtime.parallelism`` value ``/stats/recent`` uses for queue
        position; models without that metadata are treated as 1 slot.

        That 1-slot fallback assumes a generative model with a handful of
        KV-cache slots, which doesn't hold for single-pass encoder models
        (embeddings/pooling/rerank/classification/score) — they have no
        per-slot KV cache to exhaust and Ollama/vLLM genuinely serve many of
        these concurrently. Reproduced live 2026-10-29: an anonymous caller
        fired ~15 parallel embedding requests at qwen3-embedding:8b (no
        ``_runtime`` metadata recorded, model was unloaded) and ~91 got
        rejected with 429 against a cap of only 4. For these, skip the
        per-slot scaling entirely and use the flat ``max_inflight`` ceiling.

        ``capabilities`` alone turned out not to be a dependable signal: it is
        only populated by a local load (or restored from the Redis cache of a
        past one), so a model that only ever executes on a federation peer
        keeps an all-false default and silently fell back to the 4-concurrent
        generative cap. ``request_kind`` (the endpoint, see
        ``ENCODER_REQUEST_KINDS``) is therefore checked first; the capability
        test stays as the fallback for callers that have no request kind to
        offer, such as the Batches runner.
        """
        if max_inflight <= 0:
            return max_inflight
        # Primary signal: the endpoint being called. Always available, and
        # correct even for a model that has never been loaded in this process
        # — notably one served by a federation peer, whose local ModelState
        # stays CONFIGURED with all-false capabilities forever. Without this,
        # the remote-only reranker was admitted at 1 slot x max_queued_per_slot
        # = 4 concurrent and rejected the rest with 429 (found 2026-11-06).
        if remote_bound:
            # Headed for a federation peer (see
            # ``stats.collector._request_bound_for_peer``). The slot scaling
            # below models a *local* worker's KV cache, which this request
            # will never touch, and the peer applies its own admission
            # control. Without this, a generative model that only runs on a
            # peer inherits the 1-slot assumption and is throttled to 4
            # concurrent requests however much headroom the peer has.
            return max_inflight
        if request_kind is not None and request_kind in ENCODER_REQUEST_KINDS:
            return max_inflight
        canonical = self._canonical_runtime_model_id(model_id)
        state = self._states.get(canonical) or self._states.get(model_id)
        if state is not None and state.capabilities is not None:
            caps = state.capabilities
            if caps.embeddings or caps.pooling or caps.rerank or caps.classification or caps.score:
                return max_inflight
        # Shared with the fair-share gate (see resolve_worker_slots). This used
        # to read only ``_runtime.parallelism`` and otherwise assume 1 slot,
        # while the gate already fell back to the configured llama.cpp
        # ``parallel_slots``. Since only the runtime-preset coordinator writes
        # ``_runtime.parallelism``, every llama.cpp model without a preset
        # ladder got a 4-slot gate and an admission cap of 4 — the 5th
        # concurrent request was rejected with 429 while three slots sat idle.
        slots = (resolve_worker_slots(state) or 1) if state is not None else 1
        per_slot_cap = max(1, int(settings.max_queued_per_slot))
        return min(max_inflight, slots * per_slot_cap)

    def set_maintenance(self, model_id: str, enabled: bool) -> None:
        """Pause/resume admission of *new* requests for a model, keyed by its
        canonical id (no ``::<hash>`` suffix) so it covers every derived
        worker key. Requests already in flight are untouched — this only
        gates ``try_begin_request``, called before a request is admitted.
        """
        canonical = self._canonical_runtime_model_id(model_id)
        if enabled:
            self._maintenance_models.add(canonical)
        else:
            self._maintenance_models.discard(canonical)

    def is_in_maintenance(self, model_id: str) -> bool:
        return self._canonical_runtime_model_id(model_id) in self._maintenance_models

    def try_begin_request(
        self,
        model_id: str,
        max_inflight: int,
        *,
        source: str = "api",
        user_id: str | None = None,
        username: str | None = None,
        api_key_name: str | None = None,
        profile_id: str | None = None,
        input_tokens_estimate: int | None = None,
        request_kind: str | None = None,
        remote_bound: bool = False,
        streaming: bool | None = None,
        max_output_tokens: int | None = None,
        federation_info: dict | None = None,
        request_class: str = "interactive",
    ) -> str | None:
        """Admission control: mark one request in-flight, or return None when the
        model already has ``max_inflight`` requests running (so the caller can
        reject with 429 instead of letting a flood pile up on one worker).
        ``max_inflight <= 0`` disables the cap. The effective cap is scaled
        down for low-concurrency workers — see ``effective_inflight_cap``.

        Attribution metadata is optional: the stats middleware populates it so
        the ``/stats/recent`` endpoint can render the caller next to the in
        -flight row, instead of showing "anónimo" while the request is still
        running.
        """
        effective_max = self.effective_inflight_cap(
            model_id, max_inflight, request_kind=request_kind, remote_bound=remote_bound
        )
        with self._in_flight_lock:
            current = self._in_flight.get(model_id, 0)
            if effective_max > 0 and current >= effective_max:
                return None
            if request_class != "background":
                self._background_only.discard(model_id)
                self._background_only.discard(self._canonical_runtime_model_id(model_id))
            request_id = str(uuid.uuid4())
            self._in_flight[model_id] = current + 1
            self._fresh_until.pop(model_id, None)
            if model_id in self._served_since_load:
                self._served_since_load[model_id] += 1
            # Capture the asyncio task owning this request so a later
            # ``cancel_request`` can abort it. Safe when called from a
            # synchronous admission path (returns None).
            try:
                owning_task = asyncio.current_task()
            except RuntimeError:
                owning_task = None
            now = time.time()
            from ocabra.core import privacy

            zero = privacy.zero_data()  # who asked is not kept (user_id stays for fairness)
            self._active_requests[request_id] = ActiveRequest(
                request_id=request_id,
                model_id=model_id,
                started_at=now,
                source=source,
                user_id=user_id,
                username=None if zero else username,
                api_key_name=None if zero else api_key_name,
                profile_id=profile_id,
                task=owning_task,
                input_tokens_estimate=input_tokens_estimate,
                last_activity_at=now,
                request_kind=request_kind,
                streaming=streaming,
                max_output_tokens=max_output_tokens,
                federation_info=federation_info,
                request_class=request_class,
            )
        # Bloque 20 — track start on the estimator so
        # ``in_flight_remaining`` returns useful numbers for the dynamic
        # drain grace in pressure_eviction. Only the FIRST concurrent
        # request per model triggers a fresh timer; nested requests reuse
        # it since the estimator's ``mark_start`` overwrites.
        if current == 0:
            self.mark_request_start(model_id)
        return request_id

    def inflight_count(self, model_id: str) -> int:
        with self._in_flight_lock:
            return self._in_flight.get(model_id, 0)

    def update_request_progress(
        self, request_id: str, *, output_tokens_estimate: int | None
    ) -> None:
        """Called from the streaming tee (stats/collector.py:tee_and_record)
        as response chunks arrive, throttled to a few times per second. A
        no-op if the request already finished (cancelled/evicted) between
        the throttle check and this call — there's nothing left to update.
        """
        with self._in_flight_lock:
            req = self._active_requests.get(request_id)
            if req is None:
                return
            now = time.time()
            req.output_tokens_estimate = output_tokens_estimate
            req.last_activity_at = now
            if req.first_token_at is None and output_tokens_estimate:
                req.first_token_at = now

    def mark_request_first_token(self, request_id: str) -> None:
        """Fija el instante del primer token si aun no lo estaba.

        Lo llama el tee de streaming en cuanto ve el primer token, sin esperar
        al muestreo de ~2 Hz de ``update_request_progress``: con un prompt
        corto la fase de prefill puede durar menos que ese intervalo.
        """
        with self._in_flight_lock:
            req = self._active_requests.get(request_id)
            if req is not None and req.first_token_at is None:
                req.first_token_at = time.time()
                req.last_activity_at = req.first_token_at

    def update_prompt_progress(
        self,
        request_id: str,
        *,
        total: int | None,
        cached: int | None,
        processed: int | None,
        elapsed_ms: int | None,
    ) -> None:
        """Progreso de prefill emitido por el backend (llama.cpp).

        No-op si la peticion ya termino. Cuenta como actividad: durante un
        prefill largo no llega ningun token, y sin esto la peticion pareceria
        colgada. Con ``total=None`` solo registra que se ha pedido progreso
        (lo llama WorkerPool al abrir el stream).
        """
        with self._in_flight_lock:
            req = self._active_requests.get(request_id)
            if req is None:
                return
            req.prompt_progress_tracked = True
            if total is None:
                return
            req.prompt_tokens_total = total
            req.prompt_tokens_cached = cached
            req.prompt_tokens_processed = processed
            req.prompt_progress_ms = elapsed_ms
            req.last_activity_at = time.time()

    def load_started_at(self, model_id: str) -> float | None:
        """Cuándo empezó la carga en curso de ``model_id`` (o None)."""
        return self._load_started_at.get(model_id)

    def service_gpu_blocker(self, model_id: str) -> str | None:
        """Servicio que retiene la GPU que espera ``model_id``, si espera."""
        return (getattr(self, "_service_gpu_waiters", None) or {}).get(model_id)

    def get_load_phase(self, model_id: str) -> tuple[str, str | None]:
        """Current load phase for ``model_id``, for the live-progress UI's
        "esperando salida" indicator — distinguishes a cold load, waiting to
        evict a busy neighbour, or an actually-loaded worker just still
        processing a request.

        Returns ``(phase, detail)`` where ``phase`` is one of:
          - ``"loading"``: worker process starting / health-checking.
          - ``"waiting_for_gpu"``: blocked in pressure-eviction drain-wait;
            ``detail`` is the model_id it's waiting to evict.
          - ``"ready"``: the worker is LOADED — any further wait is request
            processing (prompt-eval or generation), not a loading phase.

        2026-10-29: added after repeatedly having to grep docker logs by
        hand during gemma4<->qwen3.8 contention investigations to tell a
        cold load apart from an eviction wait apart from a huge prompt
        still being evaluated — all three looked identical as "esperando
        salida" with nothing but elapsed time to go on.
        """
        evicting = self._eviction_wait_for.get(model_id)
        if evicting:
            return "waiting_for_gpu", evicting
        state = self._states.get(model_id)
        if state is not None and state.status == ModelStatus.LOADING:
            return "loading", None
        return "ready", None

    async def _monitor_load_vram_progress(self, model_id: str, gpu_indices: list[int]) -> None:
        """Runs concurrently with a `backend.load()` call, sampling VRAM/
        utilization every 5s on the GPUs the load is targeting. Warns once
        if VRAM stops growing AND utilization stays near 0% for ~15s+ while
        the load is still in progress — the exact pattern observed live on
        2026-10-27 (VRAM pinned at 256MB, 0% GPU util, high host CPU),
        suspected host-memory-pressure mlock() stall on a large mmap region
        but never confirmed. Cancelled by the caller once `backend.load()`
        returns, success or failure — a plain concurrent task, not a
        correctness gate.
        """
        last_used_mb: dict[int, int] = {}
        stall_samples = 0
        warned = False
        while True:
            await asyncio.sleep(5)
            stalled_this_round = True
            for idx in gpu_indices:
                try:
                    gpu_state = await self._gpu_manager.get_state(idx)
                except Exception:  # noqa: BLE001
                    stalled_this_round = False
                    continue
                if settings.debug_log_load_vram_samples:
                    logger.info(
                        "llama_cpp_load_vram_sample",
                        model_id=model_id,
                        gpu_index=idx,
                        used_vram_mb=gpu_state.used_vram_mb,
                        utilization_pct=gpu_state.utilization_pct,
                    )
                grew = gpu_state.used_vram_mb > last_used_mb.get(idx, 0)
                last_used_mb[idx] = gpu_state.used_vram_mb
                if grew or gpu_state.utilization_pct > 5:
                    stalled_this_round = False
            if stalled_this_round:
                stall_samples += 1
            else:
                stall_samples = 0
            if stall_samples >= 3 and not warned:
                warned = True
                logger.warning(
                    "model_load_appears_stalled",
                    model_id=model_id,
                    gpu_indices=gpu_indices,
                    used_vram_mb=last_used_mb,
                    stalled_seconds=stall_samples * 5,
                )

    def active_requests_snapshot(self) -> list[ActiveRequest]:
        """Copy of currently in-flight requests — for surfacing "processing,
        not yet in request_stats" rows next to completed ones (see
        /ocabra/stats/recent). request_stats only gets a row once a request
        finishes, so without this a request that's been running for minutes
        is invisible everywhere except the raw /ocabra/models/activity count.
        """
        with self._in_flight_lock:
            return list(self._active_requests.values())

    def inflight_snapshot(self) -> dict[str, int]:
        """Copy of the in-flight counters keyed by whatever id begin_request saw
        (raw request model / worker key). Callers reconcile against model states."""
        with self._in_flight_lock:
            return {k: v for k, v in self._in_flight.items() if v > 0}

    def active_request_ages(self) -> dict[str, float]:
        """Age (seconds) of the oldest in-flight request per model key — feeds a
        'stuck request' indicator (compared against busy_timeout_seconds)."""
        now = time.time()
        ages: dict[str, float] = {}
        with self._in_flight_lock:
            for req in self._active_requests.values():
                age = now - req.started_at
                if age > ages.get(req.model_id, -1.0):
                    ages[req.model_id] = age
        return ages

    def activity_sources(self) -> dict[str, dict[str, int]]:
        """Count active requests per model and origin."""
        sources: dict[str, dict[str, int]] = {}
        with self._in_flight_lock:
            for request in self._active_requests.values():
                by_source = sources.setdefault(request.model_id, {})
                by_source[request.source] = by_source.get(request.source, 0) + 1
        return sources

    async def resolve_ollama_num_ctx_cap(self, model_id: str) -> int | None:
        """num_ctx cap for an Ollama model.

        Never above the global ``ollama_max_context``: a client ``num_ctx``
        larger than that would make the shared daemon reload the model with a
        KV it was never sized for. Below it, the model's own ``ollama.num_ctx``
        or ``use_case`` context (``max`` resolved to what fits the target GPU,
        cached briefly) lowers the cap further.
        """
        state = self._states.get(model_id)
        if not state or state.backend_type != "ollama":
            return None
        cap = await self._resolve_ollama_num_ctx_cap(model_id, state)
        global_max = int(settings.ollama_max_context)
        return min(cap, global_max) if cap else global_max

    async def _resolve_ollama_num_ctx_cap(self, model_id: str, state: "ModelState") -> int | None:
        extra = state.extra_config if isinstance(state.extra_config, dict) else {}
        own = extra.get("ollama") if isinstance(extra.get("ollama"), dict) else {}
        num_ctx = own.get("num_ctx")
        if isinstance(num_ctx, int) and not isinstance(num_ctx, bool) and num_ctx > 0:
            return num_ctx
        uc = extra.get("use_case")
        if not isinstance(uc, dict):
            return None
        ctx = uc.get("context")
        if isinstance(ctx, int) and ctx > 0:
            return ctx

        now = time.time()
        cached = self._ollama_ctx_cap_cache.get(model_id)
        if cached and now - cached[0] < 60.0:
            return cached[1]
        cap: int | None = None
        try:
            gpu_states = await self._gpu_manager.get_all_states() if self._gpu_manager else []
            if gpu_states:
                idx = (
                    state.preferred_gpu
                    if state.preferred_gpu is not None
                    else max(gpu_states, key=lambda g: g.total_vram_mb).index
                )
                tgt = next((g for g in gpu_states if g.index == idx), None)
                if tgt:
                    from ocabra.core.vram_capacity import resolve_use_case

                    plan = await resolve_use_case(state, tgt.total_vram_mb)
                    if plan and plan.get("applied"):
                        cap = plan.get("effective_context")
        except Exception as exc:  # noqa: BLE001
            logger.warning("ollama_ctx_cap_resolve_failed", model_id=model_id, error=str(exc))
        self._ollama_ctx_cap_cache[model_id] = (now, cap)
        return cap

    def end_request(self, model_id: str, request_id: str | None = None) -> None:
        """Mark one in-flight request as complete.

        Legacy compat: request_id=None just decrements count.
        Also updates last_request_at in-memory for LRU accuracy.
        """
        with self._in_flight_lock:
            if request_id:
                if request_id not in self._active_requests:
                    # Already released (or never begun): a second release of
                    # the same request must not take another slot's count.
                    return
                del self._active_requests[request_id]
            count = self._in_flight.get(model_id, 0)
            if count <= 1:
                self._in_flight.pop(model_id, None)
                went_idle = True
            else:
                self._in_flight[model_id] = count - 1
                went_idle = False
        # Update last_request_at in memory for LRU eviction ordering
        state = self._states.get(model_id)
        if state:
            state.last_request_at = datetime.now(UTC)
        # Bloque 20 — release the estimator's in-flight timer only when
        # the model truly went idle. Overlapping requests share one timer
        # (the estimator can't tell them apart yet).
        if went_idle:
            self._went_idle_at[model_id] = time.monotonic()
            self.mark_request_end(model_id)

    def _in_flight_count(self, model_id: str) -> int:
        with self._in_flight_lock:
            return int(self._in_flight.get(model_id, 0))

    def is_busy(self, model_id: str) -> bool:
        """Return True if there are in-flight requests for this model."""
        with self._in_flight_lock:
            return self._in_flight.get(model_id, 0) > 0

    def claim_for_eviction(self, model_id: str) -> bool:
        """Claim an idle model for eviction, atomically with admission.

        Between "the drain saw it idle" and ``unload()`` marking it UNLOADING
        there are awaits (a shrink attempt, a VRAM snapshot): a request
        admitted in that window used to go to the worker and die with it a
        second later — 502 "incomplete chunked read" on nemotron and gemma4,
        2026-11-16. Fails (``False``) if a request is in flight; once claimed,
        ``ensure_loaded`` makes new requests wait as it does for UNLOADING.
        Always pair with :meth:`release_eviction_claim`.
        """
        with self._in_flight_lock:
            if self._in_flight.get(model_id, 0) > 0 or self.is_fresh(model_id):
                return False
            self._eviction_claims.add(model_id)
            return True

    def is_fresh(self, model_id: str) -> bool:
        """Loaded a moment ago and no request has reached it yet."""
        until = self._fresh_until.get(model_id)
        if until is None:
            return False
        if time.monotonic() >= until:
            self._fresh_until.pop(model_id, None)
            return False
        return True

    async def _wait_fresh(self, requesting_model_id: str, candidate_id: str) -> None:
        """Before evicting a model that just loaded, give the requests that
        waited for it the chance to reach it (``eviction_fresh_load_grace_s``):
        then it is busy and goes through the normal drain."""
        if not self.is_fresh(candidate_id):
            return
        logger.info(
            "pressure_eviction_fresh_wait",
            requested_model_id=requesting_model_id,
            evicting_model_id=candidate_id,
        )
        self._eviction_wait_for[requesting_model_id] = candidate_id
        try:
            for _ in range(int(float(settings.eviction_fresh_load_grace_s) * 10) + 1):
                if not self.is_fresh(candidate_id) or self.is_busy(candidate_id):
                    break
                await asyncio.sleep(0.1)
        finally:
            self._eviction_wait_for.pop(requesting_model_id, None)

    def release_eviction_claim(self, model_id: str) -> None:
        with self._in_flight_lock:
            self._eviction_claims.discard(model_id)

    def begin_claim_wait(self, model_id: str) -> None:
        """A request admitted on ``model_id`` waits for its eviction claim."""
        with self._in_flight_lock:
            self._claim_waiters[model_id] = self._claim_waiters.get(model_id, 0) + 1

    def end_claim_wait(self, model_id: str) -> None:
        with self._in_flight_lock:
            left = self._claim_waiters.get(model_id, 0) - 1
            if left > 0:
                self._claim_waiters[model_id] = left
            else:
                self._claim_waiters.pop(model_id, None)

    def _on_worker_count(self, model_id: str) -> int:
        """Requests in flight that are really on the worker: those waiting
        for an eviction claim are not (they wait for the unload)."""
        with self._in_flight_lock:
            return max(
                0,
                int(self._in_flight.get(model_id, 0)) - int(self._claim_waiters.get(model_id, 0)),
            )

    def is_eviction_claimed(self, model_id: str) -> bool:
        with self._in_flight_lock:
            return model_id in self._eviction_claims

    def any_busy_worker_except(
        self,
        target_id: str,
        *,
        also_exclude: tuple[str, ...] = (),
    ) -> bool:
        """Return True if any *other* loaded worker is currently serving.

        Used by the router to decide whether choosing an unloaded target would
        likely disrupt something in flight. Conservative heuristic: if any
        neighbour is busy, we assume loading here might need to evict it.
        Cheap: only reads the in-flight counter dict.

        ``also_exclude`` lets the caller mask additional ids that count as
        "self" for the purpose of this check — the router uses it to mask
        its own ``base_model_id``, which the stats middleware credits with
        the very request being resolved. Without the mask the router would
        skip its first target every time (see 2026-09-15 debug note).
        """
        with self._in_flight_lock:
            for mid, count in self._in_flight.items():
                if count > 0 and mid != target_id and mid not in also_exclude:
                    return True
        return False

    def get_ollama_state_by_name(self, ollama_name: str):
        """Return the model state whose Ollama backend name matches, or None.

        Used by the spill-reload monitor to map an Ollama ``/api/ps`` entry back
        to its oCabra state (to read load_policy and check in-flight requests).
        """
        for state in self._states.values():
            if state.backend_type != "ollama":
                continue
            if state.backend_model_id == ollama_name or state.model_id.endswith(f"/{ollama_name}"):
                return state
        return None

    async def _infer_ollama_gpu_map(self, loaded_vram_map: dict[str, int]) -> dict[str, list[int]]:
        """Map each loaded Ollama model → the GPU indices it occupies.

        oCabra doesn't place Ollama models (Ollama does), so their ``current_gpu``
        was always ``[]`` — which made them invisible to per-GPU eviction: a vLLM
        load could never evict a squatting Ollama model to reclaim a GPU. We
        recover the placement from NVML: Ollama runs one ``llama-server`` process
        per loaded model, so we group GPU compute processes by PID, drop PIDs that
        belong to our own (non-Ollama) workers, and greedily match each Ollama
        model to the external PID whose total resident VRAM is closest to the
        model's reported ``size_vram``. Models with no confident match stay ``[]``
        (non-evictable — the safe default).
        """
        result: dict[str, list[int]] = {}
        gm = self._gpu_manager
        if gm is None or not loaded_vram_map:
            return result
        try:
            gpu_states = await gm.get_all_states()
        except Exception:
            return result

        pid_gpus: dict[int, dict[int, int]] = {}
        for gs in gpu_states:
            for proc in getattr(gs, "processes", []) or []:
                pid = int(getattr(proc, "pid", 0) or 0)
                vram = int(getattr(proc, "used_vram_mb", 0) or 0)
                if pid <= 0 or vram < 256:
                    continue
                slot = pid_gpus.setdefault(pid, {})
                slot[gs.index] = slot.get(gs.index, 0) + vram

        # Exclude PIDs of workers we launched ourselves (vLLM/llama.cpp/…), so we
        # only match against Ollama's (and other external) processes.
        worker_pids: set[int] = set()
        for st in self._states.values():
            wi = getattr(st, "worker_info", None)
            if wi is not None and st.backend_type != "ollama":
                p = int(getattr(wi, "pid", 0) or 0)
                if p > 0:
                    worker_pids.add(p)

        pid_total = {pid: sum(g.values()) for pid, g in pid_gpus.items() if pid not in worker_pids}
        used_pids: set[int] = set()
        # Largest models first so a big model claims its big process before a
        # smaller one can mis-match to it.
        for name in sorted(loaded_vram_map, key=lambda n: loaded_vram_map[n], reverse=True):
            target = int(loaded_vram_map[name])
            if target <= 0:
                continue
            best_pid: int | None = None
            best_diff: int | None = None
            tolerance = max(2048, int(target * 0.30))
            for pid, total in pid_total.items():
                if pid in used_pids:
                    continue
                diff = abs(total - target)
                if diff <= tolerance and (best_diff is None or diff < best_diff):
                    best_pid, best_diff = pid, diff
            if best_pid is not None:
                used_pids.add(best_pid)
                result[name] = sorted(pid_gpus[best_pid].keys())
        return result

    async def _busy_watchdog(self) -> None:
        """Loop every 10s checking for requests that exceed busy_timeout_seconds."""
        logger.info("busy_watchdog_started")
        while True:
            try:
                await asyncio.sleep(10)
                await self._check_busy_timeouts()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("busy_watchdog_error", error=str(exc))

    async def _check_busy_timeouts(self) -> None:
        """One pass of the busy watchdog (see :meth:`_busy_watchdog`)."""
        inference_timeout_s = max(
            30,
            int(settings.inference_request_timeout_seconds),
        )
        timeout_s = max(
            30,
            int(settings.busy_timeout_seconds),
            inference_timeout_s + 30,
        )
        now = time.time()
        with self._in_flight_lock:
            snapshot = list(self._active_requests.values())
        for req in snapshot:
            elapsed = now - req.started_at
            # Stale time since the last streamed chunk, not total
            # duration — see ActiveRequest.last_activity_at's
            # docstring. A long batch job streaming tokens the
            # entire time isn't "stuck"; it only counts as timed
            # out once chunks stop arriving for timeout_s. For
            # non-streaming requests last_activity_at never moves
            # past started_at (nothing to tee), so this is
            # identical to the old elapsed-based check for them.
            stale_s = now - (req.last_activity_at or req.started_at)
            if stale_s <= timeout_s:
                continue
            logger.error(
                "request_busy_timeout",
                request_id=req.request_id,
                model_id=req.model_id,
                elapsed_s=f"{elapsed:.0f}",
                stale_s=f"{stale_s:.0f}",
                timeout_s=timeout_s,
            )
            with self._in_flight_lock:
                self._active_requests.pop(req.request_id, None)
                count = self._in_flight.get(req.model_id, 0)
                if count <= 1:
                    self._in_flight.pop(req.model_id, None)
                else:
                    self._in_flight[req.model_id] = count - 1
            self._timeout_counts[req.model_id] = self._timeout_counts.get(req.model_id, 0) + 1
            with self._in_flight_lock:
                others_alive = any(
                    other.model_id == req.model_id
                    and now - (other.last_activity_at or other.started_at) <= timeout_s
                    for other in self._active_requests.values()
                )
            if others_alive:
                # Other requests on this worker are still making progress, so
                # the worker is not wedged: this entry most likely leaked (an
                # end_request that never ran). Dropping it is enough; stopping
                # the worker would kill the requests it is serving.
                logger.warning(
                    "request_busy_timeout_worker_alive",
                    request_id=req.request_id,
                    model_id=req.model_id,
                )
                continue
            action = settings.busy_timeout_action
            # Both actions stop the worker. ``mark_error`` used to only flip
            # the status to ERROR with the process still alive: nothing
            # evicts or unloads an ERROR model (eviction only considers
            # LOADED ones), so its VRAM stayed taken until someone unloaded
            # it by hand, and the next request's load started a second
            # worker next to the wedged one. Now the worker is unloaded
            # (freeing its VRAM and lock) and, for ``mark_error``, the
            # model is left in ERROR *without* a process, the same state a
            # failed load leaves: visible on the dashboard, and the next
            # request loads it again.
            try:
                await self.unload(req.model_id, reason="busy_timeout")
            except Exception as exc:
                logger.warning(
                    "busy_timeout_unload_failed",
                    model_id=req.model_id,
                    error=str(exc),
                )
            if action == "restart_worker":
                continue
            state = self._states.get(req.model_id)
            if state is None or state.status not in (ModelStatus.UNLOADED, ModelStatus.ERROR):
                # Not unloaded by us (already reloading, or never loaded):
                # leave whatever state it is in now.
                continue
            state.status = ModelStatus.ERROR
            state.error_message = (
                f"Request {req.request_id} stuck: no activity "
                f"for {stale_s:.0f}s (running {elapsed:.0f}s total); worker stopped"
            )
            await self._publish_event(req.model_id, "busy_timeout")
            try:
                await publish_system_alert(
                    "warning",
                    f"Model '{req.model_id}' marked ERROR and its worker stopped: "
                    f"request stuck, no activity for {stale_s:.0f}s "
                    f"(running {elapsed:.0f}s total)",
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 11.1 — LRU eviction + VRAM watchdog
    # ------------------------------------------------------------------

    def _is_reserved_by_realtime_session(self, model_id: str) -> bool:
        """Bloque 20 — never evict a worker that a live Realtime session
        is holding. The session registry is injected by main.py; when
        absent (tests, degraded startup) we fall through as if no session
        held the worker, matching pre-Bloque 20 behaviour.
        """
        registry = getattr(self, "_session_registry", None)
        if registry is None:
            return False
        try:
            return bool(registry.has_active_session_holding(model_id))
        except Exception:  # noqa: BLE001 — never break the scheduler
            return False

    def _session_held_on_gpu(self, gpu_index: int) -> list[str]:
        """Loaded models on ``gpu_index`` that a live Realtime session holds."""
        return [
            model_id
            for model_id, state in self._states.items()
            if state.status == ModelStatus.LOADED
            and gpu_index in (state.current_gpu or [])
            and self._is_reserved_by_realtime_session(model_id)
        ]

    def _raise_if_session_blocks(
        self, requesting_model_id: str, gpu_index: int, needed_mb: int, available_mb: int
    ) -> None:
        """Fail at once when ``gpu_index`` cannot reach ``needed_mb`` even after
        evicting everything evictable because a voice session holds the rest."""
        held = self._session_held_on_gpu(gpu_index)
        if not held:
            return
        evictable = sum(
            self._physical_mb_on_gpu(candidate, gpu_index)
            for candidate in self._get_pressure_eviction_candidates(
                requesting_model_id, gpu_indices=[gpu_index]
            )
        )
        if available_mb + evictable >= needed_mb:
            return
        from ocabra.core.scheduler import GPUHeldBySessionError

        logger.info(
            "load_blocked_by_realtime_session",
            requested_model_id=requesting_model_id,
            gpu_index=gpu_index,
            needed_mb=needed_mb,
            reachable_mb=available_mb + evictable,
            held=held,
        )
        raise GPUHeldBySessionError(
            f"GPU {gpu_index} is busy with a voice (Realtime) session holding "
            f"{', '.join(held)}; '{requesting_model_id}' needs {needed_mb} MB there and "
            f"only {available_mb + evictable} MB can be freed. Retry when the session ends.",
            gpu_index=gpu_index,
            held=held,
        )

    def set_session_registry(self, registry) -> None:
        """Late-bind the SessionRegistry so ``main.py`` can wire it after
        construction. Making it an attribute rather than a constructor arg
        avoids a hard dependency for tests that don't need it."""
        self._session_registry = registry

    def set_duration_estimator(self, estimator) -> None:
        """Late-bind the DurationEstimator for dynamic drain grace in
        pressure eviction (Bloque 20, Etapa 7). Missing estimator falls
        back to the static pressure_eviction_drain_timeout_s — matches
        pre-B20 behaviour for tests and degraded startup."""
        self._duration_estimator = estimator

    def set_batch_priority(self, coordinator) -> None:
        """Late-bind the BatchPriorityCoordinator (2026-10-30) so pressure
        eviction can tell a batch-serving candidate apart from one serving
        real interactive traffic, and apply a short, bounded drain wait for
        the former instead of the full dynamic ``remaining + 15s`` grace —
        a batch line has no human waiting on it, so cutting it short to
        free VRAM for an interactive load is the right trade. Missing
        coordinator falls back to the pre-existing behaviour unchanged."""
        self._batch_priority = coordinator

    def mark_request_start(self, worker_key: str) -> None:
        """Bridge for the worker_pool: notify the estimator when a request
        starts on ``worker_key`` so ``in_flight_remaining`` returns useful
        numbers. Delegated here so the pool doesn't need a direct estimator
        handle."""
        estimator = getattr(self, "_duration_estimator", None)
        if estimator is not None:
            try:
                estimator.mark_start(worker_key)
            except Exception:  # noqa: BLE001 — never break the pool
                pass

    def mark_request_end(self, worker_key: str) -> None:
        estimator = getattr(self, "_duration_estimator", None)
        if estimator is not None:
            try:
                estimator.mark_end(worker_key)
            except Exception:  # noqa: BLE001
                pass

    def _get_eviction_candidates(self, gpu_index: int) -> list[str]:
        """The VRAM watchdog's list for one GPU: the cascade's order
        (``rank_pressure_candidates``: on-demand < warm, least recently used
        first) without any PIN, and only models idle right now. Never a model
        held by a live Realtime session (Bloque 20 veto).
        """
        return [
            model_id
            for model_id in rank_pressure_candidates(
                self._states,
                self._worker_pool._workers,
                "",
                [gpu_index],
                is_session_held=self._is_reserved_by_realtime_session,
                include_pins=False,
                fallback=False,
            )
            if not self.is_busy(model_id)
        ]

    def _drain_wait_budget_s(self, requesting_model_id: str, wanted_s: int) -> int:
        """Seconds the load of ``requesting_model_id`` may still spend waiting
        for a busy eviction candidate to drain, capped at ``wanted_s``.

        Each load gets one budget (``max_drain_timeout_s``, set when it enters
        the gate) shared by every candidate it waits on. Waits outside a load
        (``ensure_vram_free`` for a service) keep their per-candidate wait.
        """
        deadline = self._drain_deadlines.get(requesting_model_id)
        if deadline is None:
            return wanted_s
        remaining = deadline - asyncio.get_running_loop().time()
        return max(0, min(int(wanted_s), int(remaining)))

    def _drain_timeout_for(self, requesting_model_id: str, candidate_id: str) -> int:
        """Seconds to wait for a busy eviction candidate to drain.

        ``pressure_eviction_drain_timeout_s``; when the duration estimator
        knows how long its live request has left, that plus a 15 s margin
        (Bloque 20), capped at ``max_drain_timeout_s``; always within the
        load's one drain budget (BUG-24, ``_drain_wait_budget_s``).
        """
        static_timeout_s = max(1, int(settings.pressure_eviction_drain_timeout_s))
        drain_timeout_s = static_timeout_s
        estimator = getattr(self, "_duration_estimator", None)
        if estimator is not None:
            try:
                remaining = estimator.in_flight_remaining(candidate_id, model_id=candidate_id)
            except Exception:  # noqa: BLE001
                remaining = None
            if remaining is not None and remaining > 0:
                drain_timeout_s = min(
                    max(static_timeout_s, int(settings.max_drain_timeout_s)),
                    int(remaining) + 15,
                )
        return self._drain_wait_budget_s(requesting_model_id, drain_timeout_s)

    async def _wait_drained(
        self, requesting_model_id: str, candidate_id: str, timeout_s: float
    ) -> bool:
        """Wait up to ``timeout_s`` for ``candidate_id``'s requests to end;
        returns whether it is idle. The one drain wait of every eviction.

        Shown on the activity card (``_eviction_wait_for``) and registered as
        a passive wait of the arbiter's owner: a request on the candidate that
        waits for the arbiter (vision, whisper) gives up instead of closing a
        cycle with it.
        """
        self._eviction_wait_for[requesting_model_id] = candidate_id
        try:
            # Lendable: a request on the candidate may borrow the arbiter for
            # its own VRAM change (vision projector) instead of giving up.
            with self._arbiter.waiting_on(candidate_id, lendable=True):
                for _ in range(int(timeout_s * 2)):
                    if not self.is_busy(candidate_id):
                        break
                    await asyncio.sleep(0.5)
                # Never resume while a loan is out: the borrower is changing
                # this card. A loan is one shrink plus one projector load.
                for _ in range(600):  # 120 s at most
                    if not self._arbiter.lent_for(candidate_id):
                        break
                    await asyncio.sleep(0.2)
        finally:
            self._eviction_wait_for.pop(requesting_model_id, None)
        return not self.is_busy(candidate_id)

    def _background_refuses(self, action: str, model_id: str) -> bool:
        """True when the current request is a background one
        (core/background_requests.py): it never evicts, shrinks or reloads
        another model to make room. Checked at every step that would, as a
        backstop for paths that do not pass ``allow_pressure_eviction``."""
        from ocabra.core.background_requests import is_background

        if not is_background():
            return False
        logger.info("background_request_no_room_making", action=action, model_id=model_id)
        return True

    async def _evict_for_space(self, gpu_index: int, needed_mb: int) -> int:
        """The VRAM watchdog's eviction: idle warm/on-demand models on
        ``gpu_index`` in the cascade's order (``_get_eviction_candidates``),
        shrinking a llama.cpp context instead when that frees enough, until
        ``needed_mb`` is freed. Never a PIN, never waits for a busy model.

        Returns MB freed.
        """
        freed = 0
        for model_id in self._get_eviction_candidates(gpu_index):
            if freed >= needed_mb:
                break
            got = await self._evict_one(
                "vram_watchdog",
                model_id,
                gpu_index=gpu_index,
                needed_mb=needed_mb - freed,
                reason="vram_pressure",
                drain=False,
                try_shrink=True,
                wait_release=False,
            )
            freed += got or 0
        return freed

    async def _evict_last_resort_for_space(
        self, requesting_model_id: str, gpu_index: int, needed_mb: int
    ) -> int:
        """The eviction cascade on one GPU: ``_get_pressure_eviction_candidates``
        (on-demand < warm < soft pin; never a hard pin or a Realtime
        session's worker) one by one through ``_evict_one`` — busy ones are
        drained (bounded) and skipped if they stay busy, a llama.cpp context
        is shrunk instead when that frees enough — until ``needed_mb`` is
        freed on ``gpu_index``. The forced-placement admission
        (``_admit_gpu_load``) and ``grow_context_back`` use it; the
        scheduler's cascade (``_assign_gpus_for_load``) walks the same list
        with the same step.

        Returns MB freed.
        """
        freed = 0
        candidate_ids = self._get_pressure_eviction_candidates(
            requesting_model_id, gpu_indices=[gpu_index]
        )
        logger.info(
            "vram_eviction_candidates",
            requested_model_id=requesting_model_id,
            gpu_index=gpu_index,
            candidates=candidate_ids,
            needed_mb=needed_mb,
        )
        for candidate_id in candidate_ids:
            if freed >= needed_mb:
                break
            got = await self._evict_one(
                requesting_model_id,
                candidate_id,
                gpu_index=gpu_index,
                needed_mb=needed_mb - freed,
                reason="vram_pressure",
                try_shrink=True,
            )
            freed += got or 0
        return freed

    async def _evict_one(
        self,
        requesting_model_id: str,
        candidate_id: str,
        *,
        gpu_index: int | None,
        needed_mb: int,
        reason: str,
        drain: bool = True,
        try_shrink: bool = False,
        wait_release: bool = True,
        suppress_reload_seconds: int = 0,
    ) -> int | None:
        """One step of the eviction cascade: make ``candidate_id`` give back
        its memory. Returns the MB freed (on ``gpu_index``, or everything it
        held when ``None``), or ``None`` when it was skipped.

        1. Busy: a candidate serving only batch traffic is preempted (short
           wait); otherwise its requests are drained for ``_drain_timeout_for``
           (``drain=False``: skipped at once). Still busy → skipped.
        2. Claimed (``claim_for_eviction``) so a request arriving now waits for
           the unload instead of dying with the worker; lost the race → skipped.
        3. ``try_shrink``: a llama.cpp context shrunk in place instead, when
           that frees ``needed_mb`` on ``gpu_index``.
        4. Unloaded (its PIN reload held off ``suppress_reload_seconds``), then
           the release is waited for from a baseline taken before the unload.
        """
        if self._background_refuses("evict", candidate_id):
            return None
        if self.is_fresh(candidate_id):
            if not drain:
                return None  # the watchdog never waits: leave it alone
            await self._wait_fresh(requesting_model_id, candidate_id)
        chain_deadline = time.monotonic() + max(0.0, float(settings.eviction_followup_max_chain_s))
        while True:
            if self.is_busy(candidate_id):
                if not drain or not await self._drain_or_preempt(requesting_model_id, candidate_id):
                    return None
            if not drain or not await self._followup_grace(
                requesting_model_id, candidate_id, chain_deadline
            ):
                break
        state = self._states.get(candidate_id)
        if state is None:
            return None
        if not self.claim_for_eviction(candidate_id):
            logger.info(
                "pressure_eviction_raced",
                requested_model_id=requesting_model_id,
                evicting_model_id=candidate_id,
                gpu_index=gpu_index,
            )
            return None
        try:
            if try_shrink and gpu_index is not None:
                # Claimed: if shrinking falls short the model is unloaded right
                # after, so growing its context back first is wasted (and used
                # to wait for the requests parked on the claim).
                shrunk = await self._try_shrink_for_space(
                    candidate_id, gpu_index, needed_mb, restore_on_failure=False
                )
                if shrunk:
                    return shrunk
            # What it holds on THIS GPU, not vram_used_mb split evenly: a
            # tensor-split worker rarely lands evenly (BUG-27).
            released_mb = (
                self._physical_mb_on_gpu(candidate_id, gpu_index)
                if gpu_index is not None
                else int(state.vram_used_mb)
            )
            logger.info(
                "pressure_eviction_attempt",
                requested_model_id=requesting_model_id,
                evicting_model_id=candidate_id,
                gpu_index=gpu_index,
                vram_mb=released_mb,
                reason=reason,
            )
            # Always set explicitly (None clears any stale suppression left
            # over from an earlier service-triggered eviction) so a plain
            # model-vs-model eviction never inherits a leftover hold.
            state.reload_suppressed_until = (
                datetime.now(UTC) + timedelta(seconds=suppress_reload_seconds)
                if suppress_reload_seconds > 0
                else None
            )
            released_gpus = (
                [gpu_index] if gpu_index is not None else list(state.current_gpu or [])
            ) or None
            # Baseline before the unload: taken after it, a release already
            # published made the wait below last its full bound.
            before = await self._get_vram_free_snapshot(released_gpus) if wait_release else None
            self._evicted_for[candidate_id] = requesting_model_id
            await self.unload(candidate_id, reason=reason)
        finally:
            self.release_eviction_claim(candidate_id)
        if wait_release:
            await self._wait_for_vram_released(
                released_mb,
                baseline_free_mb=before[0] if before is not None else None,
                gpu_indices=released_gpus,
            )
        return released_mb

    async def _followup_grace(
        self, requesting_model_id: str, candidate_id: str, chain_deadline: float
    ) -> bool:
        """Hold an idle eviction candidate a moment for its client's next request.

        Agents chain requests: the next one comes 0.1-0.6 s after the previous
        ends. Evicting right away made gemma4:26b and ornith-1.5:35b swap the
        3090 twelve times in ten minutes (2026-11-19) — each of those follow-ups
        then waited one or two minutes for a reload to do one second of work.
        Over seven days 68-80 % of the follow-ups arrived within 3 s.

        Waits up to ``eviction_followup_grace_s`` counted from when the
        candidate went idle; returns True when a request arrived (the caller
        drains it and asks again). No grace once ``chain_deadline``
        (``eviction_followup_max_chain_s`` after the eviction started) has
        passed, so a client that never stops cannot keep the GPU from the
        model waiting for it.
        """
        grace = float(settings.eviction_followup_grace_s)
        if grace <= 0:
            return False
        now = time.monotonic()
        if now >= chain_deadline:
            return False
        idle_since = self._went_idle_at.get(candidate_id)
        if idle_since is None:
            return False
        window = min(grace - (now - idle_since), chain_deadline - now)
        if window <= 0:
            return False
        self._eviction_wait_for[requesting_model_id] = candidate_id
        try:
            deadline = now + window
            while time.monotonic() < deadline:
                if self.is_busy(candidate_id):
                    logger.info(
                        "pressure_eviction_followup_served",
                        requested_model_id=requesting_model_id,
                        evicting_model_id=candidate_id,
                        chain_left_s=round(chain_deadline - time.monotonic(), 1),
                    )
                    return True
                await asyncio.sleep(0.05)
        finally:
            self._eviction_wait_for.pop(requesting_model_id, None)
        return self.is_busy(candidate_id)

    async def _drain_or_preempt(self, requesting_model_id: str, candidate_id: str) -> bool:
        """Wait for a busy eviction candidate to go idle; returns whether it did.

        Bloque 20 — grace dinámico: bounded by what the estimator says its
        live request has left (+15 s) instead of a global constant, within
        the load's one drain budget. A candidate serving ONLY batch traffic
        (2026-10-30) has no human waiting on it: it is preempted (per
        ``batch_preempt_mode``) and given a few seconds instead.
        """
        batch_priority = getattr(self, "_batch_priority", None)
        if (
            batch_priority is not None
            and settings.batch_priority_enabled
            and batch_priority.has_batch_activity(candidate_id)
        ):
            n_cancelled = await batch_priority.preempt_now(
                candidate_id, estimator=getattr(self, "_duration_estimator", None)
            )
            logger.info(
                "pressure_eviction_batch_preempt",
                requested_model_id=requesting_model_id,
                evicting_model_id=candidate_id,
                cancelled=n_cancelled,
            )
            # Cancellation propagates fast (closes the upstream connection,
            # see worker_pool.py); a couple of seconds is plenty for it to land.
            if not await self._wait_drained(requesting_model_id, candidate_id, 5):
                logger.warning(
                    "pressure_eviction_batch_preempt_timeout_skip",
                    evicting_model_id=candidate_id,
                )
                return False
            # Eviction's cooldown supersedes the shorter one ``preempt_now``
            # set for a plain slot-steal: a reload costs far more than losing
            # one generation, so batch waits longer before retrying.
            batch_priority.mark_cooldown(candidate_id, kind="eviction")
            return True
        drain_timeout_s = self._drain_timeout_for(requesting_model_id, candidate_id)
        logger.info(
            "pressure_eviction_drain_wait",
            requested_model_id=requesting_model_id,
            evicting_model_id=candidate_id,
            drain_timeout_s=drain_timeout_s,
        )
        if not await self._wait_drained(requesting_model_id, candidate_id, drain_timeout_s):
            logger.warning(
                "pressure_eviction_drain_timeout_skip",
                requested_model_id=requesting_model_id,
                evicting_model_id=candidate_id,
            )
            return False
        return True

    async def _vram_watchdog(self) -> None:
        """Background loop: proactively evict when VRAM exceeds threshold.

        Skips eviction when only one model is loaded on the GPU — evicting it
        just to reload on the next request creates thrashing, and a single
        worker using its configured ``gpu_memory_utilization`` is not actually
        overcommitted.
        """
        interval_s = max(1, int(settings.idle_eviction_check_interval_seconds))
        while True:
            try:
                await asyncio.sleep(interval_s)
                if not self._gpu_manager:
                    continue
                if self._load_gate_busy():
                    # A load is admitting/evicting/starting: usage is mid-change
                    # and it is already making room under the gate. Evicting
                    # here too raced it on stale figures; the next tick will
                    # see the settled card.
                    logger.debug("vram_watchdog_skipped_load_in_progress")
                    continue
                threshold = float(settings.vram_eviction_threshold)
                gpu_states = await self._gpu_manager.get_all_states()
                for gpu_state in gpu_states:
                    if gpu_state.total_vram_mb <= 0:
                        continue
                    ratio = gpu_state.used_vram_mb / gpu_state.total_vram_mb
                    if ratio > threshold:
                        loaded_on_gpu = [
                            s
                            for s in self._states.values()
                            if s.status == ModelStatus.LOADED
                            and gpu_state.index in (s.current_gpu or [])
                        ]
                        if len(loaded_on_gpu) <= 1:
                            # Single legit worker pushing past threshold via its
                            # own gpu_memory_utilization. Evicting causes thrash.
                            continue
                        over_mb = gpu_state.used_vram_mb - int(gpu_state.total_vram_mb * threshold)
                        if over_mb > 0:
                            logger.warning(
                                "vram_threshold_exceeded",
                                gpu_index=gpu_state.index,
                                used_mb=gpu_state.used_vram_mb,
                                total_mb=gpu_state.total_vram_mb,
                                ratio=f"{ratio:.2f}",
                                threshold=f"{threshold:.2f}",
                                evicting_mb=over_mb,
                                loaded_count=len(loaded_on_gpu),
                            )
                            # Under the arbiter: the check above and the
                            # eviction used to leave a window for a load to
                            # start admitting on the same figures (BUG-23).
                            async with self._try_load_gate("vram_watchdog") as held:
                                if not held:
                                    logger.debug("vram_watchdog_skipped_load_in_progress")
                                    continue
                                # Re-read under the arbiter: the figure above
                                # may predate a release or an eviction.
                                over_mb = await self._watchdog_overage_mb(
                                    gpu_state.index, threshold, over_mb
                                )
                                if over_mb > 0:
                                    await self._evict_for_space(gpu_state.index, over_mb)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("vram_watchdog_error", error=str(exc))

    async def _watchdog_overage_mb(self, gpu_index: int, threshold: float, fallback: int) -> int:
        """MB over the watchdog threshold on one GPU, read now (``fallback``
        when no reading is available)."""
        try:
            self._refresh_live([gpu_index])
            state = await self._gpu_manager.get_state(gpu_index)
            used = int(state.used_vram_mb)
            total = int(state.total_vram_mb)
        except Exception:  # noqa: BLE001 - keep the figure the tick started with
            return fallback
        if total <= 0:
            return fallback
        return used - int(total * threshold)

    def set_gpu_manager(self, gpu_manager) -> None:
        self._gpu_manager = gpu_manager

    @property
    def gpu_manager(self):
        return self._gpu_manager

    def mark_service_gpu_wait(self, model_id: str, service_id: str) -> None:
        self._service_gpu_waiters[model_id] = service_id

    def clear_service_gpu_wait(self, model_id: str) -> None:
        self._service_gpu_waiters.pop(model_id, None)

    def set_service_manager(self, service_manager) -> None:
        self._service_manager = service_manager

    def register_event_listener(self, listener: Callable[[dict], Awaitable[None]]) -> None:
        self._event_listeners.append(listener)

    def _create_background_task(
        self,
        coro: Awaitable[object],
        *,
        task_name: str,
        **context: object,
    ) -> asyncio.Task:
        task = asyncio.create_task(coro, name=task_name)

        def _log_task_result(done: asyncio.Task) -> None:
            with suppress(asyncio.CancelledError):
                exc = done.exception()
                if exc is not None:
                    logger.warning(
                        "background_task_failed",
                        task=task_name,
                        error=str(exc),
                        **context,
                    )

        task.add_done_callback(_log_task_result)
        return task

    async def _reconcile_ollama_state(self) -> None:
        """Adopt (or flag) Ollama models that are actually resident in a
        pool but that our own bookkeeping has no record of.

        Worker tracking for derived/ephemeral keys lives only in
        ``self._states`` / the worker pool, in-memory — an API restart wipes
        it. Ollama's containers are separate, long-lived services that
        survive the restart, so a model can stay loaded (and holding real
        VRAM) while oCabra believes it is unloaded. Reproduced 2026-10-25:
        gemma4:12b stayed resident across a restart and oCabra kept
        rejecting qwen3.8:27b with "insufficient VRAM" against free memory
        that NVML correctly reported as unavailable but nothing had
        attributed. Must run before the PIN auto-load loop in ``start()`` so
        an already-resident PIN model is adopted instead of redundantly
        reloaded.
        """
        try:
            backend = await self._worker_pool.get_backend("ollama")
        except KeyError:
            return
        discover = getattr(backend, "discover_resident_models", None)
        if not callable(discover):
            return
        try:
            resident = await discover()
        except Exception as exc:  # noqa: BLE001 — must never block startup
            logger.warning("ollama_reconciliation_failed", error=str(exc))
            return
        if not resident:
            return

        by_backend_model_id: dict[str, ModelState] = {
            state.backend_model_id: state
            for state in self._states.values()
            if state.backend_type == "ollama"
        }
        for item in resident:
            state = by_backend_model_id.get(item["name"])
            if state is None:
                logger.warning(
                    "ollama_resident_model_unknown",
                    name=item["name"],
                    vram_mb=item["vram_mb"],
                    pool_url=item["pool_url"],
                    pool_gpus=item["pool_gpus"],
                )
                continue
            was_loaded = state.status == ModelStatus.LOADED
            previous_gpus = list(state.current_gpu or [])
            # The single daemon sees every GPU and places layers itself: keep
            # what oCabra already attributed, else count it on all of them.
            gpus = list(item["pool_gpus"]) or previous_gpus
            if not gpus and self._gpu_manager is not None:
                try:
                    gpus = [g.index for g in await self._gpu_manager.get_all_states()]
                except Exception:  # noqa: BLE001
                    gpus = []
            event = (
                "ollama_model_residency_refreshed"
                if was_loaded
                else "ollama_model_adopted_on_startup"
            )
            logger.info(
                event,
                model_id=state.model_id,
                vram_mb=item["vram_mb"],
                pool_gpus=gpus,
                previous_gpus=previous_gpus,
            )
            worker_info = WorkerInfo(
                backend_type="ollama",
                model_id=state.model_id,
                gpu_indices=gpus,
                port=0,
                pid=0,
                vram_used_mb=item["vram_mb"],
                endpoint_url=item["pool_url"],
            )
            note_resident = getattr(backend, "note_resident_endpoint", None)
            if callable(note_resident) and item["pool_url"]:
                note_resident(state.backend_model_id, item["pool_url"])
            state.worker_info = worker_info
            state.current_gpu = gpus
            state.vram_used_mb = item["vram_mb"]
            state.status = ModelStatus.LOADED
            state.loaded_at = datetime.now(UTC)
            state.error_message = None
            self._worker_pool.set_worker(state.model_id, worker_info)
            if not was_loaded and self._gpu_manager and gpus:
                vram_per_gpu = item["vram_mb"] // max(1, len(gpus))
                for gpu_idx in gpus:
                    await self._gpu_manager.lock_vram(gpu_idx, vram_per_gpu, state.model_id)

    async def warm_template_capabilities(self) -> None:
        """Read each llama.cpp model's chat template from its GGUF, off the loop.

        ``resolve_display_capabilities`` uses it for models that are not
        loaded, so the list shows what the model really supports.
        """
        read = failed = 0
        for state in list(self._states.values()):
            if await ensure_template_caps(state) is not None:
                read += 1
            elif _template_path(state):
                failed += 1
        logger.info("template_capabilities_warmed", models=read, unreadable=failed)

    async def start(self) -> None:
        await self._load_configs_from_db()
        await self._hydrate_last_request_at_from_redis()
        await self._purge_orphan_redis_states()
        await self._reconcile_ollama_state()
        self._create_background_task(
            self.warm_template_capabilities(), task_name="warm-template-capabilities"
        )
        # PIN: always preload, never evictable. WARM: load on first request
        # and then keep resident until VRAM pressure requires eviction.
        # ON_DEMAND also stays lazy. The PIN preload is delayed (see
        # _autoload_pinned) so the first request after a restart does not
        # fight it for VRAM.
        self._pin_autoload_task = self._create_background_task(
            self._autoload_pinned(), task_name="pin-autoload"
        )
        # Bare asyncio.create_task here previously: if either loop ever died from
        # an exception the `while True` structure doesn't catch (or the task got
        # GC'd for lack of a live reference before this assignment completed),
        # it would fail *silently* — nothing awaits these tasks or logs their
        # outcome, so a dead watchdog looks identical to a healthy idle one.
        # Reproduced 2026-09-29: in_flight counters for a router's base model_id
        # leaked past the 930s effective busy_timeout with zero log output.
        # _create_background_task's done-callback at least surfaces the death.
        self._busy_watchdog_task = self._create_background_task(
            self._busy_watchdog(), task_name="busy-watchdog"
        )
        self._vram_watchdog_task = self._create_background_task(
            self._vram_watchdog(), task_name="vram-watchdog"
        )

    def _pinned_needing_load(self) -> list[str]:
        # A long-lived Ollama pool may already hold the PIN across an API
        # restart. Reconciliation adopts that worker as LOADED; scheduling
        # another load would move it through LOADING and make it temporarily
        # invisible to pressure eviction even though it is still consuming
        # physical VRAM. A request may also have loaded (or be loading) the
        # PIN during the startup delay.
        return [
            model_id
            for model_id, state in self._states.items()
            if state.load_policy == LoadPolicy.PIN
            and not is_derived_worker_key(model_id)
            and state.status not in {ModelStatus.LOADED, ModelStatus.LOADING, ModelStatus.UNLOADING}
            and model_id not in self._load_in_progress
            and not self._pin_held_by_derived(model_id)
        ]

    def _pin_held_by_derived(self, model_id: str) -> bool:
        """A PIN with presets is served by a derived worker (``model::hash``):
        with one loaded (or loading) the PIN is satisfied."""
        return any(
            mid != model_id
            and strip_worker_suffix(mid) == model_id
            and st.status in (ModelStatus.LOADED, ModelStatus.LOADING)
            for mid, st in self._states.items()
        )

    async def _pin_load_target(self, model_id: str) -> str:
        """What to load for a PIN: the worker its requests use.

        Loading the bare model for a PIN with presets started a worker no
        request uses; the first request then loaded the preset's worker and
        evicted the PIN's (same weights twice on the card), ~20 s of outage
        after every restart (gemma4:26b, 2026-11-13).
        """
        resolver = self.pin_worker_resolver
        if resolver is None or is_derived_worker_key(model_id):
            return model_id
        try:
            target = await resolver(model_id)
        except Exception as exc:  # noqa: BLE001 - fall back to the model itself
            logger.warning("pin_worker_resolve_failed", model_id=model_id, error=str(exc))
            return model_id
        return target or model_id

    async def _autoload_pinned(self) -> None:
        """Load the PIN models some time after startup.

        Restarting with traffic used to start every PIN load at t=0 while the
        first request was also loading its model: two loads racing for the
        same VRAM, one evicting the other. Now the PIN loads wait
        ``pin_autoload_delay_s`` and then for any load in progress to finish
        (up to ``pin_autoload_max_wait_s``), so a request that arrives right
        after the restart places its model first.

        The PINs then load only into room that is genuinely free, never by
        evicting: they go through the same polite watcher as a pressure-evicted
        PIN (_watch_and_reload, ``allow_pressure_eviction=False``), first
        attempt immediate, then every ``pin_reload_poll_interval_s``. On
        purpose: WARM models that were used recently stay resident until real
        pressure, so several big models can stay loaded; PIN is only the
        default layout for when there is room. A request for a PIN still
        loads it through the normal (evicting) path.
        """
        delay = max(0, int(settings.pin_autoload_delay_s))
        # There is no "persisted ERROR" to recover here: status is never read
        # back from the database or Redis (_load_configs_from_db builds every
        # state as CONFIGURED, _reconcile_ollama_state only adopts LOADED), and
        # GPUManager's VRAM locks are in memory, so a restart starts clean. An
        # "unload every PIN in ERROR" pass that used to sit here could only
        # ever see a load that failed in the first instants of this run, and
        # unloading that again did nothing useful.
        if delay and self._pinned_needing_load():
            logger.info("pin_autoload_delayed", seconds=delay, models=self._pinned_needing_load())
            await asyncio.sleep(delay)
        waited = 0.0
        max_wait = max(0, int(settings.pin_autoload_max_wait_s))
        while self._load_in_progress and waited < max_wait and not self._stopped:
            await asyncio.sleep(2)
            waited += 2
        if self._stopped:
            return
        for model_id in self._pinned_needing_load():
            logger.info(
                "auto_loading_managed_model",
                model_id=model_id,
                policy=LoadPolicy.PIN.value,
                waited_for_loads_s=waited,
            )
            if self._gpu_scheduler is None:
                # No scheduler means no eviction either: nothing to be polite
                # about (and the watcher needs the scheduler to probe room).
                target = await self._pin_load_target(model_id)
                self._create_background_task(
                    self._load_model(target),
                    task_name=f"load:{target}",
                    model_id=target,
                )
                continue
            self._create_background_task(
                self._watch_and_reload(model_id, immediate=True),
                task_name=f"watch-and-reload:{model_id}",
                model_id=model_id,
            )

    async def stop(self) -> None:
        """Signal all background loops to exit."""
        self._stopped = True
        for task_attr in ("_busy_watchdog_task", "_vram_watchdog_task", "_pin_autoload_task"):
            task = getattr(self, task_attr, None)
            if task:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                setattr(self, task_attr, None)

    async def _load_configs_from_db(self) -> None:
        async with database.AsyncSessionLocal() as session:
            result = await session.execute(sa.select(ModelConfig))
            configs = list(result.scalars().all())

            canonical_map: dict[str, tuple[ModelConfig, str]] = {}
            duplicates: list[ModelConfig] = []
            for cfg in configs:
                try:
                    canonical_model_id, backend_model_id = normalize_model_ref(
                        cfg.backend_type, cfg.model_id
                    )
                except ValueError as exc:
                    logger.warning(
                        "invalid_model_config_skipped",
                        model_id=cfg.model_id,
                        backend_type=cfg.backend_type,
                        error=str(exc),
                    )
                    continue

                normalized_backend = str(cfg.backend_type or "").strip().lower()
                if cfg.model_id != canonical_model_id:
                    cfg.model_id = canonical_model_id
                if cfg.backend_type != normalized_backend:
                    cfg.backend_type = normalized_backend

                if canonical_model_id in canonical_map:
                    duplicates.append(cfg)
                    continue
                canonical_map[canonical_model_id] = (cfg, backend_model_id)

            for duplicate in duplicates:
                await session.delete(duplicate)

            await session.commit()

            logical_rows = (await session.execute(sa.select(LogicalModel))).scalars().all()
            registry_meta = {row.model_key: row.registry_metadata for row in logical_rows}
            self._default_backends = {row.model_key: row.default_backend for row in logical_rows}

        for canonical_model_id, (cfg, backend_model_id) in canonical_map.items():
            backend_type = str(cfg.backend_type or "").strip().lower()
            self._states[canonical_model_id] = ModelState(
                model_id=canonical_model_id,
                # The id is ``<backend>/<model_key>``; what the backend needs
                # (HF repo, Ollama tag, voice...) lives in the artifact.
                backend_model_id=model_artifacts.backend_ref(cfg.artifact, backend_model_id),
                model_key=cfg.model_key,
                artifact=cfg.artifact,
                display_name=cfg.display_name or backend_model_id,
                backend_type=backend_type,
                load_policy=LoadPolicy(cfg.load_policy),
                pin_permanent=cfg.pin_permanent,
                preferred_gpu=cfg.preferred_gpu,
                extra_config=self._derived_extra_config(
                    backend_type,
                    cfg.artifact,
                    cfg.extra_config,
                    registry_meta.get(cfg.model_key),
                ),
                created_at=cfg.created_at,
                updated_at=cfg.updated_at,
            )
            self._load_locks[canonical_model_id] = asyncio.Lock()
            self._persisted_model_ids.add(canonical_model_id)

    @staticmethod
    def _derived_extra_config(
        backend_type: str,
        artifact: dict | None,
        extra_config: dict | None,
        registry_metadata: dict | None = None,
    ) -> dict:
        """In-memory extra_config: the persisted one plus what is derived and
        never stored — the artifact's resolved file paths and the model's
        upstream ``registry_metadata`` (kept here for the readers that expect
        it in extra_config)."""
        extra = model_artifacts.materialize(
            backend_type, artifact, extra_config, model_artifacts.ollama_root()
        )
        if registry_metadata:
            extra["registry_metadata"] = registry_metadata
        return extra

    async def _purge_orphan_redis_states(self) -> None:
        """Drop ``model:state:*`` keys of models that no longer exist.

        They never expire, so every rename or deletion that bypassed
        delete_model (migration 0034 renames every llama.cpp id) left them
        behind for good, and stats/UI kept showing phantom models.
        """
        try:
            from ocabra.redis_client import get_redis

            client = get_redis()
            known = set(self._states)
            removed = 0
            async for key in client.scan_iter(match="model:state:*", count=500):
                key_s = key.decode() if isinstance(key, bytes) else str(key)
                model_id = key_s[len("model:state:") :]
                base = strip_worker_suffix(model_id)
                if model_id not in known and base not in known:
                    removed += int(await client.delete(key_s))
            if removed:
                logger.info("orphan_model_states_purged", removed=removed)
        except Exception as exc:  # noqa: BLE001 — housekeeping must never block startup
            logger.warning("orphan_model_states_purge_failed", error=str(exc))

    async def stop_worker_process(self, state: ModelState) -> None:
        """Stop the backend process (or daemon-side model) serving ``state``.

        The one place that knows how each backend is told to stop: Ollama
        models live in a shared daemon and are unloaded through its endpoint;
        every other backend kills its own worker. Used by :meth:`unload` and by
        the process monitor when a worker dies or hangs.
        """
        backend = await self._worker_pool.get_backend(state.backend_type)
        if (
            state.backend_type == "ollama"
            and state.worker_info is not None
            and state.worker_info.endpoint_url
        ):
            await backend.unload(
                state.backend_model_id,
                endpoint_url=state.worker_info.endpoint_url,
            )
        else:
            await backend.unload(state.backend_model_id)

    async def _publish_event(self, model_id: str, event: str) -> None:
        """Tell the dashboard a model changed. Never raises (except cancellation).

        It is a notification, not part of the state machine, but it runs in
        the middle of it: load() and unload() set LOADING/UNLOADING and publish
        before their ``try``. A Redis error there used to escape and leave the
        model stuck in that state with its worker alive; the next request then
        started a second worker next to it.
        """
        state = self._states.get(model_id)
        if not state:
            return
        try:
            await publish(
                "model:events",
                {
                    "event": event,
                    "model_id": model_id,
                    "canonical_model_id": self._canonical_runtime_model_id(model_id),
                    "new_status": state.status.value,
                },
            )
        except Exception as exc:  # noqa: BLE001 - see docstring
            logger.warning(
                "model_event_publish_failed", model_id=model_id, model_event=event, error=str(exc)
            )
        await self._persist_state(model_id)

    async def _persist_state(self, model_id: str) -> None:
        state = self._states.get(model_id)
        if not state:
            return
        try:
            await set_key(f"model:state:{model_id}", state.to_dict())
        except Exception as exc:
            logger.warning("model_state_persist_failed", model_id=model_id, error=str(exc))

    async def _hydrate_last_request_at_from_redis(self) -> None:
        for model_id, state in self._states.items():
            try:
                payload = await get_key(f"model:state:{model_id}")
            except Exception as exc:
                logger.warning(
                    "model_state_restore_failed",
                    model_id=model_id,
                    error=str(exc),
                )
                continue

            if not isinstance(payload, dict):
                continue

            parsed = self._parse_datetime(payload.get("last_request_at"))
            if parsed is not None:
                state.last_request_at = parsed

            # Restore the last-known capabilities so cold models can report
            # them ("cached") instead of all-false until their first load.
            if state.status != ModelStatus.LOADED and not capabilities_populated(
                state.capabilities
            ):
                restored = BackendCapabilities.from_dict(payload.get("capabilities"))
                if capabilities_populated(restored):
                    state.capabilities = heal_cached_capabilities(state, restored)

    async def _share_capabilities_with_base(self, state: ModelState) -> None:
        """Copy a derived worker's live capability flags to its base model.

        Models with presets are only ever served by derived workers
        (``<base>::<hash>``); the base state, which ``/v1/models`` and the
        routers read, never loads, so it kept the name heuristic forever.
        2026-11-15: ``ornith-1.5:35b`` loads its vision projector and answers
        images, yet was listed (and routed) as ``vision: false``.

        Only the boolean flags are shared: numeric fields (context, slots) are
        the preset's own, and the public context comes from the presets.
        A loaded base keeps its own live capabilities.
        """
        if not is_derived_worker_key(state.model_id):
            return
        base = self._states.get(strip_worker_suffix(state.model_id))
        if base is None or base.status == ModelStatus.LOADED:
            return
        merged = base.capabilities.to_dict()
        for key, value in state.capabilities.to_dict().items():
            if isinstance(value, bool):
                merged[key] = value
        base.capabilities = BackendCapabilities.from_dict(merged)
        # Persisted so the base keeps them ("cached") across restarts.
        await self._persist_state(base.model_id)

    @staticmethod
    def _parse_datetime(value: object) -> datetime | None:
        if not isinstance(value, str) or not value.strip():
            return None

        normalized = value.strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)

    async def touch_last_request_at(self, model_id: str, at: datetime | None = None) -> None:
        state = self._states.get(model_id)
        if not state:
            raise KeyError(f"Model '{model_id}' not configured")

        state.last_request_at = at or datetime.now(UTC)
        await self._persist_state(model_id)

    async def mark_runtime_request(
        self,
        model_id: str,
        required_tokens: int | None = None,
        at: datetime | None = None,
    ) -> None:
        """Record demand that should keep a high-context runtime resident.

        Small requests routed through an already-loaded large context do not
        normally extend its grace period. This is separate from the generic
        LRU timestamp, which every successful request must still update.
        """

        state = self._states.get(model_id)
        if state is None or not isinstance(state.extra_config, dict):
            return
        runtime = state.extra_config.get("_runtime")
        if not isinstance(runtime, dict):
            return
        effective = int(runtime.get("effective_context") or 0)
        default = int(runtime.get("default_context") or effective)
        required = int(required_tokens or 0)
        extend_small = bool(runtime.get("small_requests_extend_large_ttl", False))
        if effective <= default or required > default or extend_small:
            runtime["last_large_request_at"] = (at or datetime.now(UTC)).isoformat()
            await self._persist_state(model_id)

    def _notify_event_listeners(self, event: str, state: "ModelState") -> None:
        if not self._event_listeners:
            return

        payload = {
            "event": event,
            "model_id": state.model_id,
            "backend_type": state.backend_type,
            "display_name": state.display_name,
            "load_policy": state.load_policy.value,
            "new_status": state.status.value,
            "status": state.status.value,
        }
        for listener in list(self._event_listeners):
            self._create_background_task(
                self._run_event_listener(listener, payload),
                task_name=f"listener:{payload.get('event')}:{payload.get('model_id')}",
                model_id=payload.get("model_id"),
                event=payload.get("event"),
            )

    async def _run_event_listener(
        self,
        listener: Callable[[dict], Awaitable[None]],
        payload: dict,
    ) -> None:
        try:
            await listener(payload)
        except Exception as exc:
            logger.warning(
                "model_event_listener_failed",
                lifecycle_event=payload.get("event"),
                model_id=payload.get("model_id"),
                error=str(exc),
            )

    async def _estimate_load_footprint(self, state: "ModelState", backend: Any) -> tuple[int, bool]:
        """Pre-load VRAM estimate (MB) plus whether it is a hand-validated
        measurement. Behaviour-preserving seam of :meth:`_load_model` (REF-05)."""
        model_id = state.model_id
        vram_needed = await backend.get_vram_estimate_mb(
            state.backend_model_id, extra_config=state.extra_config
        )
        manually_validated_vram = False
        if state.backend_type == "bitnet":
            vram_needed = self._estimate_bitnet_vram_from_config(state)
        elif is_llama_cpp_family(state.backend_type):
            # The llama.cpp backend can only estimate VRAM after load
            # (its option cache is filled in load()); estimate from the
            # GGUF size + config so the scheduler sees the real need and
            # can evict/pick a GPU with room instead of blindly starting.
            est = estimate_llama_cpp_vram_from_config(
                state,
                default_gpu_layers=settings.llama_cpp_gpu_layers,
                default_ctx_size=settings.llama_cpp_ctx_size,
            )
            if est > 0:
                vram_needed = est
            # llama.cpp's own projection beats the formula when the
            # tool is installed (2026-11-16: gemma4:26b with experts in
            # RAM was refused on Mapache's 1660 for 22 MB by a formula
            # estimate 619 MB above the real load). A validated
            # measurement below still wins.
            projected = await self._project_llama_cpp_vram(state, backend)
            if projected:
                vram_needed = projected
            runtime_meta = (
                state.extra_config.get("_runtime") if isinstance(state.extra_config, dict) else None
            )
            calibrated_vram = (
                runtime_meta.get("capacity_vram_mb")
                if isinstance(runtime_meta, dict) and runtime_meta.get("capacity_validated")
                else None
            )
            try:
                calibrated_vram_mb = int(calibrated_vram or 0)
            except (TypeError, ValueError):
                calibrated_vram_mb = 0
            if calibrated_vram_mb > 0:
                logger.info(
                    "llama_cpp_validated_vram_applied",
                    model_id=model_id,
                    estimated_vram_mb=vram_needed,
                    calibrated_vram_mb=calibrated_vram_mb,
                )
                vram_needed = calibrated_vram_mb
                manually_validated_vram = True
        elif state.backend_type == "rustingstrata":
            from ocabra.core.background_requests import is_background

            auto = await self._rustingstrata_auto_budget(
                state, backend, preferred_gpu=state.preferred_gpu, release=not is_background()
            )
            if auto is not None:
                vram_needed = auto.budget_mb
        elif state.backend_type == "vllm":
            # vLLM's own get_vram_estimate_mb is weights-only. Long-context
            # loads then pass the eviction filter (weights fit) but crash
            # inside vLLM when the paged KV pool can't hold one sequence
            # at max_model_len — no eviction was ever going to fix that
            # because oCabra never asked for the KV reserve. Estimate the
            # honest weights + KV(max_model_len × 1) + overhead so the
            # eviction path frees the right amount.
            est = estimate_vllm_vram_from_config(
                state,
                models_dir=settings.models_dir,
                default_gpu_memory_utilization=float(settings.vllm_gpu_memory_utilization),
                hf_cache_dir=getattr(settings, "hf_cache_dir", None),
            )
            if est > 0:
                vram_needed = est
        return vram_needed, manually_validated_vram

    async def _rustingstrata_auto_budget(
        self,
        state: "ModelState",
        backend: Any,
        *,
        preferred_gpu: int | None,
        release: bool,
    ) -> "RustingStrataBudget | None":
        """The VRAM budget of a RustingStrata model without one set by hand
        (see :func:`rustingstrata_budget` for the rule), on ``preferred_gpu``
        when set, else on the GPU that needs no eviction for it (the one that
        gives most otherwise). ``release=False``: a load that may not evict
        gets only what is free now. ``None`` when the user set a budget or
        there is no GPU to size from."""
        if self._gpu_manager is None or not hasattr(backend, "vram_bounds_mb"):
            return None
        if backend.user_budget_mb(state.extra_config):
            return None
        from ocabra.core.auto_setup import gpu_budgets

        try:
            states = await self._gpu_manager.get_all_states()
        except Exception:  # noqa: BLE001 - sizing is advisory before admission
            return None
        indices = [int(getattr(g, "index", -1)) for g in states]
        if preferred_gpu is not None:
            indices = [i for i in indices if i == int(preferred_gpu)]
        if not indices:
            return None
        # Both with the buffer and foreign processes (a desktop) out, and
        # without the eviction threshold: the figures admission compares.
        free = {
            b.index: b.budget_mb
            for b in await gpu_budgets(self, indices, margin_mb=0, release=False, threshold=False)
        }
        releasable = (
            {
                b.index: b.budget_mb
                for b in await gpu_budgets(self, indices, margin_mb=0, threshold=False)
            }
            if release
            else free
        )
        if not free:
            return None
        minimum, most = await backend.vram_bounds_mb(state.extra_config)
        options = [
            rustingstrata_budget(
                gpu,
                free=free[gpu],
                releasable=max(free[gpu], releasable.get(gpu, free[gpu])),
                minimum=minimum,
                most=most,
            )
            for gpu in indices
            if gpu in free
        ]
        # A GPU that reaches the model's minimum first: one that "needs no
        # eviction" but cannot hold it made the load fail while another GPU
        # could (review of backends#51). Among those, no eviction first; then
        # the biggest budget (if none reaches it, the error names the GPU
        # that can give most); then the lowest index.
        return max(
            options,
            key=lambda o: (
                o.budget_mb >= o.minimum_mb,
                o.budget_mb >= o.minimum_mb and o.budget_mb <= o.free_mb,
                o.budget_mb,
                -o.gpu,
            ),
        )

    async def _resolve_load_placement(
        self,
        state: "ModelState",
        *,
        vram_needed: int,
        gpu_managed: bool,
        manually_validated_vram: bool,
    ) -> _LoadPlacement:
        """Resolve forced placement, base allowances and the observed-VRAM
        raise inside the gate, before admission. Behaviour-preserving seam of
        :meth:`_load_model` (REF-05)."""
        model_id = state.model_id
        # Admission must share the same critical section as the
        # backend start. Otherwise another model (notably Ollama,
        # whose runner may span every GPU) can consume VRAM after
        # vLLM's headroom check but before its process starts.
        # Runtime placement ``_runtime.gpu_indices`` bypasses
        # scheduler placement for both one and many GPUs.
        # A forced single-GPU preset must not be widened to a
        # spill allocation merely because its conservative
        # estimate exceeds that card while the backend's
        # measured configuration is known to fit there.
        _runtime_meta = (
            state.extra_config.get("_runtime") if isinstance(state.extra_config, dict) else None
        )
        required_gpu_indices: list[int] | None = None
        required_gpu_vram_mb: dict[int, int] | None = None
        if isinstance(_runtime_meta, dict):
            raw_indices = _runtime_meta.get("gpu_indices") or []
            if isinstance(raw_indices, list) and raw_indices:
                try:
                    required_gpu_indices = [int(i) for i in raw_indices]
                except (TypeError, ValueError):
                    required_gpu_indices = None
            raw_per_gpu = _runtime_meta.get("capacity_vram_by_gpu_mb")
            if isinstance(raw_per_gpu, dict) and required_gpu_indices:
                try:
                    candidate = {
                        int(index): max(0, int(value)) for index, value in raw_per_gpu.items()
                    }
                    if all(index in candidate for index in required_gpu_indices):
                        required_gpu_vram_mb = {
                            index: candidate[index] for index in required_gpu_indices
                        }
                except (TypeError, ValueError):
                    required_gpu_vram_mb = None
        # A llama.cpp model without a preset placement picks
        # its GPUs by ``split_policy`` among the GPUs it does
        # not exclude (see _llama_cpp_base_placement).
        base_allowed_gpus: list[int] | None = None
        base_allow_split = True
        split_rebalance: dict | None = None
        if is_llama_cpp_family(state.backend_type) and gpu_managed and not required_gpu_indices:
            (
                always_gpus,
                base_allowed_gpus,
                base_allow_split,
            ) = await self._llama_cpp_base_placement(state)
            if always_gpus:
                required_gpu_indices = always_gpus
        if (
            is_llama_cpp_family(state.backend_type)
            and required_gpu_indices
            and len(required_gpu_indices) > 1
            and required_gpu_vram_mb is None
        ):
            llama_config = state.extra_config.get("llama_cpp")
            tensor_split = (
                llama_config.get("tensor_split") if isinstance(llama_config, dict) else None
            )
            # llama.cpp's own projection per GPU first: shares of the split
            # are layers, not memory. With MoE experts in RAM the first
            # layers are light, so «total × ratio» asked 25.8 GB of the 3090
            # for Mistral Small 4 (23.1 projected), the load-time rebalance
            # moved layers to the 3060 and the load ran out of memory there
            # (2026-12-17).
            required_gpu_vram_mb = self._projected_shares(
                model_id, required_gpu_indices, vram_needed
            )
            if (
                required_gpu_vram_mb is None
                and isinstance(tensor_split, list)
                and len(tensor_split) == len(required_gpu_indices)
            ):
                try:
                    ratios = [max(0.0, float(value)) for value in tensor_split]
                    ratio_total = sum(ratios)
                    if ratio_total > 0:
                        required_gpu_vram_mb = {
                            gpu_index: math.ceil(vram_needed * ratio / ratio_total)
                            for gpu_index, ratio in zip(
                                required_gpu_indices,
                                ratios,
                                strict=True,
                            )
                        }
                except (TypeError, ValueError):
                    required_gpu_vram_mb = None
        # An automatic split (oCabra computed it) may adapt to the free
        # VRAM at admission; one set by hand never does.
        if (
            is_llama_cpp_family(state.backend_type)
            and required_gpu_indices
            and len(required_gpu_indices) > 1
            and isinstance(_runtime_meta, dict)
            # ``placement.auto``: oCabra computed the split (auto_setup). Read
            # from the placement already in ``_runtime`` — a new ``_runtime``
            # key would change the worker key of every loaded preset.
            and isinstance(_runtime_meta.get("placement"), dict)
            and _runtime_meta["placement"].get("auto")
            and settings.llama_cpp_auto_split_rebalance
        ):
            llama_section = state.extra_config.get("llama_cpp")
            auto_split = (
                llama_section.get("tensor_split") if isinstance(llama_section, dict) else None
            )
            if isinstance(auto_split, list) and len(auto_split) == len(required_gpu_indices):
                try:
                    split_rebalance = {
                        "order": list(required_gpu_indices),
                        "ratios": [max(0.0, float(v)) for v in auto_split],
                    }
                except (TypeError, ValueError):
                    split_rebalance = None
        # Raise the estimate to what this exact configuration
        # was measured to hold last time (see observed_vram).
        # Fingerprinted here, before use-case resolution
        # rewrites extra_config, and recorded with the same
        # fingerprint once the worker is up.
        observed_fingerprint: str | None = None
        raised_to_observed = False
        # A preset validated by hand keeps its measured figure:
        # those sit at the edge of the card on purpose (qwen3.8
        # "normal": 24,000 of 24,159), and margin on top would
        # make them unloadable. Learning still records them.
        if is_llama_cpp_family(state.backend_type) and gpu_managed:
            observed_fingerprint = observed_vram.footprint_fingerprint(state.extra_config)
            observed = await observed_vram.lookup(model_id, fingerprint=observed_fingerprint)
            if (
                observed
                and not manually_validated_vram
                and settings.llama_cpp_observed_vram_apply
                and self._gpu_manager is not None
            ):
                # Same free-VRAM reading the admission will use:
                # physical for validated presets, buffered else.
                physical = bool(
                    isinstance(_runtime_meta, dict) and _runtime_meta.get("capacity_validated")
                )
                ceilings = {
                    gpu: self._gpu_manager.admission_ceiling_mb(gpu, physical=physical)
                    for gpu in set(observed) | set(required_gpu_vram_mb or {})
                }
                raised_total, raised_per_gpu = observed_vram.raise_to_observed(
                    vram_needed, required_gpu_vram_mb, observed, ceilings
                )
                if raised_total != vram_needed or (raised_per_gpu != required_gpu_vram_mb):
                    logger.info(
                        "llama_cpp_observed_vram_applied",
                        model_id=model_id,
                        estimated_vram_mb=vram_needed,
                        observed_per_gpu_mb=observed,
                        vram_needed_mb=raised_total,
                        required_gpu_vram_mb=raised_per_gpu,
                        ceilings_mb=ceilings,
                    )
                raised_to_observed = raised_total > vram_needed
                vram_needed, required_gpu_vram_mb = (
                    raised_total,
                    raised_per_gpu,
                )
        return _LoadPlacement(
            vram_needed=vram_needed,
            required_gpu_indices=required_gpu_indices,
            required_gpu_vram_mb=required_gpu_vram_mb,
            base_allowed_gpus=base_allowed_gpus,
            base_allow_split=base_allow_split,
            observed_fingerprint=observed_fingerprint,
            split_rebalance=split_rebalance if required_gpu_vram_mb else None,
            raised_to_observed=raised_to_observed,
        )

    async def _resolve_use_case_extra(
        self, state: "ModelState", gpu_indices: list[int] | None, gpu_managed: bool
    ) -> Any:
        """Resolve the use-case plan against the admitted GPUs and return the
        effective ``extra_config``. Advisory: never blocks a load.
        Behaviour-preserving seam of :meth:`_load_model` (REF-05)."""
        model_id = state.model_id
        # Use-case resolution stays inside the gate because it
        # depends on the GPU selected by admission.
        effective_extra = state.extra_config
        try:
            if self._gpu_manager and (
                (gpu_managed and gpu_indices) or state.backend_type == "ollama"
            ):
                from ocabra.core.vram_capacity import (
                    apply_use_case_flags,
                    resolve_use_case,
                )

                gpu_states = await self._gpu_manager.get_all_states()
                if gpu_indices and len(gpu_indices) > 1:
                    # Multi-GPU forced placement (Ollama's
                    # shared pool, llama.cpp/bitnet's
                    # --split-mode layer): capacity is the
                    # SUM across every selected GPU, not
                    # just the first one. Using only
                    # gpu_indices[0] here used to size the
                    # use-case plan against a single GPU
                    # (often the smallest) that alone
                    # can't even hold the weights,
                    # producing a zero/negative budget —
                    # apply_use_case_flags then silently
                    # no-ops on falsy ctx and the load
                    # keeps whatever stale ctx_size was
                    # already in extra_config.
                    gpu_total = sum(g.total_vram_mb for g in gpu_states if g.index in gpu_indices)
                else:
                    target_gpu = gpu_indices[0] if gpu_indices else state.preferred_gpu
                    if target_gpu is None and gpu_states:
                        target_gpu = max(
                            gpu_states,
                            key=lambda gpu: gpu.total_vram_mb,
                        ).index
                    tgt = next(
                        (g for g in gpu_states if g.index == target_gpu),
                        None,
                    )
                    gpu_total = tgt.total_vram_mb if tgt else 0
                if gpu_total:
                    plan = await resolve_use_case(state, gpu_total, gpu_indices=gpu_indices)
                    if plan and plan.get("applied"):
                        effective_extra = apply_use_case_flags(
                            state.extra_config,
                            state.backend_type,
                            plan,
                        )
                        logger.info(
                            "use_case_applied",
                            model_id=model_id,
                            effective_context=plan.get("effective_context"),
                            slots=plan.get("slots"),
                            measured_context=plan.get("measured_context"),
                            warnings=plan.get("warnings"),
                        )
        except Exception as exc:  # noqa: BLE001
            # Planning is advisory and must never block a load.
            logger.warning(
                "use_case_resolution_failed",
                model_id=model_id,
                error=str(exc),
            )
            effective_extra = state.extra_config
        return effective_extra

    async def _start_backend_worker(
        self,
        state: "ModelState",
        backend: Any,
        gpu_indices: list[int] | None,
        assigned_port: int,
        effective_extra: Any,
    ) -> "tuple[WorkerInfo, set]":
        """Start the worker process under a VRAM-progress monitor and return
        its :class:`WorkerInfo` plus the pre-load raw PID set used for
        adoption. Behaviour-preserving seam of :meth:`_load_model` (REF-05)."""
        model_id = state.model_id
        # Ollama is one shared daemon now (no per-GPU pools to
        # pick): the scheduler's GPUs are only its accounting.
        backend_gpu_indices = gpu_indices
        monitor_task = (
            asyncio.create_task(self._monitor_load_vram_progress(model_id, backend_gpu_indices))
            if backend_gpu_indices and self._gpu_manager
            else None
        )
        raw_before = (
            self._gpu_manager.raw_compute_pids(backend_gpu_indices)
            if backend_gpu_indices
            and callable(getattr(self._gpu_manager, "raw_compute_pids", None))
            else set()
        )
        try:
            worker_info = await backend.load(
                state.backend_model_id,
                backend_gpu_indices,
                port=assigned_port,
                extra_config=effective_extra,
                load_policy=state.load_policy.value,
            )
        finally:
            if monitor_task is not None:
                monitor_task.cancel()
                with suppress(asyncio.CancelledError):
                    await monitor_task
        return worker_info, raw_before

    async def _commit_loaded_state(
        self,
        state: "ModelState",
        backend: Any,
        *,
        worker_info: "WorkerInfo",
        raw_before: set,
        vram_needed: int,
        required_gpu_vram_mb: dict[int, int] | None,
        observed_fingerprint: str | None,
        gpu_managed: bool,
        sized_by_measurement: bool = False,
    ) -> tuple[list[int], int]:
        """Record capabilities, residency and the VRAM lock for a worker that
        just started, and publish it to the pool. Returns the actual GPU
        placement and the effective VRAM figure. Behaviour-preserving seam of
        :meth:`_load_model` (REF-05).

        ``sized_by_measurement``: admission sized this load with a reading of
        this same configuration (a hand-validated preset capacity or the
        observed-VRAM raise), which then rules over the worker's formula like
        a projection does (backends#63)."""
        model_id = state.model_id
        capabilities = await backend.get_capabilities(state.backend_model_id)
        capabilities = self._apply_capability_fallbacks(state, capabilities)

        # WorkerInfo.gpu_indices is always a list (never
        # None) — CPU-only backends (e.g. Piper) report
        # [] deliberately. An `or gpu_indices` fallback
        # here would silently replace that empty list
        # with the scheduler's REQUESTED placement,
        # making a CPU-only model look GPU-resident in
        # the UI/stats even though it never touched that
        # GPU. Found 2026-10-28: Piper models showed a
        # GPU badge and VRAM attribution on a GPU card
        # they never loaded onto.
        actual_gpu_indices = worker_info.gpu_indices
        adopt = getattr(self._gpu_manager, "adopt_new_processes", None)
        if callable(adopt) and actual_gpu_indices:
            with suppress(Exception):
                adopt(
                    actual_gpu_indices,
                    raw_before,
                    worker_info.pid,
                    expected_mb=int(vram_needed or 0) or None,
                )
        # Whether admission sized this load with llama.cpp's own projection
        # (llama-fit-params) of this exact configuration, or with a reading of
        # it. Read before the calibration task below takes the projection away.
        # A validated preset capacity sits below the projection on purpose
        # (gemma4:26b on the 3090: 22398 validated, 24690 projected, 21570
        # held), and the formula (23600) won there until backends#63.
        projected_mb = int(
            (self._last_projection.get(model_id) or {}).get("estimated_vram_mb") or 0
        )
        projection_rules = is_llama_cpp_family(state.backend_type) and (
            (projected_mb > 0 and int(vram_needed or 0) >= projected_mb)
            or (sized_by_measurement and int(vram_needed or 0) > 0)
        )
        if model_id in self._last_projection and actual_gpu_indices:
            spawn(
                self._calibrate_after_load(model_id, worker_info.pid, list(actual_gpu_indices)),
                name=f"llama-fit-calibrate:{model_id}",
            )
        state.worker_info = worker_info
        state.current_gpu = actual_gpu_indices
        # Prefer the honest pre-load estimate over the backend's
        # weights-only report so KV cache is represented too.
        #
        # llama.cpp's worker report is the planner formula, which admission
        # only uses when there is no projection. With one, the formula must
        # not win afterwards: its MTP draft term extrapolates 549 MB per slot
        # beyond the 1-3 slots it was measured at, and Qwen4-35B-A3B with 4
        # slots on an 8176 MB RX 6650 XT was recorded at 9969 MB — and locked
        # at that, leaving the card with no free VRAM for anything else —
        # while it held 7074 (backends#62). What the process holds, once
        # measured below, is the floor.
        effective_vram_mb = (
            int(vram_needed) if projection_rules else max(worker_info.vram_used_mb, vram_needed)
        )
        state.vram_used_mb = effective_vram_mb
        state.vram_estimate_mb = max(0, int(vram_needed or 0))
        state.ram_used_mb = (
            await _measure_process_ram_mb(worker_info.pid) if not actual_gpu_indices else 0
        )
        state.capabilities = capabilities
        await self._share_capabilities_with_base(state)
        state.status = ModelStatus.LOADED
        state.live_context = self._initial_live_context(state, backend)
        self._live_context_unsupported.discard(state.model_id)
        state.loaded_at = datetime.now(UTC)
        state.error_message = None
        # The requests that waited for this load have not reached it yet: a
        # load queued behind this one used to evict it in that gap and they
        # died with «All connection attempts failed» (rpdcst, gemma4:26b,
        # 2026-12-11 05:14 and 06:11).
        grace = float(settings.eviction_fresh_load_grace_s)
        if grace > 0:
            self._fresh_until[state.model_id] = time.monotonic() + grace
        self._served_since_load[state.model_id] = 0

        if gpu_managed and self._gpu_manager:
            # An even split across GPUs is wrong whenever
            # a tensor-split worker doesn't actually land
            # evenly (the common case — layer counts and
            # KV share rarely divide cleanly). Prefer the
            # real per-GPU usage NVML already reports for
            # this worker's PID, which GPUManager samples
            # into GPUState.processes.
            #
            # Only trust it when every GPU this worker
            # touched has a reading — a partial one (hw-
            # monitor's poll hasn't caught up with the
            # just-spawned PID on every GPU yet) is worse
            # than the even-split fallback: locking 0 on
            # a GPU that's actually heavily used lets the
            # next admission over-subscribe it. Reproduced
            # live 2026-11-04: qwen3.8:27b split 8.3 GB/
            # 23.2 GB across two GPUs but got locked for
            # ~15.7 GB on *each*, making GPU0 register as
            # fully reserved (free computed as negative,
            # clamped to 0) while it actually had ~3.6 GB
            # physically free — starving an unrelated
            # whisper load that would have fit there.
            #
            # Read live from this container's NVML: the
            # polled snapshot came from hw-monitor, whose
            # PID namespace sees no processes at all, so
            # until 2026-11-09 this always fell back to the
            # even split. Limited to llama.cpp, whose worker
            # execs llama-server so the recorded PID is the
            # one holding the memory; vLLM's is not (its
            # EngineCore child allocates), and a small
            # reading there would under-lock every GPU.
            real_per_gpu_mb: dict[int, int] = {}
            if worker_info.pid and is_llama_cpp_family(state.backend_type):
                try:
                    for gpu_idx in actual_gpu_indices:
                        measured = self._gpu_manager.get_process_vram_mb(gpu_idx).get(
                            worker_info.pid
                        )
                        if measured:
                            real_per_gpu_mb[gpu_idx] = int(measured)
                except Exception:  # noqa: BLE001
                    real_per_gpu_mb = {}
            measured_everywhere = bool(actual_gpu_indices) and len(real_per_gpu_mb) == len(
                actual_gpu_indices
            )
            if projection_rules and measured_everywhere:
                # Never record less than the process already holds: a
                # projection can trail the real load by tens of MB
                # (qwen3.8: 23422 projected, 23448 held) until its
                # calibration offset is learned.
                effective_vram_mb = max(effective_vram_mb, sum(real_per_gpu_mb.values()))
                state.vram_used_mb = effective_vram_mb
            fallback_per_gpu = effective_vram_mb // max(1, len(actual_gpu_indices))
            if measured_everywhere and observed_fingerprint is not None:
                await observed_vram.record(
                    model_id,
                    fingerprint=observed_fingerprint,
                    per_gpu_mb=real_per_gpu_mb,
                )
            if measured_everywhere:
                await self._record_vram_curve_point(
                    model_id, state, real_per_gpu_mb, list(actual_gpu_indices)
                )
            # The single-GPU lock keeps the estimate, as before;
            # the reading reaches it through the next admission.
            use_real = len(actual_gpu_indices) > 1 and measured_everywhere
            for gpu_idx in actual_gpu_indices:
                configured = (required_gpu_vram_mb or {}).get(gpu_idx)
                await self._gpu_manager.lock_vram(
                    gpu_idx,
                    (
                        real_per_gpu_mb[gpu_idx]
                        if use_real
                        else configured
                        if configured is not None
                        else fallback_per_gpu
                    ),
                    model_id,
                )

        # Make the completed model visible to the next admission
        # before releasing the gate.
        self._worker_pool.set_worker(model_id, worker_info)
        return actual_gpu_indices, effective_vram_mb

    async def _rollback_failed_load(
        self,
        state: "ModelState",
        model_id: str,
        *,
        backend_to_unload: Any | None,
        assigned_port: int,
        cleanup_log_event: str,
    ) -> None:
        """Undo a load that failed or was cancelled: stop any started worker,
        release the port and clear residency. Shared ``rollback`` seam of the
        three exception handlers in :meth:`_load_model` (REF-05); keeps each
        handler's own state transition and event publishing at the call site."""
        try:
            if backend_to_unload is not None:
                await backend_to_unload.unload(state.backend_model_id)
        except Exception:  # noqa: BLE001
            logger.warning(cleanup_log_event, model_id=model_id)
        self._worker_pool.remove_worker(model_id)
        if assigned_port:
            self._worker_pool.release_port(assigned_port)
        await self._release_failed_load_residency(state, model_id)

    async def _load_model(
        self,
        model_id: str,
        force_gpu: int | None = None,
        allow_pressure_eviction: bool = True,
    ) -> "ModelState":
        # A background request with no interactive traffic anywhere loads as an
        # interactive one would (core/background_requests.py): yielding its
        # turn must not mean no service when there is nobody to yield to.
        from ocabra.core.background_requests import (
            INTERACTIVE,
            current_request_class,
            interactive_traffic,
            is_background,
        )

        if is_background() and not interactive_traffic(self):
            logger.info("background_load_as_interactive", model_id=model_id)
            token = current_request_class.set(INTERACTIVE)
            try:
                return await self._load_model(
                    model_id,
                    force_gpu=force_gpu,
                    allow_pressure_eviction=allow_pressure_eviction,
                )
            finally:
                current_request_class.reset(token)

        state = self._states[model_id]
        # «Mi servidor, mis reglas»: a load a peer triggers may not push out a
        # model in use here if its rules say so (core/federation_rules.py).
        from ocabra.core.federation_rules import current_peer_rules

        peer_rules = current_peer_rules.get()
        if peer_rules is not None and not peer_rules.allow_evict:
            allow_pressure_eviction = False
        # A background request (core/background_requests.py) with interactive
        # traffic around never makes room: its model goes only into VRAM that
        # is already free (or that its own idle models free).
        background_load = is_background()
        if background_load:
            allow_pressure_eviction = False
            if force_gpu is None and state.status != ModelStatus.LOADED:
                await self._make_room_for_background(state)

        async with self._acquire_model_load_lock(model_id):
            if state.status == ModelStatus.LOADED:
                return state

            status_before_load = state.status
            error_before_load = state.error_message
            state.status = ModelStatus.LOADING
            load_started_at = datetime.now(UTC)
            load_task = asyncio.current_task()
            if load_task is not None:
                self._load_tasks[model_id] = load_task

            try:
                # Inside the try: a cancellation on this first await (a
                # Realtime session closing as its background load starts) used
                # to skip the cleanup below and leave the model in LOADING for
                # good, so nothing would load it again until a restart.
                await self._publish_event(model_id, "status_changed")
                if state.artifact:
                    # Re-resolve on every load: an ``ollama pull`` that updated
                    # the tag points it at a new blob, and the old one is gone.
                    state.extra_config = model_artifacts.materialize(
                        state.backend_type,
                        state.artifact,
                        state.extra_config,
                        model_artifacts.ollama_root(),
                    )
                backend = await self._worker_pool.get_backend(state.backend_type)
                vram_needed, manually_validated_vram = await self._estimate_load_footprint(
                    state, backend
                )

                # A node with no NVIDIA driver (setup.sh --cpu) runs llama.cpp
                # and BitNet in RAM whatever the config says: their GPU
                # admission asked for VRAM that does not exist and refused
                # every load («Need 3018 MB VRAM; total free 0 MB»).
                # llama.cpp also runs on AMD cards (Vulkan/ROCm builds);
                # BitNet is a CUDA build only.
                from ocabra.core.backend_installer import (
                    cuda_driver_available,
                    llama_gpu_available,
                )

                is_llama = is_llama_cpp_family(state.backend_type)
                no_gpu_node = (
                    not await asyncio.to_thread(llama_gpu_available)
                    if is_llama
                    else not cuda_driver_available()
                )
                bitnet_cpu_only = state.backend_type == "bitnet" and (
                    no_gpu_node or self._resolve_bitnet_gpu_layers(state) <= 0
                )
                llama_cpp_cpu_only = is_llama and (
                    no_gpu_node
                    or resolve_llama_cpp_gpu_layers(state, settings.llama_cpp_gpu_layers) <= 0
                )
                gpu_managed = (
                    state.backend_type != "ollama"
                    and state.backend_type != "piper"
                    and not bitnet_cpu_only
                    and not llama_cpp_cpu_only
                )
                needs_port = state.backend_type != "ollama"
                assigned_port = await self._worker_pool.assign_port() if needs_port else 0
                backend_loaded = False
                vllm_gpu_memory_utilization = (
                    self._resolve_vllm_gpu_memory_utilization(state)
                    if state.backend_type == "vllm"
                    else None
                )
                enforce_vllm_headroom = (
                    state.backend_type == "vllm" and not self._has_explicit_vllm_kv_cache(state)
                )

                self._load_queue_waiters += 1
                gate_entered = False
                try:
                    async with self._acquire_load_gate():
                        self._load_queue_waiters -= 1
                        gate_entered = True
                        self._load_in_progress.add(model_id)
                        self._load_started_at[model_id] = time.time()
                        # One drain budget for the whole load (BUG-24): each
                        # busy candidate used to get its own wait of up to
                        # max_drain_timeout_s, so a load could hold the gate
                        # far longer than the loads queued behind it wait.
                        self._drain_deadlines[model_id] = asyncio.get_running_loop().time() + max(
                            1, int(settings.max_drain_timeout_s)
                        )
                        try:
                            if state.backend_type == "ollama":
                                await self._prepare_ollama_runtime_switch(state)
                            # Admission must share the same critical section as the
                            # backend start (see _resolve_load_placement / _admit_gpu_load
                            # / _start_backend_worker). Otherwise another model (notably
                            # Ollama, whose runner may span every GPU) can consume VRAM
                            # after vLLM's headroom check but before its process starts.
                            placement = await self._resolve_load_placement(
                                state,
                                vram_needed=vram_needed,
                                gpu_managed=gpu_managed,
                                manually_validated_vram=manually_validated_vram,
                            )
                            vram_needed = placement.vram_needed
                            required_gpu_vram_mb = placement.required_gpu_vram_mb
                            observed_fingerprint = placement.observed_fingerprint
                            load_gpu = force_gpu if force_gpu is not None else state.preferred_gpu
                            rs_budget_mb: int | None = None
                            if state.backend_type == "rustingstrata" and gpu_managed:
                                rs_gpu = (
                                    placement.required_gpu_indices[0]
                                    if placement.required_gpu_indices
                                    else load_gpu
                                )
                                auto = await self._rustingstrata_auto_budget(
                                    state,
                                    backend,
                                    preferred_gpu=rs_gpu,
                                    release=allow_pressure_eviction,
                                )
                                if auto is not None:
                                    load_gpu, rs_budget_mb = auto.gpu, auto.budget_mb
                                    if rs_budget_mb < auto.minimum_mb:
                                        from ocabra.core.scheduler import InsufficientVRAMError

                                        raise InsufficientVRAMError(
                                            "RustingStrata needs at least "
                                            f"{auto.minimum_mb} MB of VRAM for this "
                                            "configuration (dense weights, K/V and buffers "
                                            "plus the smallest expert pool), and GPU "
                                            f"{auto.gpu} can give it {auto.releasable_mb} MB"
                                            + (
                                                " even unloading oCabra's models"
                                                if allow_pressure_eviction
                                                else ""
                                            )
                                            + ": lower the context or the parallel slots, "
                                            "or free the memory other programs hold"
                                        )
                                    vram_needed = rs_budget_mb
                            if background_load and force_gpu is None and gpu_managed:
                                load_gpu = await self._background_load_gpu(
                                    vram_needed, placement.base_allowed_gpus, load_gpu
                                )
                            gpu_indices = await self._admit_gpu_load(
                                model_id=model_id,
                                vram_needed=vram_needed,
                                preferred_gpu=load_gpu,
                                gpu_managed=gpu_managed,
                                enforce_vllm_headroom=enforce_vllm_headroom,
                                vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
                                required_gpu_indices=placement.required_gpu_indices,
                                required_gpu_vram_mb=required_gpu_vram_mb,
                                allow_pressure_eviction=allow_pressure_eviction,
                                allowed_gpus=placement.base_allowed_gpus,
                                allow_split=placement.base_allow_split,
                                split_rebalance=placement.split_rebalance,
                            )

                            effective_extra = await self._resolve_use_case_extra(
                                state, gpu_indices, gpu_managed
                            )
                            if rs_budget_mb is not None and isinstance(effective_extra, dict):
                                from ocabra.backends.rustingstrata_backend import AUTO_BUDGET_KEY

                                section = effective_extra.get("rustingstrata")
                                effective_extra = {
                                    **effective_extra,
                                    "rustingstrata": {
                                        **(section if isinstance(section, dict) else {}),
                                        AUTO_BUDGET_KEY: rs_budget_mb,
                                    },
                                }
                            rebalanced = (placement.split_rebalance or {}).get("tensor_split")
                            if rebalanced and isinstance(effective_extra, dict):
                                section = effective_extra.get("llama_cpp")
                                effective_extra = {
                                    **effective_extra,
                                    "llama_cpp": {
                                        **(section if isinstance(section, dict) else {}),
                                        "tensor_split": rebalanced,
                                    },
                                }
                                # What this load measures belongs to the adapted
                                # split, not to the preset's: do not teach it.
                                observed_fingerprint = None

                            worker_info, raw_before = await self._start_backend_worker(
                                state, backend, gpu_indices, assigned_port, effective_extra
                            )
                            backend_loaded = True
                            actual_gpu_indices, effective_vram_mb = await self._commit_loaded_state(
                                state,
                                backend,
                                worker_info=worker_info,
                                raw_before=raw_before,
                                vram_needed=vram_needed,
                                required_gpu_vram_mb=required_gpu_vram_mb,
                                observed_fingerprint=observed_fingerprint,
                                gpu_managed=gpu_managed,
                                sized_by_measurement=(
                                    manually_validated_vram or placement.raised_to_observed
                                ),
                            )
                        finally:
                            self._load_in_progress.discard(model_id)
                            self._load_started_at.pop(model_id, None)
                            self._drain_deadlines.pop(model_id, None)
                except BaseException:
                    # Only decrement the waiter counter when the exception
                    # happened before we even entered the gate; once inside,
                    # the inline decrement above already ran.
                    if not gate_entered:
                        self._load_queue_waiters -= 1
                    raise
                await self._record_model_load_stat(
                    model_id=model_id,
                    backend_type=state.backend_type,
                    started_at=load_started_at,
                    finished_at=state.loaded_at,
                    gpu_indices=actual_gpu_indices,
                    state=state,
                    pid=getattr(self._worker_pool.get_worker(model_id), "pid", None),
                )

                if background_load:
                    self._background_only.add(model_id)
                else:
                    self._background_only.discard(model_id)
                await self._publish_event(model_id, "status_changed")
                self._notify_event_listeners("load", state)
                logger.info(
                    "model_loaded",
                    model_id=model_id,
                    gpu=gpu_indices,
                    vram_mb=effective_vram_mb,
                )
            except asyncio.CancelledError:
                # Cancellation can arrive while backend.load() is waiting for
                # worker startup. Backends clean their partial process, while
                # the manager must also release its port and reset residency
                # state so a later load is not blocked by a ghost LOADING row.
                await self._rollback_failed_load(
                    state,
                    model_id,
                    backend_to_unload=backend if "backend" in locals() else None,
                    assigned_port=assigned_port if "assigned_port" in locals() else 0,
                    cleanup_log_event="model_load_cancel_cleanup_failed",
                )
                state.status = ModelStatus.UNLOADED
                state.live_context = None
                self._live_context_unsupported.discard(state.model_id)
                state.error_message = None
                await self._publish_event(model_id, "load_cancelled")
                logger.info("model_load_cancelled", model_id=model_id)
                raise
            except LoadGateTimeoutError as e:
                # Queued behind another load for too long: nothing was started
                # and nothing is broken (BUG-24). Put the model back as it was
                # — not ERROR, no system alert — so the caller's 503 carries
                # Retry-After and concurrent waiters see a retryable state.
                await self._rollback_failed_load(
                    state,
                    model_id,
                    backend_to_unload=(
                        backend if "backend_loaded" in locals() and backend_loaded else None
                    ),
                    assigned_port=assigned_port if "assigned_port" in locals() else 0,
                    cleanup_log_event="model_load_cleanup_failed",
                )
                state.status = status_before_load
                state.error_message = error_before_load
                await self._publish_event(model_id, "status_changed")
                logger.warning("model_load_gate_timeout", model_id=model_id, error=str(e))
                raise
            except Exception as e:
                from ocabra.core.scheduler import InsufficientVRAMError as _NoRoom

                if (background_load or not allow_pressure_eviction) and isinstance(e, _NoRoom):
                    # Expected for a load that never makes room (a background
                    # request, the soft-pin watcher, a peer not allowed to
                    # evict): put the model back as it was, no ERROR and no
                    # system alert, and let an interactive request waiting on
                    # this load try its own (``background_load_gave_up``).
                    # 2026-12-12 13:57: the watcher saw GPU 1 free while an
                    # image model was still loading there, its polite gemma4
                    # load failed, and the chat request that had joined it got
                    # a 500 while its own retry, allowed to evict, worked. The
                    # ERROR also stopped the watcher for good.
                    await self._rollback_failed_load(
                        state,
                        model_id,
                        backend_to_unload=(
                            backend if "backend_loaded" in locals() and backend_loaded else None
                        ),
                        assigned_port=assigned_port if "assigned_port" in locals() else 0,
                        cleanup_log_event="model_load_cleanup_failed",
                    )
                    state.status = status_before_load
                    state.error_message = error_before_load
                    self._background_gave_up_at[model_id] = time.monotonic()
                    await self._publish_event(model_id, "status_changed")
                    logger.info("background_load_no_room", model_id=model_id, error=str(e))
                    raise
                state.status = ModelStatus.ERROR
                state.error_message = str(e)
                # Ensure no leaked subprocess/port after partial load failures.
                await self._rollback_failed_load(
                    state,
                    model_id,
                    backend_to_unload=(
                        backend if "backend_loaded" in locals() and backend_loaded else None
                    ),
                    assigned_port=assigned_port if "assigned_port" in locals() else 0,
                    cleanup_log_event="model_load_cleanup_failed",
                )
                await self._publish_event(model_id, "load_failed")
                # ``str(e)`` returns empty for ``asyncio.TimeoutError`` and
                # some bare exception classes, which used to hide the real
                # cause of ollama load failures. Fall back to a typed label
                # so the log always names *something*.
                _err_text = str(e) or f"{type(e).__name__}"
                logger.error("model_load_failed", model_id=model_id, error=_err_text)
                from ocabra.core.scheduler import InsufficientVRAMError as _NoRoom

                if "load_started_at" in locals():
                    await self._record_model_load_stat(
                        model_id=model_id,
                        backend_type=state.backend_type,
                        started_at=load_started_at,
                        finished_at=datetime.now(UTC),
                        gpu_indices=[],
                        status="rejected" if isinstance(e, _NoRoom) else "failed",
                        error=_err_text[:500],
                    )
                if "cudaMalloc failed" in _err_text or "CUDA error: out of memory" in _err_text:
                    await self._log_cuda_oom_snapshot(model_id)
                from ocabra.core.scheduler import InsufficientVRAMError

                if isinstance(e, InsufficientVRAMError):
                    await publish_system_alert(
                        "error",
                        f"VRAM exhausted while loading '{model_id}': {e}",
                    )
                else:
                    await publish_system_alert(
                        "error",
                        f"Failed to load model '{model_id}': {e}",
                    )
                raise
            finally:
                if self._load_tasks.get(model_id) is load_task:
                    self._load_tasks.pop(model_id, None)

        return state

    async def _release_failed_load_residency(self, state: ModelState, model_id: str) -> None:
        """Undo the residency a load that failed or was cancelled had recorded.

        The VRAM lock is taken once the worker is up, and awaits that can still
        fail or be cancelled come after it (load stats, events). Neither error
        path released it: the reservation stayed in ``GPUManager`` and made the
        GPU look fuller until the same model loaded there again or the API
        restarted. Same fields :meth:`unload` clears.
        """
        if self._gpu_manager is not None:
            for gpu_idx in self._gpu_manager.locked_gpu_indices(model_id):
                await self._gpu_manager.unlock_vram(gpu_idx, model_id)
        state.current_gpu = []
        state.vram_used_mb = 0
        state.ram_used_mb = 0
        self._forget_worker_pid(state)
        state.worker_info = None
        state.loaded_at = None

    def _forget_worker_pid(self, state: ModelState) -> None:
        """Drop the NVML PID alias of a worker that is going away."""
        forget = getattr(self._gpu_manager, "forget_worker_pid", None)
        info = getattr(state, "worker_info", None)
        if callable(forget) and info is not None:
            forget(getattr(info, "pid", None))

    async def _log_cuda_oom_snapshot(self, model_id: str) -> None:
        """Record what every GPU held when admission said a load fit but CUDA
        refused the allocation.

        Added 2026-11-09 after two such failures on the 3060 during a benchmark
        whose cause could not be reconstructed: the API had been restarted and
        its logs were gone. Comparing locks with real per-process usage is what
        tells an estimate that fell short from a load that raced another one.
        """
        if self._gpu_manager is None:
            return
        try:
            snapshot = []
            pid_owner = {
                st.worker_info.pid: mid
                for mid, st in self._states.items()
                if st.worker_info is not None and st.worker_info.pid
            }
            for gpu_state in await self._gpu_manager.get_all_states():
                index = int(gpu_state.index)
                snapshot.append(
                    {
                        "gpu": index,
                        "nvml_free_mb": gpu_state.free_vram_mb,
                        "locks_mb": self._gpu_manager.locks_snapshot(index),
                        "processes_mb": {
                            pid_owner.get(pid, f"pid:{pid}"): mb
                            for pid, mb in self._gpu_manager.get_process_vram_mb(index).items()
                        },
                    }
                )
            logger.error(
                "model_load_cuda_oom_snapshot",
                model_id=model_id,
                loading=sorted(self._load_in_progress),
                gpus=snapshot,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("model_load_cuda_oom_snapshot_failed", model_id=model_id, error=str(exc))

    @staticmethod
    def _apply_capability_fallbacks(
        state: ModelState,
        capabilities: BackendCapabilities,
    ) -> BackendCapabilities:
        fallback_context_length = ModelManager._resolve_context_length_fallback(state)
        if fallback_context_length <= 0:
            return capabilities

        current_context_length = int(getattr(capabilities, "context_length", 0) or 0)
        if current_context_length <= 0 or (
            state.backend_type == "tensorrt_llm"
            and fallback_context_length > current_context_length
        ):
            capabilities.context_length = fallback_context_length
        return capabilities

    @staticmethod
    def _resolve_context_length_fallback(state: ModelState) -> int:
        return resolve_context_length_fallback(state)

    async def _record_model_load_stat(
        self,
        model_id: str,
        backend_type: str,
        started_at: datetime,
        finished_at: datetime | None,
        gpu_indices: list[int],
        *,
        state: "ModelState | None" = None,
        pid: int | None = None,
        status: str = "ok",
        error: str | None = None,
    ) -> None:
        from ocabra.core.background_requests import is_background
        from ocabra.core.model_churn import disk_read_bytes, weights_bytes
        from ocabra.core.request_telemetry import current_inflight_request_id

        duration_ms = None
        if finished_at is not None:
            duration_ms = max(0, int((finished_at - started_at).total_seconds() * 1000))

        try:
            async with database.AsyncSessionLocal() as session:
                session.add(
                    ModelLoadStat(
                        model_id=model_id,
                        backend_type=backend_type,
                        started_at=started_at,
                        finished_at=finished_at,
                        duration_ms=duration_ms,
                        gpu_count=len(gpu_indices),
                        gpu_indices=",".join(str(idx) for idx in gpu_indices)
                        if gpu_indices
                        else None,
                        status=status,
                        error=error,
                        weights_bytes=(
                            await asyncio.to_thread(weights_bytes, state)
                            if state is not None and status == "ok"
                            else None
                        ),
                        disk_read_bytes=disk_read_bytes(pid),
                        vram_mb=int(state.vram_used_mb or 0) or None
                        if state is not None and status == "ok"
                        else None,
                        trigger=(
                            "background"
                            if is_background()
                            else "request"
                            if current_inflight_request_id.get()
                            else "system"
                        ),
                    )
                )
                await session.commit()
        except Exception as exc:
            logger.warning("model_load_stat_write_failed", model_id=model_id, error=str(exc))

        # Invalidate the expected-load cache so the new sample is reflected on
        # the next query.
        self._expected_load_cache.pop(model_id, None)

    async def get_expected_load_seconds(self, model_id: str, *, sample_size: int = 5) -> int | None:
        """Return the expected load time in seconds for *model_id*.

        Uses the median ``duration_ms`` of the last ``sample_size`` successful
        loads recorded in :class:`ModelLoadStat`. Results are cached in memory
        for ``self._expected_load_cache_ttl_s`` seconds. Returns ``None`` if
        there is no historical data (caller decides whether to omit the hint
        or fall back to a default).
        """
        cached = self._expected_load_cache.get(model_id)
        now_mono = time.monotonic()
        if cached is not None:
            cached_at, cached_value = cached
            if now_mono - cached_at < self._expected_load_cache_ttl_s:
                return cached_value

        seconds: int | None = None
        try:
            async with database.AsyncSessionLocal() as session:
                stmt = (
                    sa.select(ModelLoadStat.duration_ms)
                    .where(
                        ModelLoadStat.model_id == model_id,
                        ModelLoadStat.duration_ms.isnot(None),
                        ModelLoadStat.finished_at.isnot(None),
                        ModelLoadStat.status == "ok",
                    )
                    .order_by(ModelLoadStat.started_at.desc())
                    .limit(max(1, sample_size))
                )
                rows = (await session.execute(stmt)).scalars().all()
        except Exception as exc:
            logger.warning(
                "expected_load_seconds_query_failed",
                model_id=model_id,
                error=str(exc),
            )
            rows = []

        durations_ms = sorted(int(d) for d in rows if d is not None and d > 0)
        if durations_ms:
            mid = len(durations_ms) // 2
            if len(durations_ms) % 2 == 1:
                median_ms = durations_ms[mid]
            else:
                median_ms = (durations_ms[mid - 1] + durations_ms[mid]) // 2
            seconds = max(1, int(round(median_ms / 1000)))

        self._expected_load_cache[model_id] = (now_mono, seconds)
        return seconds

    def _resolve_bitnet_gpu_layers(self, state: "ModelState") -> int:
        return resolve_bitnet_gpu_layers(state, settings.bitnet_gpu_layers)

    def _estimate_bitnet_vram_from_config(self, state: "ModelState") -> int:
        return estimate_bitnet_vram_from_config(
            state,
            default_gpu_layers=settings.bitnet_gpu_layers,
            default_ctx_size=settings.bitnet_ctx_size,
            models_dir=settings.models_dir,
        )

    @staticmethod
    def _get_vllm_option(state: "ModelState", key: str, default: object) -> object:
        return resolve_vllm_option(state, key, default)

    @staticmethod
    def _resolve_vllm_gpu_memory_utilization(state: "ModelState") -> float:
        return resolve_vllm_gpu_memory_utilization(
            ModelManager._get_vllm_option(
                state,
                "gpu_memory_utilization",
                settings.vllm_gpu_memory_utilization,
            )
        )

    @staticmethod
    def _has_explicit_vllm_kv_cache(state: "ModelState") -> bool:
        """Return whether vLLM has a fixed per-GPU KV cache allocation."""
        direct_value = ModelManager._get_vllm_option(
            state,
            "kv_cache_memory_bytes",
            None,
        )
        if direct_value not in (None, "", 0, "0"):
            return True

        extra_args = ModelManager._get_vllm_option(state, "extra_args", [])
        if not isinstance(extra_args, (list, tuple)):
            return False
        return any(
            str(arg) == "--kv-cache-memory-bytes" or str(arg).startswith("--kv-cache-memory-bytes=")
            for arg in extra_args
        )

    async def ensure_vram_free(
        self,
        requesting_id: str,
        vram_needed_mb: int,
        preferred_gpu: int | None,
        suppress_reload_seconds: int = 0,
    ) -> list[int]:
        """Evict on-demand/warm models (and evictable services) on ``preferred_gpu``
        until ``vram_needed_mb`` is free, reusing the same pressure-eviction cascade
        as a normal model load (on_demand/warm/soft-pin, in that priority order —
        see ``_get_pressure_eviction_candidates``). Never evicts hard-pin
        (``pin_permanent=True``) models. Intended for external interactive
        services (Hunyuan, TRELLIS.2, ...) to call before loading their own
        pipeline, since those services load VRAM outside of oCabra's own
        scheduler and would otherwise never trigger eviction on their behalf.

        ``suppress_reload_seconds`` holds off the pressure-reload watcher on any
        PIN model evicted here — otherwise it reloads itself ~30s later (as soon as
        the scheduler sees free VRAM again) and re-fills the GPU mid-generation,
        since a service generation can run for several minutes. Set this to roughly
        the service's worst-case generation time.

        Raises InsufficientVRAMError if not enough VRAM could be freed.

        Under the VRAM arbiter (BUG-23): the evictions here and a load's
        admission no longer interleave, and a service's reservation
        (``service:<id>`` VRAM lock, what ``POST /services/{id}/ensure-vram``
        takes afterwards) is written before the arbiter is released, so a load
        admitted right after sees the room as taken. The caller is a service
        mid-request and a load holding the arbiter can be waiting on that same
        service (``pressure_evict`` waits out its generation): then this gives
        up at once (InsufficientVRAMError) instead of holding both until the
        timeouts. The wait is bounded by ``pressure_eviction_drain_timeout_s``
        and running out is also an InsufficientVRAMError — the caller's
        contract for "could not free it all" (it loads anyway).
        """
        from ocabra.core.scheduler import InsufficientVRAMError

        async with self._arbiter.hold(
            timeout_s=max(1, int(settings.pressure_eviction_drain_timeout_s)),
            purpose="ensure_vram_free",
            abort_if=lambda: self._arbiter.is_waiting_on(requesting_id),
            timeout_yields_false=True,
        ) as held:
            if not held:
                logger.info(
                    "ensure_vram_free_arbiter_unavailable",
                    requesting_id=requesting_id,
                    being_evicted=self._arbiter.is_waiting_on(requesting_id),
                    holder=self._arbiter.purpose,
                )
                raise InsufficientVRAMError(
                    "Another model's load/eviction is using the GPU right now"
                    + (
                        " and is evicting this service"
                        if self._arbiter.is_waiting_on(requesting_id)
                        else ""
                    )
                )
            if self._gpu_manager is not None:
                with suppress(Exception):
                    self._refresh_live(
                        [int(gpu.index) for gpu in await self._gpu_manager.get_all_states()]
                    )
            try:
                gpu_indices = await self._assign_gpus_for_load(
                    model_id=requesting_id,
                    vram_needed=vram_needed_mb,
                    preferred_gpu=preferred_gpu,
                    enforce_vllm_headroom=False,
                    suppress_reload_seconds=suppress_reload_seconds,
                )
            except InsufficientVRAMError:
                # The endpoint reserves on a partial failure too (the service
                # loads anyway): do it here, while the arbiter is held.
                await self._reserve_for_service(requesting_id, vram_needed_mb)
                raise
            await self._reserve_for_service(requesting_id, vram_needed_mb)
            return gpu_indices

    async def _reserve_for_service(self, requesting_id: str, vram_mb: int) -> None:
        """Write a service's VRAM reservation into the ledger (GPU locks).

        Same call ``api/internal/services.py`` makes after ``ensure_vram_free``
        returns (idempotent: it sets the same lock), made here so there is no
        window between the evictions and the reservation for a load to take
        the room. Best effort: the endpoint still reserves on its own.
        """
        if not requesting_id.startswith("service:") or self._service_manager is None:
            return
        reserve = getattr(self._service_manager, "reserve_gpu_vram", None)
        if not callable(reserve):
            return
        try:
            await reserve(requesting_id.removeprefix("service:"), int(vram_mb))
        except Exception as exc:  # noqa: BLE001 - the endpoint reserves again
            logger.warning(
                "ensure_vram_free_reserve_failed", requesting_id=requesting_id, error=str(exc)
            )

    async def _llama_cpp_base_placement(
        self, state: "ModelState"
    ) -> tuple[list[int] | None, list[int] | None, bool]:
        """GPU choice of a llama.cpp load that no preset placed.

        Returns ``(required_gpus, allowed_gpus, allow_split)``:

        * allowed = every GPU minus ``llama_cpp.disabled_gpus``; ``None``
          when that excludes nothing (the scheduler is not restricted).
        * ``split_policy`` (see ``resolve_llama_cpp_split_policy``):
          ``always`` with two or more allowed GPUs loads on all of them
          (``required_gpus``, the same path as a multi-GPU preset);
          ``single`` never lets the scheduler fall back to a multi-GPU
          spread; ``when_needed`` keeps the scheduler's behaviour (spread only
          when no single GPU can hold the model).
        """
        if self._gpu_manager is None:
            return None, None, True
        try:
            all_gpus = sorted(int(gpu.index) for gpu in await self._gpu_manager.get_all_states())
        except Exception:  # noqa: BLE001 — placement must not break a load
            return None, None, True
        if not all_gpus:
            return None, None, True
        policy = resolve_llama_cpp_split_policy(state)
        allowed = resolve_llama_cpp_allowed_gpus(state, all_gpus)
        if policy == "always" and len(allowed) >= 2:
            return allowed, None, True
        return (
            None,
            allowed if allowed != all_gpus else None,
            policy != "single",
        )

    async def _make_room_for_background(self, state: "ModelState") -> list[str]:
        """Unload idle models until a background load of ``state`` fits.

        A background load never evicts the users' models while they are in
        use (``core/background_requests.py``), but two kinds of idle model
        may go, in this order and least recently used first:

        1. Models only background traffic has used (``_background_only``:
           loaded by a background load, never touched by any other class
           since). 07/12: a wake-word job switching TTS engines waited ~5 min
           each time for the previous one, which only it used, to idle out.
        2. ``on_demand``/``warm`` models without a request for
           ``BACKGROUND_EVICT_IDLE_S``. 07/12: a warm embedding model used
           once at 21:47 sat on the 3060 and a wake-word job waited over an
           hour; warm models only leave under pressure, so it would have
           waited for ever. They reload on their next request.

        Never PIN (or permanent) models, a model with requests in flight or a
        model being loaded. Best effort: any failure leaves the plain
        no-eviction path to decide.
        """
        from ocabra.core.background_requests import BACKGROUND_EVICT_IDLE_S

        picker = getattr(self._gpu_scheduler, "pick_background_gpu", None)
        if picker is None:
            return []
        unloaded: list[str] = []
        floor = datetime.min.replace(tzinfo=UTC)

        def last_used(m: "ModelState") -> datetime:
            return m.last_request_at or m.loaded_at or floor

        def evictable(mid: str, other: "ModelState") -> bool:
            return (
                mid != state.model_id
                and other.status == ModelStatus.LOADED
                and bool(other.current_gpu)
                and mid not in self._load_in_progress
                and self.inflight_count(mid) == 0
                and self.inflight_count(self._canonical_runtime_model_id(mid)) == 0
            )

        try:
            backend = await self._worker_pool.get_backend(state.backend_type)
            vram_needed, _validated = await self._estimate_load_footprint(state, backend)
            while await picker(int(vram_needed or 0), None) is None:
                idle_before = datetime.now(UTC) - timedelta(seconds=BACKGROUND_EVICT_IDLE_S)
                own = [
                    other
                    for mid in list(self._background_only)
                    if (other := self._states.get(mid)) is not None and evictable(mid, other)
                ]
                stale = [
                    other
                    for mid, other in list(self._states.items())
                    if mid not in self._background_only
                    and evictable(mid, other)
                    and other.load_policy in (LoadPolicy.ON_DEMAND, LoadPolicy.WARM)
                    and not other.pin_permanent
                    and last_used(other) < idle_before
                ]
                candidates = own or stale
                if not candidates:
                    break
                victim = min(candidates, key=last_used)
                self._background_only.discard(victim.model_id)
                logger.info(
                    "background_unload_idle_model",
                    model_id=victim.model_id,
                    only_background=bool(own),
                    last_used=last_used(victim).isoformat(),
                    for_model=state.model_id,
                    vram_needed_mb=vram_needed,
                )
                self._evicted_for[victim.model_id] = state.model_id
                await self.unload(victim.model_id, reason="background_make_room")
                unloaded.append(victim.model_id)
        except Exception as exc:  # noqa: BLE001 - the no-eviction path still applies
            logger.warning("background_make_room_failed", model_id=state.model_id, error=str(exc))
        return unloaded

    async def _background_load_gpu(
        self, vram_needed: int, allowed_gpus: list[int] | None, fallback: int | None
    ) -> int | None:
        """Preferred GPU of a background load: the unlocked GPU with the most
        free VRAM that holds ``vram_needed`` (``GPUScheduler.pick_background_gpu``);
        ``fallback`` (the model's own preference) when none does or there is no
        scheduler, so the no-eviction admission refuses it as usual."""
        picker = getattr(self._gpu_scheduler, "pick_background_gpu", None)
        if picker is None:
            return fallback
        try:
            chosen = await picker(int(vram_needed or 0), allowed_gpus)
        except Exception as exc:  # noqa: BLE001 - the plain path still applies
            logger.warning("background_gpu_pick_failed", error=str(exc))
            return fallback
        return fallback if chosen is None else int(chosen)

    async def _admit_gpu_load(
        self,
        *,
        model_id: str,
        vram_needed: int,
        preferred_gpu: int | None,
        gpu_managed: bool,
        enforce_vllm_headroom: bool,
        vllm_gpu_memory_utilization: float | None,
        required_gpu_indices: list[int] | None = None,
        required_gpu_vram_mb: dict[int, int] | None = None,
        allow_pressure_eviction: bool = True,
        allowed_gpus: list[int] | None = None,
        allow_split: bool = True,
        split_rebalance: dict | None = None,
    ) -> list[int]:
        """Assign and validate GPUs immediately before a backend starts.

        ``split_rebalance`` (an automatic multi-GPU split): when a card cannot
        free its share but the others can take it, the shares move and
        ``split_rebalance["tensor_split"]`` carries the split to launch with
        (see ``core/split_rebalance``).

        The caller must hold ``_backend_load_gate``. Keeping admission and the
        backend start in one critical section prevents another cold load from
        invalidating the VRAM decision while this model waits to start.

        ``required_gpu_indices`` short-circuits GPU selection: used when the
        caller already knows which GPUs the backend will spread onto (e.g.
        Ollama shared pool with OLLAMA_SCHED_SPREAD) and only needs admission
        to validate VRAM and evict LRU neighbours in all of them.
        """
        if not gpu_managed:
            return []

        # Decide on what the cards hold now, not on hw-monitor's last publish
        # (~2 s behind): under the arbiter nothing of ours allocates
        # meanwhile, and a stale figure either refused a load right after an
        # eviction or (worse) admitted one onto memory just taken (16/11).
        if self._gpu_manager is not None:
            with suppress(Exception):
                self._refresh_live(
                    [int(gpu.index) for gpu in await self._gpu_manager.get_all_states()]
                )

        if required_gpu_indices:
            gpu_indices = list(required_gpu_indices)
        elif self._gpu_scheduler:
            gpu_indices = await self._assign_gpus_for_load(
                model_id=model_id,
                vram_needed=vram_needed,
                preferred_gpu=preferred_gpu,
                enforce_vllm_headroom=enforce_vllm_headroom,
                vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
                allow_pressure_eviction=allow_pressure_eviction,
                allowed_gpus=allowed_gpus,
                allow_split=allow_split,
            )
        else:
            gpu_indices = [settings.default_gpu_index]

        # Pre-load: try to evict LRU models if VRAM is insufficient.
        if self._gpu_manager and gpu_indices:
            physical_residents_reconciled = False
            admission_state = self._states.get(model_id)
            admission_runtime = (
                admission_state.extra_config.get("_runtime")
                if admission_state is not None and isinstance(admission_state.extra_config, dict)
                else None
            )
            capacity_validated = bool(
                isinstance(admission_runtime, dict) and admission_runtime.get("capacity_validated")
            )

            async def admission_free_vram(gpu_index: int) -> int:
                if not capacity_validated:
                    return await self._gpu_manager.get_free_vram(gpu_index)
                # Exact preset + placement combinations in
                # validated_context_tokens have already passed real load and
                # modality tests.  Use physical free VRAM for those profiles
                # so the generic scheduler buffer does not reject a measured
                # edge configuration by a few MiB. Unvalidated loads retain
                # the normal safety reserve.
                gpu_state = await self._gpu_manager.get_state(gpu_index)
                free = int(gpu_state.free_vram_mb)
                # The poll can trail a load that just finished (we hold the
                # load gate, so nothing is allocating now): trust the lower of
                # the polled and the live reading.
                live_reader = getattr(self._gpu_manager, "live_free_vram_mb", None)
                live = live_reader(gpu_index) if callable(live_reader) else None
                if inspect.iscoroutine(live):  # an async double: no live reading
                    live.close()
                    live = None
                if isinstance(live, int) and live < free:
                    logger.info(
                        "admission_stale_vram_reading",
                        model_id=model_id,
                        gpu_index=gpu_index,
                        polled_free_mb=free,
                        live_free_mb=live,
                    )
                    free = live
                # The physical figure misses memory another model reserved
                # but hasn't allocated yet: ComfyUI video takes its 23.5 GB on
                # the first video, not at load. Seen live 2026-12-20: gemma4
                # (validated) loaded onto GPU1 just after ltx-2.5, both ran
                # out of memory with the first video and the vision request
                # failed. Cap by the reservations as get_free_vram does,
                # without its generic buffer.
                from ocabra.core.gpu_manager import is_reservation

                snapshot = getattr(self._gpu_manager, "locks_snapshot", None)
                locks = snapshot(gpu_index) if callable(snapshot) else None
                if inspect.iscoroutine(locks):  # an async double: no reservations
                    locks.close()
                    locks = None
                if isinstance(locks, dict) and locks:
                    model_locked = sum(
                        int(mb)
                        for key, mb in locks.items()
                        if key != model_id and not is_reservation(key)
                    )
                    service_locked = sum(
                        int(mb) for key, mb in locks.items() if is_reservation(key)
                    )
                    total = int(getattr(gpu_state, "total_vram_mb", 0) or 0)
                    if total > 0:
                        capped = min(free, total - model_locked) - service_locked
                        if capped < free:
                            logger.info(
                                "admission_reserved_vram_counted",
                                model_id=model_id,
                                gpu_index=gpu_index,
                                physical_free_mb=free,
                                free_mb=capped,
                            )
                        free = max(0, capped)
                return free

            async def admission_free_vram_after_eviction(gpu_index: int, required_mb: int) -> int:
                """Wait out partial hw-monitor samples while a process exits:
                until the card offers ``required_mb`` (read live), bounded."""

                async def read() -> int:
                    self._refresh_live([gpu_index])
                    return await admission_free_vram(gpu_index)

                return int(
                    await wait_for_reading(
                        read, target=required_mb, max_s=_VRAM_RELEASE_MAX_S, poll_s=0.75
                    )
                )

            async def reconcile_physical_residents(*, force: bool = False) -> None:
                nonlocal physical_residents_reconciled
                if (physical_residents_reconciled and not force) or not allow_pressure_eviction:
                    return
                # Ollama runners outlive the API process and its in-memory
                # state can briefly lag the periodic inventory. Refresh on an
                # actual deficit so a physically resident soft-pin is visible
                # to pressure eviction instead of making a dual transition
                # fail against unattributed VRAM.
                await self._reconcile_ollama_state()
                physical_residents_reconciled = True

            async def free_card(gpu_idx: int, needed_mb: int, label: str) -> None:
                """Make ``needed_mb`` free on one card or raise: the cheap ways
                (shrink, cheap evictions), the polite LRU pass, the last
                resort, then a fresh reading and one more last-resort pass
                against the physical deficit."""
                available = await admission_free_vram(gpu_idx)
                deficit = max(0, needed_mb - available)
                if deficit and allow_pressure_eviction:
                    self._raise_if_session_blocks(model_id, gpu_idx, needed_mb, available)
                    await reconcile_physical_residents()
                    if await self._relieve_gpu_cheaply(model_id, gpu_idx, needed_mb):
                        available = await admission_free_vram(gpu_idx)
                        deficit = max(0, needed_mb - available)
                if not deficit:
                    return
                if allow_pressure_eviction:
                    # External services on the card (ComfyUI, A1111…) first, as
                    # the scheduler's path does: a ComfyUI that had just
                    # generated held 22 GB of GPU 1 and gemma4 (placed on that
                    # card) failed for 12 min with only the model cascade.
                    async for _service_id in self._evict_services_on_gpu(model_id, gpu_idx):
                        available = await admission_free_vram(gpu_idx)
                        deficit = max(0, needed_mb - available)
                        if not deficit:
                            return
                if allow_pressure_eviction:
                    # The one cascade order (on-demand < warm < soft pin), as
                    # the scheduler's path: the forced placement used to run a
                    # pure-LRU pass over warm/on-demand first.
                    await self._evict_last_resort_for_space(model_id, gpu_idx, deficit)
                # Declared model VRAM is only an estimate (and can be tens of
                # MiB below what the driver actually releases): decide from a
                # fresh physical reading, not ``available + estimated_freed``.
                available_after = await admission_free_vram_after_eviction(gpu_idx, needed_mb)
                if needed_mb > available_after and allow_pressure_eviction:
                    # Candidate VRAM estimates can be double-counted if a soft
                    # PIN reloads while the first eviction pass is running.
                    # Reconcile and make one final pass against the
                    # *physical* remaining deficit.
                    await reconcile_physical_residents(force=True)
                    await self._evict_last_resort_for_space(
                        model_id, gpu_idx, needed_mb - available_after
                    )
                    available_after = await admission_free_vram_after_eviction(gpu_idx, needed_mb)
                if needed_mb > available_after:
                    from ocabra.core.scheduler import InsufficientVRAMError

                    raise InsufficientVRAMError(
                        f"{label}: need {needed_mb} MB, only {available_after} MB "
                        + (
                            "available after eviction"
                            if allow_pressure_eviction
                            else "free (this load may not evict other models)"
                        )
                    )

            if len(gpu_indices) > 1:
                # Tensor-parallel backends shard the model across GPUs, so
                # validate and evict against each known shard. A combined
                # check can pass while one card is a few MiB short for its
                # tensor_split allocation and the backend then OOMs.
                if required_gpu_vram_mb and split_rebalance is not None:
                    await self._admit_rebalancing_shards(
                        model_id,
                        gpu_indices,
                        required_gpu_vram_mb,
                        split_rebalance,
                        free_card,
                        admission_free_vram,
                    )
                elif required_gpu_vram_mb:
                    for gpu_idx in gpu_indices:
                        await free_card(
                            gpu_idx,
                            required_gpu_vram_mb.get(gpu_idx, 0),
                            f"GPU {gpu_idx} shard",
                        )
                else:
                    # Backends without an explicit split still use combined
                    # capacity; their own runtime controls the distribution.
                    available_total = 0
                    for gpu_idx in gpu_indices:
                        available_total += await admission_free_vram(gpu_idx)
                    if vram_needed > available_total:
                        deficit = vram_needed - available_total
                        freed_total = 0
                        if allow_pressure_eviction:
                            await reconcile_physical_residents()
                            for gpu_idx in gpu_indices:
                                if freed_total >= deficit:
                                    break
                                freed_total += await self._evict_last_resort_for_space(
                                    model_id, gpu_idx, deficit - freed_total
                                )
                        available_after_total = sum(
                            [await admission_free_vram(gpu_idx) for gpu_idx in gpu_indices]
                        )
                        if vram_needed > available_after_total:
                            from ocabra.core.scheduler import InsufficientVRAMError

                            raise InsufficientVRAMError(
                                f"Tensor-parallel across GPUs {gpu_indices}: need "
                                f"{vram_needed} MB, only {available_after_total} MB "
                                "free combined after eviction"
                            )
            else:
                for gpu_idx in gpu_indices:
                    await free_card(gpu_idx, vram_needed, f"GPU {gpu_idx}")

        # vLLM checks against a fraction of total VRAM, not only model weights.
        if enforce_vllm_headroom and self._gpu_manager:
            from ocabra.core.scheduler import InsufficientVRAMError

            for gpu_idx in gpu_indices:
                gpu_state = await self._gpu_manager.get_state(gpu_idx)
                # get_free_vram subtracts oCabra's generic buffer. vLLM's own
                # utilization limit already reserves its safety margin, so use
                # physical free memory here to avoid counting it twice.
                physical_free_mb = gpu_state.free_vram_mb
                utilization = (
                    vllm_gpu_memory_utilization
                    if vllm_gpu_memory_utilization is not None
                    else float(settings.vllm_gpu_memory_utilization)
                )
                required_free_mb = int(gpu_state.total_vram_mb * utilization)
                if physical_free_mb < required_free_mb:
                    raise InsufficientVRAMError(
                        "GPU "
                        f"{gpu_idx} has {physical_free_mb} MB physically free, "
                        f"vLLM requires at least {required_free_mb} MB free "
                        f"(gpu_memory_utilization={utilization:g})."
                    )

        return gpu_indices

    async def _admit_rebalancing_shards(
        self,
        model_id: str,
        gpu_indices: list[int],
        required_gpu_vram_mb: dict[int, int],
        split_rebalance: dict,
        free_card: Any,
        admission_free_vram: Any,
    ) -> None:
        """Per-card admission of an automatic split that moves the share of a
        card that cannot free it to the cards that can. Updates
        ``required_gpu_vram_mb`` in place and leaves the split to launch with
        in ``split_rebalance["tensor_split"]``."""
        from ocabra.core.scheduler import InsufficientVRAMError
        from ocabra.core.split_rebalance import (
            REMEMBER_S,
            rebalanced_ratios,
            rebalanced_shards,
        )

        order = [int(g) for g in split_rebalance.get("order") or gpu_indices]
        ratios = list(split_rebalance.get("ratios") or [1.0] * len(order))
        original = dict(required_gpu_vram_mb)
        # A split adapted recently for this same preset goes first: finding
        # a card short again costs ~24 s of waiting for memory that is not
        # coming. If it does not fit, start over from the preset's split.
        remembered = self._rebalanced_splits.get(model_id)
        if (
            remembered is not None
            and remembered["original"] == original
            and time.monotonic() - remembered["at"] < REMEMBER_S
        ):
            try:
                for gpu_idx in gpu_indices:
                    await free_card(
                        gpu_idx,
                        remembered["required"].get(gpu_idx, 0),
                        f"GPU {gpu_idx} shard (rebalanced)",
                    )
            except InsufficientVRAMError:
                self._rebalanced_splits.pop(model_id, None)
            else:
                split_rebalance["tensor_split"] = list(remembered["tensor_split"])
                required_gpu_vram_mb.update(remembered["required"])
                logger.info(
                    "llama_cpp_split_rebalanced",
                    model_id=model_id,
                    remembered=True,
                    required_after_mb=remembered["required"],
                    tensor_split=split_rebalance["tensor_split"],
                )
                return

        short: dict[int, int] = {}
        first_error: InsufficientVRAMError | None = None
        for gpu_idx in gpu_indices:
            try:
                await free_card(
                    gpu_idx, required_gpu_vram_mb.get(gpu_idx, 0), f"GPU {gpu_idx} shard"
                )
            except InsufficientVRAMError as exc:
                first_error = first_error or exc
                short[gpu_idx] = int(await admission_free_vram(gpu_idx))
        if not short:
            self._rebalanced_splits.pop(model_id, None)
            return
        new_required = rebalanced_shards(required_gpu_vram_mb, short)
        if new_required is None:
            raise first_error  # type: ignore[misc]
        for gpu_idx in gpu_indices:
            if gpu_idx not in short:
                await free_card(gpu_idx, new_required[gpu_idx], f"GPU {gpu_idx} shard (rebalanced)")
        split_rebalance["tensor_split"] = rebalanced_ratios(
            order, ratios, required_gpu_vram_mb, new_required
        )
        self._rebalanced_splits[model_id] = {
            "original": original,
            "required": dict(new_required),
            "tensor_split": list(split_rebalance["tensor_split"]),
            "at": time.monotonic(),
        }
        logger.info(
            "llama_cpp_split_rebalanced",
            model_id=model_id,
            short_available_mb=short,
            required_before_mb=dict(required_gpu_vram_mb),
            required_after_mb=new_required,
            tensor_split=split_rebalance["tensor_split"],
        )
        required_gpu_vram_mb.update(new_required)

    async def _assign_gpus_for_load(
        self,
        model_id: str,
        vram_needed: int,
        preferred_gpu: int | None,
        enforce_vllm_headroom: bool,
        vllm_gpu_memory_utilization: float | None = None,
        suppress_reload_seconds: int = 0,
        allow_pressure_eviction: bool = True,
        allowed_gpus: list[int] | None = None,
        allow_split: bool = True,
    ) -> list[int]:
        from ocabra.core.scheduler import InsufficientVRAMError

        if not self._gpu_scheduler:
            return [settings.default_gpu_index]

        # Only passed when they restrict something, so schedulers (and test
        # doubles) that predate them keep working unchanged.
        placement_kwargs: dict[str, Any] = {}
        if allowed_gpus is not None:
            placement_kwargs["allowed_gpus"] = list(allowed_gpus)
        if not allow_split:
            placement_kwargs["allow_split"] = False

        try:
            return await self._gpu_scheduler.find_gpu_for_model(
                vram_needed,
                preferred_gpu,
                enforce_vllm_headroom=enforce_vllm_headroom,
                vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
                **placement_kwargs,
            )
        except InsufficientVRAMError as initial_exc:
            if not allow_pressure_eviction:
                # PIN's own background self-reload (see _watch_and_reload)
                # calls us with this False — it should only reclaim a GPU
                # that's genuinely free, never force room by evicting
                # whatever is legitimately resident there (e.g. a WARM
                # model that loaded into the PIN's old slot while it was
                # unloaded). Only a real client request for this model
                # goes through the default allow_pressure_eviction=True
                # path and can actually evict a neighbour. Reproduced live
                # 2026-10-31: the watcher's pre-check in _watch_and_reload
                # can see stale "free" VRAM while a competing load is still
                # ramping up (locks are only registered once that load
                # finishes — see _load_model's lock_vram call), so without
                # this guard the watcher would reach here and evict a
                # worker that had, in the meantime, actually become
                # resident.
                raise initial_exc
            last_exc = initial_exc

            # First: try stopping external services (ACE-Step, ComfyUI, etc.) on the
            # preferred GPU — they often hold large amounts of VRAM and can be restarted.
            async for _service_id in self._evict_services_on_gpu(model_id, preferred_gpu):
                try:
                    return await self._gpu_scheduler.find_gpu_for_model(
                        vram_needed,
                        preferred_gpu,
                        enforce_vllm_headroom=enforce_vllm_headroom,
                        vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
                        **placement_kwargs,
                    )
                except InsufficientVRAMError as exc:
                    last_exc = exc
                    continue

            # Then: evict model workers (on-demand first, then warm, then
            # pinned). Try each GPU's resident models as the eviction pool,
            # in preference order (preferred_gpu first, then the rest) —
            # this still never evicts a model on GPU A hoping to free GPU B
            # (VRAM isn't a shared pool across GPUs, so that would
            # accomplish nothing: each pass below scopes candidates to
            # exactly one GPU). It just no longer gives up the moment
            # preferred_gpu alone can't free enough, when a *different*
            # GPU's resident models could. find_gpu_for_model itself always
            # scans every GPU on retry (preferred_gpu only affects try
            # order, not which GPUs are eligible — see its ``ordered``
            # list above), so freeing room on any one of them is enough for
            # the retry below to succeed on that GPU instead. Reproduced
            # live 2026-11-02: a model merely *preferring* GPU0 (not
            # restricted to it) failed outright because GPU1 held a
            # soft-pin model that would have freed plenty of room, but
            # eviction only ever considered GPU0's much smaller resident
            # set. Without an explicit preferred_gpu there's no single pool
            # to start from — keep the old unrestricted candidate list in
            # one pass.
            if preferred_gpu is not None:
                try:
                    gpu_states_for_pool = (
                        await self._gpu_manager.get_all_states() if self._gpu_manager else []
                    )
                    other_gpus = [
                        int(s.index) for s in gpu_states_for_pool if int(s.index) != preferred_gpu
                    ]
                except Exception:  # noqa: BLE001
                    other_gpus = []
                gpu_pool_order: list[int | None] = [preferred_gpu, *other_gpus]
            else:
                gpu_pool_order = [None]
            if allowed_gpus is not None:
                # Evicting on a GPU the model may not use frees nothing for it.
                allowed_set = {int(index) for index in allowed_gpus}
                restricted = [
                    gpu for gpu in gpu_pool_order if gpu is not None and gpu in allowed_set
                ]
                if gpu_pool_order == [None]:
                    restricted = sorted(allowed_set)
                gpu_pool_order = list(restricted) or gpu_pool_order

            # Capacities measured by an earlier load are stale (contexts and
            # residents changed since); this pass measures its own.
            self._shrink_capacity.clear()

            # Shrinking an idle llama.cpp context costs ~0.5 s and is undone
            # later; evicting costs the next request a full reload. So try
            # shrinking on EVERY GPU before evicting on any. Seen live
            # 2026-11-10: qwen3-embedding:4b preferring the 3060 evicted
            # qwen3.8 there (its 3060 share of KV frees ~3 GB at most) while
            # shrinking qwen3.8 on the 3090 would have freed ~7 GB.
            for gpu_pool in gpu_pool_order:
                for candidate_id in self._get_pressure_eviction_candidates(
                    model_id,
                    gpu_indices=[gpu_pool] if gpu_pool is not None else None,
                ):
                    if self.is_busy(candidate_id):
                        continue
                    if not await self._shrink_candidate_for_load(
                        candidate_id, gpu_pool, vram_needed
                    ):
                        continue
                    try:
                        return await self._gpu_scheduler.find_gpu_for_model(
                            vram_needed,
                            preferred_gpu,
                            enforce_vllm_headroom=enforce_vllm_headroom,
                            vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
                            **placement_kwargs,
                        )
                    except InsufficientVRAMError:
                        continue

            # Still nothing: on each GPU, try evicting cheap idle models and
            # shrinking a context for the rest, before evicting a big model.
            for gpu_pool in gpu_pool_order:
                if gpu_pool is None:
                    continue
                if not await self._evict_cheap_then_shrink(model_id, gpu_pool, vram_needed):
                    continue
                try:
                    return await self._gpu_scheduler.find_gpu_for_model(
                        vram_needed,
                        preferred_gpu,
                        enforce_vllm_headroom=enforce_vllm_headroom,
                        vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
                        **placement_kwargs,
                    )
                except InsufficientVRAMError:
                    continue

            for gpu_pool in gpu_pool_order:
                candidates = self._get_pressure_eviction_candidates(
                    model_id,
                    gpu_indices=[gpu_pool] if gpu_pool is not None else None,
                )
                logger.info(
                    "pressure_eviction_candidates",
                    requested_model_id=model_id,
                    gpu_pool=gpu_pool,
                    candidates=candidates,
                )
                if not candidates:
                    continue

                # Eviction is destructive, so reject an impossible plan before
                # unloading anything.  ``get_free_vram`` already applies the
                # scheduler buffer and service reservations; adding every
                # candidate's resident estimate gives an optimistic upper bound.
                # If even that bound is below the requested footprint, no ordering
                # of these evictions can make the load fit on THIS gpu_pool —
                # scoped to it alone (not summed across every GPU), since
                # candidates here are already scoped to gpu_pool and freeing
                # one GPU never adds free VRAM on another.
                #
                # The bound is projected per GPU from what each candidate's
                # process really holds there. Summing ``vram_used_mb`` was not
                # an upper bound: that is the estimate, and when it falls short
                # of the real footprint the plan looks impossible. Seen live
                # 2026-11-09: ravenx estimated at 23,237 MB but holding ~23,594
                # left gemma4:26b (23,600, the PIN model) refused with a 409 on
                # a 3090 that evicting ravenx would have freed to 23,647.
                if self._gpu_manager is not None:
                    try:
                        totals_by_gpu: dict[int, int] = {}
                        if gpu_pool is not None:
                            pool_indices = [gpu_pool]
                        else:
                            all_gpu_states = await self._gpu_manager.get_all_states()
                            pool_indices = [int(gpu_state.index) for gpu_state in all_gpu_states]
                            totals_by_gpu = {
                                int(gpu_state.index): int(
                                    getattr(gpu_state, "total_vram_mb", 0) or 0
                                )
                                for gpu_state in all_gpu_states
                            }
                        released = {
                            candidate_id: (
                                self._states[candidate_id].worker_info.pid
                                if self._states[candidate_id].worker_info is not None
                                else None
                            )
                            for candidate_id in candidates
                            if candidate_id in self._states
                        }
                        free_by_gpu: dict[int, int] = {}
                        max_by_gpu: dict[int, int] = {}
                        for gpu_index in pool_indices:
                            free_by_gpu[gpu_index] = int(
                                await self._gpu_manager.get_free_vram(gpu_index)
                            )
                            max_by_gpu[gpu_index] = int(
                                await self._gpu_manager.get_free_vram_if_released(
                                    gpu_index, released
                                )
                            )
                        # The scheduler only splits a model across GPUs when no
                        # single card is big enough for it (find_gpu_for_model's
                        # fits_single_gpu). If one is, the load needs it all on
                        # ONE card, so judge the best card, not the sum. Seen
                        # 2026-11-11: ornith (24,174 MB, fits the 3090's 24,576
                        # total) passed on 35,037 free across both cards, evicted
                        # whisper and gemma4, then failed: the 3090 offers 23,647.
                        single_card = any(t >= vram_needed for t in totals_by_gpu.values())
                        judged_gpu = gpu_pool
                        if single_card:
                            judged_gpu = max(max_by_gpu, key=lambda g: max_by_gpu[g])
                            free_now_mb = free_by_gpu[judged_gpu]
                            maximum_available_mb = max_by_gpu[judged_gpu]
                        else:
                            free_now_mb = sum(free_by_gpu.values())
                            maximum_available_mb = sum(max_by_gpu.values())
                        # Models with no VRAM lock anywhere (Ollama runners
                        # live in another container, so neither lock nor PID
                        # is ours) keep counting by their estimate, as before.
                        for candidate_id in released:
                            candidate_state = self._states[candidate_id]
                            if self._gpu_manager.locked_gpu_indices(candidate_id):
                                continue
                            if judged_gpu is not None and judged_gpu not in (
                                candidate_state.current_gpu or []
                            ):
                                continue
                            maximum_available_mb += max(0, int(candidate_state.vram_used_mb))
                        reclaimable_mb = max(0, maximum_available_mb - free_now_mb)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "pressure_eviction_preflight_failed",
                            requested_model_id=model_id,
                            gpu_pool=gpu_pool,
                            error=str(exc),
                        )
                    else:
                        if maximum_available_mb < vram_needed:
                            logger.info(
                                "pressure_eviction_impossible_skip",
                                requested_model_id=model_id,
                                gpu_pool=gpu_pool,
                                vram_needed_mb=vram_needed,
                                free_now_mb=free_now_mb,
                                reclaimable_mb=reclaimable_mb,
                                maximum_available_mb=maximum_available_mb,
                            )
                            continue

                for candidate_id in candidates:
                    # Same step as every other cascade (drain/preempt, claim,
                    # unload, wait for the release); the scheduler already
                    # tried shrinking above, so no shrink here.
                    if (
                        await self._evict_one(
                            model_id,
                            candidate_id,
                            gpu_index=None,
                            needed_mb=vram_needed,
                            reason="pressure",
                            suppress_reload_seconds=suppress_reload_seconds,
                        )
                        is None
                    ):
                        continue
                    if gpu_pool is not None:
                        await self._wait_for_free_vram(gpu_pool, vram_needed)
                    try:
                        return await self._gpu_scheduler.find_gpu_for_model(
                            vram_needed,
                            preferred_gpu,
                            enforce_vllm_headroom=enforce_vllm_headroom,
                            vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
                            **placement_kwargs,
                        )
                    except InsufficientVRAMError as exc:
                        last_exc = exc
                        continue
            raise last_exc from initial_exc

    def _get_pressure_eviction_candidates(
        self, requested_model_id: str, gpu_indices: list[int] | None = None
    ) -> list[str]:
        """Last-resort eviction order when the polite LRU pass
        (``_get_eviction_candidates``, which excludes ALL pin) finds no
        candidate and a new load genuinely has nowhere else to go.

        Soft-pin (``pin_permanent=False``, the default) is still a
        candidate here — lowest priority, evicted only if nothing else can
        free the VRAM. Hard-pin (``pin_permanent=True``) is excluded even
        from this path: the only way to move it is an explicit admin unload.

        ``gpu_indices``, when given, restricts candidates to models actually
        resident on one of those GPUs — VRAM isn't a shared pool across
        GPUs, so evicting a model on GPU0 can never free room on GPU1.
        CPU-only models (``current_gpu`` empty, e.g. piper) are excluded
        unconditionally for the same reason: evicting them frees no VRAM on
        any GPU. Reproduced live 2026-10-31: a GPU1 load evicted piper (0
        GPU usage) and GPU0's whisper before ever reaching the GPU1 model
        that actually had room to give — pure disruption, no benefit,
        because candidate order only considered load_policy/last-used and
        never which GPU (if any) a candidate actually occupied.

        Decision in ``vram_arbiter.rank_pressure_candidates``.
        """
        return rank_pressure_candidates(
            self._states,
            self._worker_pool._workers,
            requested_model_id,
            gpu_indices,
            is_session_held=self._is_reserved_by_realtime_session,
        )

    def _refresh_live(self, gpu_indices: list[int]) -> bool:
        """Bring the polled figures of these GPUs up to NVML's reading now
        (``GPUManager.refresh_from_live``). Returns whether any was read."""
        refresh = getattr(self._gpu_manager, "refresh_from_live", None)
        if not callable(refresh):
            return False
        read = False
        for gpu in gpu_indices:
            try:
                result = refresh(int(gpu))
            except Exception:  # noqa: BLE001 - a reading is never required
                continue
            if inspect.iscoroutine(result):  # an async test double: no reading
                result.close()
                continue
            read = read or isinstance(result, int)
        return read

    async def _get_vram_free_snapshot(
        self, gpu_indices: list[int] | None = None
    ) -> tuple[int, int] | None:
        """Return physical free/total VRAM, optionally scoped to selected GPUs.

        Read live from NVML when it is available (see ``_refresh_live``), so a
        baseline taken before an unload and the readings of the wait after it
        come from the same, current source.
        """
        if not self._gpu_manager:
            return None
        try:
            states = await self._gpu_manager.get_all_states()
            wanted = [
                int(getattr(state, "index", -1))
                for state in states
                if gpu_indices is None or int(getattr(state, "index", -1)) in gpu_indices
            ]
            if self._refresh_live(wanted):
                states = await self._gpu_manager.get_all_states()
        except Exception:
            return None

        selected = [
            state
            for state in states
            if gpu_indices is None or int(getattr(state, "index", -1)) in gpu_indices
        ]
        if not selected:
            return None
        return (
            sum(int(getattr(state, "free_vram_mb", 0)) for state in selected),
            sum(int(getattr(state, "total_vram_mb", 0)) for state in selected),
        )

    async def _wait_for_free_vram(
        self,
        gpu_index: int,
        needed_mb: int,
        *,
        timeout_s: float = 15.0,
        poll_s: float = 0.5,
        settle_s: float = 3.0,
    ) -> None:
        """After an eviction, wait until one GPU offers ``needed_mb`` or stops
        freeing memory, so the scheduler does not judge a half-released card.

        ``_wait_for_vram_released`` returns once free VRAM rises by 1 GiB, which
        only proves that a sample after the exit was published. A 21 GB worker
        is still releasing then, and hw-monitor refreshes every ~2 s. Seen live
        2026-11-09: gemma4:26b (23,600) evicted ravenx-chaos-agent, saw 23,307
        free 0.7 s later, failed, and freed the gate for ravenx to come back.

        Stops early once the figure has not moved for ``settle_s``: when one
        eviction is not enough, the caller moves on to the next candidate.
        """
        if self._gpu_manager is None or needed_mb <= 0:
            return

        async def read() -> int | None:
            self._refresh_live([gpu_index])
            try:
                return int(await self._gpu_manager.get_free_vram(gpu_index))
            except Exception:  # noqa: BLE001
                return None

        await wait_for_reading(
            read, target=needed_mb, max_s=timeout_s, poll_s=poll_s, settle_s=settle_s
        )

    async def _evict_services_on_gpu(self, model_id: str, gpu_index: int | None):
        """Stop the external services (ComfyUI, A1111, ACE-Step…) holding
        ``gpu_index`` one by one (``None`` = any GPU), yielding each one once
        its memory is back so the caller can re-check whether the load fits.
        ``pressure_evict`` waits out a generation in progress (≤ 30 s). Never
        the service asking (``ensure_vram_free`` for itself): stopping it
        would free its own memory for nobody."""
        if not self._service_manager:
            return
        requesting_service = (
            model_id.removeprefix("service:") if model_id.startswith("service:") else None
        )
        service_candidates = [
            service_id
            for service_id in self._service_manager.get_pressure_eviction_candidates(gpu_index)
            if service_id != requesting_service
        ]
        if service_candidates:
            logger.info(
                "pressure_eviction_service_candidates",
                requested_model_id=model_id,
                gpu_index=gpu_index,
                candidates=service_candidates,
            )
        for service_id in service_candidates:
            logger.info(
                "pressure_eviction_service_attempt",
                requested_model_id=model_id,
                evicting_service_id=service_id,
            )
            # If that service is the one asking ensure_vram_free (waiting for
            # this arbiter), it gives up instead of waiting for us. Baseline
            # before the stop: taken after it, a release already visible made
            # the wait below last its full bound.
            gpus = [gpu_index] if gpu_index is not None else None
            before = await self._get_vram_free_snapshot(gpus)
            with self._arbiter.waiting_on(f"service:{service_id}"):
                evicted = await self._service_manager.pressure_evict(service_id)
            if not evicted:
                continue
            await self._wait_for_vram_released(
                0,
                baseline_free_mb=before[0] if before is not None else None,
                gpu_indices=gpus,
            )
            yield service_id

    async def _wait_for_vram_released(
        self,
        released_vram_mb: int,
        *,
        baseline_free_mb: int | None = None,
        gpu_indices: list[int] | None = None,
    ) -> None:
        if not self._gpu_manager:
            return

        # Ollama-managed models report 0 VRAM to oCabra even though evicting them
        # frees real memory, and the GPU-state source (hw-monitor) only refreshes
        # on a ~2s cadence — so a plain ``released_vram_mb <= 0`` short-circuit let
        # the scheduler re-check stale/occupied VRAM 150ms after eviction and fail
        # with "insufficient_vram". Poll aggregate free VRAM until it actually
        # rises (across refresh cycles), capped so a load never blocks forever.
        initial = await self._get_vram_free_snapshot(gpu_indices)
        if initial is None:
            # No GPU readings at all: nothing to wait on, only a short pause
            # for the process exit to land.
            await asyncio.sleep(3.0)
            return
        current_free_mb, total_vram_mb = initial
        baseline = current_free_mb if baseline_free_mb is None else baseline_free_mb

        # A one-GiB rise is enough to prove that hw-monitor published a sample
        # taken after process exit. Waiting for the entire reported allocation
        # was both unnecessary and sometimes impossible once driver overhead
        # and the generic safety buffer were included in the estimate.
        expected_rise_mb = min(released_vram_mb, 1024) if released_vram_mb > 0 else 1024
        target = min(total_vram_mb, baseline + expected_rise_mb)
        if current_free_mb >= target or baseline >= total_vram_mb:
            return

        async def read() -> int | None:
            snapshot = await self._get_vram_free_snapshot(gpu_indices)
            # A missing reading keeps waiting (as before), it does not end it.
            return snapshot[0] if snapshot is not None else -1

        await wait_for_reading(
            read, target=target, max_s=_VRAM_RELEASE_MAX_S, poll_s=0.75, initial=current_free_mb
        )

    def background_load_gave_up(self, model_id: str, within_s: float = 10.0) -> bool:
        """Whether a background load of ``model_id`` gave up for lack of free
        VRAM in the last ``within_s`` seconds. An interactive request that was
        waiting on that load then starts its own (which may make room) instead
        of failing because a background one could not."""
        at = self._background_gave_up_at.get(model_id)
        return at is not None and time.monotonic() - at <= within_s

    async def load(self, model_id: str, force_gpu: int | None = None) -> "ModelState":
        if model_id not in self._states:
            raise KeyError(f"Model '{model_id}' not configured")
        return await self._load_model(model_id, force_gpu)

    def runtime_transition(self, model_id: str) -> str | None:
        """Return the elastic transition for a canonical or derived id."""

        return self._runtime_transitions.get(self._canonical_runtime_model_id(model_id))

    def _canonical_runtime_model_id(self, model_id: str) -> str:
        """Resolve a derived worker id without corrupting GGUF ``repo::file`` ids."""

        persisted = [
            candidate
            for candidate in self._persisted_model_ids
            if model_id == candidate or model_id.startswith(f"{candidate}::")
        ]
        if persisted:
            return max(persisted, key=len)

        def _is_base(candidate: ModelState) -> bool:
            runtime = (
                candidate.extra_config.get("_runtime")
                if isinstance(candidate.extra_config, dict)
                else None
            )
            return not isinstance(runtime, dict)

        configured = [
            candidate.model_id
            for candidate in self._states.values()
            if _is_base(candidate)
            and (model_id == candidate.model_id or model_id.startswith(f"{candidate.model_id}::"))
        ]
        if configured:
            return max(configured, key=len)
        return strip_worker_suffix(model_id)

    async def cancel_load(self, model_id: str) -> list[str]:
        """Cancel active loads for a canonical model and all its variants.

        Cancellation is deliberately routed through the task that owns
        ``_load_model``. That preserves the backend/port cleanup in its
        ``CancelledError`` handler instead of mutating a LOADING state behind
        the coroutine's back.
        """

        base_id = self._canonical_runtime_model_id(model_id)
        target_ids = [
            worker_id
            for worker_id, state in self._states.items()
            if (worker_id == model_id or self._canonical_runtime_model_id(worker_id) == base_id)
            and state.status == ModelStatus.LOADING
        ]
        current_task = asyncio.current_task()
        cancelled: list[str] = []
        for worker_id in target_ids:
            task = self._load_tasks.get(worker_id)
            if task is None or task is current_task or task.done():
                continue
            task.cancel()
            cancelled.append(worker_id)
        return cancelled

    def can_downsize_runtime(self, model_id: str) -> bool:
        """Whether a loaded multi-GPU worker has a one-GPU default target."""

        state = self._states.get(model_id)
        runtime = (
            state.extra_config.get("_runtime")
            if state is not None and isinstance(state.extra_config, dict)
            else None
        )
        if state is None or state.status != ModelStatus.LOADED or not isinstance(runtime, dict):
            return False
        raw_gpus = runtime.get("gpu_indices")
        current_gpus = raw_gpus if isinstance(raw_gpus, list) else state.current_gpu
        if len(current_gpus) <= 1:
            return False

        default_context = int(runtime.get("default_context") or 0)
        if default_context <= 0:
            return False
        default_overrides = runtime.get("default_load_overrides")
        override_runtime = (
            default_overrides.get("_runtime") if isinstance(default_overrides, dict) else None
        )
        override_gpus = (
            override_runtime.get("gpu_indices") if isinstance(override_runtime, dict) else None
        )
        if isinstance(override_gpus, list) and len(override_gpus) == 1:
            return True

        profile_id = runtime.get("profile_id")
        return any(
            candidate.model_id != model_id
            and isinstance(candidate.extra_config, dict)
            and isinstance(candidate.extra_config.get("_runtime"), dict)
            and candidate.extra_config["_runtime"].get("profile_id") == profile_id
            and int(candidate.extra_config["_runtime"].get("effective_context") or 0)
            == default_context
            and len(candidate.extra_config["_runtime"].get("gpu_indices") or []) == 1
            for candidate in self._states.values()
        )

    def _initial_live_context(self, state: ModelState, backend) -> dict | None:
        """``live_context`` for a worker that started below its maximum.

        A probed two-GPU preset keeps a reserve free (whisper on the 3060) by
        starting at a smaller context; it grows to the maximum only when a
        request needs it, and returns to this starting size after
        ``llama_cpp_return_to_initial_seconds`` idle.
        """
        nominal_of = getattr(backend, "nominal_context_options", None)
        nominal = nominal_of(state.backend_model_id) if callable(nominal_of) else None
        if not nominal:
            return None
        current = backend.context_options(state.backend_model_id)
        runtime = state.extra_config.get("_runtime") if isinstance(state.extra_config, dict) else {}
        runtime = runtime if isinstance(runtime, dict) else {}
        at_max = runtime.get("context_probe_used_mb") or {}
        return {
            "n_ctx": current.get("n_ctx"),
            "n_ctx_slot": current.get("n_ctx"),
            "n_parallel": current.get("n_parallel"),
            "n_ubatch": current.get("n_ubatch"),
            "n_batch": current.get("n_batch"),
            "nominal": nominal,
            "nominal_vram_mb": {int(g): int(mb) for g, mb in at_max.items()} or None,
            "initial_ctx": current.get("n_ctx"),
        }

    def _worker_vram_by_gpu(self, state: ModelState) -> dict[int, int]:
        """VRAM the worker process holds on each of its GPUs, read from NVML now."""
        if self._gpu_manager is None or state.worker_info is None or not state.worker_info.pid:
            return {}
        usage: dict[int, int] = {}
        for gpu_idx in state.current_gpu or []:
            used = self._gpu_manager.get_process_vram_mb(gpu_idx).get(state.worker_info.pid)
            if used:
                usage[int(gpu_idx)] = int(used)
        return usage

    def _can_change_context_live(self, model_id: str) -> bool:
        state = self._states.get(model_id)
        if (
            not settings.llama_cpp_live_context_enabled
            or state is None
            or state.status != ModelStatus.LOADED
            or not is_llama_cpp_family(state.backend_type)
        ):
            return False
        if model_id in self._live_context_unsupported:
            return False
        backend = self._registered_backend(state.backend_type)
        return bool(getattr(backend, "SUPPORTS_LIVE_CONTEXT", False))

    def _registered_backend(self, backend_type: str):
        backends = getattr(self._worker_pool, "_backends", None)
        return backends.get(backend_type) if isinstance(backends, dict) else None

    async def _try_shrink_for_space(
        self,
        model_id: str,
        gpu_index: int,
        needed_mb: int,
        *,
        tolerate_in_flight: int = 0,
        restore_on_failure: bool = True,
    ) -> int:
        """Shrink an idle llama.cpp worker's context to free ``needed_mb`` on a GPU.

        Halves the KV pool step by step, down to ``llama_cpp_shrink_min_context``,
        measuring what each step really frees on ``gpu_index``: how much a GPU
        gives back depends on how the model is split (qwen3.8 in tensor mode
        freed 1.8 GB on the 3060 and 4.2 GB on the 3090 going 262k -> 128k).
        Returns the MB freed when that was enough, so the caller keeps the model
        loaded instead of evicting it. Otherwise puts the context back where it
        was (``restore_on_failure``; an eviction that follows does not need it)
        and returns 0, and the caller evicts as before.

        Not attempted when an earlier try already measured that shrinking to
        the floor frees less than ``needed_mb`` on this GPU
        (``_shrink_capacity``): gemma4:26b and ornith were shrunk and grown back
        on every turn of their ping-pong to free 2.7 of the 22 GB needed.
        """
        if self._background_refuses("shrink", model_id):
            return 0
        if not settings.llama_cpp_shrink_before_evict or needed_mb <= 0:
            return 0
        if (
            not self._can_change_context_live(model_id)
            or self._on_worker_count(model_id) > tolerate_in_flight
        ):
            return 0
        known = self._shrink_capacity.get((model_id, gpu_index))
        if known is not None and known < needed_mb:
            logger.info(
                "shrink_for_space_skipped_known_capacity",
                model_id=model_id,
                gpu_index=gpu_index,
                needed_mb=needed_mb,
                capacity_mb=known,
            )
            return 0
        state = self._states[model_id]
        if gpu_index not in (state.current_gpu or []):
            return 0
        start = self._worker_vram_by_gpu(state).get(gpu_index)
        if not start:
            return 0

        backend = self._registered_backend(state.backend_type)
        nominal = (state.live_context or {}).get("nominal") or backend.context_options(
            state.backend_model_id
        )
        original_ctx = int((state.live_context or {}).get("n_ctx") or nominal.get("n_ctx") or 0)
        try:
            baseline_free = int(await self._gpu_manager.get_free_vram(gpu_index))
        except Exception:  # noqa: BLE001
            baseline_free = None
        minimum = max(1, int(settings.llama_cpp_shrink_min_context))
        ctx = original_ctx
        freed = 0
        capacity: int | None = None
        while freed < needed_mb:
            target = max(minimum, ctx // 2)
            if target >= ctx:
                break
            try:
                await self.resize_context(
                    model_id, context=target, tolerate_in_flight=tolerate_in_flight
                )
            except LiveContextUnsupported:
                self._live_context_unsupported.add(model_id)
                break
            except Exception as exc:  # noqa: BLE001 - shrinking is best effort
                logger.info("shrink_for_space_step_failed", model_id=model_id, error=str(exc))
                break
            ctx = target
            now = self._worker_vram_by_gpu(state).get(gpu_index, start)
            freed = max(0, start - now)
            # KV memory is linear in context: project the floor from what
            # this step freed and stop now if even that cannot be enough
            # (gemma4:26b was shrunk three times to free 21 GB it never had).
            if freed < needed_mb and original_ctx > ctx:
                projected = freed * (original_ctx - minimum) / (original_ctx - ctx)
                if projected < needed_mb:
                    capacity = int(projected)
                    break

        if freed >= needed_mb:
            await self._wait_for_shrink_published(gpu_index, baseline_free, freed)
            logger.info(
                "shrink_instead_of_evict",
                model_id=model_id,
                gpu_index=gpu_index,
                needed_mb=needed_mb,
                freed_mb=freed,
                context=ctx,
                original_context=original_ctx,
            )
            return freed

        if ctx != original_ctx and restore_on_failure:
            try:
                if original_ctx == nominal.get("n_ctx"):
                    await self.resize_context(
                        model_id, restore=True, tolerate_in_flight=tolerate_in_flight
                    )
                else:
                    await self.resize_context(
                        model_id, context=original_ctx, tolerate_in_flight=tolerate_in_flight
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("shrink_for_space_undo_failed", model_id=model_id, error=str(exc))
        # What shrinking to the floor could free here: _evict_cheap_then_shrink
        # combines it with evicting a cheaper idle model on the same GPU.
        self._shrink_capacity[(model_id, gpu_index)] = capacity if capacity is not None else freed
        logger.info(
            "shrink_for_space_insufficient",
            model_id=model_id,
            gpu_index=gpu_index,
            needed_mb=needed_mb,
            freed_mb=freed,
            capacity_mb=self._shrink_capacity[(model_id, gpu_index)],
        )
        return 0

    async def _wait_for_shrink_published(
        self, gpu_index: int, baseline_free: int | None, freed_mb: int, timeout_s: float = 6.0
    ) -> None:
        """The freed memory is measured on the worker's own process, but the
        scheduler reads the GPU's free figure, which hw-monitor refreshes every
        ~2 s. Seen live 2026-11-10: qwen3.8 freed 6.3 GB on the 3090, the
        scheduler still saw the old figure and evicted it anyway. Wait until
        the free figure shows the release."""
        if self._gpu_manager is None or baseline_free is None:
            return
        target = baseline_free + freed_mb - _GROW_MARGIN_MB
        failed = False

        async def read() -> int | None:
            nonlocal failed
            self._refresh_live([gpu_index])
            try:
                return int(await self._gpu_manager.get_free_vram(gpu_index))
            except Exception:  # noqa: BLE001
                failed = True
                return None

        reached = await wait_for_reading(read, target=target, max_s=timeout_s, poll_s=0.25)
        if not failed and (reached is None or reached < target):
            logger.info("shrink_release_not_published", gpu_index=gpu_index, freed_mb=freed_mb)

    async def _reload_cost_seconds(self, model_id: str) -> int:
        """What evicting a model costs its next request: its recent median load
        time, or, with no history, a guess from its size (~400 MB/s)."""
        try:
            seconds = await self.get_expected_load_seconds(model_id)
        except Exception:  # noqa: BLE001
            seconds = None
        if seconds:
            return int(seconds)
        state = self._states.get(model_id)
        return max(5, int((state.vram_used_mb if state else 0) // 400))

    def _physical_mb_on_gpu(self, model_id: str, gpu_index: int) -> int:
        """MB a model's process really holds on one GPU (what unloading frees).

        Measured per PID when NVML sees the worker; else the VRAM lock it holds
        on that GPU (per-GPU already: real usage or the preset's split, see
        _load_model); only then ``vram_used_mb`` split evenly.
        """
        state = self._states.get(model_id)
        if state is None:
            return 0
        used = self._worker_vram_by_gpu(state).get(gpu_index)
        if used:
            return int(used)
        snapshot = getattr(self._gpu_manager, "locks_snapshot", None)
        if callable(snapshot):
            try:
                locks = snapshot(gpu_index)
            except Exception:  # noqa: BLE001 - fall back to the even split
                locks = None
            locked = locks.get(model_id) if isinstance(locks, dict) else None
            if isinstance(locked, int) and locked > 0:
                return locked
        return int(state.vram_used_mb // max(1, len(state.current_gpu or [1])))

    async def _evict_cheap_then_shrink(
        self, requesting_id: str, gpu_index: int, vram_needed: int
    ) -> bool:
        """Free ``vram_needed`` on one GPU by evicting cheap idle models and
        shrinking a llama.cpp context for the rest, when that costs less than
        evicting the shrinkable model itself.

        Shrinking alone may fall short while evicting the big model is the
        costliest way to make room. Example (2026-11-10): qwen3-embedding:4b
        (6,006 MB) on a 3060 holding whisper (idle, ~2,250 MB, ~10 s to reload)
        and qwen3.8's share (shrinkable by ~3,160 MB, 45-100 s to reload).
        Neither alone is enough; the eviction order took qwen3.8 out. Evicting
        whisper and shrinking qwen3.8 fits for a fraction of the cost.

        Only idle candidates of the usual last-resort list are considered (soft
        pins included, hard pins and realtime sessions never).
        """
        if self._background_refuses("evict", requesting_id):
            return False
        if self._gpu_manager is None or not settings.llama_cpp_shrink_before_evict:
            return False
        candidates = [
            c
            for c in self._get_pressure_eviction_candidates(requesting_id, gpu_indices=[gpu_index])
            if not self.is_busy(c)
        ]
        shrinkables = [
            c
            for c in candidates
            if self._can_change_context_live(c) and (c, gpu_index) in self._shrink_capacity
        ]
        if not shrinkables:
            return False
        try:
            free = int(await self._gpu_manager.get_free_vram(gpu_index))
        except Exception:  # noqa: BLE001
            return False
        deficit = int(vram_needed) - free
        if deficit <= 0:
            return False

        for shrinkable in shrinkables:
            capacity = self._shrink_capacity[(shrinkable, gpu_index)]
            to_evict = deficit - capacity + _GROW_MARGIN_MB
            if to_evict <= 0:
                continue  # shrinking alone was already tried
            shrinkable_cost = await self._reload_cost_seconds(shrinkable)
            others = []
            for c in candidates:
                if c == shrinkable or self._can_change_context_live(c):
                    continue
                others.append((await self._reload_cost_seconds(c), c))
            chosen: list[str] = []
            gained = cost = 0
            for c_cost, c in sorted(others):
                if gained >= to_evict:
                    break
                chosen.append(c)
                gained += self._physical_mb_on_gpu(c, gpu_index)
                cost += c_cost
            if gained < to_evict or cost >= shrinkable_cost:
                logger.info(
                    "evict_cheap_then_shrink_skipped",
                    gpu_index=gpu_index,
                    shrinkable=shrinkable,
                    shrinkable_cost_s=shrinkable_cost,
                    cheap=chosen,
                    cheap_cost_s=cost,
                    cheap_freed_mb=gained,
                    needed_from_eviction_mb=to_evict,
                )
                continue

            logger.info(
                "evict_cheap_then_shrink",
                requested_model_id=requesting_id,
                gpu_index=gpu_index,
                evicting=chosen,
                evicted_cost_s=cost,
                instead_of=shrinkable,
                instead_of_cost_s=shrinkable_cost,
                shrink_capacity_mb=capacity,
            )
            for c in chosen:
                if not self.claim_for_eviction(c):
                    continue  # got a request meanwhile: not cheap any more
                try:
                    released = self._physical_mb_on_gpu(c, gpu_index)
                    snapshot = await self._get_vram_free_snapshot([gpu_index])
                    self._evicted_for[c] = requesting_id
                    await self.unload(c, reason="vram_pressure")
                finally:
                    self.release_eviction_claim(c)
                await self._wait_for_vram_released(
                    released,
                    baseline_free_mb=snapshot[0] if snapshot is not None else None,
                    gpu_indices=[gpu_index],
                )
            free = int(await self._gpu_manager.get_free_vram(gpu_index))
            remaining = int(vram_needed) - free
            if remaining <= 0:
                return True
            return bool(await self._try_shrink_for_space(shrinkable, gpu_index, remaining))
        return False

    async def _relieve_gpu_cheaply(self, model_id: str, gpu_idx: int, needed_mb: int) -> bool:
        """Forced-GPU admission: before the eviction cascade, try the cheap ways
        to free ``needed_mb`` (total, not deficit) on ``gpu_idx`` — shrinking a
        llama.cpp context, then evicting cheap idle models plus a shrink — the
        same order _assign_gpus_for_load follows for a preferred GPU. Whatever
        is still missing is left to the cascade. Returns whether it freed
        anything (so the caller only re-reads free VRAM when it changed)."""
        self._shrink_capacity = {
            key: mb for key, mb in self._shrink_capacity.items() if key[1] != gpu_idx
        }
        for candidate in self._get_pressure_eviction_candidates(model_id, gpu_indices=[gpu_idx]):
            if self.is_busy(candidate):
                continue
            if await self._shrink_candidate_for_load(candidate, gpu_idx, needed_mb):
                return True
        return await self._evict_cheap_then_shrink(model_id, gpu_idx, needed_mb)

    async def _fresh_free_vram(self, gpu: int, *, exclude_reservation: str | None = None) -> int:
        """Free VRAM on a GPU from a direct per-process reading, minus the buffer.

        ``get_physical_free_vram`` follows hw-monitor, which refreshes every
        ~2 s: right after a load it still shows the card empty. Seen live
        2026-11-11: an image arrived just after qwen3.8 filled the 3090, the
        stale figure said the projector fitted, and the worker died with
        cudaMalloc. The admission ceiling minus what every process holds now
        does not lag.
        """
        ceiling = self._gpu_manager.admission_ceiling_mb(gpu, physical=True)
        if ceiling is None:
            return int(await self._gpu_manager.get_physical_free_vram(gpu))
        held = sum(int(mb) for mb in self._gpu_manager.get_process_vram_mb(gpu).values())
        # Growth another request is about to allocate (whisper) is taken too.
        reserved = 0
        snapshot = getattr(self._gpu_manager, "locks_snapshot", None)
        if callable(snapshot):
            with suppress(Exception):
                locks = snapshot(gpu)
                if isinstance(locks, dict):
                    reserved = sum(
                        int(mb)
                        for key, mb in locks.items()
                        if str(key).startswith("reserve:") and key != exclude_reservation
                    )
        return max(0, int(ceiling) - held - reserved - int(settings.vram_buffer_mb))

    async def _record_vram_curve_point(
        self,
        model_id: str,
        state: "ModelState",
        per_gpu_mb: dict[int, int],
        gpus: list[int],
        *,
        live: dict | None = None,
    ) -> None:
        """One (context, measured VRAM) reading for the preset planner's curve
        (see ``observed_vram.lookup_curve``). Best effort; never raises."""
        try:
            if not is_llama_cpp_family(state.backend_type) or not per_gpu_mb:
                return
            extra = state.extra_config if isinstance(state.extra_config, dict) else {}
            llama = dict(extra.get("llama_cpp") or {})
            if str(llama.get("vision_mode") or "") != "enabled":
                # An on-demand projector loaded in place (~1.1 GB on qwen3.8)
                # would mix readings with and without it in one curve and
                # flatten its slope, which overestimates what fits.
                backend = self._registered_backend(state.backend_type)
                active = getattr(backend, "vision_is_active", None)
                if callable(active) and active(state.backend_model_id):
                    return
            if live:
                if live.get("n_parallel"):
                    llama["parallel_slots"] = int(live["n_parallel"])
                if live.get("n_ubatch"):
                    llama["ubatch_size"] = int(live["n_ubatch"])
                if live.get("n_batch"):
                    llama["batch_size"] = int(live["n_batch"])
                context = int(live.get("n_ctx") or 0)
            else:
                started = (state.live_context or {}).get("n_ctx")
                context = int(started or llama.get("ctx_size") or 0)
            if context <= 0:
                return
            await observed_vram.record_curve_point(
                self._canonical_runtime_model_id(model_id),
                key=observed_vram.curve_key(llama, gpus),
                context_tokens=context,
                total_mb=int(sum(per_gpu_mb.values())),
            )
        except Exception as exc:  # noqa: BLE001 - learning is best effort
            logger.debug("vram_curve_point_skipped", model_id=model_id, error=str(exc))

    async def make_room_for_whisper(self, model_id: str, *, diarize: bool) -> None:
        """Before a transcription that will grow whisper past its estimate, shrink
        a llama.cpp model's context on its GPU if the card lacks the room.

        whisper is sized for two plain transcriptions at once. Diarizing loads
        pyannote in the same process (+~3.4 GB) and each extra concurrent
        request adds ~350 MB; that memory is allocated inside the request, where
        nothing can make room for it, so it is made here, before. Best effort:
        if no context can give way the request goes ahead; the diarizer then
        retries at smaller batch sizes and, failing that, the endpoint falls
        back to :meth:`evict_for_whisper`.
        """
        state = self._states.get(model_id)
        if state is None or self._gpu_manager is None or not state.current_gpu:
            return
        concurrent = self._in_flight_count(model_id)  # this request included
        extra = max(0, concurrent - 2) * int(settings.whisper_extra_per_request_mb)
        diarizer_missing = False
        if diarize:
            now = time.monotonic()
            last = self._whisper_diarized_at.get(model_id)
            # Margin below the worker's idle unload, so a diarizer about to be
            # freed counts as gone.
            window = max(0.0, float(settings.whisper_diarizer_idle_unload_s) - 30.0)
            diarizer_missing = last is None or now - last >= window
            self._whisper_diarized_at[model_id] = now
            if diarizer_missing:
                extra += int(settings.whisper_diarization_extra_mb)
        if extra <= 0:
            return
        gpu = int(state.current_gpu[0])
        own_key = _whisper_reservation_key(model_id)
        free = await self._fresh_free_vram(gpu, exclude_reservation=own_key)
        if free >= extra:
            # The room is there now; reserve it so a load admitted before the
            # growth lands does not take it (BUG-23 left this window open).
            await self._reserve_whisper_growth(model_id, gpu, extra)
            return
        # Shrinking a neighbour changes VRAM: under the arbiter, so a load's
        # admission neither races the shrink nor takes the room it made
        # (BUG-23). Gives up if the arbiter's owner is draining this whisper
        # worker (this request is one of its requests).
        async with self._arbiter_for_request(model_id, "whisper_room") as held:
            if not held:
                logger.info(
                    "whisper_room_unavailable",
                    whisper=model_id,
                    gpu_index=gpu,
                    needed_mb=extra - free,
                    diarize=diarize,
                    reason="vram_arbiter_busy",
                )
            else:
                await self._make_room_for_whisper_held(
                    model_id,
                    gpu,
                    extra,
                    diarize=diarize,
                    diarizer_missing=diarizer_missing,
                    concurrent=concurrent,
                )
            # The growth happens inside the request, after the arbiter is
            # released: reserved before that (inside it when held), so the
            # room made here is not handed to the next load. Also when no
            # room could be made: the request grows anyway, and a load that
            # counts on that memory would make it fail.
            await self._reserve_whisper_growth(model_id, gpu, extra)

    async def _reserve_whisper_growth(self, model_id: str, gpu: int, extra_mb: int) -> None:
        """Reserve ``extra_mb`` on ``gpu`` for a whisper request's growth.

        Written as the GPU lock ``reserve:whisper:<model_id>`` (a reservation:
        every free-VRAM figure subtracts it, see gpu_manager.is_reservation)
        and dropped by ``_watch_whisper_reservation`` as soon as the card shows
        the growth, the model's requests end, or after
        ``_WHISPER_RESERVATION_TTL_S``. Several requests share one reservation
        (the largest figure asked). Best effort: never fails the request.
        """
        if self._gpu_manager is None or extra_mb <= 0:
            return
        key = _whisper_reservation_key(model_id)
        loop = asyncio.get_running_loop()
        entry = self._whisper_reservations.get(model_id)
        try:
            if entry is not None and entry["gpu"] != gpu:
                await self._gpu_manager.unlock_vram(entry["gpu"], key)
                entry = None
            mb = max(int(extra_mb), int(entry["mb"]) if entry else 0)
            await self._gpu_manager.lock_vram(gpu, mb, key)
        except Exception as exc:  # noqa: BLE001 - a reservation is best effort
            logger.warning("whisper_reservation_failed", whisper=model_id, error=str(exc))
            return
        used_at = entry["used_at"] if entry else self._gpu_used_now(gpu)
        self._whisper_reservations[model_id] = {
            "gpu": gpu,
            "mb": mb,
            "used_at": used_at,
            "deadline": loop.time() + _WHISPER_RESERVATION_TTL_S,
        }
        logger.info("whisper_growth_reserved", whisper=model_id, gpu_index=gpu, reserved_mb=mb)
        if entry is None:
            self._create_background_task(
                self._watch_whisper_reservation(model_id),
                task_name=f"whisper-reservation:{model_id}",
                model_id=model_id,
            )

    def _gpu_used_now(self, gpu: int) -> int | None:
        """MB in use on a GPU now: NVML here, else the polled figure."""
        total = None
        state = None
        getter = getattr(self._gpu_manager, "get_state_nowait", None)
        if callable(getter):
            with suppress(Exception):
                state = getter(gpu)
        if state is not None:
            total = getattr(state, "total_vram_mb", None)
        live_reader = getattr(self._gpu_manager, "live_free_vram_mb", None)
        live = None
        if callable(live_reader):
            with suppress(Exception):
                live = live_reader(gpu)
        if inspect.iscoroutine(live):
            live.close()
            live = None
        if isinstance(live, int) and isinstance(total, int):
            return total - live
        used = getattr(state, "used_vram_mb", None) if state is not None else None
        return int(used) if isinstance(used, int) else None

    async def _watch_whisper_reservation(self, model_id: str, poll_s: float = 0.5) -> None:
        """Drop a whisper growth reservation once it is no longer needed."""
        loop = asyncio.get_running_loop()
        never = asyncio.Event()
        try:
            while True:
                # Not asyncio.sleep: tests that stub it out would make this
                # background loop spin without yielding.
                with suppress(TimeoutError):
                    await asyncio.wait_for(never.wait(), timeout=poll_s)
                entry = self._whisper_reservations.get(model_id)
                if entry is None:
                    return
                state = self._states.get(model_id)
                used_now = self._gpu_used_now(entry["gpu"])
                grown = (
                    used_now is not None
                    and entry["used_at"] is not None
                    and used_now - entry["used_at"] >= entry["mb"] - _GROW_MARGIN_MB
                )
                cause = (
                    "grown"
                    if grown
                    else "requests_ended"
                    if self._in_flight_count(model_id) == 0
                    else "not_loaded"
                    if state is None or state.status != ModelStatus.LOADED
                    else "expired"
                    if loop.time() >= entry["deadline"]
                    else None
                )
                if cause is not None:
                    await self._release_whisper_reservation(model_id, cause=cause)
                    return
        finally:
            # Cancelled (shutdown): never leave the reservation behind.
            if model_id in self._whisper_reservations and self._gpu_manager is not None:
                entry = self._whisper_reservations.pop(model_id)
                with suppress(Exception):
                    await self._gpu_manager.unlock_vram(
                        entry["gpu"], _whisper_reservation_key(model_id)
                    )

    async def _release_whisper_reservation(self, model_id: str, *, cause: str) -> None:
        entry = self._whisper_reservations.pop(model_id, None)
        if entry is None or self._gpu_manager is None:
            return
        with suppress(Exception):
            await self._gpu_manager.unlock_vram(entry["gpu"], _whisper_reservation_key(model_id))
        logger.info(
            "whisper_growth_reservation_released",
            whisper=model_id,
            gpu_index=entry["gpu"],
            reserved_mb=entry["mb"],
            cause=cause,
        )

    async def _make_room_for_whisper_held(
        self,
        model_id: str,
        gpu: int,
        extra: int,
        *,
        diarize: bool,
        diarizer_missing: bool,
        concurrent: int,
    ) -> None:
        """Body of :meth:`make_room_for_whisper`; the caller holds the arbiter."""
        free = await self._fresh_free_vram(
            gpu, exclude_reservation=_whisper_reservation_key(model_id)
        )
        if free >= extra:
            return
        for candidate in self._get_pressure_eviction_candidates(model_id, gpu_indices=[gpu]):
            if candidate == model_id or not self._can_change_context_live(candidate):
                continue
            freed = await self._try_shrink_for_space(candidate, gpu, extra - free)
            if freed:
                logger.info(
                    "whisper_room_made",
                    whisper=model_id,
                    shrunk=candidate,
                    gpu_index=gpu,
                    needed_mb=extra - free,
                    freed_mb=freed,
                    diarize=diarize,
                    concurrent=concurrent,
                )
                return
        if diarizer_missing:
            # The diarizer loads inside this request, where nothing can make
            # room any more. When it was a worker of its own its load evicted
            # what was in the way; on demand nothing did, and with the 3060
            # holding an 8 GB embedder the transcriptions died with CUDA out
            # of memory (2026-11-12). Evict like that load did: idle models
            # only, the pressure order, hard pins never. Not the ones that
            # can shrink live (qwen3.8 on both cards: 45-100 s to reload): the
            # order is shrink, then pyannote's smaller batches, and only then
            # evict them, which the endpoint does on diarization_out_of_memory.
            if await self.evict_for_whisper(model_id, needed_mb=extra, only_unshrinkable=True):
                logger.info("whisper_room_made", whisper=model_id, gpu_index=gpu, evicted=True)
                return
        logger.info(
            "whisper_room_unavailable",
            whisper=model_id,
            gpu_index=gpu,
            needed_mb=extra - free,
            diarize=diarize,
        )

    async def evict_for_whisper(
        self, model_id: str, *, needed_mb: int | None = None, only_unshrinkable: bool = False
    ) -> bool:
        """Last resort when the diarizer ran out of memory even at batch size
        1: evict models on whisper's card the way a load under pressure does
        (same candidate order, soft pins included, hard pins never), until the
        diarizer's extra fits. Busy models are left alone. Returns True when
        the room was made, so the caller retries the transcription once.
        """
        if self._background_refuses("evict", model_id):
            return False
        state = self._states.get(model_id)
        if state is None or self._gpu_manager is None or not state.current_gpu:
            return False
        async with self._try_load_gate() as gated:
            if not gated:
                # A load is evicting/admitting right now: don't evict on top of
                # it with figures it is about to change. The request fails
                # with its usual "retry later" instead.
                logger.info("whisper_eviction_skip_load_in_progress", whisper=model_id)
                return False
            return await self._evict_for_whisper_gated(
                model_id, state, needed_mb=needed_mb, only_unshrinkable=only_unshrinkable
            )

    async def _evict_for_whisper_gated(
        self,
        model_id: str,
        state: ModelState,
        *,
        needed_mb: int | None,
        only_unshrinkable: bool,
    ) -> bool:
        gpu = int(state.current_gpu[0])
        own_key = _whisper_reservation_key(model_id)
        needed = int(needed_mb if needed_mb is not None else settings.whisper_diarization_extra_mb)
        for candidate in self._get_pressure_eviction_candidates(model_id, gpu_indices=[gpu]):
            if candidate == model_id:
                continue
            if only_unshrinkable and self._can_change_context_live(candidate):
                continue
            if self.is_busy(candidate):
                logger.info("whisper_eviction_skip_busy", whisper=model_id, candidate=candidate)
                continue
            if not self.claim_for_eviction(candidate):
                logger.info("whisper_eviction_skip_busy", whisper=model_id, candidate=candidate)
                continue
            try:
                released = self._physical_mb_on_gpu(candidate, gpu)
                snapshot = await self._get_vram_free_snapshot([gpu])
                logger.info(
                    "whisper_eviction",
                    whisper=model_id,
                    evicting=candidate,
                    gpu_index=gpu,
                    needed_mb=needed,
                )
                self._evicted_for[candidate] = model_id
                await self.unload(candidate, reason="pressure")
            finally:
                self.release_eviction_claim(candidate)
            await self._wait_for_vram_released(
                released,
                baseline_free_mb=snapshot[0] if snapshot is not None else None,
                gpu_indices=[gpu],
            )
            if await self._fresh_free_vram(gpu, exclude_reservation=own_key) >= needed:
                return True
        free = await self._fresh_free_vram(gpu, exclude_reservation=own_key)
        logger.info("whisper_eviction_insufficient", whisper=model_id, gpu_index=gpu, free_mb=free)
        return free >= needed

    def _vision_cost_estimate(self, state: ModelState, path: str) -> dict[int, int]:
        """MB the projector will take per GPU: the probe's measurement for this
        preset when there is one, else its file size plus compute headroom."""
        runtime = (
            (state.extra_config or {}).get("_runtime")
            if isinstance(state.extra_config, dict)
            else None
        )
        backend = self._registered_backend(state.backend_type)
        getter = getattr(backend, "vision_projector_gpu", None)
        pinned = getter(state.backend_model_id) if callable(getter) else None
        if not isinstance(pinned, int):
            pinned = None
        if isinstance(runtime, dict):
            measured = (runtime.get("context_probe_vision_mb") or {}) if runtime else {}
            if measured:
                # The probe records every card, 0 where the projector is not.
                cost = {int(g): int(mb) for g, mb in measured.items() if int(mb or 0) > 0}
                # Probes taken before the projector was pinned measured it on
                # the first visible card; the size is the same wherever it goes.
                if pinned is not None and len(cost) == 1 and pinned not in cost:
                    return {pinned: next(iter(cost.values()))}
                return cost
        gpus = [int(g) for g in state.current_gpu or []]
        if not gpus:
            return {}
        if pinned is not None and pinned in gpus:
            main = pinned
        else:
            section = (state.extra_config or {}).get("llama_cpp") or {}
            main = section.get("main_gpu") if isinstance(section, dict) else None
            main = int(main) if main is not None and int(main) in gpus else gpus[0]
        try:
            size_mb = os.path.getsize(path) / 1024 / 1024
        except OSError:
            size_mb = 1024
        return {main: int(size_mb * 1.1) + 256}

    async def _shrink_exactly(self, model_id: str, gpu: int, needed_mb: int) -> int:
        """Give back just ``needed_mb`` of context on ``gpu``, using the KV cost
        per 1k tokens the preset's probe measured. Halving to make room for a
        1 GB projector left qwen3.8 at 57k when 90k fitted (2026-11-11).
        Returns the MB freed, 0 when there is no measurement to go on."""
        if self._background_refuses("shrink", model_id):
            return 0
        state = self._states[model_id]
        runtime = (
            state.extra_config.get("_runtime") if isinstance(state.extra_config, dict) else None
        )
        kv = (runtime or {}).get("context_probe_kv_mb_per_1k") or {}
        slope = float(kv.get(str(gpu)) or 0)
        live = state.live_context or {}
        backend = self._registered_backend(state.backend_type)
        current = int(
            live.get("n_ctx")
            or (backend.context_options(state.backend_model_id) if backend else {}).get("n_ctx")
            or 0
        )
        if slope <= 0 or current <= 0:
            return 0
        granularity = 4096
        # A step of slack: the KV figure is a straight line through two points.
        cut = int(needed_mb / slope * 1024) + granularity
        target = max(granularity, (current - cut) // granularity * granularity)
        if target >= current:
            return 0
        start = self._worker_vram_by_gpu(state).get(gpu, 0)
        try:
            await self.resize_context(model_id, context=target, tolerate_in_flight=1)
        except Exception as exc:  # noqa: BLE001 - fall back to halving
            logger.info("vision_exact_shrink_failed", model_id=model_id, error=str(exc))
            return 0
        freed = max(0, start - self._worker_vram_by_gpu(state).get(gpu, start))
        return freed if freed >= needed_mb else 0

    async def make_room_for_vision(self, model_id: str, body: dict) -> None:
        """Before the first image reaches a llama.cpp worker whose card is full,
        shrink its context so the vision projector fits.

        The projector is loaded on demand and cannot be unloaded, and when it
        does not fit llama-server dies with ``cudaMalloc failed`` (gemma4:26b,
        2026-11-10, every image request crashed the worker). The maximum
        context is sized without the projector on purpose, so this is the moment
        to give some of it back. Shrinking is in place (~0.5 s) and measured;
        if even the smallest context leaves no room, the request fails with a
        clear error instead of the worker crashing.
        """
        from ocabra.core.worker_pool import VisionNoRoomError

        state = self._states.get(model_id)
        if state is None or state.status != ModelStatus.LOADED:
            return
        backend = self._registered_backend(state.backend_type)
        contains_image = getattr(backend, "_contains_image", None)
        if backend is None or not callable(contains_image) or not contains_image(body):
            return
        if backend.vision_is_active(state.backend_model_id):
            return
        path = backend.vision_projector_path(state.backend_model_id)
        if not path or self._gpu_manager is None:
            return
        # Shrinking and loading the projector both change VRAM: under the
        # arbiter, so a load's admission cannot read the card between the
        # shrink and the projector taking that room, nor shrink/evict this
        # worker meanwhile (BUG-23). This request is in flight on the model:
        # if the arbiter's owner is draining it, give up at once (503, a
        # router retries elsewhere) instead of holding both until timeouts.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, float(settings.vision_room_busy_wait_s))
        while True:
            # Making room shrinks the context, which needs the worker idle
            # (but for this request). With others generating, wait for them
            # here, outside the arbiter, instead of holding it through the
            # drain: 2026-12-12 15:30 an image to gemma4 failed after 30 s
            # while a 63k-token request finished 30 s later.
            if self._on_worker_count(model_id) > 1 and await self._vision_needs_room(state, path):
                logger.info(
                    "vision_room_waiting_for_idle",
                    model_id=model_id,
                    in_flight=self._on_worker_count(model_id),
                )
                while self._on_worker_count(model_id) > 1 and loop.time() < deadline:  # noqa: ASYNC110 - the in-flight count has no event to wait on
                    await asyncio.sleep(0.5)
            try:
                async with self._arbiter_for_request(model_id, "vision_room") as held:
                    if not held:
                        raise VisionNoRoomError(
                            f"Another model's load is changing the memory of the card "
                            f"'{model_id}' runs on; the vision projector cannot be loaded "
                            "right now. Retry shortly."
                        )
                    if state.status != ModelStatus.LOADED or backend.vision_is_active(
                        state.backend_model_id
                    ):
                        return
                    await self._make_room_for_vision_held(model_id, state, backend, path)
                return
            except VisionNoRoomError:
                # Busy again (a request arrived meanwhile): wait more, bounded.
                if loop.time() >= deadline or self._on_worker_count(model_id) <= 1:
                    raise

    async def _vision_needs_room(self, state: ModelState, path: str) -> bool:
        """Whether loading the projector needs a context shrink right now."""
        cost = await asyncio.to_thread(self._vision_cost_estimate, state, path)
        for gpu, projector_mb in cost.items():
            if await self._fresh_free_vram(gpu) < projector_mb + _VISION_ROOM_MARGIN_MB:
                return True
        return False

    async def _make_room_for_vision_held(
        self, model_id: str, state: ModelState, backend: Any, path: str
    ) -> None:
        """Body of :meth:`make_room_for_vision`; the caller holds the arbiter."""
        from ocabra.core.worker_pool import VisionNoRoomError

        cost = await asyncio.to_thread(self._vision_cost_estimate, state, path)
        for gpu, projector_mb in cost.items():
            # The projector's figure leaves no room for the encode buffers of
            # the first image (~150 MB ×2 + ~290 MB on gemma4): made room to
            # the exact MB, the first image OOMed in the encoder (500 «failed
            # to process mtmd chunk») and the next one crashed the worker
            # (2026-12-12).
            needed = projector_mb + _VISION_ROOM_MARGIN_MB
            free = await self._fresh_free_vram(gpu)
            if free >= needed:
                continue
            if not self._can_change_context_live(model_id):
                raise VisionNoRoomError(
                    f"The vision projector needs ~{needed} MB on GPU {gpu} and only "
                    f"{free} MB are free; this model cannot shrink its context to make room."
                )
            before = self._worker_vram_by_gpu(state)
            freed = await self._shrink_exactly(model_id, gpu, needed - free)
            if not freed:
                freed = await self._try_shrink_for_space(
                    model_id, gpu, needed - free, tolerate_in_flight=1
                )
            if not freed:
                raise VisionNoRoomError(
                    f"The vision projector needs ~{needed} MB on GPU {gpu} and shrinking the "
                    f"context of '{model_id}' cannot free them; try again with the card freer."
                )
            logger.info(
                "vision_room_made",
                model_id=model_id,
                gpu_index=gpu,
                needed_mb=needed,
                freed_mb=freed,
                vram_before_mb=before.get(gpu),
                context=(state.live_context or {}).get("n_ctx"),
            )
        before = self._worker_vram_by_gpu(state)
        await backend.activate_vision(state.backend_model_id)
        after = self._worker_vram_by_gpu(state)
        loaded = {g: max(0, after.get(g, 0) - before.get(g, 0)) for g in after}
        if state.live_context is not None:
            state.live_context["vision_mb"] = {str(g): mb for g, mb in loaded.items() if mb}

    async def _shrink_candidate_for_load(
        self, candidate_id: str, gpu_pool: int | None, vram_needed: int
    ) -> bool:
        """Pressure-loop variant of ``_try_shrink_for_space``: try the GPU being
        freed (or, with no pool, the candidate's GPU closest to fitting)."""
        if self._background_refuses("shrink", candidate_id):
            return False
        if self._gpu_manager is None or not self._can_change_context_live(candidate_id):
            return False
        state = self._states[candidate_id]
        gpus = [gpu_pool] if gpu_pool is not None else list(state.current_gpu or [])
        deficits: list[tuple[int, int]] = []
        for gpu_idx in gpus:
            if gpu_idx not in (state.current_gpu or []):
                continue
            try:
                free = int(await self._gpu_manager.get_free_vram(gpu_idx))
            except Exception:  # noqa: BLE001
                continue
            deficits.append((max(1, int(vram_needed) - free), int(gpu_idx)))
        for deficit, gpu_idx in sorted(deficits):
            if await self._try_shrink_for_space(candidate_id, gpu_idx, deficit):
                return True
        return False

    async def _missing_vram_to_grow(self, state: ModelState) -> dict[int, int]:
        """MB each GPU lacks for the worker to take its loaded context back."""
        missing: dict[int, int] = {}
        if self._gpu_manager is None or state.live_context is None:
            return missing
        current = self._worker_vram_by_gpu(state)
        # A projector loaded since the first shrink is in ``current`` but was
        # not in the nominal footprint: it stays, so growing needs it on top.
        vision_mb = {
            int(gpu): int(mb) for gpu, mb in (state.live_context.get("vision_mb") or {}).items()
        }
        for gpu_key, nominal_mb in (state.live_context.get("nominal_vram_mb") or {}).items():
            gpu_idx = int(gpu_key)
            current[gpu_idx] = int(current.get(gpu_idx, 0)) - vision_mb.get(gpu_idx, 0)
            # get_physical_free_vram already keeps the scheduler's buffer.
            needed = int(nominal_mb) - int(current.get(gpu_idx, 0))
            free = int(await self._gpu_manager.get_physical_free_vram(gpu_idx))
            if needed > free:
                missing[gpu_idx] = needed - free
        return missing

    async def _room_to_grow_to(self, state: ModelState, target: int) -> bool:
        """Whether every GPU has the room to grow ``state`` to ``target`` tokens,
        prorating what the full nominal context would need."""
        live = state.live_context or {}
        nominal_ctx = int((live.get("nominal") or {}).get("n_ctx") or 0)
        current = int(live.get("n_ctx") or 0)
        if nominal_ctx <= current or target <= current:
            return target <= current
        share = (target - current) / (nominal_ctx - current)
        current_mb = self._worker_vram_by_gpu(state)
        # A projector loaded since the shrink is in the worker's footprint but
        # not in the nominal one: without discounting it, growing looked cheaper.
        vision_mb = {int(g): int(mb) for g, mb in (live.get("vision_mb") or {}).items()}
        for gpu_key, nominal_mb in (live.get("nominal_vram_mb") or {}).items():
            gpu = int(gpu_key)
            kv_now = int(current_mb.get(gpu, 0)) - vision_mb.get(gpu, 0)
            needed = max(0, int(nominal_mb) - kv_now) * share
            free = int(await self._gpu_manager.get_physical_free_vram(gpu))
            if needed > free:
                return False
        return True

    @staticmethod
    def _partial_grow_target(state: ModelState, required_tokens: int | None) -> int | None:
        """Pool size (``n_ctx``) that gives each slot ``required_tokens``, rounded
        up to 4096, when it lies between the live and the nominal context."""
        live = state.live_context or {}
        current = int(live.get("n_ctx") or 0)
        nominal = int((live.get("nominal") or {}).get("n_ctx") or 0)
        if not required_tokens or current <= 0 or nominal <= current:
            return None
        per_slot = int(live.get("n_ctx_slot") or current)
        # Separate (non-unified) KV: each slot holds n_ctx / n_parallel.
        ratio = current / per_slot if per_slot > 0 else 1.0
        step = 4096
        target = -(-int(required_tokens * ratio) // step) * step
        if target <= current or target >= nominal:
            return None
        return target

    async def _return_to_initial(self, model_id: str) -> None:
        """Back to the starting context after a request took the worker higher,
        so the reserve it keeps (whisper's room) is free again."""
        try:
            state = self._states.get(model_id)
            if state is None or state.live_context is None or self.is_busy(model_id):
                return
            initial = state.live_context.get("initial_ctx")
            if not initial or int(state.live_context.get("n_ctx") or 0) <= int(initial):
                return
            logger.info("live_context_return_to_initial", model_id=model_id, context=initial)
            await self.resize_context(model_id, context=int(initial), background=True)
        except Exception as exc:  # noqa: BLE001 - retried on the next idle tick
            logger.info("live_context_return_to_initial_failed", model_id=model_id, error=str(exc))
        finally:
            self._regrow_pending.discard(model_id)

    async def _regrow_if_room(self, model_id: str) -> None:
        """Idle check: grow a shrunk worker back when its GPUs have room again,
        without evicting anything for it."""
        try:
            state = self._states.get(model_id)
            if state is None or state.live_context is None or self.is_busy(model_id):
                return
            async with self._acquire_load_gate("regrow_context"):
                if state.live_context is None or self.is_busy(model_id):
                    return
                live = state.live_context
                initial = live.get("initial_ctx")
                current = int(live.get("n_ctx") or 0)
                if initial:
                    # A worker that keeps a reserve free never grows past its
                    # starting context on its own; only requests take it higher.
                    if current >= int(initial):
                        return
                    if not await self._room_to_grow_to(state, int(initial)):
                        return
                    logger.info("live_context_regrow_idle", model_id=model_id, context=initial)
                    await self.resize_context(model_id, context=int(initial))
                    return
                missing = await self._missing_vram_to_grow(state)
                if missing:
                    return
                logger.info("live_context_regrow_idle", model_id=model_id)
                await self.resize_context(model_id, restore=True)
        except Exception as exc:  # noqa: BLE001 - retried on the next idle tick
            logger.info("live_context_regrow_idle_failed", model_id=model_id, error=str(exc))
        finally:
            self._regrow_pending.discard(model_id)

    def _projected_shares(
        self, model_id: str, gpus: list[int], vram_needed: int
    ) -> dict[int, int] | None:
        """``vram_needed`` split across ``gpus`` as the last llama.cpp
        projection for ``model_id`` splits it, or None without one that
        covers every GPU."""
        projection = self._last_projection.get(model_id) or {}
        try:
            per_gpu = {int(g): int(mb) for g, mb in (projection.get("vram_by_gpu") or {}).items()}
        except (TypeError, ValueError):
            return None
        if not gpus or any(per_gpu.get(int(g), 0) <= 0 for g in gpus):
            return None
        total = sum(per_gpu[int(g)] for g in gpus)
        return {int(g): math.ceil(vram_needed * per_gpu[int(g)] / total) for g in gpus}

    async def _project_llama_cpp_vram(self, state: ModelState, backend: Any) -> int:
        """Total VRAM llama.cpp projects for ``state``'s next load, or 0.

        GPUs: the preset's (``_runtime.gpu_indices``), else the preferred GPU,
        else every GPU. 0 when the backend cannot project (tool not installed,
        weights missing), so the caller keeps the formula estimate.
        """
        # A projection left from an earlier load (other preset, failed load)
        # must not stand in for this one's split across GPUs.
        self._last_projection.pop(state.model_id, None)
        project = getattr(backend, "project_memory", None)
        if not callable(project):
            return 0
        extra = state.extra_config if isinstance(state.extra_config, dict) else {}
        runtime = extra.get("_runtime") if isinstance(extra.get("_runtime"), dict) else {}
        gpus = [int(g) for g in runtime.get("gpu_indices") or []]
        if not gpus and state.preferred_gpu is not None:
            gpus = [int(state.preferred_gpu)]
        if not gpus and self._gpu_manager is not None:
            try:
                gpus = [int(g.index) for g in await self._gpu_manager.get_all_states()]
            except Exception:  # noqa: BLE001
                gpus = []
        try:
            result = await project(state.backend_model_id, gpus, extra)
        except Exception as exc:  # noqa: BLE001 - an estimate never blocks a load
            logger.info("llama_fit_projection_failed", model_id=state.model_id, error=str(exc))
            return 0
        if not result:
            return 0
        logger.info(
            "llama_fit_projection",
            model_id=state.model_id,
            vram_by_gpu=result.get("vram_by_gpu"),
            host_mb=result.get("host_mb"),
        )
        self._last_projection[state.model_id] = result
        return int(result.get("estimated_vram_mb") or 0)

    async def _calibrate_after_load(
        self, model_id: str, worker_pid: int | None, gpus: list[int], delay_s: float = 10.0
    ) -> None:
        """Compare a llama.cpp worker's real VRAM with its projection.

        Once the load has settled, the NVML usage of the worker's process tree
        on each GPU is folded into llama_fit's per-file offset, which later
        projections (preview, admission, automatic setup) add.
        """
        from ocabra.core import llama_fit
        from ocabra.stats.live_activity import _process_tree

        projection = self._last_projection.pop(model_id, None)
        if not projection or not worker_pid or self._gpu_manager is None:
            return
        raw = projection.get("raw_vram_by_gpu") or {}
        model_file = projection.get("model_file")
        if not raw or not model_file:
            return
        await asyncio.sleep(delay_s)
        state = self._states.get(model_id)
        info = getattr(state, "worker_info", None)
        if info is None or getattr(info, "pid", None) != worker_pid:
            return
        tree = await asyncio.to_thread(_process_tree, int(worker_pid))
        for gpu in gpus:
            if gpu not in raw:
                continue
            usage = self._gpu_manager.get_process_vram_mb(int(gpu))
            measured = sum(mb for pid, mb in usage.items() if pid in tree)
            if measured > 0:
                llama_fit.record_measurement(str(model_file), int(gpu), measured, int(raw[gpu]))

    async def release_vision_by_reload(self, model_id: str, request_body: dict | None) -> bool:
        """Reload a worker without its on-demand vision projector.

        llama-server cannot unload a projector once loaded, and loading it may
        have shrunk the context (``make_room_for_vision``). When a request
        without images then needs that context back and the GPU has no other
        room, unloading the worker is the only way: the caller's normal load
        brings it back at its full context, with no projector until the next
        image. Only for an idle worker whose shrink was for the projector;
        returns whether it was unloaded.
        """
        if self._background_refuses("reload", model_id):
            return False
        state = self._states.get(model_id)
        if state is None or state.status != ModelStatus.LOADED:
            return False
        if not (state.live_context or {}).get("vision_mb"):
            return False
        backend = self._registered_backend(state.backend_type)
        active = getattr(backend, "vision_is_active", None)
        if not callable(active) or not active(state.backend_model_id):
            return False
        contains_image = getattr(backend, "_contains_image", None)
        if request_body and callable(contains_image) and contains_image(request_body):
            return False
        if self.is_busy(model_id):
            return False
        logger.info(
            "vision_released_by_reload",
            model_id=model_id,
            context=(state.live_context or {}).get("n_ctx"),
        )
        await self.unload(model_id, reason="vision_release")
        return True

    async def grow_context_back(
        self, model_id: str, required_tokens: int | None = None
    ) -> ModelState:
        """Give a shrunk worker its loaded context back, making room if needed.

        Called when a request needs more than the reduced context. If the GPUs
        no longer have the room it gave up, the usual last-resort eviction frees
        it (the models that moved in meanwhile go, as they would for a load),
        all under the load gate so it does not race other loads.

        With ``required_tokens``, when the full context does not fit but the
        request's does, the worker grows only that far and nothing is evicted.
        2026-11-27: ornith-1.5:35b shrank from 229k to 143k to load its vision
        projector, and with the projector in it the 3090 could never hold the
        229k again; a 143 688-token conversation with an image got a 503 on
        every retry although ~147k fit.
        """
        state = self._states.get(model_id)
        if state is None:
            raise KeyError(f"Model '{model_id}' not configured")
        if state.live_context is None:
            return state
        # A request on this worker is waiting: if the arbiter's owner is
        # draining this very worker, give up at once (the caller answers a
        # retryable 503 or reloads without the projector) instead of both
        # waiting on each other until the timeouts; otherwise wait no longer
        # than a load would wait for this request.
        async with self._arbiter_for_request(model_id, "grow_context") as held:
            if not held:
                raise LoadGateTimeoutError(
                    f"Another load is changing GPU memory; '{model_id}' cannot grow its "
                    "context back right now"
                )
            if state.live_context is None:
                return state
            missing = await self._missing_vram_to_grow(state)
            partial = self._partial_grow_target(state, required_tokens) if missing else None
            if partial is not None and await self._room_to_grow_to(state, partial):
                logger.info(
                    "live_context_grow_partial",
                    model_id=model_id,
                    context=partial,
                    required_tokens=required_tokens,
                    missing_mb=missing,
                )
                return await self.resize_context(model_id, context=partial)
            for gpu_idx, missing_mb in missing.items():
                logger.info(
                    "live_context_grow_back_evicting",
                    model_id=model_id,
                    gpu_index=gpu_idx,
                    missing_mb=missing_mb,
                )
                await self._evict_last_resort_for_space(model_id, gpu_idx, missing_mb)
            return await self.resize_context(model_id, restore=True)

    async def resize_context(
        self,
        model_id: str,
        *,
        context: int | None = None,
        parallel: int | None = None,
        ubatch: int | None = None,
        batch: int | None = None,
        restore: bool = False,
        tolerate_in_flight: int = 0,
        background: bool = False,
    ) -> ModelState:
        """Change a loaded llama.cpp worker's context in place, keeping its weights.

        Under the VRAM arbiter (see ``_arbiter_for_resize``); ``background``
        marks idle housekeeping, which never waits behind a load.

        ``tolerate_in_flight`` lets the caller's own request stay counted as in
        flight (the image request that needs room for the vision projector has
        not reached llama-server yet, so it does not block the change there).

        ``context`` is the KV pool llama-server holds (``--ctx-size``), ``parallel``
        its slots. With ``restore=True`` the worker goes back to the sizes it was
        loaded with. The worker is drained first: its requests in flight must
        finish within ``llama_cpp_live_context_drain_timeout_s``.

        Only the state this changes is updated: ``live_context`` (read by the
        admission and the planner), capabilities, VRAM locks and usage.
        ``extra_config`` keeps the loaded configuration, so the worker key and
        anything written back to the database stay nominal; the learned VRAM
        reading is left alone for the same reason.

        Raises:
            KeyError: unknown model.
            RuntimeError: disabled, not loaded, backend without support, the
                worker stayed busy, or the VRAM arbiter was not available.
            LiveContextError: from the backend (the worker kept or restored
                its previous context).
        """
        if not settings.llama_cpp_live_context_enabled:
            raise RuntimeError("live context changes are disabled (llama_cpp_live_context_enabled)")
        state = self._states.get(model_id)
        if state is None:
            raise KeyError(f"Model '{model_id}' not configured")
        if not is_llama_cpp_family(state.backend_type):
            raise RuntimeError(f"'{model_id}' is not a llama.cpp model")
        backend = await self._worker_pool.get_backend(state.backend_type)
        if not getattr(backend, "SUPPORTS_LIVE_CONTEXT", False):
            raise RuntimeError(f"backend '{state.backend_type}' cannot change context live")

        async with self._arbiter_for_resize(model_id, background=background) as held:
            if not held:
                raise RuntimeError(
                    f"another load or eviction is changing GPU memory; '{model_id}' "
                    "context change not attempted, retry shortly"
                )
            return await self._resize_context_held(
                state,
                backend,
                model_id,
                context=context,
                parallel=parallel,
                ubatch=ubatch,
                batch=batch,
                restore=restore,
                tolerate_in_flight=tolerate_in_flight,
            )

    @asynccontextmanager
    async def _arbiter_for_resize(self, model_id: str, *, background: bool):
        """The VRAM arbiter for one ``resize_context``; yields whether held.

        A context change frees or takes VRAM, so outside the arbiter it raced
        a load's admission like an unload did (BUG-23 left it out: the API
        endpoint, the context probe and ``_return_to_initial``).

        * Already held by this task (shrinks inside a load or inside
          make_room_for_*, grow_context_back, _regrow_if_room): reentrant.
        * This task holds some model's load lock without the arbiter: go on
          without it, as before (waiting would invert the lock order).
        * ``background`` (idle housekeeping): only if no load is in progress;
          otherwise ``False`` and a later tick retries.
        * Otherwise (API, probe): wait, bounded by
          ``pressure_eviction_drain_timeout_s``; ``False`` when it runs out.
        """
        if self._holds_load_gate():
            yield True
            return
        current = asyncio.current_task()
        if current is not None and any(
            owner is current for owner in self._load_lock_owners.values()
        ):
            yield True
            return
        async with self._arbiter.hold(
            timeout_s=max(1, int(settings.pressure_eviction_drain_timeout_s)),
            purpose=f"resize_context:{model_id}",
            abort_if=(lambda: bool(self._load_in_progress)) if background else None,
            timeout_yields_false=True,
        ) as held:
            yield held

    async def _resize_context_held(
        self,
        state: ModelState,
        backend: Any,
        model_id: str,
        *,
        context: int | None,
        parallel: int | None,
        ubatch: int | None,
        batch: int | None,
        restore: bool,
        tolerate_in_flight: int,
    ) -> ModelState:
        """Body of :meth:`resize_context`; the arbiter is held (or skipped by
        the rules of ``_arbiter_for_resize``)."""

        # Arbiter -> model lock is the order of everything but a load (model
        # lock -> arbiter). A load or unload of this model holding its lock
        # has it LOADING/UNLOADING: give up then instead of waiting on a load
        # that may be waiting for the arbiter this task holds.
        def _not_loaded() -> bool:
            return state.status != ModelStatus.LOADED

        async with self._acquire_model_load_lock(model_id, abort_if=_not_loaded) as locked:
            if not locked or state.status != ModelStatus.LOADED:
                raise RuntimeError(f"'{model_id}' is not loaded")

            nominal = (state.live_context or {}).get("nominal") or backend.context_options(
                state.backend_model_id
            )
            if restore:
                context = nominal.get("n_ctx")
                parallel = nominal.get("n_parallel")
                ubatch = nominal.get("n_ubatch")
                batch = nominal.get("n_batch")

            loop = asyncio.get_running_loop()
            deadline = loop.time() + float(settings.llama_cpp_live_context_drain_timeout_s)
            # A passive wait of the arbiter's owner: a request on this worker
            # that wants the arbiter (vision, whisper) gives up instead of
            # waiting for this drain, which waits for it.
            with self._arbiter.waiting_on(model_id):
                while self._on_worker_count(model_id) > tolerate_in_flight:
                    if loop.time() >= deadline:
                        raise RuntimeError(
                            f"'{model_id}' stayed busy; live context change not attempted"
                        )
                    await asyncio.sleep(0.1)

            # What each GPU held at the loaded size, measured before the first
            # change: growing back needs that much room again (grow_context_back).
            nominal_vram = (state.live_context or {}).get("nominal_vram_mb")
            if nominal_vram is None:
                nominal_vram = self._worker_vram_by_gpu(state)

            result = await backend.reconfigure_context(
                state.backend_model_id,
                n_ctx=context,
                n_parallel=parallel,
                n_ubatch=ubatch,
                n_batch=batch,
            )

            live = {
                key: result.get(key)
                for key in ("n_ctx", "n_ctx_slot", "n_parallel", "n_ubatch", "n_batch")
            }
            back_to_nominal = all(
                live.get(key) == nominal.get(key) for key in ("n_ctx", "n_parallel", "n_ubatch")
            )
            vision_mb = (state.live_context or {}).get("vision_mb")
            initial_ctx = (state.live_context or {}).get("initial_ctx")
            state.live_context = (
                None
                if back_to_nominal and not initial_ctx
                else {
                    **live,
                    "nominal": nominal,
                    "nominal_vram_mb": nominal_vram,
                    **({"vision_mb": vision_mb} if vision_mb else {}),
                    **({"initial_ctx": initial_ctx} if initial_ctx else {}),
                }
            )
            state.capabilities = self._apply_capability_fallbacks(
                state, await backend.get_capabilities(state.backend_model_id)
            )

            # The footprint changed: lock what the worker really holds now.
            if (
                self._gpu_manager is not None
                and state.worker_info is not None
                and state.worker_info.pid
            ):
                measured: dict[int, int] = {}
                for gpu_idx in state.current_gpu or []:
                    used = self._gpu_manager.get_process_vram_mb(gpu_idx).get(state.worker_info.pid)
                    if used:
                        measured[gpu_idx] = int(used)
                if measured and len(measured) == len(state.current_gpu or []):
                    for gpu_idx, used in measured.items():
                        await self._gpu_manager.lock_vram(gpu_idx, used, model_id)
                    state.vram_used_mb = sum(measured.values())
                    state.worker_info.vram_used_mb = state.vram_used_mb
                    await self._record_vram_curve_point(
                        model_id, state, measured, list(state.current_gpu or []), live=live
                    )

            logger.info(
                "llama_cpp_live_context_changed",
                model_id=model_id,
                restore=restore,
                live_context=state.live_context,
                vram_used_mb=state.vram_used_mb,
                t_ms=result.get("t_ms"),
            )
            await self._publish_event(model_id, "status_changed")
            return state

    async def downsize_runtime(self, model_id: str) -> str:
        """Restore an idle multi-GPU derived runtime to its default preset."""

        base_id = self._canonical_runtime_model_id(model_id)
        candidates: list[ModelState] = []
        for state in self._states.values():
            if self._canonical_runtime_model_id(state.model_id) != base_id:
                continue
            runtime = (
                state.extra_config.get("_runtime") if isinstance(state.extra_config, dict) else None
            )
            if state.status != ModelStatus.LOADED or not isinstance(runtime, dict):
                continue
            if self.can_downsize_runtime(state.model_id):
                candidates.append(state)
        if not candidates:
            raise RuntimeError("No loaded multi-GPU runtime is available to downsize")

        state = max(
            candidates,
            key=lambda candidate: int(
                candidate.extra_config["_runtime"].get("effective_context") or 0
            ),
        )
        if self.is_busy(state.model_id):
            raise RuntimeError("Cannot downsize while the model has active requests")

        await self._downgrade_runtime_variant(state.model_id)
        return state.model_id

    async def unload(self, model_id: str, reason: str = "manual") -> None:
        state = self._states.get(model_id)
        if not state:
            return
        if state.status not in (ModelStatus.LOADED, ModelStatus.ERROR):
            # ERROR is included alongside LOADED: a model can reach ERROR
            # while its backend process is still alive and its VRAM lock
            # still held (e.g. a generation timeout or health-check failure
            # that never went through a clean unload) — unload() must still
            # be able to kill that process and release the lock, or it's
            # stuck until the API restarts (the lock lives only in
            # GPUManager's in-memory dict). Reproduced live
            # 2026-11-04: gemma4:26b sat in ERROR holding 23632 MB on GPU1
            # — every other model's load attempt on that GPU failed with
            # "insufficient VRAM" until the process was killed by hand,
            # because unload() no-opped here before this fix.
            #
            # Runtime presets load a derived worker key (``model_id::<hash>``,
            # see add_model/_load_model), never the canonical id itself — the
            # canonical entry's own status can sit at CONFIGURED/UNLOADED
            # forever while a derived sibling is the one actually resident
            # (same split _overlay_loaded_derived_state already patches for
            # display in api/internal/models.py). Unlike that display-only
            # fix, this one is load-bearing: calling unload() with the
            # canonical id used to silently no-op here, so anyone recovering
            # a hung worker (no_op → stuck worker never actually killed)
            # had to already know the derived key by heart. Reproduced live
            # 2026-10-30 during the "Luis gemma4 hang" recovery. Redirect to
            # every currently-loaded derived sibling instead of just the
            # canonical key — "unload this model" should mean exactly that,
            # regardless of which preset(s) happen to be resident.
            if self._canonical_runtime_model_id(model_id) == model_id:
                derived_loaded = [
                    sibling_id
                    for sibling_id, sibling in self._states.items()
                    if sibling.status == ModelStatus.LOADED
                    and sibling_id != model_id
                    and self._canonical_runtime_model_id(sibling_id) == model_id
                ]
                for sibling_id in derived_loaded:
                    await self.unload(sibling_id, reason=reason)
            return

        # Same per-model lock loads take: a load arriving while this unload
        # runs waits for it instead of starting a worker next to the one
        # being stopped (there are awaits between the status flip and the
        # process exit). Reentrant for a task already holding it. If the
        # model turns LOADING/UNLOADING under another holder while we wait
        # (someone else is loading or unloading it), give up: that is the
        # same no-op the status check above makes, and it keeps an eviction
        # running inside the load gate from waiting on a load that is itself
        # queued behind that gate.
        def _not_unloadable() -> bool:
            return state.status not in (ModelStatus.LOADED, ModelStatus.ERROR)

        # Stopping a worker changes VRAM: outside a load it goes through the
        # VRAM arbiter (gate first, then the model's lock — the order every
        # eviction inside a load already uses), so it cannot interleave with
        # a load's admission and eviction figures (BUG-23).
        async with self._arbiter_for_unload(model_id, reason, _not_unloadable) as proceed:
            if not proceed:
                logger.info(
                    "model_unload_skipped",
                    model_id=model_id,
                    reason=reason,
                    status=state.status.value,
                    cause="vram_arbiter",
                )
                return
            async with self._acquire_model_load_lock(model_id, abort_if=_not_unloadable) as held:
                if not held or _not_unloadable():
                    logger.info(
                        "model_unload_skipped",
                        model_id=model_id,
                        reason=reason,
                        status=state.status.value,
                    )
                    return
                await self._unload_locked(state, model_id, reason)

    # Unloads started by a background housekeeping loop: they never wait for
    # a load (the model stays idle and goes on a later tick).
    _BACKGROUND_UNLOAD_REASONS = frozenset({"idle"})

    @asynccontextmanager
    async def _arbiter_for_unload(
        self, model_id: str, reason: str, not_unloadable: Callable[[], bool]
    ):
        """The VRAM arbiter for one ``unload()``; yields whether to go ahead.

        * Already held by this task (an eviction inside a load): reentrant.
        * This task holds some model's load lock without the arbiter: go
          ahead without it, as before. Waiting would invert the lock order
          (model lock -> arbiter is the load's order, and the owner may be
          waiting for that very lock as an eviction victim).
        * Housekeeping (``idle``): wait unless a load is in progress or the
          model stops being unloadable; then skip it (``False``).
        * Anything else (manual, schedules, watchdogs, request-path cleanups):
          wait for the arbiter, bounded by ``pressure_eviction_drain_timeout_s``.
          Go ahead without it — the old behaviour, never worse — when the
          owner is in a passive wait (draining requests, a service's grace: it
          measures nothing then and re-reads afterwards, and the request it
          waits on may be the one asking for this unload), when the model
          stops being unloadable (the lock step below then skips it), or when
          the wait runs out (a stuck load must not block recovering a worker
          by hand).
        """
        if self._holds_load_gate():
            yield True
            return
        current = asyncio.current_task()
        if current is not None and any(
            owner is current for owner in self._load_lock_owners.values()
        ):
            yield True
            return
        if reason in self._BACKGROUND_UNLOAD_REASONS:
            async with self._arbiter.hold(
                timeout_s=max(1, int(settings.pressure_eviction_drain_timeout_s)),
                purpose=f"unload:{reason}",
                abort_if=lambda: bool(self._load_in_progress) or not_unloadable(),
                timeout_yields_false=True,
            ) as held:
                yield held
            return
        async with self._arbiter.hold(
            timeout_s=max(1, int(settings.pressure_eviction_drain_timeout_s)),
            purpose=f"unload:{reason}",
            abort_if=lambda: self._arbiter.is_waiting() or not_unloadable(),
            timeout_yields_false=True,
        ) as held:
            if not held and not not_unloadable() and not self._arbiter.is_waiting():
                logger.warning(
                    "model_unload_without_arbiter",
                    model_id=model_id,
                    reason=reason,
                    holder=self._arbiter.purpose,
                )
            yield True

    async def _unload_locked(self, state: ModelState, model_id: str, reason: str) -> None:
        """Body of :meth:`unload`; the caller holds ``model_id``'s load lock."""
        released_vram_mb = state.vram_used_mb
        released_gpu_indices = list(state.current_gpu)
        churn = {
            "loaded_at": state.loaded_at,
            "served": self._served_since_load.pop(model_id, None),
            "evicted_for": self._evicted_for.pop(model_id, None),
            "gpus": list(state.current_gpu or []),
            "vram_mb": int(state.vram_used_mb or 0) or None,
        }
        if self._gpu_manager:
            locked_gpu_indices_result = getattr(
                self._gpu_manager, "locked_gpu_indices", lambda _model_id: []
            )(model_id)
            if isinstance(locked_gpu_indices_result, Awaitable):
                locked_gpu_indices_result = await locked_gpu_indices_result
            locked_gpu_indices = (
                list(locked_gpu_indices_result)
                if isinstance(locked_gpu_indices_result, (list, tuple, set))
                else []
            )
            released_gpu_indices = list(dict.fromkeys([*released_gpu_indices, *locked_gpu_indices]))
        wait_for_fresh_vram = reason in {"manual", "runtime_context_downgrade"}
        baseline_free_mb: int | None = None
        if wait_for_fresh_vram and released_gpu_indices and self._gpu_manager:
            snapshot = await self._get_vram_free_snapshot(released_gpu_indices)
            if snapshot is not None:
                baseline_free_mb = snapshot[0]

        status_before = state.status
        state.status = ModelStatus.UNLOADING
        stopping = False

        try:
            await self._publish_event(model_id, "status_changed")
            stopping = True
            await self.stop_worker_process(state)
            await self._release_whisper_reservation(model_id, cause="unloaded")

            if self._gpu_manager:
                for gpu_idx in released_gpu_indices:
                    await self._gpu_manager.unlock_vram(gpu_idx, model_id)

            self._worker_pool.remove_worker(model_id)
            state.status = ModelStatus.UNLOADED
            state.live_context = None
            self._live_context_unsupported.discard(state.model_id)
            state.current_gpu = []
            state.vram_used_mb = 0
            state.vram_estimate_mb = 0
            state.ram_used_mb = 0
            self._forget_worker_pid(state)
            state.worker_info = None
            state.loaded_at = None
            await self._publish_event(model_id, "status_changed")
            self._notify_event_listeners("unload", state)
            logger.info("model_unloaded", model_id=model_id, reason=reason)
            if churn["loaded_at"] is not None:
                from ocabra.core.model_churn import record_unload

                spawn(
                    record_unload(
                        model_id=model_id,
                        backend_type=state.backend_type,
                        reason=reason,
                        loaded_at=churn["loaded_at"],
                        requests_served=churn["served"],
                        evicted_for=churn["evicted_for"],
                        gpu_indices=churn["gpus"],
                        vram_mb=churn["vram_mb"],
                    ),
                    name=f"unload-stat:{model_id}",
                )

            # The backend process has exited, but hw-monitor publishes physical
            # VRAM on a slower cadence. Do not let a caller issue an immediate
            # manual reload against the stale pre-unload sample.
            if wait_for_fresh_vram and released_gpu_indices:
                await self._wait_for_vram_released(
                    released_vram_mb,
                    baseline_free_mb=baseline_free_mb,
                    gpu_indices=released_gpu_indices,
                )

            # PIN means "always loaded": if it got pushed out under VRAM
            # pressure (only possible for soft-pin — see
            # _get_pressure_eviction_candidates), reclaim the GPU the moment
            # there's room again instead of waiting for the next client
            # request. WARM/ON_DEMAND never do this — losing a WARM model to
            # pressure is the eviction working as intended, not something to
            # immediately undo (2026-10-30: this used to be a separate
            # per-model ``auto_reload`` checkbox; folded into load_policy
            # itself since the checkbox had no use case independent of it).
            if reason in {"pressure", "vram_pressure"} and state.load_policy == LoadPolicy.PIN:
                self._create_background_task(
                    self._watch_and_reload(model_id),
                    task_name=f"watch-and-reload:{model_id}",
                    model_id=model_id,
                )
        except asyncio.CancelledError:
            # Cancelled mid-unload (typically a load evicting this model was
            # cancelled). Leaving UNLOADING made the model unusable and
            # un-unloadable until a restart. Before the worker was told to
            # stop nothing changed: back to how it was. After, its process and
            # locks are in an unknown state: ERROR, which unload() and the
            # eviction fallback both accept, so the next one finishes the job.
            if stopping:
                state.status = ModelStatus.ERROR
                state.error_message = "unload interrupted by cancellation; unload it again"
            else:
                state.status = status_before
            spawn(
                self._publish_event(model_id, "status_changed"),
                name=f"unload-cancelled-event:{model_id}",
            )
            logger.warning("model_unload_cancelled", model_id=model_id, reason=reason)
            raise
        except Exception as e:
            state.status = ModelStatus.ERROR
            state.error_message = str(e)
            await self._publish_event(model_id, "unload_failed")
            logger.error("model_unload_failed", model_id=model_id, error=str(e))
            raise

    async def _prepare_ollama_runtime_switch(self, target: "ModelState") -> None:
        """Drain and unload a stale context variant of the same Ollama model.

        A single Ollama daemon can only keep one runner configuration for a
        model tag. Derived oCabra workers therefore represent successive
        contexts, not independently resident processes. This guard prevents
        stale LOADED states and never replaces a runner with live requests.
        """

        target_extra = target.extra_config if isinstance(target.extra_config, dict) else {}
        target_runtime = target_extra.get("_runtime")
        if not isinstance(target_runtime, dict):
            return
        siblings = [
            state
            for state in self._states.values()
            if state.model_id != target.model_id
            and state.backend_type == "ollama"
            and state.backend_model_id == target.backend_model_id
            and state.status == ModelStatus.LOADED
            and (
                target.preferred_gpu is None
                or not state.current_gpu
                or target.preferred_gpu in state.current_gpu
            )
        ]
        if not siblings:
            return

        timeout_s = max(1, int(settings.max_drain_timeout_s))
        for _ in range(timeout_s * 2):
            if not any(self.is_busy(sibling.model_id) for sibling in siblings):
                break
            await asyncio.sleep(0.5)
        if any(self.is_busy(sibling.model_id) for sibling in siblings):
            raise RuntimeError(
                "cannot switch Ollama context while another profile request is active"
            )

        for sibling in siblings:
            await self.unload(sibling.model_id, reason="runtime_context_switch")

    async def _downgrade_runtime_variant(self, model_id: str) -> None:
        """Unload an idle high-context variant and restore a warm default."""

        state = self._states.get(model_id)
        runtime = (
            state.extra_config.get("_runtime")
            if state is not None and isinstance(state.extra_config, dict)
            else None
        )
        base_id = (
            str(runtime.get("base_model_id"))
            if isinstance(runtime, dict) and runtime.get("base_model_id")
            else self._canonical_runtime_model_id(model_id)
        )
        self._runtime_transitions[base_id] = "downsizing"
        try:
            if state is None or not isinstance(runtime, dict):
                return
            profile_id = runtime.get("profile_id")
            default_context = int(runtime.get("default_context") or 0)
            await self.unload(model_id, reason="runtime_context_downgrade")
            default_state = next(
                (
                    candidate
                    for candidate in self._states.values()
                    if candidate.model_id != model_id
                    and candidate.status == ModelStatus.UNLOADED
                    and candidate.load_policy in {LoadPolicy.WARM, LoadPolicy.PIN}
                    and isinstance(candidate.extra_config, dict)
                    and isinstance(candidate.extra_config.get("_runtime"), dict)
                    and candidate.extra_config["_runtime"].get("profile_id") == profile_id
                    and int(candidate.extra_config["_runtime"].get("effective_context", 0))
                    == default_context
                ),
                None,
            )
            if default_state is None:
                default_worker_key = runtime.get("default_worker_key")
                default_overrides = runtime.get("default_load_overrides")
                base_model_id = runtime.get("base_model_id")
                base_state = self._states.get(str(base_model_id))
                if (
                    default_worker_key
                    and isinstance(default_overrides, dict)
                    and base_state is not None
                ):
                    merged_extra = {
                        **base_state.extra_config,
                        **default_overrides,
                    }
                    default_runtime = default_overrides.get("_runtime")
                    default_gpus = (
                        default_runtime.get("gpu_indices")
                        if isinstance(default_runtime, dict)
                        else None
                    )
                    preferred_gpu = (
                        int(default_gpus[0])
                        if isinstance(default_gpus, list) and len(default_gpus) == 1
                        else None
                    )
                    await self.add_model(
                        model_id=str(default_worker_key),
                        backend_type=base_state.backend_type,
                        display_name=f"{base_state.display_name} (default runtime)",
                        load_policy=base_state.load_policy.value,
                        pin_permanent=base_state.pin_permanent,
                        preferred_gpu=preferred_gpu,
                        extra_config=merged_extra,
                        persist=False,
                        backend_model_id_override=base_state.backend_model_id,
                    )
                    default_state = self._states.get(str(default_worker_key))
            if default_state is not None:
                await self._load_model(default_state.model_id)
        finally:
            if isinstance(runtime, dict):
                runtime.pop("downgrade_scheduled", None)
            if self._runtime_transitions.get(base_id) == "downsizing":
                self._runtime_transitions.pop(base_id, None)
            await self._publish_event(base_id, "runtime_downsize_complete")

    async def _watch_and_reload(self, model_id: str, *, immediate: bool = False) -> None:
        """Reclaim the GPU for a soft-pinned model as soon as there is room.

        **No deadline on purpose.** This used to give up after
        ``model_load_wait_timeout_s`` (720 s): whatever took the GPU only had
        to hold it for 12 minutes and the PIN was gone until the next process
        restart. That is exactly what a benchmark —or any sustained use of
        another large model— does, and it turned "always loaded" into "loaded
        until someone else asks for something big once". Reproduced
        2026-11-07: gemma4:26b (23.600 MB of the 3090's 24.576) was evicted by
        a single qwen3.8:27b request and answered 409 to every call afterwards.

        Polling for as long as the model stays pinned and unloaded is cheap
        (one task per pinned model, one check every
        ``pin_reload_poll_interval_s``) and it never fights the model that won
        the card: ``allow_pressure_eviction=False`` means it loads only when
        the GPU is genuinely free.
        """
        if not self._gpu_scheduler:
            return
        if model_id in self._pin_reload_watchers:
            # An unload can be reported twice (manual + pressure); a second
            # watcher would double the polling and race itself into two loads.
            return
        self._pin_reload_watchers.add(model_id)
        try:
            await self._watch_and_reload_loop(model_id, immediate=immediate)
        finally:
            self._pin_reload_watchers.discard(model_id)

    async def _watch_and_reload_loop(self, model_id: str, *, immediate: bool = False) -> None:
        # CONFIGURED: never loaded since startup (the startup autoload uses
        # this same polite path, see _autoload_pinned). ``immediate`` skips the
        # first poll interval for that first attempt.
        waiting = {ModelStatus.UNLOADED, ModelStatus.CONFIGURED}
        skip_sleep = immediate
        while not self._stopped and model_id in self._states:
            state = self._states.get(model_id)
            if not state or state.load_policy != LoadPolicy.PIN:
                return
            if state.status not in waiting or self._pin_held_by_derived(model_id):
                return
            # A caller (e.g. ModelManager.ensure_vram_free, on behalf of a
            # service like Hunyuan/TRELLIS.2) may have asked to hold off
            # auto-reload for a while — respect the hold and keep waiting.
            suppressed_until = state.reload_suppressed_until
            if suppressed_until is not None and datetime.now(UTC) < suppressed_until:
                await asyncio.sleep(max(1, int(settings.pin_reload_poll_interval_s)))
                continue
            if not skip_sleep:
                await asyncio.sleep(max(1, int(settings.pin_reload_poll_interval_s)))
            skip_sleep = False
            state = self._states.get(model_id)
            if not state or state.load_policy != LoadPolicy.PIN or state.status not in waiting:
                return
            if state.reload_suppressed_until and datetime.now(UTC) < state.reload_suppressed_until:
                continue
            try:
                backend = await self._worker_pool.get_backend(state.backend_type)
                vram_needed = await backend.get_vram_estimate_mb(
                    state.backend_model_id, extra_config=state.extra_config
                )
                gpu_indices = await self._gpu_scheduler.find_gpu_for_model(
                    vram_needed, state.preferred_gpu
                )
                if gpu_indices:
                    # allow_pressure_eviction=False: this pre-check can be
                    # stale (a competing load's VRAM lock is only registered
                    # once it finishes — see _load_model's lock_vram call —
                    # so a model that's mid-load or has just become
                    # resident can look like free space here). Only reclaim
                    # the GPU if _load_model's own fresh check still finds
                    # it genuinely free; never force room by evicting a
                    # neighbour that beat us to it. A real client request
                    # for this model uses the default (evicting) path and
                    # can still take the GPU back at any time.
                    target = await self._pin_load_target(model_id)
                    await self._load_model(target, allow_pressure_eviction=False)
                    break
            except Exception:
                continue

    async def check_preferred_gpu_replacements(self) -> None:
        """Move a model back to its preferred GPU once that GPU can hold it.

        ``find_gpu_for_model`` decides placement from whatever is free at that
        instant, which is right, but nothing revisited the decision afterwards:
        a model whose preferred GPU was briefly full landed elsewhere and
        stayed. Observed 2026-11-06 — whisper (``preferred_gpu=0``, PIN) ran
        17 minutes on GPU 1 while GPU 0 was empty.

        Every condition here exists to make the move free of collateral,
        because a move is an unload plus a cold start:

        * the model is idle and no other load is running — never compete with
          real traffic for the GPU;
        * the preferred GPU already fits it **without evicting anything**, so
          this cannot start an eviction cascade (which is exactly what the
          pressure heuristic in the scheduler is there to avoid);
        * it is a single-GPU placement — a tensor-split model has no single
          "preferred" GPU to return to;
        * a forced runtime preset wins, since that placement was chosen
          explicitly and is already honoured;
        * minimum residency plus a per-model cooldown, so two GPUs taking
          turns at being free cannot make a model ping-pong.
        """
        if not settings.preferred_gpu_replacement_enabled or self._gpu_manager is None:
            return
        # A load queued on the gate is not in _load_in_progress yet.
        if self._load_in_progress or self._load_gate_busy():
            return

        now = time.time()
        min_residency = max(0, int(settings.preferred_gpu_replacement_min_residency_s))
        cooldown = max(0, int(settings.preferred_gpu_replacement_cooldown_s))

        for model_id, state in list(self._states.items()):
            if state.status != ModelStatus.LOADED or state.preferred_gpu is None:
                continue
            if len(state.current_gpu or []) != 1 or state.current_gpu[0] == state.preferred_gpu:
                continue
            if self.is_busy(model_id) or self.inflight_count(model_id) > 0:
                continue
            runtime = (
                state.extra_config.get("_runtime") if isinstance(state.extra_config, dict) else None
            )
            if isinstance(runtime, dict) and runtime.get("gpu_indices"):
                continue  # forced by a runtime preset; that placement is deliberate
            if now - self._preferred_gpu_move_at.get(model_id, 0.0) < cooldown:
                continue
            loaded_at = state.loaded_at
            if (
                loaded_at is not None
                and (datetime.now(UTC) - loaded_at).total_seconds() < min_residency
            ):
                continue

            target = int(state.preferred_gpu)
            if self._gpu_manager.has_service_lock(target):
                continue
            needed = max(0, int(state.vram_estimate_mb or state.vram_used_mb or 0))
            if needed <= 0:
                continue
            try:
                free = await self._gpu_manager.get_free_vram(target)
            except Exception:  # noqa: BLE001 -- best effort, never break the loop
                continue
            if free < needed:
                continue

            logger.info(
                "preferred_gpu_replacement",
                model_id=model_id,
                from_gpu=state.current_gpu[0],
                to_gpu=target,
                needed_mb=needed,
                free_mb=free,
            )
            self._preferred_gpu_move_at[model_id] = now
            try:
                await self.unload(model_id, reason="preferred_gpu_replacement")
                await self.load(model_id, force_gpu=target)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "preferred_gpu_replacement_failed", model_id=model_id, error=str(exc)
                )
            # One move per pass: the next tick re-reads real free VRAM instead
            # of acting on figures this move just invalidated.
            return

    async def check_idle_evictions(self) -> None:
        global_timeout = int(settings.idle_timeout_seconds)
        now = datetime.now(UTC)
        for model_id, state in list(self._states.items()):
            if state.status != ModelStatus.LOADED:
                continue
            live = state.live_context
            if (
                live is not None
                and live.get("initial_ctx")
                and int(live.get("n_ctx") or 0) > int(live["initial_ctx"])
                and model_id not in self._regrow_pending
                and not self.is_busy(model_id)
            ):
                # Grew above its starting context for a large request: once idle
                # long enough, give the reserve back.
                anchor = state.last_request_at or state.loaded_at or now
                idle_s = (now - anchor).total_seconds()
                if idle_s >= int(settings.llama_cpp_return_to_initial_seconds):
                    self._regrow_pending.add(model_id)
                    self._create_background_task(
                        self._return_to_initial(model_id),
                        task_name=f"live-context-return:{model_id}",
                        model_id=model_id,
                    )
            elif (
                live is not None
                and settings.llama_cpp_regrow_when_idle
                and model_id not in self._regrow_pending
                and not self.is_busy(model_id)
                and not (
                    live.get("initial_ctx")
                    and int(live.get("n_ctx") or 0) >= int(live["initial_ctx"])
                )
            ):
                self._regrow_pending.add(model_id)
                self._create_background_task(
                    self._regrow_if_room(model_id),
                    task_name=f"live-context-regrow:{model_id}",
                    model_id=model_id,
                )
            runtime = (
                state.extra_config.get("_runtime") if isinstance(state.extra_config, dict) else None
            )
            if isinstance(runtime, dict):
                effective = int(runtime.get("effective_context") or 0)
                default_context = int(runtime.get("default_context") or effective)
                restore_default = bool(runtime.get("restore_default_when_idle", True))
                if effective > default_context and restore_default and not self.is_busy(model_id):
                    loaded_at = state.loaded_at or now
                    residence_s = (now - loaded_at).total_seconds()
                    last_large = self._parse_datetime(runtime.get("last_large_request_at"))
                    demand_anchor = last_large or loaded_at
                    grace_s = max(0, int(runtime.get("downgrade_grace_seconds", 600)))
                    min_residence_s = max(0, int(runtime.get("minimum_residency_seconds", 120)))
                    if (
                        residence_s >= min_residence_s
                        and (now - demand_anchor).total_seconds() >= grace_s
                        and not runtime.get("downgrade_scheduled")
                    ):
                        runtime["downgrade_scheduled"] = True
                        logger.info(
                            "runtime_context_downgrade",
                            model_id=model_id,
                            effective_context=effective,
                            default_context=default_context,
                        )
                        self._create_background_task(
                            self._downgrade_runtime_variant(model_id),
                            task_name=f"runtime-downgrade:{model_id}",
                            model_id=model_id,
                        )
                        continue
            if state.load_policy != LoadPolicy.ON_DEMAND:
                continue
            if self.is_busy(model_id):
                continue
            # Sprint 17.4 — per-model ``keep_alive_seconds`` override on top
            # of the global ``idle_timeout_seconds``. Stored under
            # ``extra_config["llama_cpp"]["keep_alive_seconds"]`` (Tier 4
            # field). ``0`` or negative disables eviction for the model;
            # ``None`` falls back to the global default.
            timeout_s = self._resolve_keep_alive_seconds(state, global_timeout)
            if timeout_s <= 0:
                continue
            # Idle clock starts at whichever is more recent: the last request
            # served, or the moment the model was (re)loaded. Without the
            # loaded_at floor a stale ``last_request_at`` persisted in Redis
            # makes the watchdog evict a freshly-reloaded model on the first
            # tick.
            anchor = state.last_request_at
            if state.loaded_at is not None and (anchor is None or state.loaded_at > anchor):
                anchor = state.loaded_at
            if anchor is None:
                continue
            idle_s = (now - anchor).total_seconds()
            if idle_s > timeout_s:
                if self._load_gate_busy():
                    # Don't free memory under a load that is measuring it; the
                    # model stays idle and goes on the next tick.
                    continue
                logger.info("idle_eviction", model_id=model_id, idle_s=int(idle_s))
                self._create_background_task(
                    self.unload(model_id, reason="idle"),
                    task_name=f"idle-unload:{model_id}",
                    model_id=model_id,
                )

    async def _extract_llama_cpp_fingerprint(
        self, model_id: str, extra_config: dict
    ) -> tuple[int | None, int | None, int | None]:
        """Extract ``(vocab_size, bos_id, eos_id)`` from the GGUF for a llama.cpp model.

        Best-effort: any error (backend unavailable, file missing, malformed
        GGUF) returns ``(None, None, None)`` without raising. The values are
        used to populate the ``model_configs`` row at registration time so the
        ``GET /ocabra/models/{id}/speculative-candidates`` endpoint can match
        compatible draft models without requiring the user to load anything.
        """
        from ocabra.registry.local_scanner import parse_gguf_tokenizer_fingerprint

        try:
            backend = await self._worker_pool.get_backend("llama_cpp")
        except Exception:
            return (None, None, None)
        resolver = getattr(backend, "_resolve_model_file", None)
        if not callable(resolver):
            return (None, None, None)
        try:
            path = await asyncio.to_thread(resolver, model_id, extra_config)
        except Exception:
            return (None, None, None)
        try:
            return await asyncio.to_thread(parse_gguf_tokenizer_fingerprint, path)
        except Exception:
            return (None, None, None)

    async def refresh_tokenizer_fingerprints(self) -> dict[str, int]:
        """Backfill ``vocab_size``/``bos_id``/``eos_id`` for existing llama.cpp models.

        Iterates over registered ``llama_cpp`` model_configs, parses the GGUF
        header and writes the fingerprint columns. Returns a summary
        ``{updated: int, skipped: int, missing: int}``.
        """
        updated = 0
        skipped = 0
        missing = 0
        async with database.AsyncSessionLocal() as session:
            from sqlalchemy import select, update

            rows = (
                (
                    await session.execute(
                        select(ModelConfig).where(ModelConfig.backend_type.in_(LLAMA_CPP_FAMILY))
                    )
                )
                .scalars()
                .all()
            )
            for row in rows:
                vocab, bos, eos = await self._extract_llama_cpp_fingerprint(
                    row.model_id, row.extra_config or {}
                )
                if vocab is None and bos is None and eos is None:
                    missing += 1
                    continue
                if row.vocab_size == vocab and row.bos_id == bos and row.eos_id == eos:
                    skipped += 1
                    continue
                await session.execute(
                    update(ModelConfig)
                    .where(ModelConfig.model_id == row.model_id)
                    .values(vocab_size=vocab, bos_id=bos, eos_id=eos)
                )
                updated += 1
            await session.commit()
        return {"updated": updated, "skipped": skipped, "missing": missing}

    @staticmethod
    def _resolve_keep_alive_seconds(state: "ModelState", global_default: int) -> int:
        """Return the effective idle timeout for a model.

        Looks for ``keep_alive_seconds`` under ``extra_config[backend_type]``
        first and falls back to ``extra_config["keep_alive_seconds"]`` and
        finally to ``global_default``.
        """
        extra = state.extra_config if isinstance(state.extra_config, dict) else {}
        # llamacpp_mks reads its options from the shared ``llama_cpp`` section
        # (config_section_for); looking only under the backend name made the
        # per-model override invisible for every mks model.
        sections = [state.backend_type, model_artifacts.config_section_for(state.backend_type)]
        for name in dict.fromkeys(sections):
            section = extra.get(name)
            if isinstance(section, dict):
                value = section.get("keep_alive_seconds")
                if isinstance(value, int) and not isinstance(value, bool):
                    return value
        value = extra.get("keep_alive_seconds")
        if isinstance(value, int):
            return value
        return int(global_default)

    def default_backend_of(self, model_key: str | None) -> str | None:
        """Backend that serves ``model_key``'s public name (None if unknown)."""
        return self._default_backends.get(model_key) if model_key else None

    def note_default_backend(self, model_key: str, backend: str) -> None:
        self._default_backends[model_key] = backend

    def is_default_deployment(self, state: "ModelState") -> bool:
        """True for the deployment that serves its model's public name.

        States without a model (in-memory Ollama inventory, derived workers)
        count as default so legacy resolution keeps treating them as before.
        """
        default = self.default_backend_of(state.model_key)
        return default is None or default == state.backend_type

    async def get_state(self, model_id: str) -> "ModelState | None":
        return self._states.get(model_id)

    async def list_states(self, *, include_derived: bool = False) -> list["ModelState"]:
        """Return the registered ModelState list.

        Derived workers (created by ``_ensure_worker_loaded`` for profiles
        with non-empty ``load_overrides``) would surface in the model list as
        phantom ``(override)`` entries. Se reconocen por su id
        ``<canonico>::<hash>`` — ``_canonical_runtime_model_id`` lo resuelve
        sin confundirse con los ids GGUF ``repo::fichero``, que llevan ``::``
        y no son derivados.

        Callers that render the user-facing model catalog pass the default
        ``include_derived=False``; the scheduler / eviction watchdog / stats
        code paths that need the full picture pass ``True``.
        """
        if include_derived:
            return list(self._states.values())
        return [
            state
            for state in self._states.values()
            # Tener fila en ``model_configs`` implica ser canonico.
            if state.model_id in self._persisted_model_ids
            # Y un estado sin fila tampoco es derivado si su id ya es el
            # canonico. El filtro usaba solo ``_persisted_model_ids``, que
            # significa "esta en la base de datos", no "no es derivado": por
            # eso los modelos que ``sync_ollama_models`` descubre instalados en
            # Ollama pero sin registrar en oCabra se caian del listado. El
            # endpoint GET /ocabra/models sincroniza el inventario y acto
            # seguido llamaba a list_states(), que descartaba justo lo que la
            # sincronizacion acababa de anadir.
            or self._canonical_runtime_model_id(state.model_id) == state.model_id
        ]

    async def sync_ollama_models(self, model_ids: list[str]) -> int:
        """Ensure native Ollama models are present in the internal inventory."""
        added = 0
        seen: set[str] = set()
        for backend_model_id in model_ids:
            normalized = backend_model_id.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            model_id = build_model_ref("ollama", normalized)
            if model_id in self._states:
                continue

            self._states[model_id] = ModelState(
                model_id=model_id,
                backend_model_id=normalized,
                backend_type="ollama",
                display_name=normalized,
                load_policy=LoadPolicy.ON_DEMAND,
            )
            self._load_locks[model_id] = asyncio.Lock()
            added += 1
        return added

    async def discover_ollama_resident_models(self) -> list[dict[str, Any]]:
        """Thin public wrapper around the Ollama backend's
        ``discover_resident_models()`` (queries every configured pool's own
        ``/api/ps``, not just the default ``OLLAMA_BASE_URL``) — exposed here
        so callers outside this module (the periodic inventory loop in
        ``main.py``) don't need to reach into ``self._worker_pool`` directly.
        Returns ``[]`` if the Ollama backend isn't registered.
        """
        try:
            backend = await self._worker_pool.get_backend("ollama")
        except KeyError:
            return []
        discover = getattr(backend, "discover_resident_models", None)
        if not callable(discover):
            return []
        try:
            return await discover()
        except Exception as exc:  # noqa: BLE001 — never break the caller's loop
            logger.warning("ollama_resident_discovery_failed", error=str(exc))
            return []

    async def sync_ollama_inventory(
        self,
        installed_model_ids: list[str],
        loaded_model_ids: list[str] | None = None,
        loaded_vram_mb: dict[str, int] | None = None,
        loaded_pool_url: dict[str, str] | None = None,
        loaded_pool_gpus: dict[str, list[int]] | None = None,
    ) -> int:
        added = await self.sync_ollama_models(installed_model_ids)
        installed_set = {model_id.strip() for model_id in installed_model_ids if model_id.strip()}
        loaded_set = {model_id.strip() for model_id in (loaded_model_ids or []) if model_id.strip()}
        loaded_vram_map = {
            k.strip(): int(v) for k, v in (loaded_vram_mb or {}).items() if k and str(k).strip()
        }
        loaded_pool_url_map = {
            k.strip(): v for k, v in (loaded_pool_url or {}).items() if k and str(k).strip() and v
        }
        loaded_pool_gpu_map = {
            k.strip(): [int(index) for index in indices]
            for k, indices in (loaded_pool_gpus or {}).items()
            if k and str(k).strip() and indices
        }
        parsed = urlparse(settings.ollama_base_url)
        ollama_port = int(parsed.port or 11434)
        changed: list[str] = []
        try:
            ollama_backend = await self._worker_pool.get_backend("ollama")
        except Exception:
            ollama_backend = None

        # Recover which GPU(s) each loaded Ollama model actually sits on, so the
        # per-GPU eviction logic can treat them as candidates (they used to be
        # ``current_gpu=[]`` and thus never evictable cross-backend).
        gpu_map = await self._infer_ollama_gpu_map(loaded_vram_map)

        for model_id, state in self._states.items():
            if state.backend_type != "ollama":
                continue
            backend_model_id = state.backend_model_id
            if backend_model_id not in installed_set:
                continue
            if ollama_backend is not None:
                state.capabilities = await ollama_backend.get_capabilities(backend_model_id)

            if backend_model_id in loaded_set:
                loaded_vram = max(0, int(loaded_vram_map.get(backend_model_id, 0)))
                # Pool configuration is authoritative and avoids depending on
                # a best-effort PID/NVML match.  The latter remains useful for
                # legacy callers that only provide names and VRAM sizes.
                inferred_gpus = loaded_pool_gpu_map.get(
                    backend_model_id, gpu_map.get(backend_model_id, [])
                )
                # Which pool actually holds this model — see the 2026-10-30
                # comment in main.py's _ollama_inventory_loop for why this
                # matters: without it, ModelManager.unload() (which only
                # trusts state.worker_info.endpoint_url) falls back to the
                # default pool and silently fails to unload a model resident
                # on a non-default one (e.g. ollama-3060).
                endpoint_url = loaded_pool_url_map.get(backend_model_id) or None
                if endpoint_url and ollama_backend is not None:
                    note_resident = getattr(ollama_backend, "note_resident_endpoint", None)
                    if callable(note_resident):
                        note_resident(backend_model_id, endpoint_url)
                if state.status != ModelStatus.LOADED:
                    state.status = ModelStatus.LOADED
                    state.loaded_at = state.loaded_at or datetime.now(UTC)
                    # Refresh last_request_at so the idle eviction watchdog
                    # does not immediately desalojate this model again. Without
                    # this, a model the watchdog just unloaded but Ollama is
                    # still holding in its keep_alive cache flips back to
                    # LOADED with a stale last_request_at and gets re-evicted
                    # every tick — a tight loop visible as repeated
                    # ``idle_eviction`` log lines for the same model.
                    state.last_request_at = datetime.now(UTC)
                    state.error_message = None
                    state.current_gpu = inferred_gpus
                    state.vram_used_mb = loaded_vram
                    state.worker_info = WorkerInfo(
                        backend_type="ollama",
                        model_id=backend_model_id,
                        gpu_indices=inferred_gpus,
                        port=ollama_port,
                        pid=0,
                        vram_used_mb=loaded_vram,
                        endpoint_url=endpoint_url,
                    )
                    self._worker_pool.set_worker(model_id, state.worker_info)
                    changed.append(model_id)
                else:
                    state.vram_used_mb = loaded_vram
                    # Keep placement fresh (Ollama can re-place on reload); only
                    # overwrite when we have a confident inference, so a transient
                    # NVML read miss doesn't wipe a known placement.
                    if inferred_gpus:
                        state.current_gpu = inferred_gpus
                    if state.worker_info is not None:
                        state.worker_info.vram_used_mb = loaded_vram
                        if inferred_gpus:
                            state.worker_info.gpu_indices = inferred_gpus
                        if endpoint_url:
                            state.worker_info.endpoint_url = endpoint_url
                continue

            if state.status in {ModelStatus.LOADED, ModelStatus.LOADING, ModelStatus.UNLOADING}:
                # Don't race ``_load_model``:
                #   1. LOADING is a mid-flight load — respect it and let the
                #      load path drive the transition (LOADED or ERROR).
                #   2. LOADED with a very recent ``loaded_at`` may just be
                #      waiting on Ollama's ``/api/ps`` visibility to catch up
                #      (runner readiness latency is several seconds after
                #      ``/api/generate`` accepts the load); demoting now
                #      surfaces as ``is not available (status: unloaded)`` at
                #      the very next client request.
                if state.status == ModelStatus.LOADING:
                    continue
                if state.status == ModelStatus.LOADED and state.loaded_at is not None:
                    grace_s = max(
                        0,
                        int(settings.ollama_inventory_loaded_grace_s),
                    )
                    age_s = (datetime.now(UTC) - state.loaded_at).total_seconds()
                    if age_s < grace_s:
                        continue
                state.status = ModelStatus.UNLOADED
                state.live_context = None
                self._live_context_unsupported.discard(state.model_id)
                state.current_gpu = []
                state.vram_used_mb = 0
                state.vram_estimate_mb = 0
                state.ram_used_mb = 0
                self._forget_worker_pid(state)
                state.worker_info = None
                state.loaded_at = None
                state.error_message = None
                self._worker_pool.remove_worker(model_id)
                changed.append(model_id)

        for model_id in changed:
            await self._publish_event(model_id, "status_changed")
            state = self._states.get(model_id)
            if not state:
                continue
            if state.status == ModelStatus.LOADED:
                self._notify_event_listeners("load", state)
            elif state.status == ModelStatus.UNLOADED:
                self._notify_event_listeners("unload", state)

        return added

    async def add_model(
        self,
        model_id: str,
        backend_type: str,
        display_name: str | None = None,
        load_policy: str = "on_demand",
        pin_permanent: bool = False,
        preferred_gpu: int | None = None,
        extra_config: dict | None = None,
        *,
        persist: bool = True,
        backend_model_id_override: str | None = None,
        model_key: str | None = None,
        artifact: dict | None = None,
    ) -> "ModelState":
        """Register a model with ModelManager.

        A persisted model is a *deployment* (``<backend>/<model_key>``) of a
        logical model; the ``models`` row is created on the fly when the key
        is new, with this backend as its default. ``model_key`` defaults to
        the id without the backend prefix. Without an explicit ``artifact``,
        one is derived from the legacy ``model_path``-style keys in
        ``extra_config`` (which are then not persisted: the artifact owns them).

        ``persist=True`` (default) writes a row to ``model_configs`` and
        marks the model as user-visible in ``/v1/models``. ``persist=False``
        keeps the state in memory only — used for derived workers created
        by ``_ensure_worker_loaded`` when a profile carries non-empty
        ``load_overrides``: the base ``model_config`` already covers the
        weights on disk, and the override tag lives on the profile, so a
        second DB row would just clutter the model list and the estimator.
        """
        normalized_model_id, backend_model_id = normalize_model_ref(backend_type, model_id)
        if isinstance(extra_config, dict) and persist:
            extra_config = normalize_case(extra_config, prefer="camel")[0]
        if backend_model_id_override:
            backend_model_id = str(backend_model_id_override)
        normalized_backend = str(backend_type or "").strip().lower()

        adopt: ModelState | None = None
        if normalized_model_id in self._states:
            if not persist or normalized_model_id in self._persisted_model_ids:
                return self._states[normalized_model_id]
            # In memory only (an Ollama tag seen by the inventory sync, ...):
            # registering it must persist it. Returning the memory-only state
            # answered 200 and wrote nothing, so the model had no logical
            # model nor public profile, and a deployment added on its backend
            # vanished (inkling-2-mini on ollama, 2026-11-21).
            adopt = self._states[normalized_model_id]

        # Derived workers (``<id>::<hash>``, per-profile load overrides) inherit
        # the base deployment's model and artifact so loads re-resolve paths.
        derived_base = (
            self._states.get(strip_worker_suffix(normalized_model_id))
            if is_derived_worker_key(normalized_model_id)
            else None
        )
        if model_key is None:
            if derived_base is not None:
                model_key = derived_base.model_key
            elif persist:
                model_key = normalized_model_id.split("/", 1)[1]
        if artifact is None:
            if derived_base is not None:
                artifact = derived_base.artifact
            elif persist:
                artifact = model_artifacts.artifact_from_legacy_extra(
                    normalized_backend, backend_model_id, extra_config
                )
        persisted_extra = (
            model_artifacts.strip_derived(normalized_backend, extra_config)
            if persist and artifact
            else extra_config
        )
        if not backend_model_id_override:
            backend_model_id = model_artifacts.backend_ref(artifact, backend_model_id)

        # Sprint 17.4 — extract GGUF tokenizer fingerprint at registration time
        # so /speculative-candidates can match draft↔target models without
        # waiting for the first load. Best-effort: failures yield (None,None,None).
        vocab_size = bos_id = eos_id = None
        if is_llama_cpp_family(normalized_backend):
            vocab_size, bos_id, eos_id = await self._extract_llama_cpp_fingerprint(
                normalized_model_id, extra_config or {}
            )

        if persist:
            from sqlalchemy.dialects.postgresql import insert as pg_insert

            async with database.AsyncSessionLocal() as session:
                await session.execute(
                    pg_insert(LogicalModel)
                    .values(
                        model_key=model_key,
                        display_name=display_name or backend_model_id,
                        default_backend=normalized_backend,
                    )
                    .on_conflict_do_nothing(index_elements=["model_key"])
                )
                self._default_backends.setdefault(
                    model_key,
                    await session.scalar(
                        sa.select(LogicalModel.default_backend).where(
                            LogicalModel.model_key == model_key
                        )
                    )
                    or normalized_backend,
                )
                cfg = ModelConfig(
                    model_id=normalized_model_id,
                    model_key=model_key,
                    artifact=artifact,
                    display_name=display_name or backend_model_id,
                    backend_type=normalized_backend,
                    load_policy=load_policy,
                    pin_permanent=pin_permanent,
                    preferred_gpu=preferred_gpu,
                    extra_config=persisted_extra,
                    vocab_size=vocab_size,
                    bos_id=bos_id,
                    eos_id=eos_id,
                    # REF-20: keep the promoted columns in sync with extra_config.
                    **promoted_columns_from_extra_config(persisted_extra, normalized_backend),
                )
                session.add(cfg)
                await session.commit()

        state = ModelState(
            model_id=normalized_model_id,
            backend_model_id=backend_model_id,
            model_key=model_key,
            artifact=artifact,
            display_name=display_name or backend_model_id,
            backend_type=normalized_backend,
            load_policy=LoadPolicy(load_policy),
            pin_permanent=pin_permanent,
            preferred_gpu=preferred_gpu,
            extra_config=(
                self._derived_extra_config(normalized_backend, artifact, persisted_extra)
                if persist
                else extra_config or {}
            ),
        )
        # The membership check at the top of this method is not enough to
        # make registration race-safe: it runs before the awaits above
        # (fingerprint extraction, DB persist), so two concurrent calls for
        # the same derived worker key (e.g. two requests racing to create
        # ``llama_cpp/qwen3.8-27b::<hash>``) can both pass it and both reach
        # here. Without a re-check, the second writer clobbers the first
        # one's ModelState *and* its asyncio.Lock — a load already running
        # on the first object keeps mutating it, but ``get_state`` (and the
        # next ``_load_model`` call, which gets a brand new unlocked Lock)
        # can no longer see it, so the real worker loads successfully onto
        # an orphaned state object while everything else believes the model
        # was never loaded. Reproduced live 2026-10-26: qwen3.8:27b's own
        # VRAM lock ended up blocking its own future admissions forever.
        # setdefault makes the actual insert atomic: whoever loses adopts
        # the winner's objects instead of overwriting them.
        existing = self._states.setdefault(normalized_model_id, state)
        if existing is not state:
            if existing is adopt and persist:
                # Keep the live object (its status, worker and lock) and give
                # it what the registration persisted.
                for name in (
                    "backend_model_id",
                    "model_key",
                    "artifact",
                    "display_name",
                    "load_policy",
                    "pin_permanent",
                    "preferred_gpu",
                    "extra_config",
                ):
                    setattr(existing, name, getattr(state, name))
                self._persisted_model_ids.add(normalized_model_id)
                self._notify_event_listeners("register", existing)
            return existing
        self._load_locks.setdefault(normalized_model_id, asyncio.Lock())
        if persist:
            self._persisted_model_ids.add(normalized_model_id)
        self._notify_event_listeners("register", state)
        return state

    async def set_registry_metadata(self, model_id: str, metadata: dict) -> bool:
        """Merge ``metadata`` under ``extra_config['registry_metadata']``.

        Returns True if the model was found and updated.
        """
        state = self._states.get(model_id)
        if not state:
            return False
        if state.model_key and model_id in self._persisted_model_ids:
            # Upstream metadata belongs to the logical model, not to one of
            # its deployments; extra_config only mirrors it in memory.
            async with database.AsyncSessionLocal() as session:
                await session.execute(
                    sa.update(LogicalModel)
                    .where(LogicalModel.model_key == state.model_key)
                    .values(registry_metadata=metadata)
                )
                await session.commit()
            for other in self._states.values():
                if other.model_key == state.model_key:
                    other.extra_config = {
                        **(other.extra_config or {}),
                        "registry_metadata": metadata,
                    }
        else:
            existing = state.extra_config if isinstance(state.extra_config, dict) else {}
            await self.update_config(
                model_id, {"extra_config": {**existing, "registry_metadata": metadata}}
            )
        await self._publish_event(model_id, "metadata_updated")
        return True

    async def update_config(self, model_id: str, patch: dict) -> "ModelState":
        state = self._states.get(model_id)
        if not state:
            raise KeyError(f"Model '{model_id}' not found")

        allowed_fields = {
            "display_name",
            "load_policy",
            "pin_permanent",
            "preferred_gpu",
            "extra_config",
        }
        unsupported_fields = sorted(set(patch) - allowed_fields)
        if unsupported_fields:
            raise ValueError("Unsupported model config fields: " + ", ".join(unsupported_fields))
        if isinstance(patch.get("extra_config"), dict):
            # One spelling per key (snake_case). In an incoming edit the
            # camelCase twin is what the UI form just wrote, so it wins.
            patch = {
                **patch,
                "extra_config": normalize_case(patch["extra_config"], prefer="camel")[0],
            }

        # The extra_config patch, computed once and merged the same way into
        # the database row and into memory. They used to differ: the row got
        # the patch stripped of derived paths and registry_metadata, memory the
        # raw one, so a UI round-trip wrote stale registry_metadata (or a
        # path) into memory that the database never had, and the two only
        # agreed again after a restart.
        raw_extra: dict | None = None
        extra_patch: dict | None = None
        if "extra_config" in patch:
            raw_extra = patch["extra_config"] or {}
            extra_patch = raw_extra
            if state.artifact:
                # The UI round-trips what GET returned, derived paths and
                # registry metadata included; those are owned by the artifact /
                # the model row, never by extra_config.
                extra_patch = model_artifacts.strip_derived(state.backend_type, raw_extra) or {}
                extra_patch = {k: v for k, v in extra_patch.items() if k != "registry_metadata"}

        if model_id in self._persisted_model_ids:
            async with database.AsyncSessionLocal() as session:
                result = await session.execute(
                    sa.select(ModelConfig).where(ModelConfig.model_id == model_id)
                )
                cfg = result.scalar_one_or_none()
                if cfg:
                    for key, val in patch.items():
                        if key == "load_policy":
                            setattr(cfg, key, LoadPolicy(val).value)
                        elif key == "preferred_gpu":
                            setattr(cfg, key, int(val) if val is not None else None)
                        elif key == "pin_permanent":
                            setattr(cfg, key, bool(val))
                        elif key == "extra_config":
                            existing_extra = (
                                cfg.extra_config if isinstance(cfg.extra_config, dict) else {}
                            )
                            if cfg.artifact:
                                new_artifact = model_artifacts.apply_path_edits(
                                    state.backend_type, cfg.artifact, raw_extra, state.extra_config
                                )
                                if new_artifact != cfg.artifact:
                                    cfg.artifact = new_artifact
                                    state.artifact = new_artifact
                            setattr(cfg, key, _deep_merge_dicts(existing_extra, extra_patch or {}))
                        else:
                            setattr(cfg, key, val)
                    if "extra_config" in patch:
                        # REF-20: resync the promoted columns from the merged
                        # extra_config. Read-only on extra_config (the deep-merge
                        # above already ran), so the PATCH data-loss fix stands.
                        for col, value in promoted_columns_from_extra_config(
                            cfg.extra_config, state.backend_type
                        ).items():
                            setattr(cfg, col, value)
                    await session.commit()

        for key, val in patch.items():
            if key == "load_policy":
                setattr(state, key, LoadPolicy(val))
            elif key == "preferred_gpu":
                setattr(state, key, int(val) if val is not None else None)
            elif key == "pin_permanent":
                setattr(state, key, bool(val))
            elif key == "extra_config":
                existing_extra = state.extra_config if isinstance(state.extra_config, dict) else {}
                merged = _deep_merge_dicts(existing_extra, extra_patch or {})
                if state.artifact:
                    # paths always come from the (possibly just edited) artifact
                    merged = model_artifacts.materialize(
                        state.backend_type, state.artifact, merged, model_artifacts.ollama_root()
                    )
                setattr(state, key, merged)
            else:
                setattr(state, key, val)

        return state

    async def delete_model(self, model_id: str) -> None:
        if model_id in self._states and self._states[model_id].status == ModelStatus.LOADED:
            await self.unload(model_id)

        model_key = self._states[model_id].model_key if model_id in self._states else None
        async with database.AsyncSessionLocal() as session:
            await session.execute(sa.delete(ModelConfig).where(ModelConfig.model_id == model_id))
            if model_key:
                remaining = await session.scalar(
                    sa.select(sa.func.count())
                    .select_from(ModelConfig)
                    .where(ModelConfig.model_key == model_key)
                )
                if not remaining:
                    await session.execute(
                        sa.delete(LogicalModel).where(LogicalModel.model_key == model_key)
                    )
            await session.commit()

        self._states.pop(model_id, None)
        self._load_locks.pop(model_id, None)
        self._persisted_model_ids.discard(model_id)
        # El estado en Redis no se borraba nunca y esas claves no caducan, asi
        # que cada modelo eliminado o renombrado dejaba una huerfana para
        # siempre: el 2026-11-07 habia 94 de 154 claves sin modelo detras, casi
        # todas del renombrado de backend llama_cpp -> llamacpp_mks. Se borran
        # tambien las de los workers derivados (``<id>::<hash>``).
        with suppress(Exception):
            await delete_keys_with_prefix(f"model:state:{model_id}")


# ── Capability display resolution ──────────────────────────────────────────
# Models only report their *real* capabilities once loaded. For cold models we
# fall back to (in order): the last-loaded capabilities still held in memory or
# rehydrated from Redis ("cached"), then a heuristic derived from backend type /
# model name ("declared"). Lets ``/v1/models`` expose useful capability/context
# info without forcing a load. See resolve_display_capabilities().


#: GGUF path -> tool/reasoning support from its chat template, filled in the
#: background at startup (``ModelManager.warm_template_capabilities``) so the
#: model list never reads a 20 GB file on the request path.
_TEMPLATE_CAPS_BY_FILE: dict[str, dict[str, bool]] = {}


def _template_path(state: "ModelState") -> str | None:
    if not is_llama_cpp_family(state.backend_type or ""):
        return None
    section = (
        (state.extra_config or {}).get("llama_cpp")
        if isinstance(state.extra_config, dict)
        else None
    )
    path = section.get("model_path") if isinstance(section, dict) else None
    return str(path) if path else None


def _template_caps_for(state: "ModelState") -> dict[str, bool] | None:
    path = _template_path(state)
    return _TEMPLATE_CAPS_BY_FILE.get(path) if path else None


async def ensure_template_caps(state: "ModelState") -> dict[str, bool] | None:
    """The template capabilities of a llama.cpp model, reading its GGUF once
    (in a thread) when they are not cached yet."""
    from pathlib import Path

    from ocabra.registry.local_scanner import gguf_template_capabilities

    path = _template_path(state)
    if not path:
        return None
    if path in _TEMPLATE_CAPS_BY_FILE:
        return _TEMPLATE_CAPS_BY_FILE[path]
    try:
        caps = await asyncio.to_thread(gguf_template_capabilities, Path(path))
    except Exception as exc:  # noqa: BLE001 - display hint only
        logger.info("template_caps_read_failed", path=path, error=str(exc))
        caps = None
    if caps:
        _TEMPLATE_CAPS_BY_FILE[path] = caps
    return caps


def resolve_display_capabilities(state: "ModelState") -> tuple[dict, str]:
    """Return ``(capabilities_dict, source)`` for display purposes.

    ``source`` is one of ``"live"`` (model loaded — authoritative),
    ``"cached"`` (last-known capabilities from a previous load) or
    ``"declared"`` (heuristic for a model never loaded this deployment).
    """
    if state.status == ModelStatus.LOADED:
        caps, source = state.capabilities.to_dict(), "live"
    elif capabilities_populated(state.capabilities):
        caps, source = state.capabilities.to_dict(), "cached"
    else:
        caps, source = declared_capabilities(state).to_dict(), "declared"
    if source != "live":
        # A cold llama.cpp model: its own chat template beats both the name
        # heuristic and a cache from an older load. flint:40b showed tools and
        # reasoning off (no hint in its name) although its template has
        # <tool_call> and <think>; once loaded the worker reported them on.
        template_caps = _template_caps_for(state)
        if template_caps and caps.get("chat"):
            caps = {**caps, **template_caps}
    # A total context window is not an independent generation cap. The public
    # profile-aware API adds runtime_policy.max_output_tokens when configured;
    # profile-unaware callers keep zero to mean "unknown".
    return caps, source
