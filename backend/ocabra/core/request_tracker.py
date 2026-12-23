"""Peticiones en vuelo de ModelManager (deuda-codigo#2, paso 2).

El camino de cada petición: admisión con tope (``try_begin_request``), fin
(``end_request``), ``rebind_request`` al worker derivado, reclamos de
expulsión (``claim_for_eviction``) y sus esperas, gracia de recién cargado,
mantenimiento, instantáneas para el panel y el vigilante de peticiones
colgadas. Trasladado literalmente desde ``core/model_manager.py``: la fachada
conserva la API pública (delegando aquí) y ``mm._in_flight``,
``mm._in_flight_lock``… son alias de los atributos de esta clase.

``_in_flight_lock`` es un ``threading.Lock``: ninguna sección que lo toma
tiene un ``await`` dentro. No importa ``model_manager``: descargar, publicar
eventos y alertas le llegan como ``ManagerHooks``.
"""

import asyncio
import time
import uuid
from datetime import UTC, datetime
from threading import Lock

import structlog

from ocabra.config import settings
from ocabra.core.model_catalog import ModelCatalog
from ocabra.core.model_manager_helpers import resolve_worker_slots
from ocabra.core.model_state import (
    ActiveRequest,
    ManagerHooks,
    ManagerWiring,
    ModelStatus,
    _request_attribution,
)

logger = structlog.get_logger(__name__)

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


class RequestTracker:
    """Peticiones en vuelo, reclamos de expulsión y gracias por modelo."""

    def __init__(self, catalog: ModelCatalog, wiring: ManagerWiring, hooks: ManagerHooks) -> None:
        self._catalog = catalog
        self._wiring = wiring
        self._hooks = hooks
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
        # the model loaded.
        self._served_since_load: dict[str, int] = {}
        self._active_requests: dict[str, ActiveRequest] = {}  # request_id -> ActiveRequest
        self._timeout_counts: dict[str, int] = {}  # model_id -> timeout count
        self._busy_watchdog_task: asyncio.Task | None = None
        # Canonical model_ids (no ``::<hash>`` suffix) currently under
        # maintenance — see set_maintenance(). In-memory only: a maintenance
        # window is a short-lived operational state, not configuration worth
        # persisting across a restart.
        self._maintenance_models: set[str] = set()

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
        canonical = self._catalog.canonical_id(model_id)
        state = self._catalog._states.get(canonical) or self._catalog._states.get(model_id)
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
        canonical = self._catalog.canonical_id(model_id)
        if enabled:
            self._maintenance_models.add(canonical)
        else:
            self._maintenance_models.discard(canonical)

    def is_in_maintenance(self, model_id: str) -> bool:
        return self._catalog.canonical_id(model_id) in self._maintenance_models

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
                self._background_only.discard(self._catalog.canonical_id(model_id))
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
        state = self._catalog._states.get(model_id)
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
                await self._hooks.unload(req.model_id, reason="busy_timeout")
            except Exception as exc:
                logger.warning(
                    "busy_timeout_unload_failed",
                    model_id=req.model_id,
                    error=str(exc),
                )
            if action == "restart_worker":
                continue
            state = self._catalog._states.get(req.model_id)
            if state is None or state.status not in (ModelStatus.UNLOADED, ModelStatus.ERROR):
                # Not unloaded by us (already reloading, or never loaded):
                # leave whatever state it is in now.
                continue
            state.status = ModelStatus.ERROR
            state.error_message = (
                f"Request {req.request_id} stuck: no activity "
                f"for {stale_s:.0f}s (running {elapsed:.0f}s total); worker stopped"
            )
            await self._hooks.publish_event(req.model_id, "busy_timeout")
            try:
                await self._hooks.alert(
                    "warning",
                    f"Model '{req.model_id}' marked ERROR and its worker stopped: "
                    f"request stuck, no activity for {stale_s:.0f}s "
                    f"(running {elapsed:.0f}s total)",
                )
            except Exception:
                pass

    def mark_request_start(self, worker_key: str) -> None:
        """Bridge for the worker_pool: notify the estimator when a request
        starts on ``worker_key`` so ``in_flight_remaining`` returns useful
        numbers. Delegated here so the pool doesn't need a direct estimator
        handle."""
        estimator = getattr(self._wiring, "duration_estimator", None)
        if estimator is not None:
            try:
                estimator.mark_start(worker_key)
            except Exception:  # noqa: BLE001 — never break the pool
                pass

    def mark_request_end(self, worker_key: str) -> None:
        estimator = getattr(self._wiring, "duration_estimator", None)
        if estimator is not None:
            try:
                estimator.mark_end(worker_key)
            except Exception:  # noqa: BLE001
                pass
