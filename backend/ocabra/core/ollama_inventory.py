"""Inventario de Ollama de ModelManager (deuda-codigo#2, paso 3).

Alta de los modelos instalados en Ollama, sincronización periódica de los
residentes (estado, VRAM, GPU y pool de cada uno), adopción al arrancar de lo
que sobrevivió a un reinicio del api, tope de ``num_ctx`` por modelo y el
cambio de runtime (un daemon solo mantiene una configuración de runner por
etiqueta). Trasladado literalmente desde ``core/model_manager.py``: la
fachada conserva la API pública (delegando aquí) y ``mm._ollama_ctx_cap_cache``
es un alias del atributo de esta clase.

No importa ``model_manager``: descargar, publicar eventos, avisar a los
oyentes y olvidar el PID de un worker le llegan como ``ManagerHooks``. Los
locks por modelo y los workers sin contexto en vivo aún son de la fachada:
recibe los mismos objetos (nadie los reasigna; pasan al árbitro y a
``LiveContext`` en los pasos 4 y 5).
"""

import asyncio
import time
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import structlog

from ocabra.backends.base import WorkerInfo
from ocabra.config import settings
from ocabra.core.model_catalog import ModelCatalog
from ocabra.core.model_ref import build_model_ref
from ocabra.core.model_state import (
    LoadPolicy,
    ManagerHooks,
    ManagerWiring,
    ModelState,
    ModelStatus,
)
from ocabra.core.request_tracker import RequestTracker

logger = structlog.get_logger(__name__)


class OllamaInventory:
    """Modelos de Ollama: inventario, residencia, tope de contexto y runtime."""

    def __init__(
        self,
        catalog: ModelCatalog,
        requests: RequestTracker,
        wiring: ManagerWiring,
        hooks: ManagerHooks,
        load_locks: dict[str, asyncio.Lock],
        live_context_unsupported: set[str],
    ) -> None:
        self._catalog = catalog
        self._requests = requests
        self._wiring = wiring
        self._hooks = hooks
        self._load_locks = load_locks
        self._live_context_unsupported = live_context_unsupported
        # model_id -> (resolved_at, num_ctx cap) for Ollama use-case clamping
        self._ollama_ctx_cap_cache: dict[str, tuple[float, int | None]] = {}

    async def resolve_ollama_num_ctx_cap(self, model_id: str) -> int | None:
        """num_ctx cap for an Ollama model.

        Never above the global ``ollama_max_context``: a client ``num_ctx``
        larger than that would make the shared daemon reload the model with a
        KV it was never sized for. Below it, the model's own ``ollama.num_ctx``
        or ``use_case`` context (``max`` resolved to what fits the target GPU,
        cached briefly) lowers the cap further.
        """
        state = self._catalog._states.get(model_id)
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
            gpu_states = (
                await self._wiring.gpu_manager.get_all_states() if self._wiring.gpu_manager else []
            )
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

    def get_ollama_state_by_name(self, ollama_name: str):
        """Return the model state whose Ollama backend name matches, or None.

        Used by the spill-reload monitor to map an Ollama ``/api/ps`` entry back
        to its oCabra state (to read load_policy and check in-flight requests).
        """
        for state in self._catalog._states.values():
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
        gm = self._wiring.gpu_manager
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
        for st in self._catalog._states.values():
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

    async def _reconcile_ollama_state(self) -> None:
        """Adopt (or flag) Ollama models that are actually resident in a
        pool but that our own bookkeeping has no record of.

        Worker tracking for derived/ephemeral keys lives only in
        ``self._catalog._states`` / the worker pool, in-memory — an API restart wipes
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
            backend = await self._wiring.worker_pool.get_backend("ollama")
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
            for state in self._catalog._states.values()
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
            if not gpus and self._wiring.gpu_manager is not None:
                try:
                    gpus = [g.index for g in await self._wiring.gpu_manager.get_all_states()]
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
            self._wiring.worker_pool.set_worker(state.model_id, worker_info)
            if not was_loaded and self._wiring.gpu_manager and gpus:
                vram_per_gpu = item["vram_mb"] // max(1, len(gpus))
                for gpu_idx in gpus:
                    await self._wiring.gpu_manager.lock_vram(gpu_idx, vram_per_gpu, state.model_id)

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
            for state in self._catalog._states.values()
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
            if not any(self._requests.is_busy(sibling.model_id) for sibling in siblings):
                break
            await asyncio.sleep(0.5)
        if any(self._requests.is_busy(sibling.model_id) for sibling in siblings):
            raise RuntimeError(
                "cannot switch Ollama context while another profile request is active"
            )

        for sibling in siblings:
            await self._hooks.unload(sibling.model_id, reason="runtime_context_switch")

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
            if model_id in self._catalog._states:
                continue

            self._catalog._states[model_id] = ModelState(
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
        ``main.py``) don't need to reach into ``self._wiring.worker_pool`` directly.
        Returns ``[]`` if the Ollama backend isn't registered.
        """
        try:
            backend = await self._wiring.worker_pool.get_backend("ollama")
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
            ollama_backend = await self._wiring.worker_pool.get_backend("ollama")
        except Exception:
            ollama_backend = None

        # Recover which GPU(s) each loaded Ollama model actually sits on, so the
        # per-GPU eviction logic can treat them as candidates (they used to be
        # ``current_gpu=[]`` and thus never evictable cross-backend).
        gpu_map = await self._infer_ollama_gpu_map(loaded_vram_map)

        for model_id, state in self._catalog._states.items():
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
                    self._wiring.worker_pool.set_worker(model_id, state.worker_info)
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
                self._hooks.forget_worker_pid(state)
                state.worker_info = None
                state.loaded_at = None
                state.error_message = None
                self._wiring.worker_pool.remove_worker(model_id)
                changed.append(model_id)

        for model_id in changed:
            await self._hooks.publish_event(model_id, "status_changed")
            state = self._catalog._states.get(model_id)
            if not state:
                continue
            if state.status == ModelStatus.LOADED:
                self._hooks.notify_listeners("load", state)
            elif state.status == ModelStatus.UNLOADED:
                self._hooks.notify_listeners("unload", state)

        return added
