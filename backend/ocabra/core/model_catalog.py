"""Catálogo de modelos de ModelManager (deuda-codigo#2, paso 1).

Configs leídas de la base de datos, ``ModelState`` de cada despliegue (y de sus
workers derivados ``::<hash>``), backend por defecto de cada modelo, huellas de
tokenizador y oyentes de eventos del ciclo de vida. Trasladado literalmente
desde ``core/model_manager.py``: la fachada conserva la API pública (delegando
aquí) y ``mm._states``, ``mm._persisted_model_ids``… son alias de los atributos
de esta clase.

No importa ``model_manager``: lo que necesita de la fachada (publicar eventos y
persistir en Redis, descargar, lanzar tareas) le llega como ``ManagerHooks``, y
los colaboradores como ``ManagerWiring``.
"""

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime

import sqlalchemy as sa
import structlog

import ocabra.database as database
from ocabra.backends.base import BackendCapabilities
from ocabra.core import artifacts as model_artifacts
from ocabra.core.config_keys import normalize_case
from ocabra.core.model_manager_helpers import (
    is_derived_worker_key,
    promoted_columns_from_extra_config,
    strip_worker_suffix,
)
from ocabra.core.model_ref import (
    LLAMA_CPP_FAMILY,
    is_llama_cpp_family,
    normalize_model_ref,
)
from ocabra.core.model_state import (
    LoadPolicy,
    ManagerHooks,
    ManagerWiring,
    ModelState,
    ModelStatus,
)
from ocabra.db.model_config import LogicalModel, ModelConfig

logger = structlog.get_logger(__name__)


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


class ModelCatalog:
    """Configs, estados y oyentes de eventos de los modelos."""

    def __init__(
        self,
        wiring: ManagerWiring,
        hooks: ManagerHooks,
        load_locks: dict[str, asyncio.Lock],
    ) -> None:
        self._wiring = wiring
        self._hooks = hooks
        # Locks por modelo: los crea y olvida el catálogo al dar de alta o de
        # baja; son de la fachada (del árbitro desde el paso 4).
        self._load_locks = load_locks
        self._states: dict[str, ModelState] = {}
        self._persisted_model_ids: set[str] = set()
        # model_key → default backend (``models.default_backend``); kept in sync
        # by set_default_backend().
        self._default_backends: dict[str, str] = {}
        self._event_listeners: list[Callable[[dict], Awaitable[None]]] = []

    def register_event_listener(self, listener: Callable[[dict], Awaitable[None]]) -> None:
        self._event_listeners.append(listener)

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
        await self._hooks.persist_state(base.model_id)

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
        await self._hooks.persist_state(model_id)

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
            await self._hooks.persist_state(model_id)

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
            self._hooks.spawn(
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

    def canonical_id(self, model_id: str) -> str:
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
            backend = await self._wiring.worker_pool.get_backend("llama_cpp")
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
        ``<canonico>::<hash>`` — ``canonical_id`` lo resuelve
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
            or self.canonical_id(state.model_id) == state.model_id
        ]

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
        await self._hooks.publish_event(model_id, "metadata_updated")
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
            await self._hooks.unload(model_id)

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
            await self._hooks.delete_keys_with_prefix(f"model:state:{model_id}")
