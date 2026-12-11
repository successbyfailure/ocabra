from __future__ import annotations

from datetime import UTC, datetime

import sqlalchemy as sa
import structlog

from ocabra.config import settings
from ocabra.core.backend_options import resolve_vllm_gpu_memory_utilization
from ocabra.database import AsyncSessionLocal
from ocabra.db.model_config import EvictionSchedule

logger = structlog.get_logger(__name__)


class InsufficientVRAMError(Exception):
    pass


class GPUHeldBySessionError(InsufficientVRAMError):
    """The card cannot make room because a live Realtime session holds a
    model on it (never evicted) and the rest would not be enough. Raised at
    once instead of after ~25 s of trying (2026-12-11): the request gets a
    503 with ``Retry-After`` saying why."""

    def __init__(self, message: str, *, gpu_index: int, held: list[str]) -> None:
        super().__init__(message)
        self.gpu_index = gpu_index
        self.held = held


class GPUScheduler:
    def __init__(self, gpu_manager, model_manager=None) -> None:
        self._gpu_manager = gpu_manager
        self._model_manager = model_manager
        self._last_schedule_run: dict[str, datetime] = {}

    def set_model_manager(self, model_manager) -> None:
        self._model_manager = model_manager

    async def pick_background_gpu(
        self, vram_needed_mb: int = 0, allowed_gpus: list[int] | None = None
    ) -> int | None:
        """GPU for a *background* load (``core/background_requests.py``).

        A background request never evicts anything, so its model may only go
        where the memory already is: the GPU with the most free VRAM
        (``get_free_vram``, which subtracts locks and the generic buffer) among
        those without a service lock (an external service or a training job
        has reserved them). Interactive loads keep their ``preferred_gpu``;
        this is only used for background ones.

        Args:
            vram_needed_mb: Estimated footprint; GPUs with less free are skipped.
                ``0`` = just the most free one.
            allowed_gpus: The only GPUs the model may use (``None`` = all).

        Returns:
            The GPU index, or ``None`` when no unlocked GPU has room.
        """
        states = await self._gpu_manager.get_all_states()
        best: tuple[int, int] | None = None  # (free_mb, -index)
        for state in states:
            index = int(state.index)
            if allowed_gpus is not None and index not in allowed_gpus:
                continue
            if self._gpu_manager.has_service_lock(index):
                continue
            free = int(await self._gpu_manager.get_free_vram(index))
            if free < vram_needed_mb:
                continue
            # Ties go to the lowest index, so the choice is stable.
            if best is None or (free, -index) > best:
                best = (free, -index)
        return None if best is None else -best[1]

    async def find_gpu_for_model(
        self,
        vram_needed_mb: int,
        preferred_gpu: int | None = None,
        enforce_vllm_headroom: bool = False,
        vllm_gpu_memory_utilization: float | None = None,
        allowed_gpus: list[int] | None = None,
        allow_split: bool = True,
    ) -> list[int]:
        """Pick the GPU(s) a model loads on.

        Args:
            vram_needed_mb: estimated footprint of the load.
            preferred_gpu: GPU tried first (``settings.default_gpu_index`` if None).
            enforce_vllm_headroom: also require vLLM's memory fraction to be free.
            vllm_gpu_memory_utilization: that fraction, when not the global one.
            allowed_gpus: the only GPUs the model may use (``None`` = all). A
                GPU the model excludes (llama.cpp ``disabled_gpus``) must never
                be picked: the backend would hide it and start with no GPU.
            allow_split: when False, never fall back to spreading the model
                over several GPUs, even if no single one could hold it.

        Returns:
            The GPU indices to load on.

        Raises:
            InsufficientVRAMError: nothing allowed has room.
        """
        preferred = preferred_gpu if preferred_gpu is not None else settings.default_gpu_index
        pressure_threshold_pct = max(0.0, min(100.0, float(settings.vram_pressure_threshold_pct)))
        states = await self._gpu_manager.get_all_states()
        gpu_indices = list(range(len(states)))
        if allowed_gpus is not None:
            allowed = {int(index) for index in allowed_gpus}
            gpu_indices = [index for index in gpu_indices if index in allowed]
        free_per_gpu = {i: await self._gpu_manager.get_free_vram(i) for i in gpu_indices}
        state_by_gpu = {state.index: state for state in states}
        vllm_utilization = resolve_vllm_gpu_memory_utilization(vllm_gpu_memory_utilization)

        def _has_vllm_headroom(gpu_idx: int) -> bool:
            if not enforce_vllm_headroom:
                return True
            state = state_by_gpu[gpu_idx]
            required_free_mb = int(state.total_vram_mb * vllm_utilization)
            # This GPU's vLLM-allocatable budget must actually cover the
            # model's real footprint, not just be proportionally free. A
            # small, empty GPU otherwise "passes" trivially (its own
            # total*utilization share is small but 100% free) ahead of a
            # larger GPU that's merely not completely idle, even though
            # the small GPU has nowhere near enough total capacity —
            # e.g. an idle 12 GB card outranking a 24 GB card for a model
            # that needs ~20 GB.
            if required_free_mb < vram_needed_mb:
                return False
            # ``get_free_vram`` subtracts oCabra's generic VRAM buffer.  vLLM's
            # ``gpu_memory_utilization`` already leaves its own share of the GPU
            # unused, so applying the generic buffer to this second check would
            # count the safety margin twice.  Compare vLLM's budget with the
            # physical free memory reported by NVML instead.
            return state.free_vram_mb >= required_free_mb

        def _is_under_pressure(gpu_idx: int) -> bool:
            state = state_by_gpu[gpu_idx]
            if state.total_vram_mb <= 0:
                return False
            free_pct = free_per_gpu[gpu_idx] * 100.0 / state.total_vram_mb
            return free_pct < pressure_threshold_pct

        healthy_gpu_indices = [i for i in gpu_indices if not _is_under_pressure(i)]
        total_free = sum(free_per_gpu.values())
        candidate_groups = [healthy_gpu_indices] if healthy_gpu_indices else []
        if not candidate_groups or healthy_gpu_indices != gpu_indices:
            candidate_groups.append(gpu_indices)

        for candidates in candidate_groups:
            ordered = []
            if preferred in candidates:
                ordered.append(preferred)
            ordered.extend(i for i in candidates if i != preferred)
            for gpu_idx in ordered:
                # A GPU reserved by an external service (Hunyuan, TRELLIS.2, ...)
                # via ServiceManager.reserve_gpu_vram is off-limits regardless of
                # the free-VRAM math below. This matters beyond the obvious case:
                # a backend that under-reports its VRAM estimate (0, or a
                # weights-only figure — see get_vram_estimate_mb on each
                # backend) would otherwise trivially satisfy
                # ``free >= vram_needed_mb`` for any GPU no matter how much of
                # it a service has reserved.
                if self._gpu_manager.has_service_lock(gpu_idx):
                    continue
                free = free_per_gpu[gpu_idx]
                if free >= vram_needed_mb and _has_vllm_headroom(gpu_idx):
                    logger.info(
                        "gpu_assigned",
                        gpu=gpu_idx,
                        vram_needed_mb=vram_needed_mb,
                        free_mb=free,
                    )
                    return [gpu_idx]

            # Tensor-parallel is a LAST resort — only for a model too big for any
            # single GPU. If it fits on one GPU but none is currently free, don't
            # split it: raise so the caller's eviction path frees a single capable
            # GPU and retries. (Splitting would also make the pre-load eviction
            # loop demand the full amount on every GPU, including ones too small
            # to ever hold it — e.g. a 22 GB model wrongly assigned to a 12 GB card.)
            fits_single_gpu = any(
                state_by_gpu[i].total_vram_mb >= vram_needed_mb for i in candidates
            )
            if allow_split and not fits_single_gpu:
                tp_candidates = [
                    i
                    for i in candidates
                    if _has_vllm_headroom(i) and not self._gpu_manager.has_service_lock(i)
                ]
                tp_total_free = sum(free_per_gpu[i] for i in tp_candidates)
                if tp_total_free >= vram_needed_mb:
                    logger.info(
                        "tensor_parallel_assigned",
                        gpus=tp_candidates,
                        vram_needed_mb=vram_needed_mb,
                        total_free_mb=tp_total_free,
                    )
                    return tp_candidates

        details = []
        for gpu_idx in gpu_indices:
            state = state_by_gpu[gpu_idx]
            reserved_note = (
                ", reserved by an external service"
                if self._gpu_manager.has_service_lock(gpu_idx)
                else ""
            )
            detail = (
                f"GPU {gpu_idx}: free {free_per_gpu[gpu_idx]} MB, "
                f"total {state.total_vram_mb} MB{reserved_note}"
            )
            if enforce_vllm_headroom:
                required_free_mb = int(state.total_vram_mb * vllm_utilization)
                detail += (
                    f", physical free {state.free_vram_mb} MB, "
                    f"vLLM headroom {required_free_mb} MB "
                    f"(gpu_memory_utilization={vllm_utilization:g})"
                )
            details.append(detail)

        raise InsufficientVRAMError(
            f"Need {vram_needed_mb} MB VRAM; available by GPU: "
            f"{'; '.join(details)}; total free {total_free} MB"
        )

    async def check_schedule_evictions(self) -> None:
        if self._model_manager is None:
            logger.debug("schedule_eviction_check_skipped", reason="missing_model_manager")
            return

        schedules = await self._load_enabled_schedules(actions={"evict_warm", "evict_all"})
        now = datetime.now(UTC)
        scheduled_models: set[str] = set()

        for schedule in schedules:
            if not self._is_schedule_due(schedule, now):
                continue
            states = await self._resolve_schedule_states(schedule)
            for state in states:
                if state is None or state.model_id in scheduled_models:
                    continue
                if not self._should_evict_state(state, schedule.action, schedule.model_id):
                    continue
                scheduled_models.add(state.model_id)
                if schedule.model_id:
                    self._hold_pin_reload(state)
                await self._model_manager.unload(
                    state.model_id,
                    reason=f"schedule:{schedule.action}",
                )

        logger.debug(
            "schedule_eviction_check",
            due_schedules=len(schedules),
            evicted_models=len(scheduled_models),
        )

    async def check_schedule_reloads(self) -> None:
        if self._model_manager is None:
            logger.debug("schedule_reload_check_skipped", reason="missing_model_manager")
            return

        schedules = await self._load_enabled_schedules(actions={"reload"})
        now = datetime.now(UTC)
        reloaded_models: set[str] = set()

        for schedule in schedules:
            if not self._is_schedule_due(schedule, now):
                continue
            states = await self._resolve_schedule_states(schedule)
            for state in states:
                if state is None or state.model_id in reloaded_models:
                    continue
                if schedule.model_id:
                    # End of a per-model window: lift the hold that kept a PIN
                    # model's watcher from reloading it during the window.
                    state.reload_suppressed_until = None
                if not self._should_reload_state(state):
                    continue
                reloaded_models.add(state.model_id)
                await self._model_manager.load(
                    state.model_id,
                    force_gpu=state.preferred_gpu,
                )

        logger.debug(
            "schedule_reload_check",
            due_schedules=len(schedules),
            reloaded_models=len(reloaded_models),
        )

    async def _load_enabled_schedules(self, actions: set[str] | None = None) -> list[EvictionSchedule]:
        query = sa.select(EvictionSchedule).where(EvictionSchedule.enabled.is_(True))
        if actions:
            query = query.where(EvictionSchedule.action.in_(sorted(actions)))

        async with AsyncSessionLocal() as session:
            result = await session.execute(query)
            return list(result.scalars().all())

    async def _resolve_schedule_states(self, schedule: EvictionSchedule) -> list:
        if self._model_manager is None:
            return []
        if schedule.model_id:
            state = await self._model_manager.get_state(schedule.model_id)
            return [state] if state is not None else []
        return await self._model_manager.list_states(include_derived=True)

    def _should_evict_state(self, state, action: str, schedule_model_id: str | None = None) -> bool:
        from ocabra.core.model_manager import LoadPolicy, ModelStatus

        if state.status != ModelStatus.LOADED:
            return False
        if schedule_model_id:
            # A per-model window names the model explicitly: it applies whatever
            # its load policy. Restricting it to WARM (the old behaviour) made
            # the schedule a silent no-op on pin and on_demand models.
            return state.model_id == schedule_model_id
        if action == "evict_warm":
            return state.load_policy == LoadPolicy.WARM
        if action == "evict_all":
            return state.load_policy in {LoadPolicy.WARM, LoadPolicy.PIN}
        return False

    @staticmethod
    def _hold_pin_reload(state) -> None:
        """Keep a PIN model's reload watcher quiet until the window's end.

        The matching ``reload`` row clears the hold; the week-long ceiling only
        guards against a window whose end row was deleted meanwhile.
        """
        from datetime import timedelta

        from ocabra.core.model_manager import LoadPolicy

        if state.load_policy == LoadPolicy.PIN:
            state.reload_suppressed_until = datetime.now(UTC) + timedelta(days=7)

    def _should_reload_state(self, state) -> bool:
        from ocabra.core.model_manager import LoadPolicy, ModelStatus

        # No separate opt-in flag needed here (the old per-model
        # "auto_reload" checkbox was removed 2026-10-30) — configuring a
        # "reload" schedule that targets this model at all is already the
        # explicit opt-in.
        if state.load_policy not in {LoadPolicy.WARM, LoadPolicy.PIN}:
            return False
        return state.status in {ModelStatus.CONFIGURED, ModelStatus.UNLOADED}

    def _is_schedule_due(self, schedule: EvictionSchedule, now: datetime) -> bool:
        current_minute = now.astimezone(UTC).replace(second=0, microsecond=0)
        schedule_id = str(schedule.id)
        if self._last_schedule_run.get(schedule_id) == current_minute:
            return False
        if not self._cron_matches(schedule.cron_expr, current_minute):
            return False
        self._last_schedule_run[schedule_id] = current_minute
        return True

    def _cron_matches(self, cron_expr: str, moment: datetime) -> bool:
        parts = str(cron_expr or "").split()
        if len(parts) != 5:
            logger.warning("invalid_schedule_cron", cron_expr=cron_expr)
            return False

        minute, hour, day, month, weekday = parts
        cron_weekday = (moment.weekday() + 1) % 7
        return all(
            (
                self._field_matches(minute, moment.minute, 0, 59),
                self._field_matches(hour, moment.hour, 0, 23),
                self._field_matches(day, moment.day, 1, 31),
                self._field_matches(month, moment.month, 1, 12),
                self._field_matches(weekday, cron_weekday, 0, 7, sunday_alias=True),
            )
        )

    def _field_matches(
        self,
        expr: str,
        value: int,
        minimum: int,
        maximum: int,
        sunday_alias: bool = False,
    ) -> bool:
        return any(
            self._part_matches(part.strip(), value, minimum, maximum, sunday_alias)
            for part in str(expr).split(",")
            if part.strip()
        )

    def _part_matches(
        self,
        expr: str,
        value: int,
        minimum: int,
        maximum: int,
        sunday_alias: bool,
    ) -> bool:
        if expr == "*":
            return True

        step = 1
        base = expr
        if "/" in expr:
            base, step_expr = expr.split("/", 1)
            try:
                step = int(step_expr)
            except ValueError:
                return False
            if step <= 0:
                return False

        if base == "*":
            return (value - minimum) % step == 0

        start, end = self._parse_range(base, minimum, maximum, sunday_alias)
        if start is None or end is None or not start <= value <= end:
            return False
        return (value - start) % step == 0

    def _parse_range(
        self,
        expr: str,
        minimum: int,
        maximum: int,
        sunday_alias: bool,
    ) -> tuple[int | None, int | None]:
        if "-" in expr:
            start_expr, end_expr = expr.split("-", 1)
            start = self._parse_int(start_expr, minimum, maximum, sunday_alias)
            end = self._parse_int(end_expr, minimum, maximum, sunday_alias)
            if start is None or end is None:
                return None, None
            return start, end

        parsed = self._parse_int(expr, minimum, maximum, sunday_alias)
        if parsed is None:
            return None, None
        return parsed, parsed

    def _parse_int(
        self,
        expr: str,
        minimum: int,
        maximum: int,
        sunday_alias: bool,
    ) -> int | None:
        try:
            parsed = int(expr)
        except ValueError:
            return None
        if sunday_alias and parsed == 7:
            parsed = 0
        if minimum <= parsed <= maximum:
            return parsed
        return None
