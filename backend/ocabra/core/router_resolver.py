"""Router resolver — picks the best target for a router profile.

Bloque 20 — Etapa 6.

A router profile has a ``routing_targets`` list (ordered ``profile_id``
strings). When a client asks for the router, the resolver runs two passes
over that list:

    1. Warm scan: is ANYTHING in the list already LOADED (not held by a
       live Realtime session)? The first such hit wins, regardless of its
       position in the list — an already-hot target is always cheaper than
       a cold start on a higher-priority one.
    2. Cold start: only if nothing in the list is loaded, walk it again in
       priority order and take the first target that can load without
       disrupting a busy neighbour.

Every decision produces a ``reason`` string that lands both in the
audit-trail sent to the client (via the attribution banner in Playground)
and in ``request_stats.via_router_profile_id`` for the Stats/Routing view.

Never blocks a load: the resolver returns a ResolvedTarget and the
caller runs its normal ``_do_ensure_loaded`` path on that target. If no
target passes the checks the resolver still returns something (the first
enabled non-loop candidate) so the caller experiences the same failure
mode as a plain profile — nothing new to handle upstream.
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import structlog

from ocabra.config import settings

# Contextvar-based attribution so the stats collector can pick up the
# router's profile_id without threading a scoped parameter through every
# handler. Set inside ``resolve_profile`` when the router picks a target;
# read at the far end of the middleware once the response is fully out.
current_router_profile_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "ocabra_current_router_profile_id",
    default=None,
)

if TYPE_CHECKING:
    from ocabra.core.duration_estimator import DurationEstimator
    from ocabra.core.gpu_manager import GPUManager
    from ocabra.core.model_manager import ModelManager
    from ocabra.core.profile_registry import ModelProfile, ProfileRegistry
    from ocabra.core.session_registry import SessionRegistry

logger = structlog.get_logger(__name__)


@dataclass
class CandidateAudit:
    """One step of the resolution walk — for the audit trail."""

    target_profile_id: str
    outcome: str  # "loaded" | "loadable" | "session_veto" | "estimator_slow" |
    # "load_would_disrupt" | "not_found" | "disabled" | "loop" | "not_capable"


@dataclass
class ResolvedTarget:
    """Router's final decision.

    ``base_model_id`` is the canonical model_id the caller will actually
    load through ``_do_ensure_loaded``. ``target_profile_id`` is the
    profile that wraps that model — that's what the router logically
    chose, and what shows up in the client-facing attribution banner.
    """

    target_profile_id: str
    base_model_id: str
    load_overrides: dict | None
    reason: str
    considered: list[CandidateAudit] = field(default_factory=list)


class RoutingLoopError(RuntimeError):
    """Raised when a router points back at itself (directly or through a chain).

    Configuration error; the resolver logs the cycle and 500s at the caller
    so the operator notices and fixes the setup instead of silently getting
    weird behaviour.
    """


class NoRoutableTargetError(RuntimeError):
    """Raised when no enabled router target can serve the request."""


class NoCapableTargetError(NoRoutableTargetError):
    """No target of the router has what the request needs (``vision`` for an
    image, ``image_editing`` for an edit...). Not transient: the caller should
    answer like a plain model without the capability (400), not 503."""

    def __init__(self, router_id: str, capabilities: tuple[str, ...]) -> None:
        self.router_id = router_id
        self.capabilities = capabilities
        super().__init__(
            f"No model behind router '{router_id}' supports {', '.join(capabilities)}."
        )


class RouterResolver:
    """Stateless router — one instance per app, injected everywhere."""

    def __init__(
        self,
        *,
        profile_registry: ProfileRegistry,
        model_manager: ModelManager,
        duration_estimator: DurationEstimator | None = None,
        session_registry: SessionRegistry | None = None,
        gpu_manager: GPUManager | None = None,
    ) -> None:
        self._profile_registry = profile_registry
        self._model_manager = model_manager
        self._duration_estimator = duration_estimator
        self._session_registry = session_registry
        self._gpu_manager = gpu_manager

    # ── Public API ────────────────────────────────────────────

    def is_router(self, profile: ModelProfile) -> bool:
        """A profile is a router when it declares ``routing_targets``.

        The feature flag ``routing_enabled`` short-circuits this — flipping
        it off makes the whole system behave as if no router existed
        (routers fall back to their own base_model_id).
        """
        if not settings.routing_enabled:
            return False
        targets = getattr(profile, "routing_targets", None)
        kind = getattr(profile, "profile_kind", None)
        return kind == "router" or (isinstance(targets, list) and len(targets) > 0)

    def _service_blocks(self, state) -> bool:
        """The target's preferred GPU is reserved by a service *and* it has no
        other GPU to load on.

        The preferred GPU is a preference, not a requirement: with the 3060
        reserved by a wake-word training, ``recomendado-stt`` skipped its first
        two whispers (preferred GPU 0) and loaded the third on the 3090, though
        the first one loads there fine (the PIN autoload put it there twice
        that same night, 2026-12-08). Only a target with nowhere else to go
        (one GPU, or every other GPU disabled for it or reserved too) is
        skipped.
        """
        gm = self._gpu_manager
        if gm is None or state is None or state.preferred_gpu is None:
            return False
        preferred = int(state.preferred_gpu)
        if not gm.has_service_lock(preferred):
            return False
        extra = state.extra_config if isinstance(getattr(state, "extra_config", None), dict) else {}
        disabled: set[int] = set()
        for section in extra.values():
            if isinstance(section, dict) and isinstance(section.get("disabled_gpus"), list):
                disabled.update(int(g) for g in section["disabled_gpus"])
        known = list(getattr(gm, "_states", {}) or {})
        return not any(
            int(g) != preferred and int(g) not in disabled and not gm.has_service_lock(int(g))
            for g in known
        )

    async def pick(
        self,
        router: ModelProfile,
        *,
        request_body: dict | None = None,
        exclude_session_id: str | None = None,
        required_capability: str | tuple[str, ...] | None = None,
        exclude_targets: set[str] | frozenset[str] | None = None,
    ) -> ResolvedTarget:
        """Walk the router's ``routing_targets`` and pick the best one now.

        ``required_capability`` (e.g. ``"image_editing"``) skips targets that
        cannot serve the endpoint asking. One router can then front models
        that each do one job — ``recomendado-imagen`` generates with one and
        edits with another, the endpoint decides — instead of sending an edit
        to a text-to-image model because it was warm (2026-11-15). A tuple
        requires all of them: a chat with an image and tools needs a target
        with ``vision`` and ``tools``.

        ``exclude_targets``: target profile ids already tried for this request
        that could not serve it (a warm target with no room for its vision
        projector). Without it the retry would pick the same warm target.

        Two-pass rule (2026-10-29 — previously a single pass only asked "would
        loading THIS target disrupt a busy neighbour", never "is a lower-
        priority target in my own list already warm". Reproduced in
        production: a Realtime session evicted the router's #1 target to
        make room for its own STT worker, then the router's very next REST
        request tried to reload that #1 target instead of just using the #2
        target, which had been sitting there warm the entire time):

          1. Scan ALL targets, in list order, for one that is already
             LOADED (session veto aside). The first hit wins — warm beats
             priority order, no matter how far down the list it is. Adding
             this request to a hot worker's queue is strictly cheaper than
             any cold start.
          2. Only if NOTHING in the list is currently loaded, walk the list
             again and cold-start the first target whose load would not
             disrupt a busy neighbour — this is the priority order the
             operator configured for the "nothing is warm" case.

        Context/runtime capacity is resolved before availability so a router
        never selects a hot target that cannot cover the incoming request.
        """
        from ocabra.core.model_manager import ModelStatus
        from ocabra.core.runtime_coordinator import plan_profile_runtime
        from ocabra.core.runtime_presets import ContextCapacityError

        audit: list[CandidateAudit] = []
        # Loop prevention: routers can point at other routers, but a cycle
        # (A→B→A) means someone typed a bad config — surface as a hard
        # error, not silent recursion.
        visited: set[str] = {router.profile_id}

        target_ids = list(router.routing_targets or [])

        # Pass 1 also resolves each target's registry entry / runtime plan /
        # state once — ``resolved`` carries that over to pass 2 so neither
        # is computed twice regardless of which pass ends up picking it.
        resolved: list[tuple[ModelProfile, object, object]] = []  # (target, runtime_plan, state)
        # First loaded target skipped only because a realtime session holds it.
        vetoed_loaded: ResolvedTarget | None = None
        # GPUs of the loaded targets vetoed that way: a session's worker
        # cannot be evicted, so a cold load needing those cards cannot fit.
        vetoed_gpus: set[int] = set()

        for target_id in target_ids:
            if target_id in visited:
                audit.append(CandidateAudit(target_id, "loop"))
                logger.warning(
                    "router_loop_detected",
                    router=router.profile_id,
                    target=target_id,
                    chain=list(visited),
                )
                continue
            visited.add(target_id)

            if exclude_targets and target_id in exclude_targets:
                audit.append(CandidateAudit(target_id, "excluded"))
                continue
            target = await self._profile_registry.get(target_id)
            if target is None:
                audit.append(CandidateAudit(target_id, "not_found"))
                continue
            if not target.enabled:
                audit.append(CandidateAudit(target_id, "disabled"))
                continue
            if (
                required_capability
                and not self.is_router(target)
                and not await self._target_has_capabilities(target, required_capability)
            ):
                audit.append(CandidateAudit(target_id, "not_capable"))
                continue

            # Nested router? Resolve it recursively — the visited set
            # carries the cycle guard across levels. A nested router commits
            # to its own decision immediately (warm-or-cold); it is not
            # folded into this level's warm-scan, since it already ran one
            # of its own.
            if self.is_router(target):
                try:
                    nested = await self.pick(
                        target,
                        request_body=request_body,
                        exclude_session_id=exclude_session_id,
                        required_capability=required_capability,
                        exclude_targets=exclude_targets,
                    )
                except RoutingLoopError:
                    audit.append(CandidateAudit(target_id, "loop"))
                    continue
                audit.append(CandidateAudit(target_id, f"nested:{nested.reason}"))
                return ResolvedTarget(
                    target_profile_id=nested.target_profile_id,
                    base_model_id=nested.base_model_id,
                    load_overrides=nested.load_overrides,
                    reason=nested.reason,
                    considered=audit + nested.considered,
                )

            if not target.base_model_id:
                audit.append(CandidateAudit(target_id, "invalid_target"))
                continue
            try:
                runtime_plan = await plan_profile_runtime(
                    target,
                    self._model_manager,
                    request_body,
                )
            except ContextCapacityError:
                audit.append(CandidateAudit(target_id, "context_unavailable"))
                continue
            worker_key = runtime_plan.worker_key
            state = await self._model_manager.get_state(worker_key)
            if state is None and worker_key != target.base_model_id:
                state = await self._model_manager.get_state(target.base_model_id)

            # 1) Loaded and unreserved → always wins over EVERY other target
            # in the list, warm or not. The router's purpose is "give me a
            # working model"; if something in the list is hot, adding this
            # request to its queue is strictly cheaper than paying a cold
            # start elsewhere + potentially evicting a neighbour to make room.
            if state is not None and state.status == ModelStatus.LOADED:
                if (
                    self._session_registry is not None
                    and self._session_registry.has_active_session_holding(
                        worker_key, exclude_session_id=exclude_session_id
                    )
                ):
                    audit.append(CandidateAudit(target_id, "session_veto"))
                    vetoed_gpus.update(int(g) for g in (getattr(state, "current_gpu", None) or []))
                    if vetoed_loaded is None:
                        vetoed_loaded = ResolvedTarget(
                            target_profile_id=target.profile_id,
                            base_model_id=target.base_model_id,
                            load_overrides=target.load_overrides,
                            reason="shared_with_session",
                            considered=audit,
                        )
                    continue
                audit.append(CandidateAudit(target_id, "loaded"))
                logger.info(
                    "router_resolver_picked",
                    router=router.profile_id,
                    target=target.profile_id,
                    reason="primary_loaded",
                    considered=[(a.target_profile_id, a.outcome) for a in audit],
                )
                return ResolvedTarget(
                    target_profile_id=target.profile_id,
                    base_model_id=target.base_model_id,
                    load_overrides=target.load_overrides,
                    reason="primary_loaded",
                    considered=audit,
                )

            audit.append(CandidateAudit(target_id, "not_loaded"))
            resolved.append((target, runtime_plan, state))

        # Pass 2: nothing anywhere in the list is currently loaded — only
        # now does cold-start priority order (the order the operator typed
        # ``routing_targets`` in) take over.
        last_resort: ResolvedTarget | None = None
        for target, runtime_plan, state in resolved:
            worker_key = runtime_plan.worker_key
            candidate = ResolvedTarget(
                target_profile_id=target.profile_id,
                base_model_id=target.base_model_id,
                load_overrides=runtime_plan.load_overrides,
                reason="forced_fallback",
                considered=list(audit),
            )
            if last_resort is None:
                last_resort = candidate

            # 2) Reserved by session even though unloaded — shouldn't happen
            # in practice (unload releases the registry entry) but guard
            # anyway so we don't accidentally hit a stale hold.
            if (
                self._session_registry is not None
                and self._session_registry.has_active_session_holding(
                    worker_key, exclude_session_id=exclude_session_id
                )
            ):
                audit.append(CandidateAudit(target.profile_id, "session_veto"))
                continue

            # 3a) Preferred GPU reserved by an external service (Hunyuan,
            # TRELLIS.2, ...) generating right now — same idea as the busy-
            # neighbour check below, but for VRAM a service is holding
            # outside of ModelManager's own bookkeeping (see
            # ServiceManager.reserve_gpu_vram). Skip to the next candidate
            # instead of racing that service for VRAM or force-evicting it.
            if self._service_blocks(state):
                audit.append(CandidateAudit(target.profile_id, "gpu_reserved_by_service"))
                continue

            # 3b) A warm target was skipped because a realtime session holds
            # it, and this cold one would load on the same card: that worker
            # cannot be evicted, so the load has nowhere to go and only
            # fails after waiting. 2026-12-09: two voice sessions on
            # recomendado-sota; the second one's agent skipped the warm
            # ornith (held by the first) and tried qwen3.8:27b on GPU 1,
            # «need 23448 MB, only 539 MB available after eviction», twice,
            # ~25 s each. Sharing the warm worker answers.
            if vetoed_loaded is not None and vetoed_gpus:
                preferred = getattr(runtime_plan, "preferred_gpu", None)
                if preferred is None:
                    preferred = getattr(state, "preferred_gpu", None)
                if preferred is None or int(preferred) in vetoed_gpus:
                    audit.append(CandidateAudit(target.profile_id, "gpu_held_by_session"))
                    continue

            # 3) Unloaded / configured / error. Only accept if loading here
            # won't force pressure-eviction over a *busy* neighbour. If some
            # other worker is currently serving, the safer bet is to skip
            # to the next candidate — otherwise we can end up cross-loading
            # a bigger model that competes for the same GPU and stalls both.
            #
            # Mask ``router.base_model_id``: the stats middleware credits the
            # in-flight counter for this very request under the router's own
            # base id (before we knew which target would serve). Without the
            # mask the router always thinks a neighbour is busy and skips
            # its first target — reproduced in production 2026-09-15.
            router_self_mask: tuple[str, ...] = (
                (router.base_model_id,) if router.base_model_id else ()
            )
            if self._model_manager.any_busy_worker_except(
                worker_key, also_exclude=router_self_mask
            ):
                audit.append(CandidateAudit(target.profile_id, "load_would_disrupt_busy"))
                continue

            audit.append(CandidateAudit(target.profile_id, "loadable"))
            logger.info(
                "router_resolver_picked",
                router=router.profile_id,
                target=target.profile_id,
                reason="loadable_no_disruption",
                considered=[(a.target_profile_id, a.outcome) for a in audit],
            )
            return ResolvedTarget(
                target_profile_id=target.profile_id,
                base_model_id=target.base_model_id,
                load_overrides=runtime_plan.load_overrides,
                reason="loadable_no_disruption",
                considered=list(audit),
            )

        # Nothing was immediately available. Use the first otherwise viable
        # target so routing remains deterministic, but never fall back to a
        # fictitious model owned by the router itself.
        logger.info(
            "router_resolver_no_immediate_winner",
            router=router.profile_id,
            considered=[(a.target_profile_id, a.outcome) for a in audit],
        )
        # A loaded target held by a realtime session beats a forced cold
        # start: the veto exists to keep the voice session fast, but forcing
        # a load that has nowhere to go turned every request into a 409
        # (2026-11-11: openclaw's agent asked recomendado-sota during a voice
        # session on qwen3.8:27b; the router skipped it and forced
        # gemma4:26b, which needed 23.6 GB with 923 MB free). Sharing the
        # session's worker makes both slower; a 409 makes the request fail.
        if vetoed_loaded is not None:
            vetoed_loaded.considered = audit
            logger.info(
                "router_resolver_picked",
                router=router.profile_id,
                target=vetoed_loaded.target_profile_id,
                reason="shared_with_session",
                considered=[(a.target_profile_id, a.outcome) for a in audit],
            )
            return vetoed_loaded
        if last_resort is not None:
            last_resort.reason = "forced_fallback"
            last_resort.considered = audit
            return last_resort
        if required_capability and any(a.outcome == "not_capable" for a in audit):
            wanted = (
                (required_capability,)
                if isinstance(required_capability, str)
                else tuple(required_capability)
            )
            raise NoCapableTargetError(router.profile_id, wanted)
        raise NoRoutableTargetError(
            f"router '{router.profile_id}' has no enabled target capable of serving the request"
        )

    async def _target_has_capabilities(
        self, target: ModelProfile, capabilities: str | tuple[str, ...]
    ) -> bool:
        """Whether ``target``'s model can serve every one of ``capabilities``.

        Uses the same capabilities ``/v1/models`` publishes (live when loaded,
        last-known otherwise), not the raw state: a diffusers model that was
        never probed reports generation AND editing until its worker says
        which pipeline it is. A target whose state is unknown is kept — the
        endpoint's own capability check still rejects it if it was wrong.
        """
        from ocabra.core.model_manager import resolve_display_capabilities

        if not target.base_model_id:
            return True
        state = await self._model_manager.get_state(target.base_model_id)
        if state is None:
            return True
        caps, _source = resolve_display_capabilities(state)
        wanted = (capabilities,) if isinstance(capabilities, str) else capabilities
        return all(caps.get(cap) for cap in wanted)

    # Note: the previous ``_should_skip_for_busy`` helper (estimator-based
    # tie-break for loaded-but-busy targets) was removed on 2026-09-15.
    # A loaded target now always wins, regardless of in-flight load — the
    # fallback is only meant to cover "can't load because the GPU is
    # occupied", not "primary is hot but slow". Ripping a loaded neighbour
    # out to shove a fallback next to it caused a documented ping-pong in
    # production (router picked vLLM 26b even though Ollama 26b was
    # serving; pressure-eviction failed; worker got stuck in ``error``
    # state and every subsequent client got a 503).


__all__ = [
    "CandidateAudit",
    "ResolvedTarget",
    "RouterResolver",
    "RoutingLoopError",
    "NoRoutableTargetError",
]


def router_advertised_context(policy: dict | None, target_contexts: list[int]) -> int:
    """Context a router advertises, given what each of its targets can serve.

    The router itself routes by fit (a request that only fits one target still
    goes there); this only decides the number clients read as
    ``context_length``. 2026-11-14: ``recomendado-sota`` advertised 1M because
    one of its nine targets (``nemotron-3-nano:30b``) has a 1M preset, while
    the other eight top out at 262k — agents compacted against 1M and, past
    262k, silently ended up on the weakest model of the list.

    Modes (``policy["mode"]``, default ``max``):

    - ``max``: the largest target context.
    - ``common``: the largest context that more than half of the targets can
      serve.
    - ``fixed``: ``policy["tokens"]``, capped at the largest target context.

    Targets that report no context (0) are ignored. Returns 0 when none does.
    """
    values = sorted((int(v) for v in target_contexts if int(v or 0) > 0), reverse=True)
    if not values:
        return 0
    mode = (policy or {}).get("mode") or "max"
    if mode == "common":
        # values[k] is reached by the k+1 largest targets; the first index
        # holding a strict majority is len // 2.
        return values[len(values) // 2]
    if mode == "fixed":
        tokens = int((policy or {}).get("tokens") or 0)
        return min(tokens, values[0]) if tokens > 0 else values[0]
    return values[0]
