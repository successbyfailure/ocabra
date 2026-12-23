"""Glue helpers between :mod:`ocabra.agents.executor` and the chat endpoints.

The executor is endpoint-agnostic and only knows about a :class:`WorkerInvoker`
contract.  This module provides:

* :class:`ProfileWorkerInvoker` — a concrete invoker backed by ``WorkerPool``
  and the same profile-resolution path the non-agent OpenAI endpoint uses.
* :func:`build_invoker_for_agent` — factory used by both the OpenAI and the
  Ollama chat handlers.
* :func:`extract_per_request_headers` — collects the relevant ``x-ocabra-*``
  and ``x-mcp-*`` headers from a Starlette request.

Plan: docs/archive/agents-mcp-plan.md — Fase 2.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import structlog
from fastapi import Request

from ocabra.agents.executor import (
    REQUIRE_APPROVAL_NEVER,
    AgentExecutor,
    AgentExecutorResult,
    WorkerInvoker,
)
from ocabra.agents.resolver import AgentSpec, resolve_agent
from ocabra.agents.tree_budget import AgentTreeBudget
from ocabra.core.inference.admission import (
    fairness_kv_budget,
    fairness_slots,
    fairness_user_key,
)
from ocabra.core.inference.errors import _openai_error, raise_upstream_http_error
from ocabra.core.inference.reasoning import to_backend_body
from ocabra.core.inference.resolution import merge_profile_defaults, resolve_profile

if TYPE_CHECKING:
    from uuid import UUID

    from ocabra.api._deps_auth import UserContext
    from ocabra.core.model_manager import ModelManager
    from ocabra.core.profile_registry import ProfileRegistry

logger = structlog.get_logger(__name__)


class ProfileWorkerInvoker(WorkerInvoker):
    """Invoker that runs each hop the way ``/v1/chat/completions`` runs a request.

    Every hop is a chat request of its own and goes through the same steps
    (:mod:`ocabra.core.inference.pipeline`), which the agent hops skipped up to
    0.179:

    * ``resolve_profile`` with the hop body: access check, router choice,
      runtime preset for the context the hop needs (it grows hop by hop) and
      loading the worker if it was evicted. The worker is ``state.model_id``,
      the preset's own key; ``compute_worker_key(base, load_overrides)`` used
      to point at a worker that did not exist for models with presets.
    * ``merge_profile_defaults``: the profile's ``request_defaults`` (sampling,
      enforced keys) below the agent's own defaults and the request body.
    * ``to_backend_body``: backend model id, ``reasoning_effort`` translation
      to each template, thinking controls.
    * Fair-share admission by user (``user_key``, slots, KV budget), so a long
      agent run takes turns with everyone else instead of jumping the queue.

    :meth:`acquire_run_lease` keeps the model marked in flight for the whole
    run (including tool execution windows), so the idle watchdog cannot evict
    it between hops.
    """

    def __init__(
        self,
        *,
        worker_pool,
        model_ref: str,
        worker_key: str | None,
        vision_capable: bool,
        model_manager,
        profile_registry=None,
        router_resolver=None,
        user=None,
        is_batch: bool = False,
    ) -> None:
        self._user = user
        self._worker_pool = worker_pool
        self._model_ref = model_ref
        self._worker_key = worker_key
        self._vision_capable = vision_capable
        self._model_manager = model_manager
        self._profile_registry = profile_registry
        self._router_resolver = router_resolver
        self._is_batch = is_batch

    @property
    def vision_capable(self) -> bool:
        return self._vision_capable

    @property
    def worker_key(self) -> str | None:
        return self._worker_key

    async def _prepare_hop(self, body: dict[str, Any]) -> tuple[str, dict[str, Any], dict]:
        """``(worker_key, backend_body, admission_kwargs)`` for one hop."""
        hop_state = SimpleNamespace()
        profile, state = await resolve_profile(
            self._model_ref,
            self._model_manager,
            self._profile_registry,
            user=self._user,
            request_body=body,
            router_resolver=self._router_resolver,
            request_state=hop_state,
        )
        if self._worker_key is None:
            # Lazy invoker (Realtime): the first hop tells which worker this
            # run uses and whether it sees images.
            self._worker_key = state.model_id
            self._vision_capable = bool(getattr(state.capabilities, "vision", False))
        merged = merge_profile_defaults(profile, body)
        backend_body = to_backend_body(state, merged)
        admission: dict[str, Any] = {}
        if self._user is not None:
            kv_capacity, kv_tokens = fairness_kv_budget(
                state,
                required_tokens=getattr(hop_state, "runtime_required_tokens", None),
                effective_context=getattr(hop_state, "runtime_effective_context", None),
                reservation_tokens=getattr(hop_state, "runtime_kv_reservation_tokens", None),
            )
            admission = {
                "user_key": fairness_user_key(self._user),
                "slots": fairness_slots(state),
                "is_batch": self._is_batch,
            }
            if kv_capacity is not None:
                admission["kv_capacity_tokens"] = kv_capacity
                admission["kv_tokens"] = kv_tokens
        return state.model_id, backend_body, admission

    async def forward(self, body: dict[str, Any]) -> dict[str, Any]:
        worker_key, backend_body, admission = await self._prepare_hop({**body, "stream": False})
        try:
            return await self._worker_pool.forward_request(
                worker_key, "/v1/chat/completions", backend_body, **admission
            )
        except httpx.HTTPStatusError as exc:
            raise_upstream_http_error(exc)
            raise

    async def forward_stream(self, body: dict[str, Any]) -> AsyncIterator[bytes]:
        worker_key, backend_body, admission = await self._prepare_hop({**body, "stream": True})
        async for chunk in self._worker_pool.forward_stream(
            worker_key, "/v1/chat/completions", backend_body, **admission
        ):
            yield chunk

    @asynccontextmanager
    async def acquire_run_lease(self) -> AsyncIterator[None]:
        """Mark the worker as in-flight for the lifetime of the agent run.

        The per-hop ``begin_request``/``end_request`` pair tracked by
        :mod:`ocabra.stats.collector` only covers individual LLM calls. While
        the agent is between hops (running tools, waiting on subagents), the
        in-flight counter is zero and the idle watchdog can evict the model.
        Holding an additional lease for the whole run keeps ``is_busy`` true
        end-to-end.
        """
        if self._worker_key is None:
            # Lazy invoker before its first hop: nothing to hold yet (in
            # Realtime the session already holds its LLM).
            yield
            return
        request_id = self._model_manager.begin_request(self._worker_key, user=self._user)
        try:
            yield
        finally:
            try:
                self._model_manager.end_request(self._worker_key, request_id)
            except Exception as exc:  # noqa: BLE001 - never break the agent flow
                logger.warning(
                    "agent_run_lease_release_failed",
                    worker_key=self._worker_key,
                    error=str(exc),
                )


def lazy_invoker_for_agent(
    agent: AgentSpec,
    *,
    model_manager: ModelManager,
    profile_registry: ProfileRegistry,
    user: UserContext,
    worker_pool,
    router_resolver=None,
) -> ProfileWorkerInvoker:
    """An invoker that resolves (and loads) the agent's model at its first hop.

    For Realtime: ``build_invoker_for_agent`` resolves the model up front,
    which also loads it, so the WebSocket waited for the LLM before the
    session even started and the STT/TTS only began loading afterwards
    (2026-12-09: ~1.5 min behind another client's ornith load). The session
    loads its LLM in the background itself; access to the base model is
    checked by the Realtime handler.
    """
    model_ref = agent.profile_id or agent.base_model_id
    if not model_ref:
        raise _openai_error(
            f"Agent '{agent.slug}' has no base model configured.",
            "invalid_request_error",
            param="model",
            code="agent_misconfigured",
            status_code=500,
        )
    return ProfileWorkerInvoker(
        worker_pool=worker_pool,
        model_ref=model_ref,
        worker_key=None,
        vision_capable=False,
        model_manager=model_manager,
        profile_registry=profile_registry,
        router_resolver=router_resolver,
        user=user,
    )


async def build_invoker_for_agent(
    agent: AgentSpec,
    *,
    model_manager: ModelManager,
    profile_registry: ProfileRegistry,
    user: UserContext,
    worker_pool,
    router_resolver=None,
    is_batch: bool = False,
) -> ProfileWorkerInvoker:
    """Resolve the agent's base model/profile and wrap it in a worker invoker.

    The first resolution happens here so that a missing or forbidden model
    fails before the run starts (404 compatible with the OpenAI endpoint) and
    the run lease has a worker to hold; each hop resolves again with its own
    body (see :class:`ProfileWorkerInvoker`).
    """
    model_ref = agent.profile_id or agent.base_model_id
    if not model_ref:
        raise _openai_error(
            f"Agent '{agent.slug}' has no base model configured.",
            "invalid_request_error",
            param="model",
            code="agent_misconfigured",
            status_code=500,
        )
    _profile, state = await resolve_profile(
        model_ref,
        model_manager,
        profile_registry,
        user=user,
        router_resolver=router_resolver,
    )
    return ProfileWorkerInvoker(
        worker_pool=worker_pool,
        model_ref=model_ref,
        worker_key=state.model_id,
        vision_capable=bool(getattr(state.capabilities, "vision", False)),
        model_manager=model_manager,
        profile_registry=profile_registry,
        router_resolver=router_resolver,
        user=user,
        is_batch=is_batch,
    )


def extract_per_request_headers(request: Request) -> dict[str, str]:
    """Return all ``x-mcp-*`` headers (used to forward auth to MCP servers)."""
    out: dict[str, str] = {}
    for raw_key, value in request.headers.items():
        key_lower = raw_key.lower()
        if key_lower.startswith("x-mcp-"):
            out[key_lower] = value
    return out


def parse_allowed_tools_header(value: str | None) -> list[str] | None:
    """Parse ``x-ocabra-allowed-tools: t1,t2`` into a list (or ``None``)."""
    if value is None:
        return None
    items = [t.strip() for t in value.split(",")]
    cleaned = [t for t in items if t]
    return cleaned if cleaned else None


def build_subagent_runner(
    executor: AgentExecutor,
    *,
    model_manager: ModelManager,
    profile_registry: ProfileRegistry,
    user: UserContext,
    worker_pool,
    router_resolver=None,
    is_batch: bool = False,
):
    """Return a closure that resolves and runs child agents on demand.

    A child runs unattended inside its parent's tool call, so it only runs if
    its own ``require_approval`` is ``never``: a child configured to ask before
    using its tools refuses the delegation (``PermissionError``, which the
    parent's model receives as the tool's error) instead of having that
    setting silently overridden, as happened up to 0.179.
    """

    async def _run_subagent(
        child_slug: str,
        args: dict[str, Any],
        user_ctx: UserContext,
        agent_chain: tuple[UUID, ...],
        per_request_headers: dict[str, str] | None,
        per_request_allowed_tools: list[str] | None,
        *,
        parent_reasoning: dict[str, Any] | None = None,
        parent_sampling: dict[str, Any] | None = None,
        tree_budget: AgentTreeBudget | None = None,
        progress_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentExecutorResult:
        del user_ctx  # the outer request user is the authority for resolution
        from ocabra.database import AsyncSessionLocal

        async with AsyncSessionLocal() as session:
            child = await resolve_agent(f"agent/{child_slug}", session, user=user)
        if child is None:
            raise ValueError(f"subagent_not_found:{child_slug}")
        if child.id in agent_chain:
            raise ValueError(f"subagent_cycle:{child_slug}")
        if child.require_approval != REQUIRE_APPROVAL_NEVER:
            raise PermissionError(
                f"Subagent '{child_slug}' requires human approval before using its tools, "
                "so it cannot run unattended as a delegate. Do the task another way or "
                "ask the user to invoke that agent directly."
            )
        invoker = await build_invoker_for_agent(
            child,
            model_manager=model_manager,
            profile_registry=profile_registry,
            user=user,
            worker_pool=worker_pool,
            router_resolver=router_resolver,
            is_batch=is_batch,
        )
        messages = [{"role": "user", "content": str(args.get("task") or "").strip()}]
        context = str(args.get("context") or "").strip()
        if context:
            messages[0]["content"] = f"{messages[0]['content']}\n\nContext:\n{context}"
        # ``subagent_reasoning``: "inherit" thinks at the level of the agent
        # that delegates (when it has one; else the child's own), "own" uses
        # the child's request_defaults / its model's default. Until 0.192 a
        # child always started from its own, so a voice turn at ``low`` could
        # delegate to a child thinking at the global ``medium``.
        options: dict[str, Any] = {}
        if getattr(child, "subagent_reasoning", "inherit") != "own" and parent_reasoning:
            options = dict(parent_reasoning)
        # Sampling and output cap the caller asked for (temperature,
        # max_tokens…; executor.SAMPLING_KEYS) always reach the child, as its
        # own request: they win over its request_defaults. Until 0.218 a child
        # used its own whatever the request said.
        options.update(parent_sampling or {})
        return await executor.run(
            child,
            messages,
            options,
            user,
            invoker,
            per_request_headers=per_request_headers,
            per_request_allowed_tools=per_request_allowed_tools,
            require_approval_override=REQUIRE_APPROVAL_NEVER,
            _agent_chain=agent_chain,
            _tree_budget=tree_budget,
            _progress_sink=progress_sink,
        )

    return _run_subagent
