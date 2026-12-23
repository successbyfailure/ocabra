"""AgentExecutor — the tool-loop runtime for ``model="agent/<slug>"``.

This module is the entry point used by the OpenAI / Ollama chat endpoints once
:func:`ocabra.agents.resolver.resolve_agent` returns a non-``None``
:class:`AgentSpec`.  It owns:

* The OpenAI ↔ MCP tool translation (delegated to :mod:`ocabra.agents.translation`).
* Allowlist intersection (server, agent, per-request header).
* JSON-Schema validation of arguments before invoking the MCP tool.
* Parallel tool execution with a global concurrency cap.
* Per-hop request stats with ``parent_request_id`` linkage.
* Per-tool ``tool_call_stats`` rows (with redacted args).
* The two-turn ``require_approval=always`` handshake.
* Streaming variant: every hop streamed token by token from the worker, with
  ``tool_calls`` reassembled from their fragments, plus opt-in
  ``ocabra.tool_*`` events between hops.
* Caller tools (the request's ``tools``) returned to the client under their
  own names with ``finish_reason: "tool_calls"``.

Plan: docs/archive/agents-mcp-plan.md — Fase 2 + Fase 3.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

import structlog
from fastapi import HTTPException

from ocabra.agents.mcp_client import MCPTool, MCPToolResult
from ocabra.agents.mcp_registry import MCPRegistry
from ocabra.agents.resolver import AgentSpec
from ocabra.agents.result_store import (
    NOTICE_RESERVE_BYTES,
    READ_DEFAULT_BYTES,
    READ_HEADER_RESERVE_BYTES,
    READ_MAX_BYTES,
    READ_TOOL_NAME,
    ToolResultStore,
    read_tool_schema,
    truncation_notice,
    utf8_head,
)
from ocabra.agents.subagent_tasks import SubagentTaskManager, get_subagent_task_manager
from ocabra.agents.trace import (
    AgentRunTrace,
    HopStat,
    ToolStat,
    current_trace,
    write_hop,
    write_tools,
)
from ocabra.agents.translation import (
    DEFAULT_REDACT_FIELDS,
    mcp_result_to_openai_message,
    mcp_tool_to_openai,
    parse_openai_tool_call,
    redact_args,
    result_text,
    sanitize_openai_function_name,
    summarise_result,
)
from ocabra.agents.tree_budget import AgentTreeBudget
from ocabra.api._deps_auth import UserContext
from ocabra.config import settings
from ocabra.core.param_aliases import without_shadowed_aliases

logger = structlog.get_logger(__name__)


REQUIRE_APPROVAL_NEVER = "never"
REQUIRE_APPROVAL_ALWAYS = "always"
SUBAGENT_TOOL_PREFIX = "delegate_"
SUBAGENT_SPAWN_TOOL_PREFIX = "spawn_"
SUBAGENT_LIST_TOOL_NAME = "list_subagents"
SUBAGENT_CHECK_TOOL_NAME = "check_subagent"
SUBAGENT_COLLECT_TOOL_NAME = "collect_subagent"
SUBAGENT_CANCEL_TOOL_NAME = "cancel_subagent"
SUBAGENT_MAX_DEPTH = 8

# Interval between SSE keepalive comments emitted while a tool gather (which
# may include a long-running subagent) is in flight. Must be smaller than the
# typical proxy / browser idle timeout (~30 s for many CDN defaults).
_KEEPALIVE_INTERVAL_S = 10.0
# How long a cancelled tool batch gets to run its cleanup (closing MCP
# sessions, terminating stdio servers) before we stop waiting for it.
_TOOL_CANCEL_GRACE_S = 5.0


# ── Result payloads ────────────────────────────────────────────


@dataclass
class ToolCallRecord:
    """Persisted record of one tool invocation inside the loop."""

    alias: str
    tool_name: str
    args_redacted: dict[str, Any]
    duration_ms: int
    status: str  # ok | timeout | schema_error | mcp_error
    error: str | None
    hop_index: int
    result_summary: str | None
    server_id: uuid.UUID | None = None
    # When ``alias == "agent"`` this carries the records of every tool the
    # subagent executed inside its own loop, so the parent can surface the
    # nested trace to the UI without leaking it into ``tool_call_stats`` (those
    # rows are already persisted by the child executor with parent_request_id).
    child_tool_calls: list[ToolCallRecord] = field(default_factory=list)


@dataclass
class AgentExecutorResult:
    """Result of a non-streaming :meth:`AgentExecutor.run` invocation."""

    openai_response: dict[str, Any]
    hops_used: int
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    stop_reason: str | None = None


@dataclass
class ToolTarget:
    """Resolved execution target for one exposed tool."""

    kind: Literal[
        "mcp",
        "subagent",
        "subagent_spawn",
        "subagent_list",
        "subagent_check",
        "subagent_collect",
        "subagent_cancel",
        "result_read",
    ]
    public_name: str
    alias: str
    tool_name: str
    mcp_tool: MCPTool | None = None
    subagent_slug: str | None = None


# ── Worker contract ────────────────────────────────────────────


class WorkerInvoker:
    """Minimal callable surface used by the executor to talk to the LLM.

    Stream B mocks this in tests.  In production, the chat endpoint wires up
    a concrete instance backed by ``WorkerPool.forward_request`` /
    ``forward_stream`` plus the same profile-resolution logic the
    non-agent path uses (see ``api/openai/chat.py``).
    """

    async def forward(self, body: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    async def forward_stream(self, body: dict[str, Any]) -> AsyncIterator[bytes]:
        """Stream one hop as OpenAI SSE bytes.

        Default: run the hop with :meth:`forward` and replay the answer as the
        equivalent SSE, so an invoker that only knows non-streaming (test
        doubles, simple adapters) still works with ``run_stream``.
        """
        response = await self.forward({**body, "stream": False})
        for piece in _response_as_sse(response):
            yield piece

    @property
    def vision_capable(self) -> bool:
        return False

    def acquire_run_lease(self):
        """Hold the underlying model busy for the duration of a run.

        Default implementation is a no-op (used by mocks and any invoker that
        does not need busy-tracking). Real implementations — see
        :class:`ocabra.agents.chat_glue.ProfileWorkerInvoker` — return an async
        context manager that increments the in-flight counter on entry and
        decrements it on exit, so the idle eviction watchdog cannot desalojate
        the worker mid-loop.
        """
        return contextlib.nullcontext()


# ── Internal helpers ───────────────────────────────────────────


async def _cancel_and_drain(task: asyncio.Future[Any]) -> None:
    """Cancel *task* and wait up to ``_TOOL_CANCEL_GRACE_S`` for it to unwind.

    Used when the caller of a streaming run goes away while tools are still
    executing. ``asyncio.wait`` never raises, so this is safe to call from a
    ``finally`` that is already propagating ``CancelledError``/``GeneratorExit``.
    """
    task.cancel()
    await asyncio.wait({task}, timeout=_TOOL_CANCEL_GRACE_S)
    if task.done() and not task.cancelled():
        # Retrieve the exception so asyncio does not log "never retrieved".
        task.exception()


# What a subagent with ``subagent_reasoning="inherit"`` takes from the agent
# that delegates to it: the reasoning level in force in that request (the
# caller's value, else the parent agent's request_defaults).
REASONING_KEYS = ("reasoning_effort", "reasoning_budget")


def _reasoning_options(options: dict[str, Any]) -> dict[str, Any]:
    return {k: options[k] for k in REASONING_KEYS if options.get(k) is not None}


# What every subagent takes from the request that reached the agent delegating
# to it: the sampling and output cap the caller asked for. Only what the
# request carries explicitly — the parent agent's or profile's own defaults
# are not "the request" — and never ``stop``/``response_format``/``tools``/
# ``tool_choice``, which shape the answer rather than how it is sampled. The
# child receives them as its own request, so they win over its
# ``request_defaults`` and travel on to its own subagents.
SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "repeat_penalty",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "max_tokens",
    "max_completion_tokens",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_penalty_last_n",
    "xtc_probability",
    "xtc_threshold",
)


def _sampling_options(request_options: dict[str, Any]) -> dict[str, Any]:
    return {k: request_options[k] for k in SAMPLING_KEYS if request_options.get(k) is not None}


def _trim_subagent_output(text: str, max_bytes: int) -> str:
    """Bound a subagent answer to *max_bytes* UTF-8 bytes, with a visible marker.

    The child's answer becomes a tool message in the parent's context; an
    unbounded answer can blow the parent's context window on the next hop.
    """
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    marker = f"\n\n[subagent output truncated: original was {len(encoded)} bytes]"
    budget = max(0, max_bytes - len(marker.encode("utf-8")))
    return encoded[:budget].decode("utf-8", errors="ignore") + marker


def _intersect(*allowlists: list[str] | None) -> list[str] | None:
    """Intersect any number of allowlists.  ``None`` means "everything"."""
    effective: set[str] | None = None
    for allow in allowlists:
        if allow is None:
            continue
        as_set = set(allow)
        effective = as_set if effective is None else effective & as_set
    if effective is None:
        return None
    return sorted(effective)


def _validate_args(
    schema: dict[str, Any] | None,
    args: dict[str, Any],
) -> str | None:
    """Validate ``args`` against ``schema`` using :mod:`jsonschema`.

    Returns ``None`` on success or an error message string on failure.  Failures
    must be surfaced to the LLM as a tool message rather than raised, so the
    caller turns a non-None return into a :class:`MCPToolResult` with
    ``is_error=True`` and ``status="schema_error"``.
    """
    if not schema:
        return None
    try:
        import jsonschema
    except ImportError:  # pragma: no cover - dep is in pyproject
        if schema.get("type") == "object" and not isinstance(args, dict):
            return "schema_error: expected object arguments"
        required = schema.get("required") or []
        if isinstance(required, list):
            for key in required:
                if key not in args:
                    return f"schema_error: '{key}' is a required property"
        return None
    try:
        jsonschema.validate(instance=args, schema=schema)
    except jsonschema.ValidationError as exc:
        return f"schema_error: {exc.message}"
    except jsonschema.SchemaError as exc:
        return f"schema_definition_error: {exc.message}"
    return None


def _ensure_system_prompt(
    messages: list[dict[str, Any]], system_prompt: str
) -> list[dict[str, Any]]:
    """Inject *system_prompt* into ``messages`` according to the plan rules.

    * If there is no leading system message, prepend one.
    * If there is, prepend ``system_prompt`` to it joined by ``\\n\\n``.
    * If ``system_prompt`` is empty, the messages are returned unchanged.
    """
    if not system_prompt:
        return list(messages)
    new_messages = list(messages)
    if (
        new_messages
        and isinstance(new_messages[0], dict)
        and new_messages[0].get("role") == "system"
    ):
        existing = new_messages[0]
        existing_content = existing.get("content") or ""
        # Preserve list-style content (vision parts) by stringifying for the prepend.
        if isinstance(existing_content, list):
            text_parts = [
                part.get("text", "")
                for part in existing_content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            existing_text = "\n".join(p for p in text_parts if p)
            new_text = f"{system_prompt}\n\n{existing_text}".rstrip()
            new_messages[0] = {**existing, "content": new_text}
        else:
            joined = f"{system_prompt}\n\n{existing_content}".rstrip()
            new_messages[0] = {**existing, "content": joined}
        return new_messages
    return [{"role": "system", "content": system_prompt}, *new_messages]


def _resolve_require_approval(agent_value: str, header_value: str | None) -> str:
    """Apply the override rule: header may not relax the agent's restrictivity.

    Restrictivity ranking: ``always`` > ``never``.  ``always`` -> ``never``
    via header is rejected (we silently keep the agent's value).  ``never`` ->
    ``always`` via header is accepted.
    """
    if not header_value:
        return agent_value
    header_value = header_value.strip().lower()
    if header_value not in (REQUIRE_APPROVAL_NEVER, REQUIRE_APPROVAL_ALWAYS):
        return agent_value
    if agent_value == REQUIRE_APPROVAL_ALWAYS and header_value == REQUIRE_APPROVAL_NEVER:
        # Caller cannot weaken the agent's restrictivity.
        return agent_value
    return header_value


def _build_caller_tool(tool: dict[str, Any]) -> dict[str, Any]:
    """Namespace a caller-provided tool with the ``caller_`` prefix."""
    fn = tool.get("function") or {}
    if not isinstance(fn, dict):
        return tool
    name = fn.get("name") or "tool"
    namespaced = sanitize_openai_function_name(f"caller_{name}")
    new_fn = {**fn, "name": namespaced}
    return {**tool, "function": new_fn}


def _make_subagent_tool_name(slug: str) -> str:
    """Return a stable OpenAI-safe function name for a child agent slug."""
    base = sanitize_openai_function_name(f"{SUBAGENT_TOOL_PREFIX}{slug}")
    if "." not in slug:
        return base
    suffix = uuid.uuid5(uuid.NAMESPACE_URL, f"ocabra-subagent:{slug}").hex[:8]
    trimmed = base[: max(1, 64 - 9)]
    return f"{trimmed}_{suffix}"


def _make_subagent_spawn_tool_name(slug: str) -> str:
    """Return a stable OpenAI-safe name for non-blocking delegation."""
    base = sanitize_openai_function_name(f"{SUBAGENT_SPAWN_TOOL_PREFIX}{slug}")
    if "." not in slug:
        return base
    suffix = uuid.uuid5(uuid.NAMESPACE_URL, f"ocabra-subagent-spawn:{slug}").hex[:8]
    trimmed = base[: max(1, 64 - 9)]
    return f"{trimmed}_{suffix}"


def _subagent_parameters_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "Task or question for the subagent.",
            },
            "context": {
                "type": "string",
                "description": "Optional supporting context for the subagent.",
            },
        },
        "required": ["task"],
        "additionalProperties": False,
    }


def _build_subagent_tool(agent: AgentSpec, child_slug: str) -> dict[str, Any]:
    """Expose a child agent as a synthetic function tool."""
    child_name = agent.subagent_names.get(child_slug, child_slug)
    child_desc = agent.subagent_descriptions.get(child_slug)
    description = f"Delegate work to subagent '{child_name}' (agent/{child_slug})."
    if child_desc:
        description = f"{description} {child_desc}"
    return {
        "type": "function",
        "function": {
            "name": _make_subagent_tool_name(child_slug),
            "description": description,
            "parameters": _subagent_parameters_schema(),
        },
    }


def _build_subagent_spawn_tool(agent: AgentSpec, child_slug: str) -> dict[str, Any]:
    """Expose a child as a background task that returns a mailbox id."""
    child_name = agent.subagent_names.get(child_slug, child_slug)
    child_desc = agent.subagent_descriptions.get(child_slug)
    description = (
        f"Start subagent '{child_name}' (agent/{child_slug}) without waiting. "
        f"Returns a task_id; use {SUBAGENT_CHECK_TOOL_NAME} later to retrieve its result."
    )
    if child_desc:
        description = f"{description} {child_desc}"
    return {
        "type": "function",
        "function": {
            "name": _make_subagent_spawn_tool_name(child_slug),
            "description": description,
            "parameters": _subagent_parameters_schema(),
        },
    }


def _subagent_task_control_schema(*, allow_wait: bool = False) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "task_id": {
            "type": "string",
            "pattern": "^agt_[0-9a-f]{32}$",
            "description": "Opaque task id returned by a spawn_* tool.",
        }
    }
    if allow_wait:
        properties["wait_seconds"] = {
            "type": "number",
            "minimum": 0,
            "maximum": 600,
            "description": "Maximum time to wait; the background task continues on timeout.",
        }
    return {
        "type": "object",
        "properties": properties,
        "required": ["task_id"],
        "additionalProperties": False,
    }


def _build_subagent_control_tool(name: str) -> dict[str, Any]:
    if name == SUBAGENT_LIST_TOOL_NAME:
        description = (
            "List this user's recent spawned subagent tasks and their status. "
            f"Use {SUBAGENT_CHECK_TOOL_NAME} with a task_id to retrieve one result."
        )
        schema = {"type": "object", "properties": {}, "additionalProperties": False}
    elif name == SUBAGENT_CHECK_TOOL_NAME:
        description = (
            "Check a previously spawned subagent task. Returns immediately with its status and, "
            "when completed, its result. Do useful independent work before checking a running task."
        )
        schema = _subagent_task_control_schema()
    elif name == SUBAGENT_COLLECT_TOOL_NAME:
        description = (
            "Wait for a spawned subagent and return its result. Use this when the next step "
            "depends on the child: the parent releases its model while waiting."
        )
        schema = _subagent_task_control_schema(allow_wait=True)
    else:
        description = "Cancel a previously spawned subagent task owned by this user."
        schema = _subagent_task_control_schema()
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": schema,
        },
    }


def _allocate_tool_name(raw: str, identity: str, used: set[str]) -> str:
    """Allocate one deterministic OpenAI-safe name without overwriting lookup entries."""
    candidate = sanitize_openai_function_name(raw)
    if candidate not in used:
        used.add(candidate)
        return candidate
    suffix = uuid.uuid5(uuid.NAMESPACE_URL, f"ocabra-tool:{identity}").hex[:8]
    candidate = f"{candidate[:55]}_{suffix}"
    counter = 2
    while candidate in used:
        tail = f"_{suffix}_{counter}"
        candidate = f"{sanitize_openai_function_name(raw)[: 64 - len(tail)]}{tail}"
        counter += 1
    used.add(candidate)
    return candidate


def _last_message_role(messages: list[dict[str, Any]]) -> str | None:
    if not messages:
        return None
    last = messages[-1]
    if not isinstance(last, dict):
        return None
    return last.get("role")


def _extract_message(response: dict[str, Any]) -> dict[str, Any] | None:
    choices = response.get("choices") or []
    if not choices:
        return None
    msg = choices[0].get("message")
    return msg if isinstance(msg, dict) else None


def _finish_reason(response: dict[str, Any]) -> str | None:
    choices = response.get("choices") or []
    if not choices:
        return None
    return choices[0].get("finish_reason")


# ── Stats persistence helpers ──────────────────────────────────


def _tool_stats(agent_id: uuid.UUID, records: Iterable[ToolCallRecord]) -> list[ToolStat]:
    return [
        ToolStat(
            agent_id=agent_id,
            alias=rec.alias,
            tool_name=rec.tool_name,
            args_redacted=rec.args_redacted,
            result_summary=rec.result_summary,
            duration_ms=rec.duration_ms,
            status=rec.status,
            error=rec.error,
            hop_index=rec.hop_index,
        )
        for rec in records
    ]


# ── Agent executor ─────────────────────────────────────────────


@dataclass
class _LoopSetup:
    """Estado compartido que ``run`` y ``run_stream`` calculan igual antes de
    entrar en el bucle de hops (herramientas, opciones fusionadas, modelo…)."""

    agent_chain: tuple[uuid.UUID, ...]
    lookup: dict[str, ToolTarget]
    all_tools: list[dict[str, Any]]
    require_approval: str
    tool_choice: Any
    loop_messages: list[dict[str, Any]]
    merged_options: dict[str, Any]
    agent_id: uuid.UUID
    trace: AgentRunTrace | None
    base_model: str
    public_model: str
    max_tool_hops: int
    tree_budget: AgentTreeBudget
    # Muestreo que trae la petición (sin los defaults del agente): lo heredan
    # los subagentes.
    request_sampling: dict[str, Any] = field(default_factory=dict)
    # Resultados de herramienta cortados de esta ejecución (agentes-voz#3):
    # solo en memoria, se vacía al acabar ``run``/``run_stream``.
    result_store: ToolResultStore | None = None
    # Nombre libre para ``read_tool_result``; la herramienta solo se ofrece
    # cuando ``result_store`` tiene algo.
    read_tool_name: str = READ_TOOL_NAME
    # Funciones del cliente: nombre con prefijo ``caller_`` → nombre original.
    caller_names: dict[str, str] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)


@dataclass
class _HopOutcome:
    """Resultado de un hop del LLM, común a las dos vías."""

    response: dict[str, Any]
    assistant_msg: dict[str, Any]
    tool_calls: list[dict[str, Any]]
    usage: dict[str, Any]
    content_text: str
    finish_reason: str | None


class AgentHopError(RuntimeError):
    """El backend cortó un hop en streaming con un error en banda."""

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


class ChatStreamAccumulator:
    """Reconstruye un hop a partir del SSE del worker.

    Va devolviendo los trozos de texto y de razonamiento según llegan (para
    reenviarlos al cliente al momento) y junta las ``tool_calls`` por
    ``index``: el primer fragmento trae ``id`` y nombre, los siguientes solo
    trozos de ``arguments``.
    """

    def __init__(self) -> None:
        self._buf = b""
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.reasoning_key = "reasoning_content"
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] = {}
        self.done = False

    def feed(self, chunk: bytes) -> list[dict[str, str]]:
        """Procesa bytes del stream; devuelve los deltas visibles (texto/razonamiento)."""
        out: list[dict[str, str]] = []
        self._buf += chunk
        while b"\n" in self._buf:
            raw, self._buf = self._buf.split(b"\n", 1)
            line = raw.rstrip(b"\r").decode("utf-8", errors="ignore")
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str:
                continue
            if data_str == "[DONE]":
                self.done = True
                continue
            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            err = data.get("error")
            if err:
                if isinstance(err, dict):
                    raise AgentHopError(str(err.get("message") or err), err.get("code"))
                raise AgentHopError(str(err))
            if isinstance(data.get("usage"), dict):
                self.usage = data["usage"]
            for choice in data.get("choices") or []:
                if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                    continue
                delta = choice.get("delta") or {}
                text = delta.get("content")
                if isinstance(text, str) and text:
                    self.content.append(text)
                    out.append({"content": text})
                for key in ("reasoning_content", "reasoning"):
                    piece = delta.get(key)
                    if isinstance(piece, str) and piece:
                        self.reasoning_key = key
                        self.reasoning.append(piece)
                        out.append({key: piece})
                        break
                for frag in delta.get("tool_calls") or []:
                    if not isinstance(frag, dict):
                        continue
                    idx = int(frag.get("index", len(self.tool_calls)) or 0)
                    slot = self.tool_calls.setdefault(
                        idx,
                        {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if frag.get("id"):
                        slot["id"] = frag["id"]
                    fn = frag.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        slot["function"]["arguments"] += args
                    elif isinstance(args, dict):
                        slot["function"]["arguments"] += json.dumps(args, ensure_ascii=False)
                if choice.get("finish_reason"):
                    self.finish_reason = choice["finish_reason"]
        return out

    def response(self) -> dict[str, Any]:
        """El hop como respuesta OpenAI no-stream (la que entiende el bucle)."""
        msg: dict[str, Any] = {"role": "assistant", "content": "".join(self.content)}
        if self.reasoning:
            msg[self.reasoning_key] = "".join(self.reasoning)
        calls = []
        for idx in sorted(self.tool_calls):
            call = self.tool_calls[idx]
            if not call["id"]:
                call["id"] = f"call_{uuid.uuid4().hex[:24]}"
            calls.append(call)
        if calls:
            msg["tool_calls"] = calls
        finish = self.finish_reason or ("tool_calls" if calls else "stop")
        return {
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": self.usage or None,
        }


def _response_as_sse(response: dict[str, Any]) -> list[bytes]:
    """Una respuesta no-stream convertida en el SSE equivalente (dos trozos)."""
    msg = _extract_message(response) or {}
    delta: dict[str, Any] = {"role": "assistant"}
    if msg.get("content"):
        delta["content"] = msg["content"]
    for key in ("reasoning_content", "reasoning"):
        if msg.get(key):
            delta[key] = msg[key]
            break
    if msg.get("tool_calls"):
        delta["tool_calls"] = [
            {**tc, "index": i} for i, tc in enumerate(msg["tool_calls"]) if isinstance(tc, dict)
        ]
    final: dict[str, Any] = {
        "choices": [{"index": 0, "delta": {}, "finish_reason": _finish_reason(response) or "stop"}]
    }
    if response.get("usage"):
        final["usage"] = response["usage"]
    return [
        _sse_chunk({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}),
        _sse_chunk(final),
        b"data: [DONE]\n\n",
    ]


def _add_usage(total: dict[str, int], usage: dict[str, Any] | None) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = (usage or {}).get(key)
        if isinstance(value, int):
            total[key] = total.get(key, 0) + value


def _rename_tool_calls(
    tool_calls: list[dict[str, Any]], names: dict[str, str]
) -> list[dict[str, Any]]:
    """Copia de ``tool_calls`` con los nombres cambiados según ``names``."""
    renamed = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict) and fn.get("name") in names:
            tc = {**tc, "function": {**fn, "name": names[fn["name"]]}}
        renamed.append(tc)
    return renamed


class _RunLease:
    """The worker's run lease (``WorkerInvoker.acquire_run_lease``), which can be
    let go while the agent waits for its subagents.

    The lease keeps the parent's model busy for the whole run so it is not
    evicted between hops. While a subagent runs the parent generates nothing,
    and if the child's model needs the same card the child's load waits for
    the parent's model to drain while the parent waits for the child: a
    deadlock until the drain timeout (2026-12-08: an agent on
    ``recomendado-sota`` → ornith delegating to a gemma4:26b subagent hung
    5 min). Released for that wait and taken back after; if the parent's
    model was evicted meanwhile, its next hop loads it again.
    """

    def __init__(self, worker: WorkerInvoker) -> None:
        self._worker = worker
        self._cm: Any = None

    async def acquire(self) -> None:
        if self._cm is None:
            cm = self._worker.acquire_run_lease()
            await cm.__aenter__()
            self._cm = cm

    async def release(self) -> None:
        if self._cm is not None:
            cm, self._cm = self._cm, None
            await cm.__aexit__(None, None, None)


@contextlib.asynccontextmanager
async def _run_lease(worker: WorkerInvoker) -> AsyncIterator[_RunLease]:
    lease = _RunLease(worker)
    await lease.acquire()
    try:
        yield lease
    finally:
        await lease.release()


class AgentExecutor:
    """Orchestrate the tool-loop for one agent invocation.

    The executor is stateless across requests; one instance can be reused as
    long as the underlying ``MCPRegistry`` is the process-wide singleton.
    """

    def __init__(
        self,
        registry: MCPRegistry,
        *,
        subagent_runner: Callable[
            [
                str,
                dict[str, Any],
                UserContext,
                tuple[uuid.UUID, ...],
                dict[str, str] | None,
                list[str] | None,
            ],
            Awaitable[AgentExecutorResult],
        ]
        | None = None,
        max_concurrent_tool_calls: int | None = None,
        result_max_bytes: int | None = None,
        redact_fields: list[str] | tuple[str, ...] = DEFAULT_REDACT_FIELDS,
        subagent_timeout_seconds: float | None = None,
        subagent_result_max_bytes: int | None = None,
        subagent_task_manager: SubagentTaskManager | None = None,
        result_store_max_bytes: int | None = None,
    ) -> None:
        self._registry = registry
        self._subagent_runner = subagent_runner
        self._max_concurrency = max(
            1,
            max_concurrent_tool_calls
            if max_concurrent_tool_calls is not None
            else settings.mcp_max_concurrent_tool_calls,
        )
        self._result_max_bytes = (
            result_max_bytes if result_max_bytes is not None else settings.mcp_result_max_bytes
        )
        self._result_store_max_bytes = (
            result_store_max_bytes
            if result_store_max_bytes is not None
            else settings.mcp_result_store_max_bytes
        )
        self._redact_fields = tuple(redact_fields)
        self._subagent_timeout_s = float(
            subagent_timeout_seconds
            if subagent_timeout_seconds is not None
            else settings.agent_subagent_timeout_seconds
        )
        self._subagent_result_max_bytes = (
            subagent_result_max_bytes
            if subagent_result_max_bytes is not None
            else settings.agent_subagent_result_max_bytes
        )
        self._subagent_tasks = subagent_task_manager or get_subagent_task_manager()
        # Anonymous callers may use tasks during one root run, but must never
        # share a mailbox merely because all of them have ``user_id=None``.
        self._anonymous_task_owner = f"anonymous:{uuid.uuid4().hex}"

    # ── Tool inventory + allowlist ───────────────────────────

    async def _load_tools(
        self,
        agent: AgentSpec,
        per_request_allow: list[str] | None,
    ) -> tuple[list[dict[str, Any]], dict[str, ToolTarget]]:
        """Return ``(openai_tools, name → ToolTarget)``.

        Names in ``openai_tools`` follow the ``{alias}_{tool_name}`` namespace.
        Empty ``MCPTool.input_schema`` is normalised to a permissive object
        schema downstream.
        """
        openai_tools: list[dict[str, Any]] = []
        lookup: dict[str, ToolTarget] = {}
        used_names: set[str] = set()

        # Synthetic tools reserve their familiar names first. MCP tools are
        # then disambiguated if an alias/tool pair happens to produce the same
        # public name; no lookup entry is silently overwritten.
        for child_slug in agent.subagent_slugs:
            schema = _build_subagent_tool(agent, child_slug)
            name = _allocate_tool_name(
                schema["function"]["name"], f"delegate:{child_slug}", used_names
            )
            schema["function"]["name"] = name
            openai_tools.append(schema)
            lookup[name] = ToolTarget(
                kind="subagent",
                public_name=name,
                alias="agent",
                tool_name=child_slug,
                subagent_slug=child_slug,
            )
            spawn_schema = _build_subagent_spawn_tool(agent, child_slug)
            spawn_name = _allocate_tool_name(
                spawn_schema["function"]["name"], f"spawn:{child_slug}", used_names
            )
            spawn_schema["function"]["name"] = spawn_name
            openai_tools.append(spawn_schema)
            lookup[spawn_name] = ToolTarget(
                kind="subagent_spawn",
                public_name=spawn_name,
                alias="agent",
                tool_name=child_slug,
                subagent_slug=child_slug,
            )
        if agent.subagent_slugs:
            for name, kind in (
                (SUBAGENT_LIST_TOOL_NAME, "subagent_list"),
                (SUBAGENT_CHECK_TOOL_NAME, "subagent_check"),
                (SUBAGENT_COLLECT_TOOL_NAME, "subagent_collect"),
                (SUBAGENT_CANCEL_TOOL_NAME, "subagent_cancel"),
            ):
                schema = _build_subagent_control_tool(name)
                allocated = _allocate_tool_name(name, f"control:{name}", used_names)
                schema["function"]["name"] = allocated
                openai_tools.append(schema)
                lookup[allocated] = ToolTarget(
                    kind=kind,
                    public_name=allocated,
                    alias="agent",
                    tool_name=name,
                )

        for binding in agent.bindings:
            try:
                tools = await self._registry.get_tools(binding.server_alias)
            except KeyError:
                logger.warning(
                    "agent_executor_alias_not_registered",
                    alias=binding.server_alias,
                    agent_slug=agent.slug,
                )
                continue
            allowed = _intersect(
                binding.server_allowed_tools,
                binding.allowed_tools,
                per_request_allow,
            )
            for tool in tools:
                if allowed is not None and tool.name not in allowed:
                    continue
                schema = mcp_tool_to_openai(binding.server_alias, tool)
                name = _allocate_tool_name(
                    schema["function"]["name"],
                    f"mcp:{binding.server_id}:{binding.server_alias}:{tool.name}",
                    used_names,
                )
                schema["function"]["name"] = name
                openai_tools.append(schema)
                lookup[name] = ToolTarget(
                    kind="mcp",
                    public_name=name,
                    alias=binding.server_alias,
                    tool_name=tool.name,
                    mcp_tool=tool,
                )
        return openai_tools, lookup

    @staticmethod
    def _merge_caller_tools(
        agent_tools: list[dict[str, Any]],
        caller_tools: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        """Append namespaced caller tools, raising 400 on collision."""
        if not caller_tools:
            return agent_tools
        agent_names = {
            (t.get("function") or {}).get("name") for t in agent_tools if isinstance(t, dict)
        }
        merged = list(agent_tools)
        seen_caller: set[str] = set()
        for raw in caller_tools:
            if not isinstance(raw, dict):
                continue
            namespaced = _build_caller_tool(raw)
            name = (namespaced.get("function") or {}).get("name")
            if not name:
                continue
            if name in agent_names:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Caller tool '{name}' collides with an agent-provided tool. "
                        "Caller tools are namespaced as 'caller_*'; agent tools as "
                        "'{alias}_*'."
                    ),
                )
            if name in seen_caller:
                continue
            seen_caller.add(name)
            merged.append(namespaced)
        return merged

    # ── Single tool invocation ───────────────────────────────

    def _subagent_task_owner(self, user_ctx: UserContext) -> str:
        if user_ctx.user_id:
            return f"user:{user_ctx.user_id}"
        return self._anonymous_task_owner

    async def _run_subagent_for_mailbox(
        self,
        *,
        child_slug: str,
        args: dict[str, Any],
        user_ctx: UserContext,
        agent_chain: tuple[uuid.UUID, ...],
        per_request_headers: dict[str, str] | None,
        per_request_allowed_tools: list[str] | None,
        parent_reasoning: dict[str, Any],
        tree_budget: AgentTreeBudget,
        progress_sink: Callable[[dict[str, Any]], None] | None = None,
        parent_sampling: dict[str, Any] | None = None,
    ) -> str:
        """Run one child and reduce its answer to the bounded mailbox payload."""
        if self._subagent_runner is None:
            raise RuntimeError("subagent runner not configured")
        result = await self._subagent_runner(
            child_slug,
            args,
            user_ctx,
            agent_chain,
            per_request_headers,
            per_request_allowed_tools,
            parent_reasoning=parent_reasoning,
            parent_sampling=parent_sampling or {},
            tree_budget=tree_budget,
            progress_sink=progress_sink,
        )
        if result.stop_reason:
            raise RuntimeError(result.stop_reason)
        child_message = _extract_message(result.openai_response) or {}
        child_content = child_message.get("content") or ""
        if isinstance(child_content, list):
            child_content = json.dumps(child_content, ensure_ascii=False)
        return _trim_subagent_output(str(child_content), self._subagent_result_max_bytes)

    @staticmethod
    def _subagent_tool_result(
        *,
        tool_call_id: str,
        payload: str,
        is_error: bool,
        vision_capable: bool,
        tool_name: str,
        args_redacted: dict[str, Any],
        duration_ms: int,
        hop_index: int,
        status: str | None = None,
        error: str | None = None,
    ) -> tuple[dict[str, Any], ToolCallRecord]:
        result = MCPToolResult(content=[{"type": "text", "text": payload}], is_error=is_error)
        message = mcp_result_to_openai_message(tool_call_id, result, vision_capable=vision_capable)
        record = ToolCallRecord(
            alias="agent",
            tool_name=tool_name,
            args_redacted=args_redacted,
            duration_ms=duration_ms,
            status=status or ("mcp_error" if is_error else "ok"),
            error=error,
            hop_index=hop_index,
            result_summary=payload[:512],
        )
        return message, record

    def _bounded_tool_text(
        self, text: str, store: ToolResultStore | None, *, read_tool_name: str
    ) -> str:
        """*text* if it fits in ``mcp_result_max_bytes``; else its head plus a notice.

        The whole text goes to the run's :class:`ToolResultStore` (memory
        only) so ``read_tool_result`` can read the rest. Without a store
        (direct ``_invoke_tool`` callers) the rest is dropped, as before.
        """
        data = text.encode("utf-8", errors="ignore")
        if len(data) <= self._result_max_bytes:
            return text
        head_budget = max(1, self._result_max_bytes - NOTICE_RESERVE_BYTES)
        head, head_bytes = utf8_head(text, head_budget)
        result_id: str | None = None
        retained = 0
        if store is not None:
            result_id, retained = store.put(data, skip=head_bytes)
        return head + truncation_notice(
            tool_name=read_tool_name,
            result_id=result_id,
            head_bytes=head_bytes,
            total_bytes=len(data),
            retained=retained,
        )

    def _read_stored_result(
        self,
        *,
        tool_call_id: str,
        target: ToolTarget,
        args: dict[str, Any],
        store: ToolResultStore | None,
        vision_capable: bool,
        hop_index: int,
        t_start: float,
    ) -> tuple[dict[str, Any], ToolCallRecord]:
        """``read_tool_result``: a byte range of a cut result, or where a text appears.

        The record keeps offsets and sizes only — never the text, nor the
        searched string — so nothing of the result reaches stats or traces.
        """
        limit = max(1, min(READ_MAX_BYTES, self._result_max_bytes - NOTICE_RESERVE_BYTES))
        redacted = {
            k: ("[redacted]" if k == "query" else v)
            for k, v in args.items()
            if k in ("result_id", "offset", "max_bytes", "query")
        }

        def reply(text: str, *, is_error: bool, summary: str) -> tuple[dict, ToolCallRecord]:
            message, record = self._subagent_tool_result(
                tool_call_id=tool_call_id,
                payload=text,
                is_error=is_error,
                vision_capable=vision_capable,
                tool_name=target.tool_name,
                args_redacted=redacted,
                duration_ms=int((time.monotonic() - t_start) * 1000),
                hop_index=hop_index,
                error=summary if is_error else None,
            )
            record.result_summary = summary
            return message, record

        schema = read_tool_schema(target.public_name)["function"]["parameters"]
        if schema_err := _validate_args(schema, args):
            return reply(schema_err, is_error=True, summary="schema_error")
        result_id = str(args["result_id"])
        offset = int(args.get("offset") or 0)
        # The header goes in front of the text and the whole reply must fit in
        # ``limit``: the text gets what the header leaves, so nothing read is
        # cut afterwards and the offsets describe exactly what is returned.
        budget = max(1, limit - READ_HEADER_RESERVE_BYTES)
        if store is None or not store.has_results:
            found = None
        elif args.get("query"):
            found = store.search(result_id, str(args["query"]), offset=offset)
        else:
            want = int(args.get("max_bytes") or READ_DEFAULT_BYTES)
            found = store.read(result_id, offset, min(want, budget))
        if found is None:
            return reply(
                f"tool_result_not_found: no cut result '{result_id}' in this run.",
                is_error=True,
                summary="tool_result_not_found",
            )
        if "matches" in found:
            # Only whole lines that fit; ``more from`` points at the first
            # match left out, so following it never skips one.
            lines: list[str] = []
            used = 0
            more_from = found["more_from_offset"]
            for match in found["matches"]:
                line = f"offset {match['offset']}: {match['context']}"
                size = len(line.encode("utf-8")) + 1
                if used + size > budget:
                    if lines:
                        more_from = match["offset"]
                        break
                    # A single match too long to show: give its offset alone
                    # so the search still moves forward.
                    line = f"offset {match['offset']}: (too long to show; read from here)"
                    size = len(line.encode("utf-8")) + 1
                lines.append(line)
                used += size
            more = f", more from offset {more_from}" if more_from is not None else ""
            header = (
                f"[{result_id}: {len(lines)} matches{more}; "
                f"kept {found['retained_bytes']} of {found['total_bytes']} bytes]"
            )
            body = "\n".join(lines) if lines else "(no matches)"
        else:
            end = found["offset"] + len(found["text"].encode("utf-8"))
            more = (
                f"; next_offset={found['next_offset']}"
                if found["next_offset"] is not None
                else "; end of the kept result"
            )
            header = f"[{result_id}: bytes {found['offset']}-{end} of {found['total_bytes']}{more}]"
            body = found["text"]
        return reply(f"{header}\n{body}", is_error=False, summary=header)

    async def _invoke_tool(
        self,
        *,
        tool_call: dict[str, Any],
        lookup: dict[str, ToolTarget],
        timeout_seconds: float,
        per_request_headers: dict[str, str] | None,
        hop_index: int,
        vision_capable: bool,
        sem: asyncio.Semaphore,
        user_ctx: UserContext,
        agent_chain: tuple[uuid.UUID, ...],
        per_request_allowed_tools: list[str] | None,
        parent_reasoning: dict[str, Any] | None = None,
        tree_budget: AgentTreeBudget | None = None,
        subagent_event_sink: Callable[[dict[str, Any]], None] | None = None,
        parent_sampling: dict[str, Any] | None = None,
        result_store: ToolResultStore | None = None,
    ) -> tuple[dict[str, Any], ToolCallRecord]:
        """Execute one tool_call and return ``(message, record)``.

        Errors are converted to tool messages so the LLM can react in the
        next hop.  Validation failures, MCP timeouts, and MCP errors are all
        captured in the :class:`ToolCallRecord` ``status`` field.
        """
        tool_call_id = str(tool_call.get("id") or "")
        async with sem:
            t_start = time.monotonic()
            try:
                public_name = (tool_call.get("function") or {}).get("name") or ""
                target = lookup.get(public_name)
                if target is None:
                    duration_ms = int((time.monotonic() - t_start) * 1000)
                    err = MCPToolResult(
                        content=[{"type": "text", "text": f"Unknown tool '{public_name}'"}],
                        is_error=True,
                    )
                    msg = mcp_result_to_openai_message(
                        tool_call_id, err, vision_capable=vision_capable
                    )
                    rec = ToolCallRecord(
                        alias="",
                        tool_name=public_name,
                        args_redacted={},
                        duration_ms=duration_ms,
                        status="schema_error",
                        error=f"unknown_tool:{public_name}",
                        hop_index=hop_index,
                        result_summary="unknown_tool",
                    )
                    return msg, rec

                if target.kind == "mcp":
                    alias, mcp_tool_name, mcp_tool = target.alias, target.tool_name, target.mcp_tool
                    try:
                        _parsed_alias, _parsed_name, args = parse_openai_tool_call(tool_call)
                    except ValueError as exc:
                        duration_ms = int((time.monotonic() - t_start) * 1000)
                        err = MCPToolResult(
                            content=[{"type": "text", "text": f"invalid_tool_call: {exc}"}],
                            is_error=True,
                        )
                        msg = mcp_result_to_openai_message(
                            tool_call_id, err, vision_capable=vision_capable
                        )
                        rec = ToolCallRecord(
                            alias=alias,
                            tool_name=mcp_tool_name,
                            args_redacted={},
                            duration_ms=duration_ms,
                            status="schema_error",
                            error=str(exc),
                            hop_index=hop_index,
                            result_summary="invalid_tool_call",
                        )
                        return msg, rec

                    redacted = redact_args(args, list(self._redact_fields))
                    schema_err = _validate_args(mcp_tool.input_schema if mcp_tool else None, args)
                    if schema_err is not None:
                        duration_ms = int((time.monotonic() - t_start) * 1000)
                        err = MCPToolResult(
                            content=[{"type": "text", "text": schema_err}], is_error=True
                        )
                        msg = mcp_result_to_openai_message(
                            tool_call_id, err, vision_capable=vision_capable
                        )
                        rec = ToolCallRecord(
                            alias=alias,
                            tool_name=mcp_tool_name,
                            args_redacted=redacted,
                            duration_ms=duration_ms,
                            status="schema_error",
                            error=schema_err,
                            hop_index=hop_index,
                            result_summary=schema_err,
                        )
                        return msg, rec

                    forwarded_headers: dict[str, str] | None = None
                    if per_request_headers:
                        prefix = f"x-mcp-{alias}-"
                        forwarded_headers = {
                            k[len(prefix) :]: v
                            for k, v in per_request_headers.items()
                            if k.lower().startswith(prefix)
                        }
                        if not forwarded_headers:
                            forwarded_headers = None

                    try:
                        result = await self._registry.call_tool(
                            alias,
                            mcp_tool_name,
                            args,
                            timeout_seconds=timeout_seconds,
                            extra_headers=forwarded_headers,
                        )
                    except KeyError:
                        duration_ms = int((time.monotonic() - t_start) * 1000)
                        err = MCPToolResult(
                            content=[{"type": "text", "text": f"alias '{alias}' not registered"}],
                            is_error=True,
                        )
                        msg = mcp_result_to_openai_message(
                            tool_call_id, err, vision_capable=vision_capable
                        )
                        rec = ToolCallRecord(
                            alias=alias,
                            tool_name=mcp_tool_name,
                            args_redacted=redacted,
                            duration_ms=duration_ms,
                            status="mcp_error",
                            error="alias_not_registered",
                            hop_index=hop_index,
                            result_summary=None,
                        )
                        return msg, rec
                    except TimeoutError:
                        duration_ms = int((time.monotonic() - t_start) * 1000)
                        err = MCPToolResult(
                            content=[{"type": "text", "text": "tool_timeout"}], is_error=True
                        )
                        msg = mcp_result_to_openai_message(
                            tool_call_id, err, vision_capable=vision_capable
                        )
                        rec = ToolCallRecord(
                            alias=alias,
                            tool_name=mcp_tool_name,
                            args_redacted=redacted,
                            duration_ms=duration_ms,
                            status="timeout",
                            error="tool_timeout",
                            hop_index=hop_index,
                            result_summary="tool_timeout",
                        )
                        return msg, rec
                    except Exception as exc:  # noqa: BLE001
                        duration_ms = int((time.monotonic() - t_start) * 1000)
                        err = MCPToolResult(
                            content=[{"type": "text", "text": f"mcp_error: {exc}"}],
                            is_error=True,
                        )
                        msg = mcp_result_to_openai_message(
                            tool_call_id, err, vision_capable=vision_capable
                        )
                        rec = ToolCallRecord(
                            alias=alias,
                            tool_name=mcp_tool_name,
                            args_redacted=redacted,
                            duration_ms=duration_ms,
                            status="mcp_error",
                            error=str(exc),
                            hop_index=hop_index,
                            result_summary=str(exc)[:512],
                        )
                        return msg, rec

                    duration_ms = int((time.monotonic() - t_start) * 1000)
                    summary = summarise_result(result, max_bytes=self._result_max_bytes)
                    msg = mcp_result_to_openai_message(
                        tool_call_id, result, vision_capable=vision_capable
                    )
                    if isinstance(msg.get("content"), str):
                        msg["content"] = self._bounded_tool_text(
                            result_text(result),
                            result_store,
                            read_tool_name=next(
                                (n for n, t in lookup.items() if t.kind == "result_read"),
                                READ_TOOL_NAME,
                            ),
                        )
                    rec = ToolCallRecord(
                        alias=alias,
                        tool_name=mcp_tool_name,
                        args_redacted=redacted,
                        duration_ms=duration_ms,
                        status="mcp_error" if result.is_error else "ok",
                        error=summary if result.is_error else None,
                        hop_index=hop_index,
                        result_summary=summary,
                    )
                    return msg, rec

                args_raw = (tool_call.get("function") or {}).get("arguments")
                if isinstance(args_raw, str):
                    args = json.loads(args_raw) if args_raw.strip() else {}
                elif isinstance(args_raw, dict):
                    args = dict(args_raw)
                else:
                    args = {}
                if target.kind == "result_read":
                    return self._read_stored_result(
                        tool_call_id=tool_call_id,
                        target=target,
                        args=args,
                        store=result_store,
                        vision_capable=vision_capable,
                        hop_index=hop_index,
                        t_start=t_start,
                    )
                redacted = redact_args(args, list(self._redact_fields))
                if target.kind in ("subagent_check", "subagent_cancel", "subagent_collect"):
                    schema = _subagent_task_control_schema(
                        allow_wait=target.kind == "subagent_collect"
                    )
                elif target.kind == "subagent_list":
                    schema = {"type": "object", "properties": {}, "additionalProperties": False}
                else:
                    schema = _subagent_parameters_schema()
                schema_err = _validate_args(schema, args)
                if schema_err is not None:
                    duration_ms = int((time.monotonic() - t_start) * 1000)
                    err = MCPToolResult(
                        content=[{"type": "text", "text": schema_err}], is_error=True
                    )
                    msg = mcp_result_to_openai_message(
                        tool_call_id, err, vision_capable=vision_capable
                    )
                    rec = ToolCallRecord(
                        alias="agent",
                        tool_name=target.subagent_slug or target.tool_name,
                        args_redacted=redacted,
                        duration_ms=duration_ms,
                        status="schema_error",
                        error=schema_err,
                        hop_index=hop_index,
                        result_summary=schema_err,
                    )
                    return msg, rec

                owner = self._subagent_task_owner(user_ctx)
                if target.kind == "subagent_list":
                    entries = self._subagent_tasks.list(owner=owner)
                    duration_ms = int((time.monotonic() - t_start) * 1000)
                    payload = json.dumps(
                        {"tasks": [entry.public(include_result=False) for entry in entries]},
                        ensure_ascii=False,
                    )
                    return self._subagent_tool_result(
                        tool_call_id=tool_call_id,
                        payload=payload,
                        is_error=False,
                        vision_capable=vision_capable,
                        tool_name=target.tool_name,
                        args_redacted=redacted,
                        duration_ms=duration_ms,
                        hop_index=hop_index,
                    )
                if target.kind in ("subagent_check", "subagent_collect", "subagent_cancel"):
                    task_id = str(args["task_id"])
                    if target.kind == "subagent_cancel":
                        entry = self._subagent_tasks.cancel(owner=owner, task_id=task_id)
                    elif target.kind == "subagent_collect":
                        entry = await self._subagent_tasks.wait(
                            owner=owner,
                            task_id=task_id,
                            timeout_seconds=float(
                                args.get("wait_seconds", self._subagent_timeout_s)
                            ),
                        )
                    else:
                        entry = self._subagent_tasks.get(owner=owner, task_id=task_id)
                    duration_ms = int((time.monotonic() - t_start) * 1000)
                    if entry is None:
                        return self._subagent_tool_result(
                            tool_call_id=tool_call_id,
                            payload="subagent_task_not_found",
                            is_error=True,
                            vision_capable=vision_capable,
                            tool_name=target.tool_name,
                            args_redacted=redacted,
                            duration_ms=duration_ms,
                            hop_index=hop_index,
                            error="subagent_task_not_found",
                        )
                    payload = json.dumps(entry.public(), ensure_ascii=False)
                    return self._subagent_tool_result(
                        tool_call_id=tool_call_id,
                        payload=payload,
                        is_error=False,
                        vision_capable=vision_capable,
                        tool_name=target.tool_name,
                        args_redacted=redacted,
                        duration_ms=duration_ms,
                        hop_index=hop_index,
                    )

                if self._subagent_runner is None or not target.subagent_slug:
                    raise RuntimeError("subagent runner not configured")
                if len(agent_chain) >= SUBAGENT_MAX_DEPTH:
                    raise RuntimeError("subagent_depth_limit")
                if tree_budget is None:
                    raise RuntimeError("subagent tree budget not configured")
                if reason := tree_budget.claim_subagent():
                    duration_ms = int((time.monotonic() - t_start) * 1000)
                    return self._subagent_tool_result(
                        tool_call_id=tool_call_id,
                        payload=reason,
                        is_error=True,
                        vision_capable=vision_capable,
                        tool_name=target.public_name,
                        args_redacted=redacted,
                        duration_ms=duration_ms,
                        hop_index=hop_index,
                        error=reason,
                    )

                if target.kind == "subagent_spawn":
                    # Background work must not append to the request trace after
                    # its middleware has already flushed it.  A child still
                    # writes standalone hop/tool stats through trace=None.
                    background_context = contextvars.copy_context()
                    background_context.run(current_trace.set, None)

                    entry_holder: dict[str, Any] = {}

                    def report_progress(progress: dict[str, Any]) -> None:
                        entry = entry_holder.get("entry")
                        if entry is not None:
                            self._subagent_tasks.progress(
                                owner=owner,
                                task_id=entry.id,
                                progress=progress,
                            )

                    async def run_background_child() -> str:
                        return await self._run_subagent_for_mailbox(
                            child_slug=target.subagent_slug,
                            args=args,
                            user_ctx=user_ctx,
                            agent_chain=agent_chain,
                            per_request_headers=per_request_headers,
                            per_request_allowed_tools=per_request_allowed_tools,
                            parent_reasoning=parent_reasoning or {},
                            parent_sampling=parent_sampling or {},
                            tree_budget=tree_budget,
                            progress_sink=report_progress,
                        )

                    duration_ms = int((time.monotonic() - t_start) * 1000)
                    try:
                        entry = self._subagent_tasks.spawn(
                            owner=owner,
                            agent_slug=target.subagent_slug,
                            run=run_background_child,
                            timeout_seconds=self._subagent_timeout_s,
                            context=background_context,
                            event_sink=subagent_event_sink,
                        )
                        entry_holder["entry"] = entry
                    except RuntimeError as exc:
                        code = str(exc)
                        if code not in (
                            "subagent_task_global_limit",
                            "subagent_task_owner_limit",
                        ):
                            raise
                        return self._subagent_tool_result(
                            tool_call_id=tool_call_id,
                            payload=code,
                            is_error=True,
                            vision_capable=vision_capable,
                            tool_name=target.public_name,
                            args_redacted=redacted,
                            duration_ms=duration_ms,
                            hop_index=hop_index,
                            error=code,
                        )
                    payload = json.dumps(entry.public(include_result=False), ensure_ascii=False)
                    return self._subagent_tool_result(
                        tool_call_id=tool_call_id,
                        payload=payload,
                        is_error=False,
                        vision_capable=vision_capable,
                        tool_name=target.public_name,
                        args_redacted=redacted,
                        duration_ms=duration_ms,
                        hop_index=hop_index,
                    )

                try:
                    result = await asyncio.wait_for(
                        self._subagent_runner(
                            target.subagent_slug,
                            args,
                            user_ctx,
                            agent_chain,
                            per_request_headers,
                            per_request_allowed_tools,
                            parent_reasoning=parent_reasoning or {},
                            parent_sampling=parent_sampling or {},
                            tree_budget=tree_budget,
                        ),
                        timeout=self._subagent_timeout_s,
                    )
                except PermissionError as exc:
                    duration_ms = int((time.monotonic() - t_start) * 1000)
                    err = MCPToolResult(content=[{"type": "text", "text": str(exc)}], is_error=True)
                    msg = mcp_result_to_openai_message(
                        tool_call_id, err, vision_capable=vision_capable
                    )
                    rec = ToolCallRecord(
                        alias="agent",
                        tool_name=target.subagent_slug,
                        args_redacted=redacted,
                        duration_ms=duration_ms,
                        status="mcp_error",
                        error="subagent_requires_approval",
                        hop_index=hop_index,
                        result_summary=str(exc)[:512],
                    )
                    return msg, rec
                except TimeoutError:
                    duration_ms = int((time.monotonic() - t_start) * 1000)
                    err = MCPToolResult(
                        content=[{"type": "text", "text": "subagent_timeout"}], is_error=True
                    )
                    msg = mcp_result_to_openai_message(
                        tool_call_id, err, vision_capable=vision_capable
                    )
                    rec = ToolCallRecord(
                        alias="agent",
                        tool_name=target.subagent_slug,
                        args_redacted=redacted,
                        duration_ms=duration_ms,
                        status="timeout",
                        error="subagent_timeout",
                        hop_index=hop_index,
                        result_summary="subagent_timeout",
                    )
                    return msg, rec
                if result.stop_reason:
                    duration_ms = int((time.monotonic() - t_start) * 1000)
                    return self._subagent_tool_result(
                        tool_call_id=tool_call_id,
                        payload=result.stop_reason,
                        is_error=True,
                        vision_capable=vision_capable,
                        tool_name=target.subagent_slug,
                        args_redacted=redacted,
                        duration_ms=duration_ms,
                        hop_index=hop_index,
                        error=result.stop_reason,
                    )
                child_message = _extract_message(result.openai_response) or {}
                child_content = child_message.get("content") or ""
                if isinstance(child_content, list):
                    child_content = json.dumps(child_content, ensure_ascii=False)
                child_content = _trim_subagent_output(
                    str(child_content), self._subagent_result_max_bytes
                )
                child_result = MCPToolResult(
                    content=[{"type": "text", "text": child_content}],
                    is_error=False,
                )
                duration_ms = int((time.monotonic() - t_start) * 1000)
                summary = str(child_content)[: self._result_max_bytes]
                msg = mcp_result_to_openai_message(
                    tool_call_id, child_result, vision_capable=vision_capable
                )
                rec = ToolCallRecord(
                    alias="agent",
                    tool_name=target.subagent_slug,
                    args_redacted=redacted,
                    duration_ms=duration_ms,
                    status="ok",
                    error=None,
                    hop_index=hop_index,
                    result_summary=summary,
                    child_tool_calls=list(result.tool_calls),
                )
                return msg, rec
            except Exception as exc:  # noqa: BLE001
                logger.exception("agent_executor_unexpected_tool_error", error=str(exc))
                duration_ms = int((time.monotonic() - t_start) * 1000)
                err = MCPToolResult(
                    content=[{"type": "text", "text": f"internal_error: {exc}"}], is_error=True
                )
                msg = mcp_result_to_openai_message(tool_call_id, err, vision_capable=vision_capable)
                rec = ToolCallRecord(
                    alias="",
                    tool_name="",
                    args_redacted={},
                    duration_ms=duration_ms,
                    status="mcp_error",
                    error=str(exc),
                    hop_index=hop_index,
                    result_summary=None,
                )
                return msg, rec

    # ── Shared tool-loop machinery ───────────────────────────

    async def _prepare_loop(
        self,
        agent: AgentSpec,
        messages: list[dict[str, Any]],
        request_options: dict[str, Any],
        *,
        per_request_allowed_tools: list[str] | None,
        caller_tools: list[dict[str, Any]] | None,
        require_approval_override: str | None,
        agent_chain_prefix: tuple[uuid.UUID, ...] | None,
        tree_budget: AgentTreeBudget | None,
    ) -> _LoopSetup:
        """Preparación común de ``run``/``run_stream`` antes del bucle de hops.

        Carga las herramientas, resuelve ``require_approval`` y ``tool_choice``,
        antepone el system prompt y fusiona ``request_defaults`` (gana el cuerpo
        de la petición), quitando las claves que el bucle fija por hop.

        Las funciones del cliente se exponen al modelo con el prefijo
        ``caller_``; en el historial que manda el cliente vienen con su nombre
        original (es el que le devolvimos), así que se renombran aquí para que
        el modelo vea los mismos nombres en el historial y en ``tools``.
        """
        agent_chain = (*(agent_chain_prefix or ()), agent.id)
        agent_tools, lookup = await self._load_tools(agent, per_request_allowed_tools)
        all_tools = self._merge_caller_tools(agent_tools, caller_tools)
        read_tool_name = _allocate_tool_name(
            READ_TOOL_NAME,
            "internal:read_tool_result",
            {(t.get("function") or {}).get("name") for t in all_tools if isinstance(t, dict)},
        )
        lookup[read_tool_name] = ToolTarget(
            kind="result_read",
            public_name=read_tool_name,
            alias="agent",
            tool_name=READ_TOOL_NAME,
        )
        caller_names: dict[str, str] = {}
        for raw in caller_tools or []:
            fn = raw.get("function") if isinstance(raw, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                namespaced = (_build_caller_tool(raw).get("function") or {}).get("name")
                if namespaced:
                    caller_names[namespaced] = fn["name"]
        require_approval = _resolve_require_approval(
            agent.require_approval, require_approval_override
        )
        # Resolve tool_choice precedence: per-request body > agent default.
        body_tool_choice = request_options.get("tool_choice")
        tool_choice = (
            body_tool_choice if body_tool_choice is not None else agent.tool_choice_default
        )
        if isinstance(tool_choice, dict):
            fn = tool_choice.get("function")
            if isinstance(fn, dict) and fn.get("name") in caller_names.values():
                original_to_ns = {v: k for k, v in caller_names.items()}
                tool_choice = {
                    **tool_choice,
                    "function": {**fn, "name": original_to_ns[fn["name"]]},
                }
        history = list(messages)
        if caller_names:
            original_to_ns = {v: k for k, v in caller_names.items()}
            history = [
                {**m, "tool_calls": _rename_tool_calls(m["tool_calls"], original_to_ns)}
                if isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls")
                else m
                for m in history
            ]
        loop_messages = _ensure_system_prompt(history, agent.system_prompt)
        # Apply request_defaults from the agent (caller body wins).
        # A default under another name of a setting the request sets
        # (max_completion_tokens vs max_tokens…) is dropped, or the one read
        # first downstream would win over the request.
        defaults = without_shadowed_aliases(agent.request_defaults or {}, request_options)
        merged_options: dict[str, Any] = {**defaults, **request_options}
        for key in ("tool_choice", "tools", "messages", "model", "stream", "stream_options"):
            merged_options.pop(key, None)
        return _LoopSetup(
            agent_chain=agent_chain,
            lookup=lookup,
            all_tools=all_tools,
            require_approval=require_approval,
            tool_choice=tool_choice,
            loop_messages=loop_messages,
            merged_options=merged_options,
            agent_id=agent.id,
            trace=current_trace.get(),
            base_model=agent.base_model_id or agent.profile_id or "",
            public_model=f"agent/{agent.slug}",
            max_tool_hops=agent.max_tool_hops,
            tree_budget=tree_budget or AgentTreeBudget.from_settings(),
            caller_names=caller_names,
            request_sampling=_sampling_options(request_options),
            result_store=ToolResultStore(max_bytes=self._result_store_max_bytes),
            read_tool_name=read_tool_name,
        )

    def _build_hop_body(
        self, setup: _LoopSetup, loop_messages: list[dict[str, Any]], *, stream: bool = False
    ) -> dict[str, Any]:
        """Cuerpo de un hop del LLM."""
        body: dict[str, Any] = {
            **setup.merged_options,
            "model": setup.base_model,
            "messages": loop_messages,
            "stream": stream,
        }
        if setup.all_tools:
            body["tools"] = setup.all_tools
            if setup.result_store is not None and setup.result_store.has_results:
                body["tools"] = [*setup.all_tools, read_tool_schema(setup.read_tool_name)]
            body["tool_choice"] = setup.tool_choice
        return body

    async def _record_hop(
        self,
        setup: _LoopSetup,
        response: dict[str, Any],
        *,
        started: datetime,
        t_hop_start: float,
    ) -> _HopOutcome:
        """Guarda la estadística del hop y extrae el mensaje del asistente."""
        duration_ms = int((time.monotonic() - t_hop_start) * 1000)
        usage = (response or {}).get("usage") or {}
        _add_usage(setup.usage, usage)
        setup.tree_budget.record_usage(usage)
        await write_hop(
            setup.trace,
            HopStat(
                id=uuid.uuid4(),
                agent_id=setup.agent_id,
                model_id=setup.base_model,
                started_at=started,
                duration_ms=duration_ms,
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
            ),
        )
        assistant_msg = _extract_message(response) or {}
        return _HopOutcome(
            response=response,
            assistant_msg=assistant_msg,
            tool_calls=assistant_msg.get("tool_calls") or [],
            usage=usage,
            content_text=assistant_msg.get("content") or "",
            finish_reason=_finish_reason(response),
        )

    def _caller_calls(self, setup: _LoopSetup, outcome: _HopOutcome) -> list[dict[str, Any]]:
        """Las tool_calls del hop que son funciones del cliente, con su nombre original."""
        calls = [
            tc
            for tc in outcome.tool_calls
            if isinstance(tc, dict) and (tc.get("function") or {}).get("name") in setup.caller_names
        ]
        return _rename_tool_calls(calls, setup.caller_names)

    def _classify_terminal(self, setup: _LoopSetup, outcome: _HopOutcome, hop: int) -> str:
        """Decide qué hacer tras un hop: terminar o ejecutar herramientas.

        Devuelve ``"no_tools"``, ``"caller"`` (hay funciones del cliente: se le
        devuelven para que las ejecute él), ``"hop_limit"``, ``"approval"`` o
        ``"execute"``.
        """
        if not outcome.tool_calls:
            return "no_tools"
        if self._caller_calls(setup, outcome):
            if len(self._caller_calls(setup, outcome)) < len(outcome.tool_calls):
                logger.info(
                    "agent_executor_mixed_tool_calls_dropped",
                    agent_id=str(setup.agent_id),
                    dropped=len(outcome.tool_calls) - len(self._caller_calls(setup, outcome)),
                )
            return "caller"
        if hop >= setup.max_tool_hops:
            return "hop_limit"
        if setup.require_approval == REQUIRE_APPROVAL_ALWAYS:
            return "approval"
        return "execute"

    @staticmethod
    def _delegates(setup: _LoopSetup, outcome: _HopOutcome) -> bool:
        """The hop waits for at least one subagent and must release its model."""
        for tc in outcome.tool_calls:
            name = (tc.get("function") or {}).get("name") if isinstance(tc, dict) else None
            target = setup.lookup.get(name or "")
            if target is not None and target.kind in ("subagent", "subagent_collect"):
                return True
        return False

    def _build_tool_tasks(
        self,
        setup: _LoopSetup,
        outcome: _HopOutcome,
        hop: int,
        *,
        worker: WorkerInvoker,
        per_request_headers: dict[str, str] | None,
        user_ctx: UserContext,
        per_request_allowed_tools: list[str] | None,
        tool_timeout_seconds: float,
        subagent_event_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[Awaitable[tuple[dict[str, Any], ToolCallRecord]]]:
        """Coroutines que ejecutan en paralelo los ``tool_calls`` de un hop."""
        sem = asyncio.Semaphore(self._max_concurrency)
        return [
            self._invoke_tool(
                tool_call=tc,
                lookup=setup.lookup,
                timeout_seconds=float(tool_timeout_seconds),
                per_request_headers=per_request_headers,
                hop_index=hop,
                vision_capable=worker.vision_capable,
                sem=sem,
                user_ctx=user_ctx,
                agent_chain=setup.agent_chain,
                per_request_allowed_tools=per_request_allowed_tools,
                parent_reasoning=_reasoning_options(setup.merged_options),
                parent_sampling=dict(setup.request_sampling),
                result_store=setup.result_store,
                tree_budget=setup.tree_budget,
                subagent_event_sink=subagent_event_sink,
            )
            for tc in outcome.tool_calls
        ]

    def _final_response(
        self, setup: _LoopSetup, response: dict[str, Any], *, message=None, finish=None
    ) -> dict[str, Any]:
        """La respuesta que ve el cliente: modelo del agente y uso sumado de todos los hops."""
        out = dict(response)
        out.setdefault("id", f"chatcmpl-agent-{uuid.uuid4().hex[:24]}")
        out.setdefault("object", "chat.completion")
        out.setdefault("created", int(time.time()))
        out["model"] = setup.public_model
        choices = [dict(c) for c in (out.get("choices") or [{"index": 0}])]
        if message is not None:
            choices[0]["message"] = message
        if finish is not None:
            choices[0]["finish_reason"] = finish
        out["choices"] = choices
        if setup.usage:
            out["usage"] = dict(setup.usage)
        return out

    def _budget_result(
        self,
        setup: _LoopSetup,
        response: dict[str, Any] | None,
        *,
        hops_used: int,
        records: list[ToolCallRecord],
        reason: str,
    ) -> AgentExecutorResult:
        message = {
            "role": "assistant",
            "content": f"Agent tree stopped because its shared budget was exhausted: {reason}.",
        }
        return AgentExecutorResult(
            openai_response=self._final_response(
                setup,
                response or {},
                message=message,
                finish="agent_tree_budget",
            ),
            hops_used=hops_used,
            tool_calls=records,
            stop_reason=reason,
        )

    # ── Public API: non-streaming ────────────────────────────

    async def run(
        self,
        agent: AgentSpec,
        messages: list[dict[str, Any]],
        request_options: dict[str, Any],
        user_ctx: UserContext,
        worker: WorkerInvoker,
        per_request_headers: dict[str, str] | None = None,
        per_request_allowed_tools: list[str] | None = None,
        caller_tools: list[dict[str, Any]] | None = None,
        require_approval_override: str | None = None,
        _agent_chain: tuple[uuid.UUID, ...] | None = None,
        _tree_budget: AgentTreeBudget | None = None,
        _progress_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentExecutorResult:
        """Execute the tool-loop until either no tool_calls remain or hop cap."""
        setup = await self._prepare_loop(
            agent,
            messages,
            request_options,
            per_request_allowed_tools=per_request_allowed_tools,
            caller_tools=caller_tools,
            require_approval_override=require_approval_override,
            agent_chain_prefix=_agent_chain,
            tree_budget=_tree_budget,
        )
        # The cut tool results live only while this run lasts (also on
        # error, cancellation or a client that goes away).
        try:
            loop_messages = setup.loop_messages
            records: list[ToolCallRecord] = []
            last_response: dict[str, Any] | None = None

            # Hold the worker busy for the entire loop (LLM hops + tool execution)
            # so the idle eviction watchdog cannot desalojate the model between
            # hops. See ProfileWorkerInvoker.acquire_run_lease.
            async with _run_lease(worker) as lease:
                for hop in range(agent.max_tool_hops + 1):
                    if reason := setup.tree_budget.claim_hop():
                        return self._budget_result(
                            setup,
                            last_response,
                            hops_used=hop,
                            records=records,
                            reason=reason,
                        )
                    body = self._build_hop_body(setup, loop_messages)
                    t_hop_start = time.monotonic()
                    started = datetime.now(UTC)
                    try:
                        response = await worker.forward(body)
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("agent_executor_worker_error", error=str(exc))
                        raise
                    outcome = await self._record_hop(
                        setup, response, started=started, t_hop_start=t_hop_start
                    )
                    if _progress_sink is not None:
                        _progress_sink(
                            {
                                "phase": "hop_completed",
                                "agent": agent.slug,
                                "hop": hop,
                                "budget": setup.tree_budget.snapshot(),
                            }
                        )
                    last_response = response

                    # Always append the assistant turn so subsequent hops see it.
                    loop_messages = [*loop_messages, outcome.assistant_msg]

                    terminal = self._classify_terminal(setup, outcome, hop)
                    if terminal == "caller":
                        message = {
                            **outcome.assistant_msg,
                            "tool_calls": self._caller_calls(setup, outcome),
                        }
                        return AgentExecutorResult(
                            openai_response=self._final_response(
                                setup, response, message=message, finish="tool_calls"
                            ),
                            hops_used=hop,
                            tool_calls=records,
                        )
                    if terminal != "execute":
                        # no_tools, hop_limit and approval all stop here with the
                        # current response and collected records.
                        return AgentExecutorResult(
                            openai_response=self._final_response(
                                setup,
                                response,
                                finish="tool_hop_limit" if terminal == "hop_limit" else None,
                            ),
                            hops_used=hop,
                            tool_calls=records,
                        )

                    reason = setup.tree_budget.check() or setup.tree_budget.claim_tool_calls(
                        len(outcome.tool_calls)
                    )
                    if reason:
                        return self._budget_result(
                            setup,
                            response,
                            hops_used=hop,
                            records=records,
                            reason=reason,
                        )

                    # Execute tool_calls in parallel (auto mode).
                    tasks = self._build_tool_tasks(
                        setup,
                        outcome,
                        hop,
                        worker=worker,
                        per_request_headers=per_request_headers,
                        user_ctx=user_ctx,
                        per_request_allowed_tools=per_request_allowed_tools,
                        tool_timeout_seconds=agent.tool_timeout_seconds,
                    )
                    delegates = self._delegates(setup, outcome)
                    if delegates:
                        await lease.release()
                    try:
                        results = await asyncio.gather(*tasks, return_exceptions=False)
                    finally:
                        if delegates:
                            await lease.acquire()
                    for tool_msg, record in results:
                        loop_messages.append(tool_msg)
                        records.append(record)
                    await write_tools(
                        setup.trace, _tool_stats(setup.agent_id, [r for _, r in results])
                    )
                    if _progress_sink is not None:
                        _progress_sink(
                            {
                                "phase": "tools_completed",
                                "agent": agent.slug,
                                "hop": hop,
                                "count": len(results),
                                "budget": setup.tree_budget.snapshot(),
                            }
                        )

            # Should not reach here — the loop returns inside the body.
            return AgentExecutorResult(
                openai_response=last_response or {},
                hops_used=agent.max_tool_hops,
                tool_calls=records,
            )
        finally:
            if setup.result_store is not None:
                setup.result_store.clear()

    # ── Public API: streaming ────────────────────────────────

    async def run_stream(
        self,
        agent: AgentSpec,
        messages: list[dict[str, Any]],
        request_options: dict[str, Any],
        user_ctx: UserContext,
        worker: WorkerInvoker,
        per_request_headers: dict[str, str] | None = None,
        per_request_allowed_tools: list[str] | None = None,
        caller_tools: list[dict[str, Any]] | None = None,
        require_approval_override: str | None = None,
        emit_ocabra_events: bool = True,
        _agent_chain: tuple[uuid.UUID, ...] | None = None,
        progress_events: bool = False,
        _tree_budget: AgentTreeBudget | None = None,
    ) -> AsyncIterator[bytes]:
        """Stream the tool-loop as OpenAI SSE chunks.

        Every hop is streamed from the worker: text and reasoning deltas reach
        the client as they are generated, in every hop (not only the last),
        while the ``tool_calls`` fragments are reassembled by index
        (:class:`ChatStreamAccumulator`). Then:

        * Agent tools (MCP, subagents) run server-side. Plain OpenAI clients
          never see them: if they did, a client with its own tools would try
          to run ``github_search`` itself. With ``emit_ocabra_events`` (header
          ``X-Ocabra-Stream-Events: true``, the Playground) the hop's
          ``tool_calls`` are replayed in a delta and progress travels as
          ``event: ocabra.tool_started`` / ``ocabra.tool_result`` frames.
        * Caller tools (the request's ``tools``) end the stream with their
          ``tool_calls`` under the client's own names and
          ``finish_reason: "tool_calls"``, like any OpenAI model.
        * ``: keepalive`` comments while tools run keep proxies from cutting
          the connection.

        An error from the backend mid-run ends the stream with an in-band
        ``{"error": ...}`` chunk, as ``/v1/chat/completions`` does.
        """
        setup = await self._prepare_loop(
            agent,
            messages,
            request_options,
            per_request_allowed_tools=per_request_allowed_tools,
            caller_tools=caller_tools,
            require_approval_override=require_approval_override,
            agent_chain_prefix=_agent_chain,
            tree_budget=_tree_budget,
        )
        # The cut tool results live only while this run lasts (also on
        # error, cancellation or a client that goes away).
        try:
            loop_messages = setup.loop_messages
            request_id = f"chatcmpl-agent-{uuid.uuid4().hex[:24]}"
            created_ts = int(time.time())

            def chunk(delta: dict[str, Any], finish: str | None = None, **extra: Any) -> bytes:
                payload = {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": setup.public_model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    **extra,
                }
                return _sse_chunk(payload)

            def finish_chunk(reason: str) -> bytes:
                return chunk({}, reason, usage=dict(setup.usage) or None)

            subagent_events: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

            def subagent_event_sink(event: dict[str, Any]) -> None:
                subagent_events.put_nowait(dict(event))

            def drain_subagent_events() -> list[bytes]:
                frames: list[bytes] = []
                while not subagent_events.empty():
                    payload = subagent_events.get_nowait()
                    event_name = str(payload.pop("event", "ocabra.subagent_status"))
                    frames.append(_sse_event(event_name, payload))
                return frames

            role_sent = False
            # Hold the worker busy for the whole streaming run (LLM hops + tool
            # execution + keepalives) so the idle eviction watchdog cannot
            # desalojate the model between hops. See
            # ProfileWorkerInvoker.acquire_run_lease.
            async with _run_lease(worker) as lease:
                for hop in range(agent.max_tool_hops + 1):
                    if reason := setup.tree_budget.claim_hop():
                        if emit_ocabra_events or progress_events:
                            yield _sse_event(
                                "ocabra.agent_budget_exhausted",
                                {"reason": reason, "budget": setup.tree_budget.snapshot()},
                            )
                        yield finish_chunk("agent_tree_budget")
                        yield b"data: [DONE]\n\n"
                        return
                    body = self._build_hop_body(setup, loop_messages, stream=True)
                    t_hop_start = time.monotonic()
                    started = datetime.now(UTC)
                    streamed = ChatStreamAccumulator()
                    try:
                        async for raw in worker.forward_stream(body):
                            if emit_ocabra_events or progress_events:
                                for frame in drain_subagent_events():
                                    yield frame
                            for delta in streamed.feed(raw):
                                if not role_sent:
                                    delta = {"role": "assistant", **delta}
                                    role_sent = True
                                yield chunk(delta)
                    except AgentHopError as exc:
                        yield _sse_chunk(
                            {
                                "error": {
                                    "message": str(exc),
                                    "type": "server_error",
                                    "code": exc.code,
                                }
                            }
                        )
                        yield b"data: [DONE]\n\n"
                        return
                    except HTTPException as exc:
                        detail = exc.detail
                        if isinstance(detail, dict) and isinstance(detail.get("error"), dict):
                            error = detail["error"]
                        else:
                            error = {"message": str(detail), "type": "server_error"}
                        yield _sse_chunk({"error": error})
                        yield b"data: [DONE]\n\n"
                        return
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("agent_executor_stream_error", error=str(exc))
                        yield _sse_chunk(
                            {
                                "error": {
                                    "message": f"agent hop failed: {exc}",
                                    "type": "server_error",
                                }
                            }
                        )
                        yield b"data: [DONE]\n\n"
                        return
                    outcome = await self._record_hop(
                        setup, streamed.response(), started=started, t_hop_start=t_hop_start
                    )
                    tool_calls = outcome.tool_calls
                    loop_messages = [*loop_messages, outcome.assistant_msg]

                    terminal = self._classify_terminal(setup, outcome, hop)
                    if terminal == "no_tools":
                        if emit_ocabra_events or progress_events:
                            for frame in drain_subagent_events():
                                yield frame
                        yield finish_chunk(outcome.finish_reason or "stop")
                        yield b"data: [DONE]\n\n"
                        return

                    if terminal == "caller":
                        calls = self._caller_calls(setup, outcome)
                        delta = {"tool_calls": [{**tc, "index": i} for i, tc in enumerate(calls)]}
                        if not role_sent:
                            delta = {"role": "assistant", **delta}
                        yield chunk(delta)
                        yield finish_chunk("tool_calls")
                        yield b"data: [DONE]\n\n"
                        return

                    if terminal == "hop_limit":
                        yield finish_chunk("tool_hop_limit")
                        yield b"data: [DONE]\n\n"
                        return

                    if terminal == "approval":
                        # The client approves and sends the tool results back: it
                        # needs the calls, so they go out even to plain clients.
                        delta = {
                            "tool_calls": [{**tc, "index": i} for i, tc in enumerate(tool_calls)]
                        }
                        if not role_sent:
                            delta = {"role": "assistant", **delta}
                        yield chunk(delta)
                        yield finish_chunk("tool_calls")
                        yield b"data: [DONE]\n\n"
                        return

                    reason = setup.tree_budget.check() or setup.tree_budget.claim_tool_calls(
                        len(outcome.tool_calls)
                    )
                    if reason:
                        if emit_ocabra_events or progress_events:
                            yield _sse_event(
                                "ocabra.agent_budget_exhausted",
                                {"reason": reason, "budget": setup.tree_budget.snapshot()},
                            )
                        yield finish_chunk("agent_tree_budget")
                        yield b"data: [DONE]\n\n"
                        return

                    if emit_ocabra_events:
                        # The Playground renders the calls inline and shows "in
                        # progress" cards before the (possibly long) execution ends.
                        yield chunk(
                            {"tool_calls": [{**tc, "index": i} for i, tc in enumerate(tool_calls)]}
                        )
                    if emit_ocabra_events or progress_events:
                        # ``progress_events``: only these frames, without the
                        # tool_calls replay above (Realtime would take those for
                        # the session's own functions). It plays its waiting
                        # sounds while the tools run.
                        for tc in tool_calls:
                            fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                            yield _sse_event(
                                "ocabra.tool_started",
                                {
                                    "hop": hop,
                                    "tool_call_id": tc.get("id") if isinstance(tc, dict) else None,
                                    "name": fn.get("name") if isinstance(fn, dict) else None,
                                },
                            )

                    tasks = self._build_tool_tasks(
                        setup,
                        outcome,
                        hop,
                        worker=worker,
                        per_request_headers=per_request_headers,
                        user_ctx=user_ctx,
                        per_request_allowed_tools=per_request_allowed_tools,
                        tool_timeout_seconds=agent.tool_timeout_seconds,
                        subagent_event_sink=(
                            subagent_event_sink if emit_ocabra_events or progress_events else None
                        ),
                    )
                    # Subagent calls and slow MCP tools can keep gather() blocked for
                    # tens of seconds while the SSE stream emits nothing, which makes
                    # proxies and browsers drop the connection. Emit an SSE comment
                    # every _KEEPALIVE_INTERVAL_S seconds while the gather runs.
                    delegates = self._delegates(setup, outcome)
                    if delegates:
                        await lease.release()
                    gather_task = asyncio.ensure_future(
                        asyncio.gather(*tasks, return_exceptions=False)
                    )
                    try:
                        while not gather_task.done():
                            try:
                                await asyncio.wait_for(
                                    asyncio.shield(gather_task),
                                    timeout=_KEEPALIVE_INTERVAL_S,
                                )
                            except TimeoutError:
                                yield b": keepalive\n\n"
                            if emit_ocabra_events or progress_events:
                                for frame in drain_subagent_events():
                                    yield frame
                    finally:
                        # The shield keeps the tools alive across keepalive ticks,
                        # but also after the client went away (BUG-39): cancel them
                        # and give their cleanup (MCP sessions, subagents) a moment.
                        if not gather_task.done():
                            await _cancel_and_drain(gather_task)
                        if delegates:
                            await lease.acquire()
                    results = gather_task.result()
                    for tool_msg, record in results:
                        loop_messages.append(tool_msg)
                        if not (emit_ocabra_events or progress_events):
                            continue
                        yield _sse_event(
                            "ocabra.tool_result",
                            {
                                "hop": hop,
                                "tool_call_id": tool_msg.get("tool_call_id") or "",
                                "alias": record.alias,
                                "tool_name": record.tool_name,
                                "status": record.status,
                                "duration_ms": record.duration_ms,
                                "error": record.error,
                                "result_summary": record.result_summary,
                                "child_tool_calls": [
                                    {
                                        "alias": c.alias,
                                        "tool_name": c.tool_name,
                                        "status": c.status,
                                        "duration_ms": c.duration_ms,
                                        "error": c.error,
                                        "result_summary": c.result_summary,
                                        "hop_index": c.hop_index,
                                    }
                                    for c in record.child_tool_calls
                                ],
                            },
                        )
                    if emit_ocabra_events or progress_events:
                        for frame in drain_subagent_events():
                            yield frame
                    await write_tools(
                        setup.trace, _tool_stats(setup.agent_id, [r for _, r in results])
                    )

            # If we exit the loop normally, the response is already terminated
            # inside the body.  This is just defensive.
            yield b"data: [DONE]\n\n"
        finally:
            if setup.result_store is not None:
                setup.result_store.clear()


def _sse_chunk(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


def _sse_event(event_name: str, payload: dict[str, Any]) -> bytes:
    return (f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n").encode()
