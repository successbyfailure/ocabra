"""Telemetría de una ejecución de agente: fila raíz, pasos y herramientas.

La fila raíz de ``request_stats`` la escribe ``StatsMiddleware`` cuando termina
la petición HTTP; los pasos del agente (``agent_hop``) y las llamadas a
herramientas (``tool_call_stats``) ocurren antes y apuntan a ella por clave
ajena. Hasta 0.180 se escribían directamente con ``parent_request_id`` sacado
de un contextvar que nadie rellenaba, y la raíz salía sin ``agent_id`` porque
el middleware (``BaseHTTPMiddleware``) corre en otro contexto: ningún paso
quedaba enlazado a su petición.

:class:`AgentRunTrace` lo arregla así: el handler crea la traza con el id que
tendrá la fila raíz y la cuelga de ``request.state`` (lo comparte con el
middleware) y del contextvar :data:`current_trace` (lo hereda el ejecutor,
también dentro de la tarea del ``StreamingResponse`` y de los subagentes). El
ejecutor deja los pasos en la traza; el middleware escribe la raíz con ese id
y después vuelca lo pendiente. Lo que llega tras el volcado se escribe al
momento, porque la raíz ya existe.

Sin traza (sesiones Realtime, que no pasan por el middleware) el ejecutor
escribe los pasos sueltos, sin padre, como antes.
"""

from __future__ import annotations

import contextvars
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class HopStat:
    """Un paso del LLM dentro del bucle del agente."""

    id: uuid.UUID
    agent_id: uuid.UUID
    model_id: str
    started_at: datetime
    duration_ms: int
    input_tokens: int | None
    output_tokens: int | None
    status_code: int = 200
    error: str | None = None


@dataclass
class ToolStat:
    """Una llamada a herramienta (MCP o subagente), con los args ya redactados."""

    agent_id: uuid.UUID
    alias: str
    tool_name: str
    args_redacted: dict[str, Any]
    result_summary: str | None
    duration_ms: int
    status: str
    error: str | None
    hop_index: int


@dataclass
class AgentRunTrace:
    """Estado compartido entre el handler, el ejecutor y ``StatsMiddleware``."""

    agent_id: uuid.UUID
    root_id: uuid.UUID = field(default_factory=uuid.uuid4)
    hops: list[HopStat] = field(default_factory=list)
    tools: list[ToolStat] = field(default_factory=list)
    # True cuando la fila raíz ya está escrita (o no se va a escribir): a
    # partir de ahí los pasos se escriben al momento.
    flushed: bool = False
    # La raíz no se guardó (modo sin datos): los pasos tampoco.
    dropped: bool = False


current_trace: contextvars.ContextVar[AgentRunTrace | None] = contextvars.ContextVar(
    "ocabra_agent_trace", default=None
)


def start_trace(request: Any, agent_id: uuid.UUID) -> AgentRunTrace:
    """Crea la traza de la petición y la deja visible al ejecutor y al middleware.

    Si la petición ya tiene una (un subagente reutiliza la de su padre), se
    devuelve esa: todo el árbol cuelga de la misma fila raíz.
    """
    existing = current_trace.get()
    if existing is not None:
        return existing
    trace = AgentRunTrace(agent_id=agent_id)
    state = getattr(request, "state", None)
    if state is not None:
        state.agent_trace = trace
    current_trace.set(trace)
    return trace


async def write_hop(trace: AgentRunTrace | None, hop: HopStat) -> None:
    """Guarda un paso: en la traza si la raíz aún no existe, si no al momento."""
    if trace is not None and not trace.flushed:
        trace.hops.append(hop)
        return
    if trace is not None and trace.dropped:
        return
    await _insert(hops=[hop], tools=[], root_id=trace.root_id if trace else None)


async def write_tools(trace: AgentRunTrace | None, tools: list[ToolStat]) -> None:
    """Guarda las llamadas a herramientas de un paso (mismo criterio que los pasos)."""
    if not tools:
        return
    if trace is not None and not trace.flushed:
        trace.tools.extend(tools)
        return
    if trace is not None and trace.dropped:
        return
    await _insert(hops=[], tools=tools, root_id=trace.root_id if trace else None)


async def flush_after_root(trace: AgentRunTrace, *, root_written: bool) -> None:
    """Lo llama ``StatsMiddleware`` justo después de escribir (o no) la raíz."""
    trace.flushed = True
    trace.dropped = not root_written
    hops, tools = trace.hops, trace.tools
    trace.hops, trace.tools = [], []
    if root_written and (hops or tools):
        await _insert(hops=hops, tools=tools, root_id=trace.root_id)


async def _insert(*, hops: list[HopStat], tools: list[ToolStat], root_id: uuid.UUID | None) -> None:
    from ocabra.core import privacy

    if privacy.zero_data():
        return
    try:
        from ocabra.database import AsyncSessionLocal
        from ocabra.db.stats import RequestStat, ToolCallStat

        async with AsyncSessionLocal() as session:
            for hop in hops:
                session.add(
                    RequestStat(
                        id=hop.id,
                        model_id=hop.model_id,
                        backend_type=None,
                        request_kind="agent_hop",
                        endpoint_path="/v1/chat/completions",
                        status_code=hop.status_code,
                        gpu_index=None,
                        started_at=hop.started_at,
                        duration_ms=hop.duration_ms,
                        input_tokens=hop.input_tokens,
                        output_tokens=hop.output_tokens,
                        energy_wh=None,
                        error=hop.error,
                        agent_id=hop.agent_id,
                        parent_request_id=root_id,
                    )
                )
            if hops:
                # Los pasos antes que las herramientas que los referencian.
                await session.flush()
            for tool in tools:
                session.add(
                    ToolCallStat(
                        request_stat_id=root_id,
                        agent_id=tool.agent_id,
                        mcp_server_alias=tool.alias,
                        tool_name=tool.tool_name,
                        tool_args_redacted=tool.args_redacted,
                        result_summary=tool.result_summary,
                        duration_ms=tool.duration_ms,
                        status=tool.status,
                        error=tool.error,
                        hop_index=tool.hop_index,
                    )
                )
            await session.commit()
    except Exception as exc:  # noqa: BLE001 - la telemetría nunca rompe el agente
        logger.warning("agent_trace_write_failed", error=str(exc))
