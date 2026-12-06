"""MCP client abstractions used by :mod:`ocabra.agents.mcp_registry`.

Three transports are supported:

* ``http``  — MCP over HTTP (``mcp.client.streamable_http``).
* ``sse``   — MCP over Server-Sent Events (``mcp.client.sse``).
* ``stdio`` — MCP over a local subprocess (``mcp.client.stdio``).

The :class:`MCPClientInterface` defines the minimal surface consumed by the
registry and (later) by the AgentExecutor.  Per-request headers (``x-mcp-*``)
are passed via ``extra_headers`` on :meth:`call_tool` but must **never**
override headers baked into the server config — that invariant is enforced by
:class:`_HeaderMerger` and the registry.

The ``mcp`` SDK is imported lazily so that a dev environment without the
package can still import this module and run the tests that mock the clients.

Plan: docs/archive/agents-mcp-plan.md — "Contratos" / MCPClientInterface.
"""

from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


# ── Data classes ─────────────────────────────────────────────


@dataclass
class MCPTool:
    """A single tool advertised by an MCP server."""

    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


@dataclass
class MCPToolResult:
    """Result of a single MCP ``tools/call`` invocation."""

    content: list[dict[str, Any]]
    is_error: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


# ── Header-merge helper ──────────────────────────────────────


class _HeaderMerger:
    """Merge ``extra_headers`` from the caller on top of ``static_headers``.

    Headers already present in ``static_headers`` are never overridden by the
    caller.  This is the mechanism that prevents a client from using
    ``x-mcp-{alias}-authorization`` to bypass server-side auth (see plan,
    "Seguridad — checklist obligatoria").
    """

    def __init__(self, static_headers: Mapping[str, str] | None) -> None:
        self._static: dict[str, str] = {k.lower(): v for k, v in (static_headers or {}).items()}

    @property
    def static(self) -> dict[str, str]:
        return dict(self._static)

    def merge(self, extra_headers: Mapping[str, str] | None) -> dict[str, str]:
        merged: dict[str, str] = dict(self._static)
        if not extra_headers:
            return merged
        for raw_key, raw_value in extra_headers.items():
            key_l = raw_key.lower()
            if key_l in self._static:
                # Static header wins — never let the caller override server auth.
                continue
            merged[key_l] = raw_value
        return merged


# ── Interface ────────────────────────────────────────────────


class MCPClientInterface(ABC):
    """Common surface for every MCP transport implementation."""

    @abstractmethod
    async def connect(self) -> None:
        """Open the underlying session.  Idempotent."""

    @abstractmethod
    async def close(self) -> None:
        """Release resources.  Idempotent."""

    @abstractmethod
    async def list_tools(self) -> list[MCPTool]:
        """Fetch the tool inventory (``tools/list``)."""

    @abstractmethod
    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout_seconds: float,
        extra_headers: Mapping[str, str] | None = None,
    ) -> MCPToolResult:
        """Invoke a single tool and return its result."""

    @abstractmethod
    async def health_check(self) -> bool:
        """Return ``True`` if the server is reachable, ``False`` otherwise."""


# ── SDK import helper ────────────────────────────────────────


def _load_mcp():
    """Import the ``mcp`` SDK lazily.  Raises a clear error if missing."""
    try:
        import mcp  # noqa: F401
        import mcp.client.session as session_mod
    except ImportError as exc:  # pragma: no cover - exercised in dev
        raise RuntimeError(
            "The 'mcp' SDK is required to talk to MCP servers. "
            "Install it with `pip install mcp>=0.9.0`."
        ) from exc
    return session_mod


def _flatten_content_blocks(content: Any) -> list[dict[str, Any]]:
    """Normalise the SDK's content blocks to plain dicts.

    The SDK returns a list of ``mcp.types.*Content`` models (TextContent,
    ImageContent, ResourceLink, ...) but we store plain JSON-serialisable
    dicts to keep the registry result opaque to the rest of the codebase.
    """
    if content is None:
        return []
    blocks: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, dict):
            blocks.append(block)
            continue
        dump = getattr(block, "model_dump", None)
        if callable(dump):
            try:
                blocks.append(dump(mode="python"))
                continue
            except TypeError:
                blocks.append(dump())
                continue
        # Fallback: best-effort dict representation
        blocks.append({"type": "text", "text": str(block)})
    return blocks


# ── Concrete implementations ─────────────────────────────────


class _BaseClient(MCPClientInterface):
    """Shared plumbing for HTTP/SSE/stdio clients.

    Each public method (``list_tools``/``call_tool``/``health_check``) opens
    a fresh ``ClientSession`` via :meth:`_open_streams` and tears it down on
    exit, all inside the *same* task scope.  This avoids the
    ``AsyncExitStack`` cancel-scope mismatch that the MCP SDK raises when the
    stack is opened in one task and closed in another (which is exactly what
    happens if ``connect``/``close`` are split across handler boundaries).

    Tests can pre-inject ``self._session`` to skip transport setup entirely.
    """

    def __init__(self) -> None:
        # Test-only injection point. Real clients leave this as None and open
        # a fresh session per operation inside _session_scope().
        self._session: Any | None = None

    async def connect(self) -> None:
        """No-op for real clients (sessions are per-operation)."""
        return

    async def close(self) -> None:
        """No-op for real clients (per-operation sessions clean up themselves)."""
        return

    @asynccontextmanager
    async def _open_streams(self) -> AsyncIterator[tuple[Any, ...]]:
        """Subclass hook: yield the ``(read, write[, ...])`` streams tuple.

        Implemented as an async context manager so the underlying transport's
        AsyncExitStack lives inside the caller's task scope.
        """
        raise NotImplementedError
        yield  # pragma: no cover - unreachable, satisfies the generator protocol

    @asynccontextmanager
    async def _session_scope(self) -> AsyncIterator[Any]:
        """Yield a live initialised ``ClientSession`` for one operation."""
        if self._session is not None:
            # Tests inject a pre-built session — skip transport setup entirely.
            yield self._session
            return
        session_mod = _load_mcp()
        async with self._open_streams() as streams:
            read, write = streams[0], streams[1]
            async with session_mod.ClientSession(read, write) as session:
                await session.initialize()
                yield session

    async def list_tools(self) -> list[MCPTool]:
        async with self._session_scope() as session:
            response = await session.list_tools()
        result: list[MCPTool] = []
        for tool in getattr(response, "tools", []):
            result.append(
                MCPTool(
                    name=getattr(tool, "name", ""),
                    description=getattr(tool, "description", "") or "",
                    input_schema=getattr(tool, "inputSchema", None)
                    or getattr(tool, "input_schema", None)
                    or {},
                )
            )
        return result

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout_seconds: float,
        extra_headers: Mapping[str, str] | None = None,
    ) -> MCPToolResult:
        # NB: ``extra_headers`` is plumbed for per-request auth.  The HTTP/SSE
        # transports in the MCP SDK do not yet accept per-call header overrides
        # without reopening the session.  Stream B will implement re-connect
        # with merged headers when the agent passes non-empty extra_headers.
        # Here we simply use the static headers baked into the client.
        try:
            async with self._session_scope() as session:
                raw = await asyncio.wait_for(
                    session.call_tool(name=name, arguments=arguments),
                    timeout=timeout_seconds,
                )
        except TimeoutError:
            return MCPToolResult(
                content=[{"type": "text", "text": "tool_timeout"}],
                is_error=True,
                raw={"error": "timeout", "timeout_seconds": timeout_seconds},
            )
        content = _flatten_content_blocks(getattr(raw, "content", None))
        is_error = bool(getattr(raw, "isError", False) or getattr(raw, "is_error", False))
        dump = getattr(raw, "model_dump", None)
        raw_dict = dump(mode="python") if callable(dump) else {"content": content}
        return MCPToolResult(content=content, is_error=is_error, raw=raw_dict)

    async def health_check(self) -> bool:
        try:
            await self.list_tools()
            return True
        except Exception as exc:  # noqa: BLE001
            logger.debug("mcp_client_health_check_failed", error=str(exc))
            return False


class HttpMCPClient(_BaseClient):
    """MCP over streamable HTTP."""

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        super().__init__()
        self._url = url
        self._merger = _HeaderMerger(headers)
        self._timeout_s = timeout_seconds

    @asynccontextmanager
    async def _open_streams(self) -> AsyncIterator[tuple[Any, ...]]:
        _load_mcp()
        import mcp.client.streamable_http as transport

        if hasattr(transport, "streamable_http_client"):
            # mcp >= 2: the transport takes a ready HTTP client (headers and
            # timeout go there). ``streamablehttp_client`` no longer exists, and
            # importing it broke every HTTP MCP tool call (0.180.0).
            http_client = transport.create_mcp_http_client(
                headers=dict(self._merger.static or {}),
                timeout=transport.httpx2.Timeout(self._timeout_s)
                if hasattr(transport, "httpx2")
                else None,
            )
            async with (
                http_client,
                transport.streamable_http_client(self._url, http_client=http_client) as streams,
            ):
                yield streams
            return
        async with transport.streamablehttp_client(
            self._url,
            headers=self._merger.static,
            timeout=self._timeout_s,
        ) as streams:
            yield streams


class SseMCPClient(_BaseClient):
    """MCP over Server-Sent Events."""

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        super().__init__()
        self._url = url
        self._merger = _HeaderMerger(headers)
        self._timeout_s = timeout_seconds

    @asynccontextmanager
    async def _open_streams(self) -> AsyncIterator[tuple[Any, ...]]:
        _load_mcp()
        from mcp.client.sse import sse_client

        async with sse_client(
            url=self._url,
            headers=self._merger.static,
            timeout=self._timeout_s,
        ) as streams:
            yield streams


class StdioMCPClient(_BaseClient):
    """MCP over a local subprocess.

    The subprocess is spawned with a *sanitised* environment: nothing is
    inherited from the parent process (the ``env`` dict is passed as-is and
    merged with a minimal ``PATH`` fallback so the ``command`` resolves).

    Security: stdio is admin-only (enforced at the router level) and the
    subprocess ``cwd`` defaults to ``/data/mcp/<alias>/`` so filesystem scope
    is bounded.
    """

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
    ) -> None:
        super().__init__()
        self._command = command
        self._args = list(args or [])
        self._env = dict(env or {})
        self._cwd = cwd

    @asynccontextmanager
    async def _open_streams(self) -> AsyncIterator[tuple[Any, ...]]:
        _load_mcp()
        from mcp import StdioServerParameters
        from mcp.client.stdio import stdio_client

        sanitised_env: dict[str, str] = {}
        # Minimal PATH fallback so the command resolves.  Explicit PATH in
        # the caller ``env`` wins.  No other variables leak from parent.
        sanitised_env["PATH"] = self._env.get(
            "PATH", os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")
        )
        sanitised_env.update(self._env)

        params = StdioServerParameters(
            command=self._command,
            args=self._args,
            env=sanitised_env,
            cwd=self._cwd,
        )
        async with stdio_client(params) as streams:
            yield streams
