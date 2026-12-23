"""agentes-voz#3: el resultado completo de una herramienta grande sigue disponible.

Un resultado de más de ``mcp_result_max_bytes`` llega al modelo cortado y con
un aviso; el resto queda en memoria durante la ejecución y se lee con
``read_tool_result``.
"""

from __future__ import annotations

import builtins
import json
import re
import uuid
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from ocabra.agents import executor as executor_mod
from ocabra.agents.executor import AgentExecutor, WorkerInvoker
from ocabra.agents.mcp_client import MCPTool, MCPToolResult
from ocabra.agents.resolver import AgentMCPBindingSpec
from ocabra.agents.result_store import ToolResultStore, utf8_head
from ocabra.agents.tree_budget import AgentTreeBudget
from tests.agents.test_agent_modern import _agent, _user
from tests.agents.test_executor import FakeRegistry, _assistant_response

_TAIL = "FIN-DEL-RESULTADO-ñ€"
# ~600 KB, con caracteres de 2 y 3 bytes para que los cortes caigan a mitad.
_BIG = ("línea € " * 75_000)[:-1] + "\n" + _TAIL
assert len(_BIG.encode()) > 600_000


def _binding(alias: str) -> list[AgentMCPBindingSpec]:
    return [
        AgentMCPBindingSpec(
            server_id=uuid.uuid4(),
            server_alias=alias,
            server_group_id=None,
            allowed_tools=None,
            server_allowed_tools=None,
        )
    ]


def _registry(text: str = _BIG, *, alias: str = "web", tool: str = "search") -> FakeRegistry:
    return FakeRegistry(
        tools_by_alias={alias: [MCPTool(name=tool, description="", input_schema={})]},
        responses={
            (alias, tool): MCPToolResult(content=[{"type": "text", "text": text}], is_error=False)
        },
    )


def _call(name: str, args: dict[str, Any] | None = None, cid: str = "c") -> dict[str, Any]:
    return _assistant_response(
        tool_calls=[
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args or {})},
            }
        ],
        finish="tool_calls",
    )


class ScriptedWorker(WorkerInvoker):
    """Cada hop lo decide una función que ve el cuerpo (y los mensajes) del hop."""

    def __init__(self, script: list[Callable[[dict[str, Any]], Any]]) -> None:
        self._script = list(script)
        self.bodies: list[dict[str, Any]] = []

    async def forward(self, body):
        self.bodies.append(body)
        step = self._script.pop(0)
        out = step(body)
        if hasattr(out, "__await__"):
            out = await out
        return out


def _tool_names(body: dict[str, Any]) -> list[str]:
    return [t["function"]["name"] for t in body.get("tools") or []]


def _last_tool_text(body: dict[str, Any]) -> str:
    return next(m["content"] for m in reversed(body["messages"]) if m.get("role") == "tool")


def _result_id(text: str) -> str:
    return re.search(r'result_id="(res_[0-9a-f]+)"', text).group(1)


@pytest.fixture(autouse=True)
def _no_db_writes():
    with patch("ocabra.agents.trace._insert", new=AsyncMock(return_value=None)):
        yield


@pytest.fixture
def no_disk_writes(monkeypatch):
    """Falla si algo abre un fichero para escribir durante la ejecución."""
    real_open = builtins.open

    def guarded(file, mode="r", *a, **kw):
        if any(flag in mode for flag in ("w", "a", "x", "+")):
            raise AssertionError(f"write to disk: {file}")
        return real_open(file, mode, *a, **kw)

    monkeypatch.setattr(builtins, "open", guarded)


@pytest.fixture
def stores(monkeypatch) -> list[ToolResultStore]:
    created: list[ToolResultStore] = []

    class Tracking(ToolResultStore):
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            created.append(self)

    monkeypatch.setattr(executor_mod, "ToolResultStore", Tracking)
    return created


# ── El caso de la ficha: 600 KB y se recupera el final ────────


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_600kb_result_head_plus_notice_and_tail_recovered(no_disk_writes, stores, stream):
    seen: dict[str, Any] = {}

    def after_cut(body):
        text = _last_tool_text(body)
        seen["head"] = text
        seen["tools"] = _tool_names(body)
        return _call("read_tool_result", {"result_id": _result_id(text), "query": "FIN-DEL"}, "c2")

    def after_search(body):
        text = _last_tool_text(body)
        offset = int(re.search(r"offset (\d+):", text).group(1))
        seen["search"] = text
        return _call(
            "read_tool_result",
            {"result_id": _result_id(seen["head"]), "offset": offset},
            "c3",
        )

    def after_read(body):
        seen["tail"] = _last_tool_text(body)
        return _assistant_response(content="ya lo tengo")

    def first(body):
        seen["first_tools"] = _tool_names(body)
        return _call("web_search")

    worker = ScriptedWorker([first, after_cut, after_search, after_read])
    executor = AgentExecutor(_registry())
    agent = _agent(bindings=_binding("web"), max_hops=6)
    messages = [{"role": "user", "content": "x"}]
    if stream:
        async for _ in executor.run_stream(agent, messages, {}, _user(), worker):
            pass
    else:
        result = await executor.run(agent, messages, {}, _user(), worker)
        # El registro de la lectura no lleva el texto del resultado.
        reads = [r for r in result.tool_calls if r.tool_name == "read_tool_result"]
        assert len(reads) == 2
        for rec in reads:
            assert _TAIL not in (rec.result_summary or "")
            assert "línea" not in (rec.result_summary or "")
        assert reads[0].args_redacted["query"] == "[redacted]"

    # Sin corte todavía, la herramienta interna no se ofrece.
    assert "read_tool_result" not in seen["first_tools"]
    assert "read_tool_result" in seen["tools"]
    head = seen["head"]
    assert len(head.encode()) <= 262_144
    assert _TAIL not in head
    total = len(_BIG.encode())
    assert f"of {total} bytes" in head
    assert "FIN-DEL" in seen["search"]
    assert seen["tail"].endswith(_TAIL)
    # Liberado al acabar.
    assert len(stores) == 1 and not stores[0].has_results and stores[0].used_bytes == 0


# ── Cortes que no parten caracteres ───────────────────────────


def test_head_and_reads_never_split_a_utf8_character():
    text = "a" + "€" * 1000 + "ñ" * 1000
    data = text.encode()
    for limit in range(1, 12):
        head, n = utf8_head(text, limit)
        assert len(head.encode()) == n <= limit
    store = ToolResultStore(max_bytes=10**6)
    rid, retained = store.put(data)
    assert retained == len(data)
    pieces, offset = [], 0
    while offset is not None:
        got = store.read(rid, offset, 7)
        pieces.append(got["text"])
        offset = got["next_offset"]
    assert "".join(pieces) == text
    # Un offset a mitad de carácter se lleva al principio del carácter.
    assert store.read(rid, 2, 3)["offset"] == 1


@pytest.mark.asyncio
async def test_cut_message_is_valid_utf8_with_multibyte_at_the_limit():
    text = "€" * 2000  # 6000 bytes
    worker = ScriptedWorker(
        [lambda b: _call("web_search"), lambda b: _assistant_response(content="ok")]
    )
    executor = AgentExecutor(_registry(text), result_max_bytes=1025)
    await executor.run(
        _agent(bindings=_binding("web")), [{"role": "user", "content": "x"}], {}, _user(), worker
    )
    head = _last_tool_text(worker.bodies[1])
    assert head.startswith("€" * 100)
    assert "�" not in head
    assert len(head.encode()) <= 1025


# ── Tope por ejecución ───────────────────────────────────────


def test_store_cap_keeps_a_prefix_then_nothing():
    store = ToolResultStore(max_bytes=5000)
    rid1, kept1 = store.put(b"x" * 4000, skip=500)
    assert rid1 and kept1 == 4000
    rid2, kept2 = store.put(b"y" * 4000, skip=500)
    assert rid2 and kept2 == 1000  # solo lo que cabe
    rid3, kept3 = store.put(b"z" * 4000, skip=500)
    assert rid3 is None and kept3 == 0
    assert store.used_bytes == 5000


@pytest.mark.asyncio
async def test_over_the_run_cap_the_model_is_told_what_was_kept():
    two_calls = _assistant_response(
        tool_calls=[
            {
                "id": f"c{i}",
                "type": "function",
                "function": {"name": "web_search", "arguments": "{}"},
            }
            for i in range(3)
        ],
        finish="tool_calls",
    )
    worker = ScriptedWorker([lambda b: two_calls, lambda b: _assistant_response(content="ok")])
    executor = AgentExecutor(
        _registry("q" * 4000), result_max_bytes=1024, result_store_max_bytes=5000
    )
    await executor.run(
        _agent(bindings=_binding("web")), [{"role": "user", "content": "x"}], {}, _user(), worker
    )
    tool_texts = [m["content"] for m in worker.bodies[1]["messages"] if m.get("role") == "tool"]
    assert len(tool_texts) == 3
    assert 'result_id="res_' in tool_texts[0] and "Only the first" not in tool_texts[0]
    assert "Only the first 1000 bytes were kept" in tool_texts[1]
    assert "The rest was not kept" in tool_texts[2] and "result_id" not in tool_texts[2]
    assert all(len(t.encode()) <= 1024 for t in tool_texts)


@pytest.mark.asyncio
async def test_store_disabled_drops_the_rest_and_offers_no_reader():
    worker = ScriptedWorker(
        [lambda b: _call("web_search"), lambda b: _assistant_response(content="ok")]
    )
    executor = AgentExecutor(_registry("q" * 4000), result_max_bytes=1024, result_store_max_bytes=0)
    await executor.run(
        _agent(bindings=_binding("web")), [{"role": "user", "content": "x"}], {}, _user(), worker
    )
    assert "The rest was not kept" in _last_tool_text(worker.bodies[1])
    assert "read_tool_result" not in _tool_names(worker.bodies[1])


# ── Aislamiento entre ejecuciones ─────────────────────────────


@pytest.mark.asyncio
async def test_a_run_cannot_read_another_runs_result():
    executor = AgentExecutor(_registry())
    agent = _agent(bindings=_binding("web"), max_hops=6)
    seen: dict[str, str] = {}

    async def while_a_is_alive(body):
        rid = _result_id(_last_tool_text(body))
        # B corre mientras A sigue viva (y con su resultado guardado).
        worker_b = ScriptedWorker(
            [
                lambda b: _call("web_search", cid="b1"),
                lambda b: _call("read_tool_result", {"result_id": rid, "offset": 0}, "b2"),
                lambda b: (
                    seen.setdefault("b", _last_tool_text(b)) and _assistant_response(content="b")
                ),
            ]
        )
        await executor.run(agent, [{"role": "user", "content": "b"}], {}, _user(), worker_b)
        return _call("read_tool_result", {"result_id": rid, "offset": 0}, "a2")

    worker_a = ScriptedWorker(
        [
            lambda b: _call("web_search", cid="a1"),
            while_a_is_alive,
            lambda b: seen.setdefault("a", _last_tool_text(b)) and _assistant_response(content="a"),
        ]
    )
    await executor.run(agent, [{"role": "user", "content": "a"}], {}, _user(), worker_a)
    assert seen["b"].startswith("tool_result_not_found")
    assert seen["a"].startswith("[res_")


# ── Liberación: fin normal, error y cancelación ───────────────


@pytest.mark.asyncio
async def test_store_freed_when_a_hop_fails(stores):
    def boom(body):
        raise RuntimeError("worker down")

    worker = ScriptedWorker([lambda b: _call("web_search"), boom])
    with pytest.raises(RuntimeError):
        await AgentExecutor(_registry()).run(
            _agent(bindings=_binding("web")),
            [{"role": "user", "content": "x"}],
            {},
            _user(),
            worker,
        )
    assert len(stores) == 1 and stores[0].used_bytes == 0 and not stores[0].has_results


@pytest.mark.asyncio
async def test_store_freed_when_the_stream_is_abandoned(stores):
    worker = ScriptedWorker(
        [lambda b: _call("web_search"), lambda b: _assistant_response(content="larga")]
    )
    gen = AgentExecutor(_registry()).run_stream(
        _agent(bindings=_binding("web")), [{"role": "user", "content": "x"}], {}, _user(), worker
    )
    async for _ in gen:
        if stores and stores[0].has_results:
            break  # el cliente se va con el resultado guardado
    assert stores[0].has_results
    await gen.aclose()
    assert stores[0].used_bytes == 0 and not stores[0].has_results


# ── Nombres y presupuesto ─────────────────────────────────────


@pytest.mark.asyncio
async def test_reader_name_does_not_collide_with_an_mcp_tool():
    # alias "read" + herramienta "tool_result" → "read_tool_result".
    registry = _registry(alias="read", tool="tool_result")
    seen: dict[str, Any] = {}

    def after_cut(body):
        text = _last_tool_text(body)
        name = re.search(r"call (\S+) with offset", text).group(1)
        seen["name"], seen["tools"] = name, _tool_names(body)
        return _call(name, {"result_id": _result_id(text), "offset": 0}, "c2")

    def done(body):
        seen["read"] = _last_tool_text(body)
        return _assistant_response(content="ok")

    worker = ScriptedWorker([lambda b: _call("read_tool_result"), after_cut, done])
    await AgentExecutor(registry).run(
        _agent(bindings=_binding("read")), [{"role": "user", "content": "x"}], {}, _user(), worker
    )
    assert registry.call_log == [("read", "tool_result", {})]
    assert seen["name"] != "read_tool_result"
    assert seen["tools"].count("read_tool_result") == 1
    assert seen["read"].startswith("[res_")


@pytest.mark.asyncio
async def test_reads_count_against_the_tree_tool_budget():
    def after_cut(body):
        return _call("read_tool_result", {"result_id": _result_id(_last_tool_text(body))}, "c2")

    worker = ScriptedWorker([lambda b: _call("web_search"), after_cut])
    budget = AgentTreeBudget(
        max_hops=10, max_tool_calls=1, max_subagents=1, max_tokens=0, timeout_seconds=0
    )
    result = await AgentExecutor(_registry()).run(
        _agent(bindings=_binding("web")),
        [{"role": "user", "content": "x"}],
        {},
        _user(),
        worker,
        _tree_budget=budget,
    )
    assert result.stop_reason == "agent_tree_tool_limit"


@pytest.mark.asyncio
async def test_read_output_is_bounded():
    def after_cut(body):
        return _call(
            "read_tool_result",
            {"result_id": _result_id(_last_tool_text(body)), "offset": 0, "max_bytes": 65536},
            "c2",
        )

    worker = ScriptedWorker(
        [lambda b: _call("web_search"), after_cut, lambda b: _assistant_response(content="ok")]
    )
    await AgentExecutor(_registry("w" * 20_000), result_max_bytes=4096).run(
        _agent(bindings=_binding("web")), [{"role": "user", "content": "x"}], {}, _user(), worker
    )
    assert len(_last_tool_text(worker.bodies[2]).encode()) <= 4096


# ── Lecturas por tramos: lo devuelto es exactamente lo que dice la cabecera ──


_MULTI = ("aé€𝄞 " * 60_000)[:330_000]  # 1, 2, 3 y 4 bytes por carácter


def _stored(
    text: str, result_max_bytes: int | None = None
) -> tuple[AgentExecutor, ToolResultStore, str]:
    executor = AgentExecutor(FakeRegistry(), result_max_bytes=result_max_bytes)
    store = ToolResultStore(max_bytes=10**7)
    rid, _ = store.put(text.encode())
    return executor, store, rid


def _tool(executor: AgentExecutor, store: ToolResultStore, args: dict[str, Any]) -> str:
    from ocabra.agents.executor import ToolTarget

    target = ToolTarget(
        kind="result_read",
        public_name="read_tool_result",
        alias="agent",
        tool_name="read_tool_result",
    )
    msg, _ = executor._read_stored_result(  # noqa: SLF001
        tool_call_id="c",
        target=target,
        args=args,
        store=store,
        vision_capable=False,
        hop_index=0,
        t_start=0.0,
    )
    return msg["content"]


_READ_HEADER = re.compile(
    r"^\[(res_[0-9a-f]+): bytes (\d+)-(\d+) of (\d+)(?:; next_offset=(\d+)|; end of the kept result)\]\n"
)


@pytest.mark.parametrize("max_bytes", [65536, 512])
def test_following_next_offset_rebuilds_the_result_byte_for_byte(max_bytes):
    executor, store, rid = _stored(_MULTI)
    data = _MULTI.encode()
    assert len(data) > 600_000
    pieces: list[bytes] = []
    offset: int | None = 0
    while offset is not None:
        out = _tool(executor, store, {"result_id": rid, "offset": offset, "max_bytes": max_bytes})
        header = _READ_HEADER.match(out)
        assert header, out[:200]
        start, end = int(header.group(2)), int(header.group(3))
        text = out[header.end() :].encode()
        # La cabecera describe exactamente lo devuelto.
        assert start == offset
        assert end - start == len(text)
        assert data[start:end] == text
        assert len(out.encode()) <= 65536
        pieces.append(text)
        nxt = header.group(5)
        offset = int(nxt) if nxt is not None else None
        if offset is not None:
            assert offset == end
    assert b"".join(pieces) == data


def test_search_never_skips_matches_cut_by_the_output_limit():
    # Mil coincidencias con contexto largo: no caben en una respuesta.
    text = "".join(f"{'é' * 300} AGUJA-{i:04d} " for i in range(1000))
    # Con un tope de salida pequeño, unas pocas coincidencias ya lo llenan.
    executor, store, rid = _stored(text, result_max_bytes=2048)
    data = text.encode()
    expected = [i for i in range(len(data)) if data.startswith(b"AGUJA-", i)]
    found: list[int] = []
    offset: int | None = 0
    while offset is not None:
        out = _tool(executor, store, {"result_id": rid, "query": "AGUJA-", "offset": offset})
        assert len(out.encode()) <= 2048
        header = re.match(r"^\[res_[0-9a-f]+: (\d+) matches(?:, more from offset (\d+))?;", out)
        assert header, out[:200]
        offsets = [int(m) for m in re.findall(r"^offset (\d+):", out, flags=re.M)]
        assert len(offsets) == int(header.group(1))
        found.extend(offsets)
        offset = int(header.group(2)) if header.group(2) else None
    assert found == expected


def test_search_moves_on_when_one_match_does_not_fit():
    needle = "ñ" * 300  # 600 bytes: más que el espacio de una respuesta con tope 1024
    text = f"x{needle}y{needle}z"
    executor, store, rid = _stored(text, result_max_bytes=1024)
    out = _tool(executor, store, {"result_id": rid, "query": needle})
    assert out.startswith(f"[{rid}: 1 matches, more from offset 602;")
    assert "offset 1: (too long to show" in out
    out = _tool(executor, store, {"result_id": rid, "query": needle, "offset": 602})
    assert out.startswith(f"[{rid}: 1 matches;")
    assert len(out.encode()) <= 1024
