"""Agentes 0.180: streaming real por hop, funciones del cliente devueltas,
pasos por el pipeline normal, trazas enlazadas y subagentes con aprobación."""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ocabra.agents import trace as trace_mod
from ocabra.agents.executor import (
    AgentExecutor,
    AgentExecutorResult,
    ChatStreamAccumulator,
    WorkerInvoker,
)
from ocabra.agents.mcp_client import MCPTool
from ocabra.agents.resolver import AgentMCPBindingSpec, AgentSpec
from ocabra.api._deps_auth import UserContext
from tests.agents.test_executor import FakeRegistry, _assistant_response


@pytest.fixture(autouse=True)
def _no_db_writes():
    with patch("ocabra.agents.trace._insert", new=AsyncMock(return_value=None)):
        yield


def _sse(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


def _delta(**delta: Any) -> bytes:
    return _sse({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]})


def _finish(reason: str, usage: dict | None = None) -> bytes:
    payload: dict[str, Any] = {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}
    if usage:
        payload["usage"] = usage
    return _sse(payload)


class StreamingWorker(WorkerInvoker):
    """Cada hop devuelve una lista de trozos SSE ya preparada."""

    def __init__(self, hops: list[list[bytes]]) -> None:
        self._hops = list(hops)
        self.bodies: list[dict[str, Any]] = []

    async def forward(self, body):  # pragma: no cover - not used here
        raise AssertionError("non-stream path not expected")

    async def forward_stream(self, body):
        self.bodies.append(body)
        for piece in self._hops.pop(0):
            yield piece


def _agent(**kw: Any) -> AgentSpec:
    return AgentSpec(
        id=uuid.uuid4(),
        slug=kw.get("slug", "bot"),
        display_name="Bot",
        description=None,
        base_model_id="qwen-test",
        profile_id=None,
        system_prompt="",
        tool_choice_default="auto",
        max_tool_hops=kw.get("max_hops", 4),
        tool_timeout_seconds=30,
        require_approval=kw.get("require_approval", "never"),
        request_defaults=kw.get("request_defaults"),
        subagent_reasoning=kw.get("subagent_reasoning", "inherit"),
        subagent_slugs=kw.get("subagents", []),
        subagent_names={s: s for s in kw.get("subagents", [])},
        subagent_descriptions={s: None for s in kw.get("subagents", [])},
        group_id=None,
        bindings=kw.get("bindings", []),
    )


def _user() -> UserContext:
    return UserContext(
        user_id="u1",
        username="tester",
        role="user",
        group_ids=[],
        accessible_model_ids=set(),
        is_anonymous=False,
    )


def _registry() -> FakeRegistry:
    return FakeRegistry(
        tools_by_alias={"web": [MCPTool(name="search", description="", input_schema={})]}
    )


_WEB = [
    AgentMCPBindingSpec(
        server_id=uuid.uuid4(),
        server_alias="web",
        server_group_id=None,
        allowed_tools=None,
        server_allowed_tools=None,
    )
]


def _events(raw: list[bytes]) -> list[dict[str, Any]]:
    out = []
    for piece in raw:
        text = piece.decode()
        if text.startswith("data: {"):
            out.append(json.loads(text[6:]))
    return out


# ── ChatStreamAccumulator ─────────────────────────────────────


def test_accumulator_reassembles_fragmented_tool_calls():
    acc = ChatStreamAccumulator()
    stream = (
        _delta(role="assistant", content="Voy ")
        + _delta(content="a buscar")
        + _delta(
            tool_calls=[{"index": 0, "id": "c1", "function": {"name": "web_", "arguments": '{"q'}}]
        )
        + _delta(tool_calls=[{"index": 0, "function": {"name": "search", "arguments": '": "x"}'}}])
        + _delta(
            tool_calls=[{"index": 1, "id": "c2", "function": {"name": "f", "arguments": "{}"}}]
        )
        + _finish("tool_calls", {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5})
        + b"data: [DONE]\n\n"
    )
    # Trocear a mitad de línea, como llega por la red.
    visible = acc.feed(stream[:37]) + acc.feed(stream[37:])
    assert [d["content"] for d in visible] == ["Voy ", "a buscar"]
    msg = acc.response()["choices"][0]["message"]
    assert msg["content"] == "Voy a buscar"
    assert msg["tool_calls"][0]["function"] == {"name": "web_search", "arguments": '{"q": "x"}'}
    assert msg["tool_calls"][1]["id"] == "c2"
    assert acc.response()["usage"]["total_tokens"] == 5


def test_accumulator_raises_on_in_band_error():
    from ocabra.agents.executor import AgentHopError

    acc = ChatStreamAccumulator()
    with pytest.raises(AgentHopError, match="boom"):
        acc.feed(_sse({"error": {"message": "boom", "code": "x"}}))


# ── Streaming del bucle ───────────────────────────────────────


@pytest.mark.asyncio
async def test_stream_forwards_text_of_every_hop_and_hides_agent_tools():
    worker = StreamingWorker(
        [
            [
                _delta(role="assistant", content="Busco. "),
                _delta(
                    tool_calls=[
                        {
                            "index": 0,
                            "id": "c1",
                            "function": {"name": "web_search", "arguments": "{}"},
                        }
                    ]
                ),
                _finish(
                    "tool_calls", {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
                ),
            ],
            [
                _delta(content="Hecho"),
                _delta(content="."),
                _finish("stop", {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}),
            ],
        ]
    )
    executor = AgentExecutor(_registry())
    raw = [
        piece
        async for piece in executor.run_stream(
            _agent(bindings=_WEB),
            [{"role": "user", "content": "hola"}],
            {},
            _user(),
            worker,
            emit_ocabra_events=False,
        )
    ]
    chunks = _events(raw)
    texts = [
        c["choices"][0]["delta"].get("content")
        for c in chunks
        if c["choices"][0]["delta"].get("content")
    ]
    assert texts == ["Busco. ", "Hecho", "."]
    # Un cliente OpenAI normal no ve las herramientas del agente.
    assert not any("tool_calls" in c["choices"][0]["delta"] for c in chunks)
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["usage"]["total_tokens"] == 17
    assert all(c["model"] == "agent/bot" for c in chunks)
    assert worker.bodies[0]["stream"] is True
    # El segundo hop lleva el resultado de la herramienta.
    assert worker.bodies[1]["messages"][-1]["role"] == "tool"


@pytest.mark.asyncio
async def test_stream_returns_caller_tools_with_original_names():
    worker = StreamingWorker(
        [
            [
                _delta(
                    tool_calls=[
                        {
                            "index": 0,
                            "id": "c9",
                            "function": {
                                "name": "caller_get_weather",
                                "arguments": '{"city":"Bilbao"}',
                            },
                        }
                    ]
                ),
                _finish("tool_calls"),
            ]
        ]
    )
    caller_tools = [
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
    ]
    executor = AgentExecutor(_registry())
    raw = [
        piece
        async for piece in executor.run_stream(
            _agent(bindings=_WEB),
            [{"role": "user", "content": "¿tiempo?"}],
            {},
            _user(),
            worker,
            caller_tools=caller_tools,
            emit_ocabra_events=False,
        )
    ]
    chunks = _events(raw)
    calls = [
        c["choices"][0]["delta"]["tool_calls"]
        for c in chunks
        if "tool_calls" in c["choices"][0]["delta"]
    ]
    assert calls == [
        [
            {
                "index": 0,
                "id": "c9",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city":"Bilbao"}'},
            }
        ]
    ]
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert raw[-1] == b"data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_stream_in_band_error_ends_with_error_chunk():
    worker = StreamingWorker([[_delta(content="a"), _sse({"error": {"message": "CUDA OOM"}})]])
    executor = AgentExecutor(_registry())
    raw = [
        p
        async for p in executor.run_stream(
            _agent(), [{"role": "user", "content": "x"}], {}, _user(), worker
        )
    ]
    chunks = _events(raw)
    assert chunks[-1]["error"]["message"] == "CUDA OOM"
    assert raw[-1] == b"data: [DONE]\n\n"


# ── Funciones del cliente en la vía no-stream ─────────────────


class FakeWorker(WorkerInvoker):
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def forward(self, body):
        self.calls.append(body)
        return self._responses.pop(0)


@pytest.mark.asyncio
async def test_run_returns_caller_tool_calls_instead_of_unknown_tool():
    worker = FakeWorker(
        [
            _assistant_response(
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "caller_lookup", "arguments": "{}"},
                    }
                ],
                finish="tool_calls",
            )
        ]
    )
    caller_tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    result = await AgentExecutor(_registry()).run(
        _agent(), [{"role": "user", "content": "x"}], {}, _user(), worker, caller_tools=caller_tools
    )
    choice = result.openai_response["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "lookup"
    assert result.openai_response["model"] == "agent/bot"
    assert len(worker.calls) == 1


@pytest.mark.asyncio
async def test_history_caller_names_are_namespaced_for_the_model():
    worker = FakeWorker([_assistant_response(content="Hace sol")])
    caller_tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    history = [
        {"role": "user", "content": "x"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "sol"},
    ]
    await AgentExecutor(_registry()).run(
        _agent(), history, {}, _user(), worker, caller_tools=caller_tools
    )
    sent = worker.calls[0]["messages"]
    assert sent[1]["tool_calls"][0]["function"]["name"] == "caller_lookup"
    assert history[1]["tool_calls"][0]["function"]["name"] == "lookup"  # sin mutar


# ── Subagente que exige aprobación ────────────────────────────


@pytest.mark.asyncio
async def test_subagent_refusal_reaches_the_model_as_tool_error():
    worker = FakeWorker(
        [
            _assistant_response(
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "delegate_child",
                            "arguments": json.dumps({"task": "t"}),
                        },
                    }
                ],
                finish="tool_calls",
            ),
            _assistant_response(content="vale"),
        ]
    )
    runner = AsyncMock(side_effect=PermissionError("Subagent 'child' requires human approval"))
    executor = AgentExecutor(_registry(), subagent_runner=runner)
    result = await executor.run(
        _agent(subagents=["child"]), [{"role": "user", "content": "x"}], {}, _user(), worker
    )
    assert result.tool_calls[0].error == "subagent_requires_approval"
    tool_msg = worker.calls[1]["messages"][-1]
    assert "requires human approval" in json.dumps(tool_msg)


@pytest.mark.asyncio
async def test_subagent_runner_refuses_child_that_requires_approval(monkeypatch):
    from ocabra.agents import chat_glue

    child = _agent(slug="child", require_approval="always")

    class _Session:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *a):
            return False

    monkeypatch.setattr("ocabra.database.AsyncSessionLocal", lambda: _Session())
    monkeypatch.setattr(chat_glue, "resolve_agent", AsyncMock(return_value=child))
    build = AsyncMock()
    monkeypatch.setattr(chat_glue, "build_invoker_for_agent", build)
    runner = chat_glue.build_subagent_runner(
        AgentExecutor(_registry()),
        model_manager=None,
        profile_registry=None,
        user=_user(),
        worker_pool=None,
    )
    with pytest.raises(PermissionError):
        await runner("child", {"task": "t"}, _user(), (), None, None)
    build.assert_not_called()


# ── Razonamiento de los subagentes ────────────────────────────


@pytest.mark.asyncio
async def test_parent_passes_its_reasoning_level_to_the_subagent_runner():
    worker = FakeWorker(
        [
            _assistant_response(
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "delegate_child",
                            "arguments": json.dumps({"task": "t"}),
                        },
                    }
                ],
                finish="tool_calls",
            ),
            _assistant_response(content="vale"),
        ]
    )
    runner = AsyncMock(
        return_value=AgentExecutorResult(
            openai_response=_assistant_response(content="hecho"), hops_used=0
        )
    )
    executor = AgentExecutor(_registry(), subagent_runner=runner)
    parent = _agent(subagents=["child"], request_defaults={"reasoning_effort": "high"})
    # The request's level wins over the parent's own (high).
    await executor.run(
        parent, [{"role": "user", "content": "x"}], {"reasoning_effort": "low"}, _user(), worker
    )
    assert runner.await_args.kwargs["parent_reasoning"] == {"reasoning_effort": "low"}


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("inherit", {"reasoning_effort": "low"}), ("own", {})],
)
@pytest.mark.asyncio
async def test_subagent_inherits_or_keeps_its_own_level(monkeypatch, mode, expected):
    from ocabra.agents import chat_glue

    child = _agent(
        slug="child", subagent_reasoning=mode, request_defaults={"reasoning_effort": "high"}
    )

    class _Session:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *a):
            return False

    monkeypatch.setattr("ocabra.database.AsyncSessionLocal", lambda: _Session())
    monkeypatch.setattr(chat_glue, "resolve_agent", AsyncMock(return_value=child))
    monkeypatch.setattr(chat_glue, "build_invoker_for_agent", AsyncMock())
    executor = AgentExecutor(_registry())
    executor.run = AsyncMock(return_value="ok")
    runner = chat_glue.build_subagent_runner(
        executor, model_manager=None, profile_registry=None, user=_user(), worker_pool=None
    )
    await runner(
        "child",
        {"task": "t"},
        _user(),
        (),
        None,
        None,
        parent_reasoning={"reasoning_effort": "low"},
    )
    # positional: (child, messages, request_options, user, invoker)
    assert executor.run.await_args.args[2] == expected


# ── Trazas ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_trace_buffers_hops_until_root_is_written():
    inserted: list[tuple] = []

    async def fake_insert(*, hops, tools, root_id):
        inserted.append((len(hops), len(tools), root_id))

    request = SimpleNamespace(state=SimpleNamespace())
    agent = _agent(bindings=_WEB)
    with patch("ocabra.agents.trace._insert", new=fake_insert):
        token_trace = trace_mod.start_trace(request, agent.id)
        try:
            worker = FakeWorker(
                [
                    _assistant_response(
                        tool_calls=[
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": "{}"},
                            }
                        ],
                        finish="tool_calls",
                    ),
                    _assistant_response(content="ok"),
                ]
            )
            await AgentExecutor(_registry()).run(
                agent, [{"role": "user", "content": "x"}], {}, _user(), worker
            )
            assert inserted == []  # la raíz aún no existe
            assert request.state.agent_trace is token_trace
            assert len(token_trace.hops) == 2 and len(token_trace.tools) == 1
            await trace_mod.flush_after_root(token_trace, root_written=True)
            assert inserted == [(2, 1, token_trace.root_id)]
            # Lo que llega después se escribe al momento, con la raíz como padre.
            await trace_mod.write_tools(token_trace, [token_trace_tool(agent.id)])
            assert inserted[-1] == (0, 1, token_trace.root_id)
        finally:
            trace_mod.current_trace.set(None)


def token_trace_tool(agent_id):
    return trace_mod.ToolStat(
        agent_id=agent_id,
        alias="web",
        tool_name="search",
        args_redacted={},
        result_summary=None,
        duration_ms=1,
        status="ok",
        error=None,
        hop_index=0,
    )


@pytest.mark.asyncio
async def test_trace_dropped_when_root_not_written():
    insert = AsyncMock()
    trace = trace_mod.AgentRunTrace(agent_id=uuid.uuid4())
    trace.tools.append(token_trace_tool(trace.agent_id))
    with patch("ocabra.agents.trace._insert", new=insert):
        await trace_mod.flush_after_root(trace, root_written=False)
        await trace_mod.write_tools(trace, [token_trace_tool(trace.agent_id)])
    insert.assert_not_called()


# ── Hop por el pipeline normal ────────────────────────────────


@pytest.mark.asyncio
async def test_profile_invoker_uses_preset_worker_defaults_and_fair_share(monkeypatch):
    from ocabra.agents import chat_glue

    profile = SimpleNamespace(
        profile_id="qwen-test",
        request_defaults={"temperature": 0.2, "top_k": 20},
        assets=None,
    )
    state = SimpleNamespace(
        model_id="llama_cpp/qwen::ctx64k",
        backend_model_id="qwen-gguf",
        backend_type="llama_cpp",
        capabilities=SimpleNamespace(vision=False),
    )
    resolve = AsyncMock(return_value=(profile, state))
    monkeypatch.setattr(chat_glue, "resolve_profile", resolve)
    monkeypatch.setattr(chat_glue, "fairness_slots", lambda st: 4)
    monkeypatch.setattr(chat_glue, "fairness_kv_budget", lambda st, **kw: (None, 0))
    pool = SimpleNamespace(forward_request=AsyncMock(return_value={"choices": []}))
    invoker = chat_glue.ProfileWorkerInvoker(
        worker_pool=pool,
        model_ref="qwen-test",
        worker_key="llama_cpp/qwen::ctx32k",
        vision_capable=False,
        model_manager=None,
        profile_registry=None,
        user=_user(),
    )
    await invoker.forward({"model": "qwen-test", "messages": [], "temperature": 0.7})
    key, path, body = pool.forward_request.await_args.args
    kwargs = pool.forward_request.await_args.kwargs
    assert key == "llama_cpp/qwen::ctx64k"  # el preset que eligió la resolución del hop
    assert body["model"] == "qwen-gguf"
    assert body["temperature"] == 0.7 and body["top_k"] == 20
    assert kwargs["user_key"] == "u1" and kwargs["slots"] == 4
    assert resolve.await_args.kwargs["request_body"]["messages"] == []


# ── Agente como modelo de una sesión Realtime ─────────────────


@pytest.mark.asyncio
async def test_realtime_session_runs_agent_loop_and_returns_only_session_functions():
    from tests.test_realtime_session_routing import _make_session

    worker = StreamingWorker(
        [
            [
                _delta(
                    tool_calls=[
                        {
                            "index": 0,
                            "id": "c1",
                            "function": {"name": "web_search", "arguments": "{}"},
                        }
                    ]
                ),
                _finish("tool_calls"),
            ],
            [
                _delta(content="Enciendo la luz."),
                _delta(
                    tool_calls=[
                        {
                            "index": 0,
                            "id": "c2",
                            "function": {"name": "caller_luz", "arguments": '{"on": true}'},
                        }
                    ]
                ),
                _finish("tool_calls"),
            ],
        ]
    )
    registry = _registry()
    executor = AgentExecutor(registry)
    agent = _agent(bindings=_WEB)

    async def agent_stream(messages, chat_body):
        options = {k: v for k, v in chat_body.items() if k not in ("messages", "tools", "stream")}
        async for piece in executor.run_stream(
            agent,
            messages,
            options,
            _user(),
            worker,
            caller_tools=chat_body.get("tools"),
            emit_ocabra_events=False,
        ):
            yield piece

    session = _make_session(audio_input_capable=False)
    session._request_recorder = AsyncMock()
    session._worker_pool.get_worker.return_value = SimpleNamespace(port=1)
    session._worker_pool.forward_stream = AsyncMock(side_effect=AssertionError("bare chat"))
    session._agent_stream = agent_stream
    session.agent_model = "agent/bot"
    tools = [{"type": "function", "name": "luz", "parameters": {"type": "object"}}]
    events = [
        e
        async for e in session._stream_llm(
            [{"role": "user", "content": "luz"}], response_overrides={"tools": tools}
        )
    ]
    assert registry.call_log == [("web", "search", {})]  # la del agente, en el servidor
    assert {"type": "content", "text": "Enciendo la luz."} in events
    calls = [e for e in events if e["type"] == "tool_call_delta"]
    assert [(c["id"], c["name"]) for c in calls] == [("c2", "luz")]
    assert events[-1] == {"type": "finish", "reason": "tool_calls"}
    assert session._session_snapshot_beta()["model"] == "agent/bot"


# ── Acceso con el grupo «all» (08/12) ─────────────────────────


def test_a_group_granting_every_model_grants_every_agent():
    """Glados-box3 (groups all + default) got model_not_found for
    agent/glados-mks, an agent of the Makers group."""
    from ocabra.agents.resolver import _is_accessible
    from ocabra.api._deps_auth import ALL_MODELS_ACCESS

    makers = uuid.uuid4()
    all_models = UserContext(
        user_id="u",
        username="makespace",
        role="user",
        group_ids=[str(uuid.uuid4())],
        accessible_model_ids={ALL_MODELS_ACCESS},
        is_anonymous=False,
    )
    other = UserContext(
        user_id="v",
        username="otro",
        role="user",
        group_ids=[str(uuid.uuid4())],
        accessible_model_ids={"gemma4:26b"},
        is_anonymous=False,
    )
    assert _is_accessible(makers, all_models)
    assert not _is_accessible(makers, other)
    assert _is_accessible(None, other)  # public agent


@pytest.mark.asyncio
async def test_the_parent_lets_go_of_its_model_while_a_subagent_runs():
    """Parent on ornith (via a router) delegating to a gemma4 subagent: the
    child's load waited for ornith to drain while the parent held it waiting
    for the child (2026-12-08, 5 min hang)."""
    import contextlib

    held: list[bool] = []
    lease_state = {"held": False}

    class LeasedWorker(FakeWorker):
        def acquire_run_lease(self):
            @contextlib.asynccontextmanager
            async def lease():
                lease_state["held"] = True
                try:
                    yield
                finally:
                    lease_state["held"] = False

            return lease()

    worker = LeasedWorker(
        [
            _assistant_response(
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "delegate_child",
                            "arguments": json.dumps({"task": "t"}),
                        },
                    }
                ],
                finish="tool_calls",
            ),
            _assistant_response(content="hecho"),
        ]
    )

    async def runner(*args, **kwargs):
        held.append(lease_state["held"])
        return AgentExecutorResult(openai_response=_assistant_response(content="hijo"), hops_used=0)

    executor = AgentExecutor(_registry(), subagent_runner=runner)
    result = await executor.run(
        _agent(subagents=["child"]), [{"role": "user", "content": "x"}], {}, _user(), worker
    )
    assert held == [False]  # released while the child ran
    assert result.openai_response["choices"][0]["message"]["content"] == "hecho"
    assert lease_state["held"] is False  # and released at the end


# ── Agente como modelo de una sesión Realtime + router (08/12) ─


@pytest.mark.asyncio
async def test_router_inside_a_realtime_session_does_not_veto_the_session_own_worker():
    """agent/glados-mks on recomendado-sota in a voice session: every hop
    vetoed ornith (held by that same session), tried to load another model
    next to it and got 409 (50-77 s turns)."""
    from ocabra.core.inference.resolution import resolve_profile
    from ocabra.core.session_registry import current_session_id

    router_profile = SimpleNamespace(
        profile_id="recomendado-sota", base_model_id=None, enabled=True, routing_targets=["a"]
    )
    registry = SimpleNamespace(
        engine_suffixed_name=AsyncMock(return_value=None),
        resolve_alias=AsyncMock(return_value=None),
        get=AsyncMock(return_value=router_profile),
    )
    seen = {}

    class _Stop(Exception):
        pass

    async def pick(profile, **kwargs):
        seen.update(kwargs)
        raise _Stop

    resolver = SimpleNamespace(is_router=lambda p: True, pick=pick)
    token = current_session_id.set("sess_voice")
    try:
        with pytest.raises(_Stop):
            await resolve_profile(
                "recomendado-sota", MagicMock(), registry, router_resolver=resolver
            )
    finally:
        current_session_id.reset(token)
    assert seen["exclude_session_id"] == "sess_voice"


@pytest.mark.asyncio
async def test_realtime_response_runs_as_its_session():
    from ocabra.core.session_registry import current_session_id
    from tests.test_realtime_session_routing import _make_session

    session = _make_session(audio_input_capable=False)
    seen = []

    async def pipeline(*args, **kwargs):
        seen.append(current_session_id.get())

    session._run_pipeline = pipeline  # noqa: SLF001
    await session._generate_response()  # noqa: SLF001
    await session._response_task  # noqa: SLF001
    assert seen == [session._session_id]  # noqa: SLF001
    assert current_session_id.get() is None  # not leaked to the caller


@pytest.mark.asyncio
async def test_lazy_invoker_resolves_nothing_until_its_first_hop(monkeypatch):
    """Realtime with an agent: building the invoker used to resolve (and
    load) the model, so the session waited for the LLM before starting."""
    from ocabra.agents import chat_glue

    resolve = AsyncMock(
        return_value=(
            SimpleNamespace(profile_id="ornith", request_defaults=None, assets=None),
            SimpleNamespace(
                model_id="llamacpp/ornith::normal",
                backend_model_id="ornith",
                backend_type="llama_cpp",
                capabilities=SimpleNamespace(vision=True),
            ),
        )
    )
    monkeypatch.setattr(chat_glue, "resolve_profile", resolve)
    invoker = chat_glue.lazy_invoker_for_agent(
        _agent(),
        model_manager=MagicMock(),
        profile_registry=None,
        user=None,
        worker_pool=SimpleNamespace(forward_request=AsyncMock(return_value={"choices": []})),
    )
    resolve.assert_not_awaited()
    assert invoker.worker_key is None
    async with invoker.acquire_run_lease():  # nothing to hold yet
        pass
    invoker._model_manager.begin_request.assert_not_called()  # noqa: SLF001
    await invoker.forward({"messages": []})
    assert invoker.worker_key == "llamacpp/ornith::normal"
    assert invoker.vision_capable is True
