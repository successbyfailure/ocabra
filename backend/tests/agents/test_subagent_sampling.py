"""agentes-voz#1: los subagentes heredan el muestreo que trae la petición del padre.

Se comprueba el cuerpo que sale hacia el modelo del hijo, con el runner real de
``chat_glue`` (solo se simulan la BD y los workers).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock

import pytest

from ocabra.agents import chat_glue
from ocabra.agents.executor import AgentExecutor
from ocabra.agents.subagent_tasks import SubagentTaskManager
from tests.agents.test_agent_modern import _agent, _registry, _user
from tests.agents.test_executor import FakeWorker, _assistant_response

# Lo que pide el cliente: muestreo + tope de salida, y cosas de formato que no
# se heredan.
_REQUEST = {
    "temperature": 0.2,
    "max_tokens": 77,
    "top_k": 5,
    "seed": 9,
    "presence_penalty": 0.3,
    "stop": ["FIN"],
    "response_format": {"type": "json_object"},
    "tool_choice": "auto",
}
_CHILD_DEFAULTS = {"temperature": 0.9, "max_tokens": 500, "min_p": 0.1}


def _call(name: str) -> dict[str, Any]:
    return _assistant_response(
        tool_calls=[
            {
                "id": f"call-{name}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps({"task": "t"})},
            }
        ],
        finish="tool_calls",
    )


class _Session:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *a):
        return False


def _wire(monkeypatch, agents: dict[str, Any], workers: dict[str, FakeWorker], **executor_kw):
    async def resolve(model, _session, user=None):
        return agents[model.removeprefix("agent/")]

    async def build_invoker(agent, **_kw):
        return workers[agent.slug]

    monkeypatch.setattr("ocabra.database.AsyncSessionLocal", lambda: _Session())
    monkeypatch.setattr(chat_glue, "resolve_agent", resolve)
    monkeypatch.setattr(chat_glue, "build_invoker_for_agent", build_invoker)
    executor = AgentExecutor(_registry(), **executor_kw)
    executor._subagent_runner = chat_glue.build_subagent_runner(  # noqa: SLF001
        executor, model_manager=None, profile_registry=None, user=_user(), worker_pool=None
    )
    return executor


async def _run_parent(executor, parent, request, worker, *, stream: bool) -> None:
    messages = [{"role": "user", "content": "x"}]
    if stream:
        async for _ in executor.run_stream(parent, messages, dict(request), _user(), worker):
            pass
    else:
        await executor.run(parent, messages, dict(request), _user(), worker)


def _assert_inherited(body: dict[str, Any]) -> None:
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 77
    assert body["top_k"] == 5
    assert body["seed"] == 9
    assert body["presence_penalty"] == 0.3
    # Lo que la petición no trae queda como lo tiene el hijo…
    assert body["min_p"] == 0.1
    # …y los defaults del agente padre no son petición.
    assert "top_p" not in body
    # El formato de la respuesta no se hereda.
    assert "stop" not in body
    assert "response_format" not in body
    assert body.get("tool_choice") in (None, "auto")


def _assert_own(body: dict[str, Any]) -> None:
    assert body["temperature"] == 0.9
    assert body["max_tokens"] == 500
    assert body["min_p"] == 0.1
    for key in ("top_k", "seed", "presence_penalty", "top_p", "stop", "response_format"):
        assert key not in body


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("with_request", [True, False])
@pytest.mark.asyncio
async def test_delegate_child_body_carries_parent_request_sampling(
    monkeypatch, stream, with_request
):
    parent = _agent(slug="parent", subagents=["child"], request_defaults={"top_p": 0.5})
    child = _agent(slug="child", request_defaults=dict(_CHILD_DEFAULTS))
    parent_worker = FakeWorker([_call("delegate_child"), _assistant_response(content="ok")])
    child_worker = FakeWorker([_assistant_response(content="hecho")])
    executor = _wire(
        monkeypatch,
        {"parent": parent, "child": child},
        {"parent": parent_worker, "child": child_worker},
    )
    await _run_parent(
        executor, parent, _REQUEST if with_request else {}, parent_worker, stream=stream
    )
    assert len(child_worker.calls) == 1
    body = child_worker.calls[0]
    (_assert_inherited if with_request else _assert_own)(body)
    # El padre sí usa todo lo suyo.
    assert parent_worker.calls[0]["top_p"] == 0.5


@pytest.mark.parametrize("with_request", [True, False])
@pytest.mark.asyncio
async def test_spawn_child_body_carries_parent_request_sampling(monkeypatch, with_request):
    parent = _agent(slug="parent", subagents=["child"], request_defaults={"top_p": 0.5})
    child = _agent(slug="child", request_defaults=dict(_CHILD_DEFAULTS))
    parent_worker = FakeWorker([_call("spawn_child"), _assistant_response(content="ok")])
    child_worker = FakeWorker([_assistant_response(content="hecho")])
    manager = SubagentTaskManager(max_tasks=4, max_tasks_per_owner=2, result_ttl_seconds=60)
    executor = _wire(
        monkeypatch,
        {"parent": parent, "child": child},
        {"parent": parent_worker, "child": child_worker},
        subagent_task_manager=manager,
    )
    await _run_parent(
        executor, parent, _REQUEST if with_request else {}, parent_worker, stream=False
    )
    for _ in range(200):
        if child_worker.calls:
            break
        await asyncio.sleep(0.01)
    assert len(child_worker.calls) == 1
    (_assert_inherited if with_request else _assert_own)(child_worker.calls[0])


@pytest.mark.asyncio
async def test_grandchild_inherits_root_request_not_child_defaults(monkeypatch):
    parent = _agent(slug="parent", subagents=["child"])
    child = _agent(slug="child", subagents=["grandchild"], request_defaults=dict(_CHILD_DEFAULTS))
    grandchild = _agent(slug="grandchild", request_defaults={"temperature": 1.3})
    parent_worker = FakeWorker([_call("delegate_child"), _assistant_response(content="ok")])
    child_worker = FakeWorker([_call("delegate_grandchild"), _assistant_response(content="c")])
    grandchild_worker = FakeWorker([_assistant_response(content="g")])
    executor = _wire(
        monkeypatch,
        {"parent": parent, "child": child, "grandchild": grandchild},
        {"parent": parent_worker, "child": child_worker, "grandchild": grandchild_worker},
    )
    await _run_parent(executor, parent, _REQUEST, parent_worker, stream=False)
    body = grandchild_worker.calls[0]
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 77
    assert body["seed"] == 9
    # Los defaults del hijo (min_p) no son la petición del nieto.
    assert "min_p" not in body
    assert "stop" not in body and "response_format" not in body


@pytest.mark.asyncio
async def test_runner_merges_sampling_over_reasoning(monkeypatch):
    child = _agent(slug="child")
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
        parent_sampling={"temperature": 0.1},
    )
    assert executor.run.await_args.args[2] == {"reasoning_effort": "low", "temperature": 0.1}


# ── Alias del mismo ajuste: gana siempre lo que pidió la petición ──


_ALIAS_CASES = [
    ({"max_tokens": 77}, {"max_completion_tokens": 500}, "max_tokens", "max_completion_tokens"),
    ({"max_completion_tokens": 77}, {"max_tokens": 500}, "max_completion_tokens", "max_tokens"),
    ({"repeat_penalty": 1.05}, {"repetition_penalty": 1.3}, "repeat_penalty", "repetition_penalty"),
    ({"repetition_penalty": 1.05}, {"repeat_penalty": 1.3}, "repetition_penalty", "repeat_penalty"),
]


@pytest.mark.parametrize(("request_opts", "child_defaults", "kept", "dropped"), _ALIAS_CASES)
@pytest.mark.asyncio
async def test_child_alias_default_does_not_shadow_parent_request(
    monkeypatch, request_opts, child_defaults, kept, dropped
):
    parent = _agent(slug="parent", subagents=["child"])
    child = _agent(slug="child", request_defaults=dict(child_defaults))
    parent_worker = FakeWorker([_call("delegate_child"), _assistant_response(content="ok")])
    child_worker = FakeWorker([_assistant_response(content="hecho")])
    executor = _wire(
        monkeypatch,
        {"parent": parent, "child": child},
        {"parent": parent_worker, "child": child_worker},
    )
    await _run_parent(executor, parent, request_opts, parent_worker, stream=False)
    body = child_worker.calls[0]
    assert body[kept] == request_opts[kept]
    assert dropped not in body


@pytest.mark.parametrize(("request_opts", "agent_defaults", "kept", "dropped"), _ALIAS_CASES)
@pytest.mark.asyncio
async def test_direct_request_alias_wins_over_agent_default(
    request_opts, agent_defaults, kept, dropped
):
    agent = _agent(slug="bot", request_defaults=dict(agent_defaults))
    worker = FakeWorker([_assistant_response(content="ok")])
    await AgentExecutor(_registry()).run(
        agent, [{"role": "user", "content": "x"}], dict(request_opts), _user(), worker
    )
    body = worker.calls[0]
    assert body[kept] == request_opts[kept]
    assert dropped not in body
