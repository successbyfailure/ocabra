"""Tests for :class:`ocabra.agents.executor.AgentExecutor` (Stream B / Fase 2+3).

The DB writes performed by the executor (request_stats hop rows + tool_call_stats)
are stubbed out via patches because the test suite does not provision a real
PostgreSQL backing store.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from ocabra.agents.executor import (
    AgentExecutor,
    AgentExecutorResult,
    WorkerInvoker,
)
from ocabra.agents.mcp_client import MCPTool, MCPToolResult
from ocabra.agents.resolver import AgentMCPBindingSpec, AgentSpec
from ocabra.agents.subagent_tasks import SubagentTaskManager
from ocabra.agents.tree_budget import AgentTreeBudget
from ocabra.api._deps_auth import UserContext

# ── Test doubles ─────────────────────────────────────────────


class FakeRegistry:
    """Async stand-in for :class:`MCPRegistry`."""

    def __init__(
        self,
        tools_by_alias: dict[str, list[MCPTool]] | None = None,
        responses: dict[tuple[str, str], MCPToolResult] | None = None,
        raise_on_call: dict[tuple[str, str], BaseException] | None = None,
    ) -> None:
        self._tools = tools_by_alias or {}
        self._responses = responses or {}
        self._raises = raise_on_call or {}
        self.call_log: list[tuple[str, str, dict[str, Any]]] = []

    async def get_tools(self, alias: str, *, force_refresh: bool = False):
        if alias not in self._tools:
            raise KeyError(alias)
        return list(self._tools[alias])

    async def call_tool(
        self,
        alias: str,
        tool_name: str,
        args: dict[str, Any],
        *,
        timeout_seconds: float,
        extra_headers=None,
    ) -> MCPToolResult:
        self.call_log.append((alias, tool_name, dict(args)))
        if (alias, tool_name) in self._raises:
            raise self._raises[(alias, tool_name)]
        return self._responses.get(
            (alias, tool_name),
            MCPToolResult(
                content=[{"type": "text", "text": f"{alias}.{tool_name} ok"}],
                is_error=False,
            ),
        )


class FakeWorker(WorkerInvoker):
    """Iterates pre-canned responses one per :meth:`forward` call."""

    def __init__(self, responses: list[dict[str, Any]], vision: bool = False) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self._vision = vision

    @property
    def vision_capable(self) -> bool:
        return self._vision

    async def forward(self, body):
        self.calls.append(body)
        if not self._responses:
            raise AssertionError("FakeWorker exhausted")
        return self._responses.pop(0)


def _agent(
    *,
    bindings: list[AgentMCPBindingSpec] | None = None,
    require_approval: str = "never",
    max_hops: int = 4,
    system_prompt: str = "You are helpful.",
    base_model_id: str = "vllm/test-model",
    tool_choice: str = "auto",
    subagent_slugs: list[str] | None = None,
) -> AgentSpec:
    return AgentSpec(
        id=uuid.uuid4(),
        slug="bot",
        display_name="Bot",
        description=None,
        base_model_id=base_model_id,
        profile_id=None,
        system_prompt=system_prompt,
        tool_choice_default=tool_choice,
        max_tool_hops=max_hops,
        tool_timeout_seconds=30,
        require_approval=require_approval,
        request_defaults=None,
        subagent_slugs=subagent_slugs or [],
        subagent_names={slug: slug for slug in (subagent_slugs or [])},
        subagent_descriptions={slug: None for slug in (subagent_slugs or [])},
        group_id=None,
        bindings=bindings or [],
    )


def _user() -> UserContext:
    return UserContext(
        user_id=str(uuid.uuid4()),
        username="tester",
        role="user",
        group_ids=[],
        accessible_model_ids=set(),
        is_anonymous=False,
    )


def _assistant_response(*, content: str = "", tool_calls=None, finish="stop"):
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-x",
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


# Patch DB writes globally — no DB available in unit tests.


@pytest.fixture(autouse=True)
def _no_db_writes():
    with patch("ocabra.agents.trace._insert", new=AsyncMock(return_value=None)):
        yield


# ── Tests ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_no_tools_simple_completion():
    """Agent with 0 tools and no tool_calls returns the LLM response unchanged."""
    agent = _agent(bindings=[])
    worker = FakeWorker([_assistant_response(content="hi")])
    registry = FakeRegistry()
    executor = AgentExecutor(registry)

    result = await executor.run(agent, [{"role": "user", "content": "hello"}], {}, _user(), worker)

    assert result.hops_used == 0
    assert result.openai_response["choices"][0]["message"]["content"] == "hi"
    # The body sent to the worker must inject the system prompt.
    assert worker.calls[0]["messages"][0]["role"] == "system"
    assert worker.calls[0]["messages"][0]["content"].startswith("You are helpful.")


@pytest.mark.asyncio
async def test_one_hop_tool_call_success():
    binding = AgentMCPBindingSpec(
        server_id=uuid.uuid4(),
        server_alias="fs",
        server_group_id=None,
        allowed_tools=None,
        server_allowed_tools=None,
    )
    agent = _agent(bindings=[binding])
    tool = MCPTool(name="read", description="Read", input_schema={"type": "object"})
    registry = FakeRegistry(
        tools_by_alias={"fs": [tool]},
        responses={("fs", "read"): MCPToolResult(content=[{"type": "text", "text": "OK"}])},
    )
    tc = {
        "id": "tc1",
        "type": "function",
        "function": {"name": "fs_read", "arguments": '{"path": "/tmp"}'},
    }
    worker = FakeWorker(
        [
            _assistant_response(tool_calls=[tc], finish="tool_calls"),
            _assistant_response(content="done"),
        ]
    )
    executor = AgentExecutor(registry)
    result = await executor.run(agent, [{"role": "user", "content": "read"}], {}, _user(), worker)

    assert result.hops_used == 1
    assert result.openai_response["choices"][0]["message"]["content"] == "done"
    assert len(result.tool_calls) == 1
    rec = result.tool_calls[0]
    assert rec.alias == "fs"
    assert rec.tool_name == "read"
    assert rec.status == "ok"
    # The second worker call must include the role=tool message.
    assert worker.calls[1]["messages"][-1]["role"] == "tool"


@pytest.mark.asyncio
async def test_n_hops_until_max_then_hop_limit():
    binding = AgentMCPBindingSpec(
        server_id=uuid.uuid4(),
        server_alias="fs",
        server_group_id=None,
        allowed_tools=None,
        server_allowed_tools=None,
    )
    agent = _agent(bindings=[binding], max_hops=2)
    tool = MCPTool(name="loop", description="", input_schema={"type": "object"})
    registry = FakeRegistry(tools_by_alias={"fs": [tool]})
    tc = {"id": "x", "function": {"name": "fs_loop", "arguments": "{}"}}
    # Worker keeps emitting tool_calls forever, but the loop must abort at max.
    responses = [_assistant_response(tool_calls=[tc], finish="tool_calls") for _ in range(5)]
    worker = FakeWorker(responses)
    executor = AgentExecutor(registry)
    result = await executor.run(agent, [{"role": "user", "content": "x"}], {}, _user(), worker)

    assert result.openai_response["choices"][0]["finish_reason"] == "tool_hop_limit"
    assert result.hops_used == 2


@pytest.mark.asyncio
async def test_tool_timeout_records_status_timeout():
    binding = AgentMCPBindingSpec(
        server_id=uuid.uuid4(),
        server_alias="fs",
        server_group_id=None,
        allowed_tools=None,
        server_allowed_tools=None,
    )
    agent = _agent(bindings=[binding])
    tool = MCPTool(name="hang", description="", input_schema={"type": "object"})
    registry = FakeRegistry(
        tools_by_alias={"fs": [tool]},
        raise_on_call={("fs", "hang"): TimeoutError()},
    )
    tc = {"id": "x", "function": {"name": "fs_hang", "arguments": "{}"}}
    worker = FakeWorker(
        [
            _assistant_response(tool_calls=[tc], finish="tool_calls"),
            _assistant_response(content="recovered"),
        ]
    )
    executor = AgentExecutor(registry)
    result = await executor.run(agent, [{"role": "user", "content": "x"}], {}, _user(), worker)
    assert result.tool_calls[0].status == "timeout"


@pytest.mark.asyncio
async def test_schema_error_does_not_call_mcp():
    binding = AgentMCPBindingSpec(
        server_id=uuid.uuid4(),
        server_alias="fs",
        server_group_id=None,
        allowed_tools=None,
        server_allowed_tools=None,
    )
    agent = _agent(bindings=[binding])
    tool = MCPTool(
        name="read",
        description="",
        input_schema={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    )
    registry = FakeRegistry(tools_by_alias={"fs": [tool]})
    tc = {"id": "x", "function": {"name": "fs_read", "arguments": "{}"}}  # missing required
    worker = FakeWorker(
        [
            _assistant_response(tool_calls=[tc], finish="tool_calls"),
            _assistant_response(content="ok"),
        ]
    )
    executor = AgentExecutor(registry)
    result = await executor.run(agent, [{"role": "user", "content": "x"}], {}, _user(), worker)
    assert result.tool_calls[0].status == "schema_error"
    # MCP must NOT have been called.
    assert registry.call_log == []


@pytest.mark.asyncio
async def test_parallel_tool_calls_executed_concurrently():
    binding = AgentMCPBindingSpec(
        server_id=uuid.uuid4(),
        server_alias="fs",
        server_group_id=None,
        allowed_tools=None,
        server_allowed_tools=None,
    )
    agent = _agent(bindings=[binding])
    tool = MCPTool(name="ping", description="", input_schema={"type": "object"})
    registry = FakeRegistry(tools_by_alias={"fs": [tool]})
    tcs = [
        {"id": f"c{i}", "function": {"name": "fs_ping", "arguments": json.dumps({"i": i})}}
        for i in range(3)
    ]
    worker = FakeWorker(
        [
            _assistant_response(tool_calls=tcs, finish="tool_calls"),
            _assistant_response(content="done"),
        ]
    )
    executor = AgentExecutor(registry, max_concurrent_tool_calls=4)
    result = await executor.run(agent, [{"role": "user", "content": "x"}], {}, _user(), worker)
    assert len(result.tool_calls) == 3
    assert all(r.status == "ok" for r in result.tool_calls)
    # All three calls reached the registry.
    assert sorted(c[1] for c in registry.call_log) == ["ping", "ping", "ping"]


@pytest.mark.asyncio
async def test_require_approval_always_returns_after_first_tool_calls():
    binding = AgentMCPBindingSpec(
        server_id=uuid.uuid4(),
        server_alias="fs",
        server_group_id=None,
        allowed_tools=None,
        server_allowed_tools=None,
    )
    agent = _agent(bindings=[binding], require_approval="always")
    tool = MCPTool(name="read", description="", input_schema={"type": "object"})
    registry = FakeRegistry(tools_by_alias={"fs": [tool]})
    tc = {"id": "x", "function": {"name": "fs_read", "arguments": "{}"}}
    worker = FakeWorker([_assistant_response(tool_calls=[tc], finish="tool_calls")])
    executor = AgentExecutor(registry)
    result = await executor.run(agent, [{"role": "user", "content": "x"}], {}, _user(), worker)
    # Tool calls returned to the caller; MCP not invoked.
    assert registry.call_log == []
    assert result.openai_response["choices"][0]["message"]["tool_calls"]


@pytest.mark.asyncio
async def test_require_approval_always_continuation_with_tool_results():
    """Second turn: client re-sends conversation including tool results."""
    binding = AgentMCPBindingSpec(
        server_id=uuid.uuid4(),
        server_alias="fs",
        server_group_id=None,
        allowed_tools=None,
        server_allowed_tools=None,
    )
    agent = _agent(bindings=[binding], require_approval="always")
    tool = MCPTool(name="read", description="", input_schema={"type": "object"})
    registry = FakeRegistry(tools_by_alias={"fs": [tool]})
    # The model now produces a final answer (no tool_calls) given the results.
    worker = FakeWorker([_assistant_response(content="final")])
    executor = AgentExecutor(registry)
    messages = [
        {"role": "user", "content": "do it"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "x", "function": {"name": "fs_read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "x", "content": "OK"},
    ]
    result = await executor.run(agent, messages, {}, _user(), worker)
    assert result.openai_response["choices"][0]["message"]["content"] == "final"


@pytest.mark.asyncio
async def test_require_approval_header_cannot_relax_agent():
    """Agent.require_approval=always must NOT be downgraded to 'never' via header."""
    binding = AgentMCPBindingSpec(
        server_id=uuid.uuid4(),
        server_alias="fs",
        server_group_id=None,
        allowed_tools=None,
        server_allowed_tools=None,
    )
    agent = _agent(bindings=[binding], require_approval="always")
    tool = MCPTool(name="read", description="", input_schema={"type": "object"})
    registry = FakeRegistry(tools_by_alias={"fs": [tool]})
    tc = {"id": "x", "function": {"name": "fs_read", "arguments": "{}"}}
    worker = FakeWorker([_assistant_response(tool_calls=[tc], finish="tool_calls")])
    executor = AgentExecutor(registry)
    result = await executor.run(
        agent,
        [{"role": "user", "content": "x"}],
        {},
        _user(),
        worker,
        require_approval_override="never",
    )
    assert registry.call_log == []  # still in approval mode
    assert result.openai_response["choices"][0]["message"]["tool_calls"]


@pytest.mark.asyncio
async def test_caller_tool_collision_raises_400():
    """Caller tools share the prefixed namespace ``caller_*``.  Collision = 400.

    The agent advertises a tool named ``caller_thing`` (via an alias literally
    called ``caller``).  When the caller adds a tool whose namespaced name
    ``caller_thing`` matches it, the executor must reject with HTTP 400.
    """
    binding_caller_alias = AgentMCPBindingSpec(
        server_id=uuid.uuid4(),
        server_alias="caller",
        server_group_id=None,
        allowed_tools=None,
        server_allowed_tools=None,
    )
    agent = _agent(bindings=[binding_caller_alias])
    tool_clash = MCPTool(name="thing", description="", input_schema={"type": "object"})
    registry = FakeRegistry(tools_by_alias={"caller": [tool_clash]})
    worker = FakeWorker([_assistant_response(content="ok")])
    executor = AgentExecutor(registry)
    caller_tools = [{"type": "function", "function": {"name": "thing", "parameters": {}}}]
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        await executor.run(
            agent,
            [{"role": "user", "content": "x"}],
            {},
            _user(),
            worker,
            caller_tools=caller_tools,
        )
    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_subagent_tool_invokes_runner():
    agent = _agent(subagent_slugs=["child-bot"])
    public_name = "delegate_child-bot"
    worker = FakeWorker(
        [
            _assistant_response(
                tool_calls=[
                    {
                        "id": "sub1",
                        "type": "function",
                        "function": {
                            "name": public_name,
                            "arguments": '{"task":"sumariza","context":"hola"}',
                        },
                    }
                ],
                finish="tool_calls",
            ),
            _assistant_response(content="done"),
        ]
    )
    registry = FakeRegistry()
    runner = AsyncMock(
        return_value=AgentExecutorResult(
            openai_response=_assistant_response(content="child result"), hops_used=0
        )
    )
    executor = AgentExecutor(registry, subagent_runner=runner)

    result = await executor.run(
        agent, [{"role": "user", "content": "delegar"}], {}, _user(), worker
    )

    assert result.tool_calls[0].alias == "agent"
    assert result.tool_calls[0].tool_name == "child-bot"
    runner.assert_awaited_once()


@pytest.mark.asyncio
async def test_spawn_subagent_returns_before_child_finishes_and_check_collects_result():
    agent = _agent(subagent_slugs=["child-bot"])
    user = _user()
    child_may_finish = asyncio.Event()

    async def runner(*_args, **_kwargs):
        await child_may_finish.wait()
        return AgentExecutorResult(
            openai_response=_assistant_response(content="background result"), hops_used=0
        )

    manager = SubagentTaskManager(
        max_tasks=4,
        max_tasks_per_owner=2,
        result_ttl_seconds=60,
    )
    spawn_call = {
        "id": "spawn1",
        "type": "function",
        "function": {
            "name": "spawn_child-bot",
            "arguments": '{"task":"research this"}',
        },
    }
    spawn_worker = FakeWorker(
        [
            _assistant_response(tool_calls=[spawn_call], finish="tool_calls"),
            _assistant_response(content="I continued without waiting."),
        ]
    )
    executor = AgentExecutor(
        FakeRegistry(),
        subagent_runner=runner,
        subagent_task_manager=manager,
    )

    first = await asyncio.wait_for(
        executor.run(agent, [{"role": "user", "content": "go"}], {}, user, spawn_worker),
        timeout=1,
    )
    assert first.openai_response["choices"][0]["message"]["content"] == (
        "I continued without waiting."
    )
    spawn_payload = json.loads(spawn_worker.calls[1]["messages"][-1]["content"])
    task_id = spawn_payload["task_id"]
    assert spawn_payload["status"] in {"queued", "running"}

    child_may_finish.set()
    entry = manager.get(owner=f"user:{user.user_id}", task_id=task_id)
    assert entry is not None and entry.asyncio_task is not None
    await entry.asyncio_task

    list_call = {
        "id": "list1",
        "type": "function",
        "function": {"name": "list_subagents", "arguments": "{}"},
    }
    list_worker = FakeWorker(
        [
            _assistant_response(tool_calls=[list_call], finish="tool_calls"),
            _assistant_response(content="found it"),
        ]
    )
    later_executor = AgentExecutor(
        FakeRegistry(),
        subagent_runner=runner,
        subagent_task_manager=manager,
    )
    await later_executor.run(agent, [{"role": "user", "content": "list"}], {}, user, list_worker)
    listed = json.loads(list_worker.calls[1]["messages"][-1]["content"])
    assert [task["task_id"] for task in listed["tasks"]] == [task_id]

    check_call = {
        "id": "check1",
        "type": "function",
        "function": {
            "name": "check_subagent",
            "arguments": json.dumps({"task_id": task_id}),
        },
    }
    check_worker = FakeWorker(
        [
            _assistant_response(tool_calls=[check_call], finish="tool_calls"),
            _assistant_response(content="integrated"),
        ]
    )
    second_executor = AgentExecutor(
        FakeRegistry(),
        subagent_runner=runner,
        subagent_task_manager=manager,
    )
    await second_executor.run(
        agent, [{"role": "user", "content": "status"}], {}, user, check_worker
    )
    checked = json.loads(check_worker.calls[1]["messages"][-1]["content"])
    assert checked["status"] == "completed"
    assert checked["result"] == "background result"


@pytest.mark.asyncio
async def test_subagent_task_mailbox_isolated_by_user_and_cancel_propagates():
    manager = SubagentTaskManager(
        max_tasks=4,
        max_tasks_per_owner=2,
        result_ttl_seconds=60,
    )
    cancelled = asyncio.Event()
    started = asyncio.Event()

    async def hanging() -> str:
        try:
            started.set()
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    entry = manager.spawn(
        owner="user:a",
        agent_slug="child",
        run=hanging,
        timeout_seconds=60,
    )
    await started.wait()
    assert manager.get(owner="user:b", task_id=entry.id) is None
    cancelled_entry = manager.cancel(owner="user:a", task_id=entry.id)
    assert cancelled_entry is not None
    assert cancelled_entry.status == "cancelling"
    assert entry.asyncio_task is not None
    await asyncio.gather(entry.asyncio_task, return_exceptions=True)
    assert cancelled.is_set()
    assert entry.status == "cancelled"


@pytest.mark.asyncio
async def test_subagent_task_manager_enforces_owner_limit_and_timeout():
    manager = SubagentTaskManager(
        max_tasks=2,
        max_tasks_per_owner=1,
        result_ttl_seconds=60,
    )
    blocker = asyncio.Event()

    async def blocked() -> str:
        await blocker.wait()
        return "done"

    first = manager.spawn(
        owner="user:a",
        agent_slug="child",
        run=blocked,
        timeout_seconds=60,
    )
    with pytest.raises(RuntimeError, match="subagent_task_owner_limit"):
        manager.spawn(
            owner="user:a",
            agent_slug="child",
            run=blocked,
            timeout_seconds=60,
        )

    async def too_slow() -> str:
        await asyncio.sleep(3600)
        return "late"

    timed = manager.spawn(
        owner="user:b",
        agent_slug="child",
        run=too_slow,
        timeout_seconds=0.01,
    )
    assert timed.asyncio_task is not None
    await timed.asyncio_task
    assert timed.status == "timed_out"
    assert timed.error == "subagent_timeout"
    manager.cancel(owner="user:a", task_id=first.id)
    assert first.asyncio_task is not None
    await asyncio.gather(first.asyncio_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_subagent_event_sink_failure_never_breaks_background_task():
    manager = SubagentTaskManager(
        max_tasks=2,
        max_tasks_per_owner=1,
        result_ttl_seconds=60,
    )

    async def work() -> str:
        return "done"

    def broken_sink(_event):
        raise RuntimeError("disconnected stream")

    entry = manager.spawn(
        owner="user:a",
        agent_slug="child",
        run=work,
        timeout_seconds=30,
        event_sink=broken_sink,
    )
    assert entry.asyncio_task is not None
    await entry.asyncio_task
    assert entry.status == "completed"
    assert entry.result == "done"


@pytest.mark.asyncio
async def test_spawn_subagent_owner_limit_is_a_tool_error():
    agent = _agent(subagent_slugs=["child-bot"])
    user = _user()
    manager = SubagentTaskManager(
        max_tasks=2,
        max_tasks_per_owner=1,
        result_ttl_seconds=60,
    )
    blocker = asyncio.Event()

    async def blocked_runner(*_args, **_kwargs):
        await blocker.wait()
        return AgentExecutorResult(openai_response=_assistant_response(content="late"), hops_used=0)

    def worker() -> FakeWorker:
        call = {
            "id": "spawn",
            "type": "function",
            "function": {"name": "spawn_child-bot", "arguments": '{"task":"work"}'},
        }
        return FakeWorker(
            [
                _assistant_response(tool_calls=[call], finish="tool_calls"),
                _assistant_response(content="continued"),
            ]
        )

    executor = AgentExecutor(
        FakeRegistry(),
        subagent_runner=blocked_runner,
        subagent_task_manager=manager,
    )
    await executor.run(agent, [{"role": "user", "content": "first"}], {}, user, worker())
    second = await executor.run(agent, [{"role": "user", "content": "second"}], {}, user, worker())
    assert second.tool_calls[0].error == "subagent_task_owner_limit"
    assert second.tool_calls[0].status == "mcp_error"
    blocker.set()
    await manager.close()


@pytest.mark.asyncio
async def test_subagent_async_inventory_keeps_blocking_delegate_available():
    agent = _agent(subagent_slugs=["child-bot"])
    worker = FakeWorker([_assistant_response(content="ok")])
    manager = SubagentTaskManager(
        max_tasks=4,
        max_tasks_per_owner=2,
        result_ttl_seconds=60,
    )
    await AgentExecutor(FakeRegistry(), subagent_task_manager=manager).run(
        agent, [{"role": "user", "content": "x"}], {}, _user(), worker
    )
    advertised = {tool["function"]["name"] for tool in worker.calls[0]["tools"]}
    assert advertised == {
        "delegate_child-bot",
        "spawn_child-bot",
        "list_subagents",
        "check_subagent",
        "collect_subagent",
        "cancel_subagent",
    }


@pytest.mark.asyncio
async def test_synthetic_tool_name_wins_mcp_collision_without_overwriting_target():
    binding = AgentMCPBindingSpec(
        server_id=uuid.uuid4(),
        server_alias="list",
        server_group_id=None,
        allowed_tools=None,
        server_allowed_tools=None,
    )
    agent = _agent(bindings=[binding], subagent_slugs=["child-bot"])
    registry = FakeRegistry(
        tools_by_alias={
            "list": [MCPTool(name="subagents", description="MCP collision", input_schema={})]
        }
    )
    executor = AgentExecutor(registry)

    tools, lookup = await executor._load_tools(agent, None)  # noqa: SLF001
    names = [tool["function"]["name"] for tool in tools]
    assert len(names) == len(set(names))
    assert lookup["list_subagents"].kind == "subagent_list"
    mcp_targets = [target for target in lookup.values() if target.kind == "mcp"]
    assert len(mcp_targets) == 1
    assert mcp_targets[0].public_name.startswith("list_subagents_")
    assert mcp_targets[0].tool_name == "subagents"


@pytest.mark.asyncio
async def test_collect_subagent_releases_parent_lease_until_child_finishes():
    agent = _agent(subagent_slugs=["child-bot"])
    user = _user()
    manager = SubagentTaskManager(
        max_tasks=4,
        max_tasks_per_owner=2,
        result_ttl_seconds=60,
    )
    lease_state = {"held": False}
    root_acquired = asyncio.Event()
    lease_released = asyncio.Event()
    observed: list[bool] = []

    async def child() -> str:
        await root_acquired.wait()
        await lease_released.wait()
        observed.append(lease_state["held"])
        return "collected result"

    entry = manager.spawn(
        owner=f"user:{user.user_id}",
        agent_slug="child-bot",
        run=child,
        timeout_seconds=30,
    )
    call = {
        "id": "collect1",
        "type": "function",
        "function": {
            "name": "collect_subagent",
            "arguments": json.dumps({"task_id": entry.id}),
        },
    }

    class LeaseWorker(FakeWorker):
        def acquire_run_lease(self):
            @contextlib.asynccontextmanager
            async def lease():
                lease_state["held"] = True
                root_acquired.set()
                try:
                    yield
                finally:
                    lease_state["held"] = False
                    lease_released.set()

            return lease()

    worker = LeaseWorker(
        [
            _assistant_response(tool_calls=[call], finish="tool_calls"),
            _assistant_response(content="integrated"),
        ]
    )
    executor = AgentExecutor(FakeRegistry(), subagent_task_manager=manager)
    await executor.run(agent, [{"role": "user", "content": "collect"}], {}, user, worker)

    assert observed == [False]
    payload = json.loads(worker.calls[1]["messages"][-1]["content"])
    assert payload["status"] == "completed"
    assert payload["result"] == "collected result"


def _tree_budget(**overrides) -> AgentTreeBudget:
    values = {
        "max_hops": 32,
        "max_tool_calls": 64,
        "max_subagents": 16,
        "max_tokens": 131072,
        "timeout_seconds": 900,
    }
    values.update(overrides)
    return AgentTreeBudget(**values)


def test_tree_time_budget_is_shared_wall_clock_limit():
    budget = _tree_budget(timeout_seconds=1)
    budget.started_monotonic -= 2
    assert budget.claim_hop() == "agent_tree_time_limit"
    assert budget.hops == 0


@pytest.mark.asyncio
async def test_tree_hop_budget_stops_before_another_model_call():
    binding = AgentMCPBindingSpec(
        server_id=uuid.uuid4(),
        server_alias="fs",
        server_group_id=None,
        allowed_tools=None,
        server_allowed_tools=None,
    )
    agent = _agent(bindings=[binding], max_hops=4)
    registry = FakeRegistry(
        tools_by_alias={"fs": [MCPTool(name="read", description="", input_schema={})]}
    )
    call = {"id": "x", "function": {"name": "fs_read", "arguments": "{}"}}
    worker = FakeWorker(
        [
            _assistant_response(tool_calls=[call], finish="tool_calls"),
            _assistant_response(content="must not run"),
        ]
    )
    result = await AgentExecutor(registry).run(
        agent,
        [{"role": "user", "content": "x"}],
        {},
        _user(),
        worker,
        _tree_budget=_tree_budget(max_hops=1),
    )
    assert result.stop_reason == "agent_tree_hop_limit"
    assert result.openai_response["choices"][0]["finish_reason"] == "agent_tree_budget"
    assert len(worker.calls) == 1


@pytest.mark.asyncio
async def test_tree_tool_and_token_budgets_stop_before_dispatch():
    binding = AgentMCPBindingSpec(
        server_id=uuid.uuid4(),
        server_alias="fs",
        server_group_id=None,
        allowed_tools=None,
        server_allowed_tools=None,
    )
    agent = _agent(bindings=[binding])
    tools = [
        MCPTool(name="one", description="", input_schema={}),
        MCPTool(name="two", description="", input_schema={}),
    ]
    calls = [
        {"id": name, "function": {"name": f"fs_{name}", "arguments": "{}"}}
        for name in ("one", "two")
    ]
    registry = FakeRegistry(tools_by_alias={"fs": tools})
    worker = FakeWorker([_assistant_response(tool_calls=calls, finish="tool_calls")])
    result = await AgentExecutor(registry).run(
        agent,
        [{"role": "user", "content": "x"}],
        {},
        _user(),
        worker,
        _tree_budget=_tree_budget(max_tool_calls=1),
    )
    assert result.stop_reason == "agent_tree_tool_limit"
    assert registry.call_log == []

    token_registry = FakeRegistry(tools_by_alias={"fs": tools})
    token_worker = FakeWorker([_assistant_response(tool_calls=[calls[0]], finish="tool_calls")])
    token_result = await AgentExecutor(token_registry).run(
        agent,
        [{"role": "user", "content": "x"}],
        {},
        _user(),
        token_worker,
        _tree_budget=_tree_budget(max_tokens=1),
    )
    assert token_result.stop_reason == "agent_tree_token_limit"
    assert token_registry.call_log == []


@pytest.mark.asyncio
async def test_tree_subagent_budget_is_shared_by_parallel_delegations():
    agent = _agent(subagent_slugs=["child-bot"])
    calls = [
        {
            "id": f"child{i}",
            "type": "function",
            "function": {
                "name": "delegate_child-bot",
                "arguments": json.dumps({"task": f"work {i}"}),
            },
        }
        for i in range(2)
    ]
    worker = FakeWorker(
        [
            _assistant_response(tool_calls=calls, finish="tool_calls"),
            _assistant_response(content="parent done"),
        ]
    )
    runner = AsyncMock(
        return_value=AgentExecutorResult(
            openai_response=_assistant_response(content="child done"), hops_used=0
        )
    )
    result = await AgentExecutor(FakeRegistry(), subagent_runner=runner).run(
        agent,
        [{"role": "user", "content": "x"}],
        {},
        _user(),
        worker,
        _tree_budget=_tree_budget(max_subagents=1),
    )
    assert runner.await_count == 1
    assert sum(record.error == "agent_tree_subagent_limit" for record in result.tool_calls) == 1


@pytest.mark.asyncio
async def test_spawn_stream_emits_subagent_lifecycle_and_progress_events():
    agent = _agent(subagent_slugs=["child-bot"])
    call = {
        "id": "spawn1",
        "type": "function",
        "function": {"name": "spawn_child-bot", "arguments": '{"task":"work"}'},
    }
    worker = FakeWorker(
        [
            _assistant_response(tool_calls=[call], finish="tool_calls"),
            _assistant_response(content="parent done"),
        ]
    )

    async def runner(*_args, progress_sink=None, **_kwargs):
        assert progress_sink is not None
        progress_sink({"phase": "hop_completed", "hop": 0})
        return AgentExecutorResult(
            openai_response=_assistant_response(content="child done"), hops_used=0
        )

    manager = SubagentTaskManager(
        max_tasks=4,
        max_tasks_per_owner=2,
        result_ttl_seconds=60,
    )
    executor = AgentExecutor(
        FakeRegistry(),
        subagent_runner=runner,
        subagent_task_manager=manager,
    )
    chunks = [
        chunk
        async for chunk in executor.run_stream(
            agent,
            [{"role": "user", "content": "x"}],
            {},
            _user(),
            worker,
            emit_ocabra_events=True,
        )
    ]
    stream = b"".join(chunks)
    assert b"event: ocabra.subagent_started" in stream
    assert b"event: ocabra.subagent_progress" in stream
    assert b"event: ocabra.subagent_completed" in stream
    await manager.close()


@pytest.mark.asyncio
async def test_per_request_allowed_tools_filters_inventory():
    binding = AgentMCPBindingSpec(
        server_id=uuid.uuid4(),
        server_alias="fs",
        server_group_id=None,
        allowed_tools=None,
        server_allowed_tools=None,
    )
    agent = _agent(bindings=[binding])
    tools = [
        MCPTool(name="read", description="", input_schema={"type": "object"}),
        MCPTool(name="write", description="", input_schema={"type": "object"}),
    ]
    registry = FakeRegistry(tools_by_alias={"fs": tools})
    worker = FakeWorker([_assistant_response(content="ok")])
    executor = AgentExecutor(registry)
    await executor.run(
        agent,
        [{"role": "user", "content": "x"}],
        {},
        _user(),
        worker,
        per_request_allowed_tools=["read"],
    )
    advertised = [t["function"]["name"] for t in worker.calls[0]["tools"]]
    assert advertised == ["fs_read"]


@pytest.mark.asyncio
async def test_system_prompt_prepended_to_existing_system_message():
    agent = _agent(system_prompt="Be terse.")
    worker = FakeWorker([_assistant_response(content="ok")])
    registry = FakeRegistry()
    executor = AgentExecutor(registry)
    await executor.run(
        agent,
        [
            {"role": "system", "content": "Speak like a pirate."},
            {"role": "user", "content": "hi"},
        ],
        {},
        _user(),
        worker,
    )
    sys_msg = worker.calls[0]["messages"][0]["content"]
    assert "Be terse." in sys_msg
    assert "Speak like a pirate." in sys_msg


# ── BUG-39 / BUG-40 ──────────────────────────────────────────


class _SlowRegistry(FakeRegistry):
    """call_tool blocks until cancelled; records start/cancel/cleanup."""

    def __init__(self, tools_by_alias):
        super().__init__(tools_by_alias=tools_by_alias)
        self.started = asyncio.Event()
        self.cancelled = False
        self.cleaned_up = False

    async def call_tool(self, alias, tool_name, args, *, timeout_seconds, extra_headers=None):
        self.started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        finally:
            # Stands in for the MCP client's ``async with`` session teardown.
            await asyncio.sleep(0)
            self.cleaned_up = True
        return MCPToolResult(content=[{"type": "text", "text": "late"}])


def _slow_tool_setup():
    binding = AgentMCPBindingSpec(
        server_id=uuid.uuid4(),
        server_alias="fs",
        server_group_id=None,
        allowed_tools=None,
        server_allowed_tools=None,
    )
    agent = _agent(bindings=[binding])
    tool = MCPTool(name="slow", description="", input_schema={"type": "object"})
    registry = _SlowRegistry({"fs": [tool]})
    tc = {"id": "s1", "type": "function", "function": {"name": "fs_slow", "arguments": "{}"}}
    worker = FakeWorker([_assistant_response(tool_calls=[tc], finish="tool_calls")])
    return agent, registry, worker


@pytest.mark.asyncio
async def test_stream_cancel_cancels_running_tool():
    """Client disconnect (consumer task cancelled) must cancel in-flight tools."""
    agent, registry, worker = _slow_tool_setup()
    executor = AgentExecutor(registry)

    async def consume():
        async for _ in executor.run_stream(
            agent, [{"role": "user", "content": "x"}], {}, _user(), worker
        ):
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(registry.started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert registry.cancelled is True
    assert registry.cleaned_up is True


@pytest.mark.asyncio
async def test_stream_aclose_cancels_running_tool(monkeypatch):
    """Closing the generator at a keepalive (Starlette on disconnect) cancels tools."""
    monkeypatch.setattr("ocabra.agents.executor._KEEPALIVE_INTERVAL_S", 0.01)
    agent, registry, worker = _slow_tool_setup()
    executor = AgentExecutor(registry)
    gen = executor.run_stream(agent, [{"role": "user", "content": "x"}], {}, _user(), worker)
    async for chunk in gen:
        if chunk == b": keepalive\n\n":
            break
    await gen.aclose()
    assert registry.cancelled is True
    assert registry.cleaned_up is True


def _delegating_worker():
    return FakeWorker(
        [
            _assistant_response(
                tool_calls=[
                    {
                        "id": "sub1",
                        "type": "function",
                        "function": {
                            "name": "delegate_child-bot",
                            "arguments": '{"task":"t","context":"c"}',
                        },
                    }
                ],
                finish="tool_calls",
            ),
            _assistant_response(content="done"),
        ]
    )


@pytest.mark.asyncio
async def test_subagent_timeout_returns_tool_error():
    agent = _agent(subagent_slugs=["child-bot"])
    worker = _delegating_worker()

    async def hanging_runner(*_args, **_kwargs):
        await asyncio.sleep(3600)

    executor = AgentExecutor(
        FakeRegistry(), subagent_runner=hanging_runner, subagent_timeout_seconds=0.05
    )
    result = await asyncio.wait_for(
        executor.run(agent, [{"role": "user", "content": "x"}], {}, _user(), worker),
        timeout=5,
    )
    rec = result.tool_calls[0]
    assert rec.status == "timeout"
    assert rec.error == "subagent_timeout"
    assert worker.calls[1]["messages"][-1]["role"] == "tool"


@pytest.mark.asyncio
async def test_subagent_output_trimmed_with_marker():
    agent = _agent(subagent_slugs=["child-bot"])
    worker = _delegating_worker()
    huge = "x" * 50_000
    runner = AsyncMock(
        return_value=AgentExecutorResult(
            openai_response=_assistant_response(content=huge), hops_used=0
        )
    )
    executor = AgentExecutor(FakeRegistry(), subagent_runner=runner, subagent_result_max_bytes=2048)
    await executor.run(agent, [{"role": "user", "content": "x"}], {}, _user(), worker)
    tool_msg = worker.calls[1]["messages"][-1]
    content = tool_msg["content"]
    text = content if isinstance(content, str) else json.dumps(content)
    assert len(text.encode("utf-8")) <= 2048 + 64  # json wrapping slack
    assert "subagent output truncated" in text
