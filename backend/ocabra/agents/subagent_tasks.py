"""In-memory lifecycle manager for non-blocking subagent work.

The manager deliberately stores no conversation or result on disk.  A task is
owned by the authenticated user that spawned it (or by one anonymous root run),
has a bounded lifetime, and can be inspected or cancelled from a later agent
hop.  Completed entries are removed lazily after their TTL.
"""

from __future__ import annotations

import asyncio
import contextvars
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

SubagentTaskStatus = Literal[
    "queued",
    "running",
    "cancelling",
    "completed",
    "failed",
    "cancelled",
    "timed_out",
]

_TERMINAL_STATUSES = {"completed", "failed", "cancelled", "timed_out"}


@dataclass
class SubagentTask:
    """One background child-agent invocation and its bounded result."""

    id: str
    owner: str
    agent_slug: str
    created_at: datetime
    created_monotonic: float
    status: SubagentTaskStatus = "queued"
    started_at: datetime | None = None
    finished_at: datetime | None = None
    finished_monotonic: float | None = None
    result: str | None = None
    error: str | None = None
    asyncio_task: asyncio.Task[None] | None = None
    progress: dict[str, Any] | None = None
    event_sink: Callable[[dict[str, Any]], None] | None = None

    def public(self, *, include_result: bool = True) -> dict[str, Any]:
        """Return the safe payload injected into the parent's tool context."""
        payload: dict[str, Any] = {
            "task_id": self.id,
            "status": self.status,
            "agent": self.agent_slug,
            "created_at": self.created_at.isoformat(),
        }
        if self.started_at is not None:
            payload["started_at"] = self.started_at.isoformat()
        if self.finished_at is not None:
            payload["finished_at"] = self.finished_at.isoformat()
        if include_result and self.status == "completed":
            payload["result"] = self.result or ""
        if self.error is not None:
            payload["error"] = self.error
        if self.progress is not None:
            payload["progress"] = dict(self.progress)
        return payload


def _is_active(entry: SubagentTask) -> bool:
    task = entry.asyncio_task
    return task is not None and not task.done()


class SubagentTaskManager:
    """Own bounded, process-local background tasks for child agents."""

    def __init__(
        self,
        *,
        max_tasks: int,
        max_tasks_per_owner: int,
        result_ttl_seconds: float,
    ) -> None:
        self._max_tasks = max(1, max_tasks)
        self._max_tasks_per_owner = max(1, max_tasks_per_owner)
        self._result_ttl_s = max(1.0, result_ttl_seconds)
        self._tasks: dict[str, SubagentTask] = {}

    def _cleanup_expired(self) -> None:
        now = time.monotonic()
        expired = [
            task_id
            for task_id, entry in self._tasks.items()
            if entry.status in _TERMINAL_STATUSES
            and not _is_active(entry)
            and entry.finished_monotonic is not None
            and now - entry.finished_monotonic >= self._result_ttl_s
        ]
        for task_id in expired:
            self._tasks.pop(task_id, None)

        # A burst of short jobs must not retain an unbounded number of results
        # until TTL. Keep a small multiple of the active-task capacity and
        # discard only the oldest terminal entries.
        max_entries = self._max_tasks * 4
        overflow = len(self._tasks) - max_entries
        if overflow > 0:
            terminal = sorted(
                (
                    entry
                    for entry in self._tasks.values()
                    if entry.status in _TERMINAL_STATUSES and not _is_active(entry)
                ),
                key=lambda entry: entry.finished_monotonic or entry.created_monotonic,
            )
            for entry in terminal[:overflow]:
                self._tasks.pop(entry.id, None)

    def spawn(
        self,
        *,
        owner: str,
        agent_slug: str,
        run: Callable[[], Awaitable[str]],
        timeout_seconds: float,
        context: contextvars.Context | None = None,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> SubagentTask:
        """Start *run* and return immediately with its mailbox entry."""
        self._cleanup_expired()
        active = [entry for entry in self._tasks.values() if _is_active(entry)]
        if len(active) >= self._max_tasks:
            raise RuntimeError("subagent_task_global_limit")
        owner_active = sum(1 for entry in active if entry.owner == owner)
        if owner_active >= self._max_tasks_per_owner:
            raise RuntimeError("subagent_task_owner_limit")

        entry = SubagentTask(
            id=f"agt_{uuid.uuid4().hex}",
            owner=owner,
            agent_slug=agent_slug,
            created_at=datetime.now(UTC),
            created_monotonic=time.monotonic(),
            event_sink=event_sink,
        )
        self._tasks[entry.id] = entry
        self._cleanup_expired()
        entry.asyncio_task = asyncio.create_task(
            self._execute(entry, run, timeout_seconds),
            name=f"subagent:{agent_slug}:{entry.id}",
            context=context,
        )
        entry.asyncio_task.add_done_callback(lambda task: self._finish_cancelled(entry, task))
        return entry

    def _finish_cancelled(self, entry: SubagentTask, task: asyncio.Task[None]) -> None:
        """Finish cancellation even when the coroutine never started running."""
        if not task.cancelled() or entry.status == "cancelled":
            return
        entry.status = "cancelled"
        entry.error = "subagent_cancelled"
        entry.finished_at = datetime.now(UTC)
        entry.finished_monotonic = time.monotonic()
        self._emit(entry, "ocabra.subagent_status")

    async def _execute(
        self,
        entry: SubagentTask,
        run: Callable[[], Awaitable[str]],
        timeout_seconds: float,
    ) -> None:
        entry.status = "running"
        entry.started_at = datetime.now(UTC)
        self._emit(entry, "ocabra.subagent_started")
        try:
            entry.result = await asyncio.wait_for(run(), timeout=max(0.001, timeout_seconds))
        except TimeoutError:
            entry.status = "timed_out"
            entry.error = "subagent_timeout"
        except asyncio.CancelledError:
            entry.status = "cancelled"
            entry.error = "subagent_cancelled"
        except Exception as exc:  # noqa: BLE001 - the error belongs in the mailbox
            entry.status = "failed"
            entry.error = str(exc)[:512]
        else:
            entry.status = "completed"
        finally:
            entry.finished_at = datetime.now(UTC)
            entry.finished_monotonic = time.monotonic()
            event_name = (
                "ocabra.subagent_completed"
                if entry.status == "completed"
                else "ocabra.subagent_status"
            )
            self._emit(entry, event_name)

    @staticmethod
    def _emit(entry: SubagentTask, event_name: str) -> None:
        if entry.event_sink is None:
            return
        try:
            entry.event_sink({"event": event_name, **entry.public(include_result=False)})
        except Exception:  # noqa: BLE001 - progress reporting never breaks the task
            pass

    def progress(
        self,
        *,
        owner: str,
        task_id: str,
        progress: dict[str, Any],
    ) -> None:
        """Update one running task and notify its originating stream."""
        entry = self._tasks.get(task_id)
        if entry is None or entry.owner != owner or entry.status not in {"queued", "running"}:
            return
        entry.progress = dict(progress)
        self._emit(entry, "ocabra.subagent_progress")

    def get(self, *, owner: str, task_id: str) -> SubagentTask | None:
        """Return an owner's task without revealing whether another owner has it."""
        self._cleanup_expired()
        entry = self._tasks.get(task_id)
        if entry is None or entry.owner != owner:
            return None
        return entry

    def list(self, *, owner: str) -> list[SubagentTask]:
        """List one owner's mailbox, newest first, without another owner's ids."""
        self._cleanup_expired()
        return sorted(
            (entry for entry in self._tasks.values() if entry.owner == owner),
            key=lambda entry: entry.created_monotonic,
            reverse=True,
        )

    async def wait(
        self,
        *,
        owner: str,
        task_id: str,
        timeout_seconds: float,
    ) -> SubagentTask | None:
        """Wait for one task without cancelling it when this wait times out."""
        entry = self.get(owner=owner, task_id=task_id)
        if entry is None:
            return None
        task = entry.asyncio_task
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(
                    asyncio.shield(task),
                    timeout=max(0.0, timeout_seconds),
                )
            except TimeoutError:
                pass
        return self.get(owner=owner, task_id=task_id)

    def cancel(self, *, owner: str, task_id: str) -> SubagentTask | None:
        """Request cancellation and return the current mailbox entry."""
        entry = self.get(owner=owner, task_id=task_id)
        if entry is None:
            return None
        if entry.status not in _TERMINAL_STATUSES and entry.asyncio_task is not None:
            entry.status = "cancelling"
            entry.error = None
            self._emit(entry, "ocabra.subagent_status")
            entry.asyncio_task.cancel()
        return entry

    async def close(self) -> None:
        """Cancel every running task, intended for application/test shutdown."""
        pending = [
            entry.asyncio_task
            for entry in self._tasks.values()
            if entry.asyncio_task is not None and not entry.asyncio_task.done()
        ]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()


_default_manager: SubagentTaskManager | None = None


def get_subagent_task_manager() -> SubagentTaskManager:
    """Return the process-wide mailbox used across separate HTTP turns."""
    global _default_manager
    if _default_manager is None:
        from ocabra.config import settings

        _default_manager = SubagentTaskManager(
            max_tasks=settings.agent_async_max_tasks,
            max_tasks_per_owner=settings.agent_async_max_tasks_per_user,
            result_ttl_seconds=settings.agent_async_result_ttl_seconds,
        )
    return _default_manager


__all__ = [
    "SubagentTask",
    "SubagentTaskManager",
    "SubagentTaskStatus",
    "get_subagent_task_manager",
]
