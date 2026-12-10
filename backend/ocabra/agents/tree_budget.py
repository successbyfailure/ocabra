"""Shared execution budget for one root agent and every descendant."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentTreeBudget:
    """Synchronous counters shared safely by tasks on one asyncio event loop."""

    max_hops: int
    max_tool_calls: int
    max_subagents: int
    max_tokens: int
    timeout_seconds: float
    started_monotonic: float = field(default_factory=time.monotonic)
    hops: int = 0
    tool_calls: int = 0
    subagents: int = 0
    tokens: int = 0
    stop_reason: str | None = None

    @classmethod
    def from_settings(cls) -> AgentTreeBudget:
        from ocabra.config import settings

        return cls(
            max_hops=settings.agent_tree_max_hops,
            max_tool_calls=settings.agent_tree_max_tool_calls,
            max_subagents=settings.agent_tree_max_subagents,
            max_tokens=settings.agent_tree_max_tokens,
            timeout_seconds=float(settings.agent_tree_timeout_seconds),
        )

    def _time_reason(self) -> str | None:
        if self.timeout_seconds <= 0:
            return None
        if time.monotonic() - self.started_monotonic >= self.timeout_seconds:
            return "agent_tree_time_limit"
        return None

    def check(self) -> str | None:
        """Return the first terminal reason, if the tree may no longer continue."""
        if self.stop_reason is None:
            self.stop_reason = self._time_reason()
        return self.stop_reason

    def claim_hop(self) -> str | None:
        if reason := self.check():
            return reason
        if self.hops >= self.max_hops:
            self.stop_reason = "agent_tree_hop_limit"
            return self.stop_reason
        self.hops += 1
        return None

    def claim_tool_calls(self, count: int) -> str | None:
        if reason := self.check():
            return reason
        if self.tool_calls + max(0, count) > self.max_tool_calls:
            self.stop_reason = "agent_tree_tool_limit"
            return self.stop_reason
        self.tool_calls += max(0, count)
        return None

    def claim_subagent(self) -> str | None:
        if reason := self.check():
            return reason
        if self.subagents >= self.max_subagents:
            self.stop_reason = "agent_tree_subagent_limit"
            return self.stop_reason
        self.subagents += 1
        return None

    def record_usage(self, usage: dict[str, Any] | None) -> str | None:
        """Add one hop's tokens; a zero max disables this particular cap."""
        self.check()
        raw_total = (usage or {}).get("total_tokens")
        if isinstance(raw_total, int):
            added = raw_total
        else:
            added = sum(
                value
                for key in ("prompt_tokens", "completion_tokens")
                if isinstance((value := (usage or {}).get(key)), int)
            )
        self.tokens += max(0, added)
        if self.stop_reason is None and self.max_tokens > 0 and self.tokens > self.max_tokens:
            self.stop_reason = "agent_tree_token_limit"
        return self.stop_reason

    def snapshot(self) -> dict[str, int | float | str | None]:
        return {
            "hops": self.hops,
            "tool_calls": self.tool_calls,
            "subagents": self.subagents,
            "tokens": self.tokens,
            "elapsed_seconds": round(time.monotonic() - self.started_monotonic, 3),
            "stop_reason": self.stop_reason,
        }


__all__ = ["AgentTreeBudget"]
