"""In-memory store of oversized tool results for one agent run (agentes-voz#3).

A tool result larger than ``mcp_result_max_bytes`` reaches the model cut to
its first bytes plus a notice with the total size and an identifier. The
whole text stays here, so the internal ``read_tool_result`` tool can read it
by byte ranges and search it.

Privacy (CLAUDE.md, «no guardes el contenido de las peticiones»):

* Only memory: never written to disk, logs, traces or stats. The tool's
  record carries offsets and sizes, never the text.
* One store per agent run (each ``AgentExecutor.run``/``run_stream`` call,
  subagents included): an identifier is only looked up in the store of the
  run that produced it, so a run cannot read another's results even if it
  guesses the identifier.
* A byte cap per run. A result that does not fit entirely keeps only as much
  as fits, and the notice says how much was retained.
* :meth:`ToolResultStore.clear` runs when the run ends, also on error or
  cancellation.

Offsets are UTF-8 byte offsets of the full text; every cut is moved to a
character boundary, so no read returns half a character.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import Any

READ_TOOL_NAME = "read_tool_result"
# A read returns at most this much text (also bounded by the run's
# ``mcp_result_max_bytes``).
READ_DEFAULT_BYTES = 16384
READ_MAX_BYTES = 65536
SEARCH_MAX_MATCHES = 20
SEARCH_CONTEXT_BYTES = 120
# Room left in a cut tool message for the notice that follows the head.
NOTICE_RESERVE_BYTES = 512
# Room kept in a read_tool_result reply for its header line (identifier,
# offsets and sizes: well under this).
READ_HEADER_RESERVE_BYTES = 200


def utf8_boundary(data: bytes, pos: int) -> int:
    """Largest offset ``<= pos`` that starts a UTF-8 character in *data*."""
    pos = max(0, min(pos, len(data)))
    while 0 < pos < len(data) and (data[pos] & 0xC0) == 0x80:
        pos -= 1
    return pos


def utf8_head(text: str, max_bytes: int) -> tuple[str, int]:
    """``(prefix, prefix_bytes)``: the longest prefix of *text* within *max_bytes*."""
    data = text.encode("utf-8", errors="ignore")
    end = utf8_boundary(data, max_bytes)
    return data[:end].decode("utf-8"), end


@dataclass
class _Entry:
    data: bytes
    total_bytes: int  # size of the whole result, retained or not


@dataclass
class ToolResultStore:
    """Full text of the cut tool results of one agent run, in memory only."""

    max_bytes: int
    used_bytes: int = 0
    _entries: dict[str, _Entry] = field(default_factory=dict)

    @property
    def has_results(self) -> bool:
        return bool(self._entries)

    def put(self, data: bytes, *, skip: int = 0) -> tuple[str | None, int]:
        """Keep *data* (the whole result); return ``(result_id, retained_bytes)``.

        ``retained_bytes`` is how much of *data* stays readable: all of it, a
        prefix when the run's cap is close, or ``0`` (no identifier) when
        nothing beyond the first *skip* bytes, which the model already has,
        would fit.
        """
        remaining = max(0, self.max_bytes - self.used_bytes)
        retained = len(data) if len(data) <= remaining else utf8_boundary(data, remaining)
        if retained <= skip:
            return None, 0
        result_id = f"res_{secrets.token_hex(6)}"
        while result_id in self._entries:  # pragma: no cover - 48 random bits
            result_id = f"res_{secrets.token_hex(6)}"
        self._entries[result_id] = _Entry(data=data[:retained], total_bytes=len(data))
        self.used_bytes += retained
        return result_id, retained

    def read(self, result_id: str, offset: int, max_bytes: int) -> dict[str, Any] | None:
        entry = self._entries.get(result_id)
        if entry is None:
            return None
        data = entry.data
        start = utf8_boundary(data, offset)
        end = utf8_boundary(data, start + max(1, max_bytes))
        if end <= start < len(data):
            # One character wider than max_bytes: return it whole.
            end = start + 1
            while end < len(data) and (data[end] & 0xC0) == 0x80:
                end += 1
        return {
            "result_id": result_id,
            "offset": start,
            "next_offset": end if end < len(data) else None,
            "total_bytes": entry.total_bytes,
            "retained_bytes": len(data),
            "text": data[start:end].decode("utf-8"),
        }

    def search(
        self, result_id: str, query: str, *, offset: int = 0, max_matches: int = SEARCH_MAX_MATCHES
    ) -> dict[str, Any] | None:
        entry = self._entries.get(result_id)
        if entry is None:
            return None
        data = entry.data
        needle = query.encode("utf-8")
        matches: list[dict[str, Any]] = []
        pos = data.find(needle, max(0, offset)) if needle else -1
        while pos != -1 and len(matches) < max_matches:
            lo = utf8_boundary(data, pos - SEARCH_CONTEXT_BYTES)
            hi = utf8_boundary(data, pos + len(needle) + SEARCH_CONTEXT_BYTES)
            if hi < pos + len(needle):
                hi = pos + len(needle)
            matches.append(
                {"offset": pos, "context": data[lo:hi].decode("utf-8", errors="replace")}
            )
            pos = data.find(needle, pos + max(1, len(needle)))
        return {
            "result_id": result_id,
            "query": query,
            "matches": matches,
            "more_from_offset": pos if pos != -1 else None,
            "total_bytes": entry.total_bytes,
            "retained_bytes": len(data),
        }

    def clear(self) -> None:
        self._entries.clear()
        self.used_bytes = 0


def read_tool_schema(name: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": (
                "Read more of a tool result that was cut because it was too large. "
                "Pass the result_id from the truncation notice and an offset (UTF-8 "
                "bytes) to read the next part, or pass query to find where a text "
                "appears (returns offsets you can then read from). Only results "
                "of this run are available."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "result_id": {"type": "string"},
                    "offset": {"type": "integer", "minimum": 0},
                    "max_bytes": {"type": "integer", "minimum": 1, "maximum": READ_MAX_BYTES},
                    "query": {"type": "string", "minLength": 1},
                },
                "required": ["result_id"],
                "additionalProperties": False,
            },
        },
    }


def truncation_notice(
    *, tool_name: str, result_id: str | None, head_bytes: int, total_bytes: int, retained: int
) -> str:
    """The note appended to a cut result, telling the model how to get the rest."""
    if result_id is None:
        return (
            f"\n\n[Result truncated: showing the first {head_bytes} of {total_bytes} bytes. "
            "The rest was not kept: this run already holds the maximum of cut results "
            "it may keep in memory.]"
        )
    kept = (
        ""
        if retained >= total_bytes
        else (
            f" Only the first {retained} bytes were kept (the run's memory limit for "
            "cut results was reached); the rest is lost."
        )
    )
    return (
        f"\n\n[Result truncated: showing the first {head_bytes} of {total_bytes} bytes. "
        f'The full result is available as result_id="{result_id}": call {tool_name} '
        f"with offset={head_bytes} to continue reading, or with query to search it.{kept}]"
    )


__all__ = [
    "NOTICE_RESERVE_BYTES",
    "READ_DEFAULT_BYTES",
    "READ_HEADER_RESERVE_BYTES",
    "READ_MAX_BYTES",
    "READ_TOOL_NAME",
    "ToolResultStore",
    "read_tool_schema",
    "truncation_notice",
    "utf8_boundary",
    "utf8_head",
]
