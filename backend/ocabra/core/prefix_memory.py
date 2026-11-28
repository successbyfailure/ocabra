"""Which part of a chat prompt llama-server will most likely find in its cache.

The adaptive admission (``FairSlotGate``) caps concurrency by the size of the
prompt to prefill: two in flight at most from 64k tokens, one prefilling at a
time from 32k. It used to judge by the whole prompt. An agent conversation
re-sends its history every turn, and llama-server reuses the prefix it already
processed, so a 95k-token turn usually prefills a few thousand. 2026-11-28:
ornith-1.5:35b, with ~90 % of every prompt cached, kept requests waiting with
free slots because each one counted as a 90k prefill.

``PrefixMemory`` remembers, per worker, a fingerprint of each recent request's
message list and how many tokens it had. A new request whose first messages
are exactly one of those lists continues that conversation: those tokens are
very likely in the cache and are not counted as prefill. It is an estimate:
llama-server may have dropped that prefix (more conversations than slots);
then the request just prefills more than the gate assumed, it does not fail.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from typing import Any

MAX_ENTRIES_PER_WORKER = 256
TTL_S = 30 * 60


def _fingerprints(messages: list[Any]) -> list[str]:
    """Cumulative fingerprint after each message (``[i]`` covers ``messages[: i + 1]``)."""
    digest = hashlib.sha256()
    out: list[str] = []
    for message in messages:
        digest.update(json.dumps(message, sort_keys=True, ensure_ascii=False, default=str).encode())
        digest.update(b"\x1e")
        out.append(digest.copy().hexdigest())
    return out


class PrefixMemory:
    def __init__(self, *, max_entries: int = MAX_ENTRIES_PER_WORKER, ttl_s: float = TTL_S):
        self._max = max_entries
        self._ttl = ttl_s
        # worker -> (identity of the running process, {fingerprint: (tokens, at)})
        self._workers: dict[str, tuple[Any, OrderedDict[str, tuple[int, float]]]] = {}

    def _entries(self, worker: str, identity: Any) -> OrderedDict[str, tuple[int, float]]:
        current = self._workers.get(worker)
        if current is None or current[0] != identity:
            # A new process has an empty cache: forget what the old one had.
            current = (identity, OrderedDict())
            self._workers[worker] = current
        return current[1]

    def uncached_tokens(
        self, worker: str, identity: Any, body: dict[str, Any], prompt_tokens: int
    ) -> int:
        """Tokens of *body* to prefill, and remember it for the next turn."""
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or prompt_tokens <= 0:
            return prompt_tokens
        prints = _fingerprints(messages)
        entries = self._entries(worker, identity)
        now = time.monotonic()
        cached = 0
        # The longest earlier request this one extends (not itself: a retry of
        # the same prompt also hits the cache, so include the full list too).
        for fingerprint in reversed(prints):
            hit = entries.get(fingerprint)
            if hit is not None and now - hit[1] <= self._ttl:
                cached = min(hit[0], prompt_tokens)
                break
        entries[prints[-1]] = (prompt_tokens, now)
        entries.move_to_end(prints[-1])
        while len(entries) > self._max:
            entries.popitem(last=False)
        return max(0, prompt_tokens - cached)

    def forget(self, worker: str) -> None:
        self._workers.pop(worker, None)
