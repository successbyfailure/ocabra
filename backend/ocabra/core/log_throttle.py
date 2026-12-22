"""Rate limit for log lines caused by DNS resolution failures.

A node without a working resolver (tester report, 2026-12-21) repeats the same
"Temporary failure in name resolution" from every periodic task that reaches
the outside — registry metadata, update checks, peers — and the log fills
with it, burying everything else. The first occurrence of each event is
logged as usual; repeats of the same event are dropped for
``DNS_LOG_INTERVAL_S`` and the next one that gets through says how many were
dropped. Only DNS failures are throttled: any other error is logged every time.
"""

from __future__ import annotations

import logging
import socket
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import structlog

DNS_LOG_INTERVAL_S = 300.0

_DNS_MARKERS = (
    "temporary failure in name resolution",
    "name or service not known",
    "nodename nor servname",
    "no address associated with hostname",
    "getaddrinfo failed",
    "failed to resolve",
)


def _exception_is_dns(exc: BaseException | None) -> bool:
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, socket.gaierror) or _text_is_dns(str(exc)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _text_is_dns(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in _DNS_MARKERS)


def _exc_from_info(exc_info: Any) -> BaseException | None:
    if isinstance(exc_info, BaseException):
        return exc_info
    if isinstance(exc_info, tuple) and len(exc_info) == 3:
        return exc_info[1]
    if exc_info is True:
        return sys.exc_info()[1]
    return None


class DnsFailureThrottle:
    """Decides whether a DNS-failure log line for *key* is emitted now."""

    def __init__(
        self,
        interval_s: float = DNS_LOG_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._interval_s = interval_s
        self._clock = clock
        self._last: dict[str, float] = {}
        self._dropped: dict[str, int] = {}
        self._lock = threading.Lock()

    def admit(self, key: str) -> int | None:
        """``None`` to drop the line, else how many were dropped since the last one."""
        now = self._clock()
        with self._lock:
            last = self._last.get(key)
            if last is not None and now - last < self._interval_s:
                self._dropped[key] = self._dropped.get(key, 0) + 1
                return None
            self._last[key] = now
            return self._dropped.pop(key, 0)

    # structlog processor
    def __call__(self, _logger: Any, _method: str, event_dict: dict[str, Any]) -> dict[str, Any]:
        if not _event_is_dns(event_dict):
            return event_dict
        dropped = self.admit(f"structlog:{event_dict.get('event')}")
        if dropped is None:
            raise structlog.DropEvent
        if dropped:
            event_dict["dns_repeats_suppressed"] = dropped
        return event_dict


def _event_is_dns(event_dict: dict[str, Any]) -> bool:
    if _exception_is_dns(_exc_from_info(event_dict.get("exc_info"))):
        return True
    for value in event_dict.values():
        if isinstance(value, BaseException) and _exception_is_dns(value):
            return True
        if isinstance(value, str) and _text_is_dns(value):
            return True
    return False


class DnsLogFilter(logging.Filter):
    """Same throttle for the standard library loggers (``huggingface_hub``, httpx…)."""

    def __init__(self, throttle: DnsFailureThrottle) -> None:
        super().__init__()
        self._throttle = throttle

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 — a broken record is not ours to judge
            return True
        exc = record.exc_info[1] if record.exc_info else None
        if not (_text_is_dns(message) or _exception_is_dns(exc)):
            return True
        dropped = self._throttle.admit(f"logging:{record.name}:{record.msg}")
        if dropped is None:
            return False
        if dropped:
            record.msg = f"{record.msg} (DNS failure repeated {dropped} more times)"
        return True


dns_throttle = DnsFailureThrottle()


def install_stdlib_filter(throttle: DnsFailureThrottle = dns_throttle) -> None:
    """Attach the throttle to the root handlers and to ``logging.lastResort``
    (what prints library warnings when nothing configured a handler)."""
    handlers = list(logging.getLogger().handlers)
    if logging.lastResort is not None:
        handlers.append(logging.lastResort)
    for handler in handlers:
        if not any(isinstance(f, DnsLogFilter) for f in handler.filters):
            handler.addFilter(DnsLogFilter(throttle))
