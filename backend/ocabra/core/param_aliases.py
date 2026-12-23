"""Request fields that are two names for one setting.

``max_tokens``/``max_completion_tokens`` (and Ollama's ``num_predict``) are
the same output cap, and ``repeat_penalty``/``repetition_penalty`` the same
penalty. When defaults (a profile's or an agent's ``request_defaults``) are
merged under a request body, a default under one name must not survive next
to the client's value under the other: oCabra reads ``max_completion_tokens``
before ``max_tokens`` (``output_limits``, ``runtime_coordinator``,
``admission``, ``reasoning``), so the default would win over what the client
asked for.
"""

from __future__ import annotations

from typing import Any

ALIAS_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"max_tokens", "max_completion_tokens", "num_predict"}),
    frozenset({"repeat_penalty", "repetition_penalty"}),
)


def aliases_of(key: str) -> frozenset[str]:
    """The other names of *key* (empty if it has none)."""
    for group in ALIAS_GROUPS:
        if key in group:
            return group - {key}
    return frozenset()


def without_shadowed_aliases(defaults: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    """*defaults* minus every key whose setting *body* already sets under another name."""
    dropped = {
        alias for key, value in body.items() if value is not None for alias in aliases_of(key)
    }
    return {k: v for k, v in defaults.items() if k not in dropped}
