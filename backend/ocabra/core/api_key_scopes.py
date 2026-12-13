"""Scopes of an API key: what a key may call, on top of its owner's role.

A key without scopes (``api_keys.scopes IS NULL``) can do everything its
owner's role allows — the behaviour before scopes existed. A key with scopes
can only call the endpoints those scopes cover; the role keeps applying on
top (a ``read`` key of a plain user still cannot read ``/ocabra/users``).

A scope is either a **named scope** from :data:`SCOPES` (``read``, ``chat``,
``admin``…) or an **endpoint rule** ``"METHOD /path"``:

* ``METHOD`` is ``GET``, ``POST``, ``PUT``, ``PATCH``, ``DELETE``, ``WS``
  (WebSocket) or ``*`` (any).
* ``/path`` is matched exactly; ``/path/*`` matches ``/path`` and everything
  below it.

The check runs where the key is resolved (``get_current_user`` and the
Realtime WebSocket), so it covers every authenticated endpoint without each
handler having to opt in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Methods a scope rule can name. ``HEAD`` counts as ``GET`` and ``OPTIONS``
#: (CORS preflight) too: they never change anything.
METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE", "WS")
_READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

#: Prefixes an endpoint rule may target (the authenticated API surface).
_RULE_PREFIXES = ("/v1", "/api", "/ocabra")

#: Always allowed to any scoped key: knowing who you are is harmless and lets
#: a client find out what its key can do.
_ALWAYS_ALLOWED = (("GET", "/ocabra/auth/me"),)

MAX_SCOPES = 64

#: Lets a key create, list and revoke its descendants (core/api_key_tree.py).
#: Never inherited: a child key gets it only when asked for explicitly.
KEYS_MANAGE = "keys:manage"
_RULE_RE = re.compile(r"^(GET|POST|PUT|PATCH|DELETE|WS|\*) (/[A-Za-z0-9._~:@!$&'()+,;=%/-]*\*?)$")


@dataclass(frozen=True)
class _Rule:
    methods: frozenset[str] | None  # None = any method
    path: str
    subtree: bool  # also matches everything below ``path``

    def matches(self, method: str, path: str) -> bool:
        if self.methods is not None and method not in self.methods:
            return False
        if path == self.path:
            return True
        return self.subtree and path.startswith(self.path.rstrip("/") + "/")


@dataclass(frozen=True)
class ScopeDef:
    """A named scope: what it is called in the panel and what it covers."""

    id: str
    label: str
    description: str
    rules: tuple[_Rule, ...]
    #: Any GET/HEAD anywhere (the ``read`` scope).
    any_read: bool = False


def _r(methods: str | None, path: str, subtree: bool = False) -> _Rule:
    return _Rule(frozenset(methods.split(",")) if methods else None, path, subtree)


SCOPES: dict[str, ScopeDef] = {
    s.id: s
    for s in (
        ScopeDef(
            "read",
            "Solo lectura",
            "Cualquier GET de la API (listar modelos, consultar ficheros, lotes, "
            "estado…), dentro de lo que permita el rol. No genera ni cambia nada.",
            (),
            any_read=True,
        ),
        ScopeDef(
            "models:read",
            "Listar modelos",
            "GET /v1/models, /v1/audio/voices y en Ollama /api/tags, /api/ps, "
            "/api/version y /api/show.",
            (
                _r("GET", "/v1/models", subtree=True),
                _r("GET", "/v1/audio/voices"),
                _r("GET", "/api/tags"),
                _r("GET", "/api/ps"),
                _r("GET", "/api/version"),
                _r("POST", "/api/show"),
            ),
        ),
        ScopeDef(
            "chat",
            "Chat y completions",
            "POST /v1/chat/completions, /v1/completions, /api/chat y /api/generate.",
            (
                _r("POST", "/v1/chat/completions"),
                _r("POST", "/v1/completions"),
                _r("POST", "/api/chat"),
                _r("POST", "/api/generate"),
            ),
        ),
        ScopeDef(
            "embeddings",
            "Embeddings y rerank",
            "POST /v1/embeddings, /v1/rerank, /v1/score, /v1/pooling, /v1/classify, "
            "/api/embed y /api/embeddings.",
            (
                _r("POST", "/v1/embeddings"),
                _r("POST", "/v1/rerank"),
                _r("POST", "/v1/score"),
                _r("POST", "/v1/pooling"),
                _r("POST", "/v1/classify"),
                _r("POST", "/api/embed"),
                _r("POST", "/api/embeddings"),
            ),
        ),
        ScopeDef(
            "audio",
            "Audio y voz",
            "/v1/audio/* (voz, transcripción, música) y la WebSocket /v1/realtime.",
            (
                _r("GET,POST", "/v1/audio", subtree=True),
                _r("WS", "/v1/realtime"),
            ),
        ),
        ScopeDef(
            "images",
            "Imágenes",
            "/v1/images/* (generar, editar, escalar).",
            (_r(None, "/v1/images", subtree=True),),
        ),
        ScopeDef(
            "video",
            "Vídeo",
            "/v1/videos y sus subrutas.",
            (_r(None, "/v1/videos", subtree=True),),
        ),
        ScopeDef(
            "files",
            "Ficheros",
            "/v1/files: subir, listar, descargar y borrar.",
            (_r(None, "/v1/files", subtree=True),),
        ),
        ScopeDef(
            "batches",
            "Lotes",
            "/v1/batches: crear, consultar y cancelar lotes (los ficheros van aparte, en «files»).",
            (_r(None, "/v1/batches", subtree=True),),
        ),
        ScopeDef(
            "models:manage",
            "Descargar y borrar modelos (Ollama)",
            "POST /api/pull y DELETE /api/delete.",
            (_r("POST", "/api/pull"), _r("DELETE", "/api/delete")),
        ),
        ScopeDef(
            KEYS_MANAGE,
            "Gestionar claves hijas",
            "Crear, listar y revocar claves que cuelgan de esta (GET/POST "
            "/ocabra/auth/keys, DELETE /ocabra/auth/keys/*). Una clave solo ve y "
            "revoca su propia descendencia. Una hija no lo hereda: hay que pedirlo "
            "de forma explícita al crearla.",
            (
                _r("GET,POST", "/ocabra/auth/keys"),
                _r("DELETE", "/ocabra/auth/keys", subtree=True),
            ),
        ),
        ScopeDef(
            "admin",
            "Administración",
            "Toda la API de administración /ocabra/* (lectura y escritura), "
            "dentro de lo que permita el rol.",
            (_r(None, "/ocabra", subtree=True),),
        ),
    )
}

#: Shortcut presets the panel offers. Not stored: a key keeps the expanded list.
PRESETS: dict[str, tuple[str, ...]] = {
    "read_only": ("read",),
    "inference": ("models:read", "chat", "embeddings", "audio", "images", "video"),
}


class ScopeError(ValueError):
    """An invalid scope list (unknown name, malformed rule, too many)."""


def _parse_rule(scope: str) -> _Rule | None:
    m = _RULE_RE.match(scope)
    if m is None:
        return None
    method, path = m.group(1), m.group(2)
    subtree = path.endswith("/*")
    if path.endswith("*") and not subtree:
        return None  # a bare trailing * other than "/*" is not supported
    if subtree:
        path = path[:-2] or "/"
    path = path.rstrip("/") or "/"
    if not any(path == p or path.startswith(p + "/") for p in _RULE_PREFIXES):
        return None
    if "/../" in path + "/" or "//" in path:
        return None
    return _Rule(None if method == "*" else frozenset({method}), path, subtree)


def normalize_scopes(scopes: list[str] | None) -> list[str] | None:
    """Validate and canonicalise a scope list for storage.

    ``None`` stays ``None`` (no restriction). A list is stripped, deduplicated
    and sorted; method names in endpoint rules are upper-cased. An empty list
    is valid and means the key can call nothing but ``GET /ocabra/auth/me``.

    Raises:
        ScopeError: an unknown named scope, a malformed endpoint rule or more
            than :data:`MAX_SCOPES` entries.
    """
    if scopes is None:
        return None
    out: set[str] = set()
    for raw in scopes:
        scope = " ".join(str(raw).split())
        if not scope:
            continue
        if " " in scope:
            method, _, path = scope.partition(" ")
            scope = f"{method.upper()} {path}"
            if _parse_rule(scope) is None:
                raise ScopeError(
                    f"Invalid endpoint rule {raw!r}: use 'METHOD /path' or 'METHOD /path/*' "
                    f"with METHOD in {', '.join(METHODS)} or *, under /v1, /api or /ocabra"
                )
        elif scope not in SCOPES:
            raise ScopeError(
                f"Unknown scope {raw!r}; valid scopes: {', '.join(SCOPES)} "
                "or an endpoint rule 'METHOD /path'"
            )
        out.add(scope)
    if len(out) > MAX_SCOPES:
        raise ScopeError(f"A key can have at most {MAX_SCOPES} scopes")
    return sorted(out)


def _normalize_method(method: str) -> str:
    method = method.upper()
    return "GET" if method in _READ_METHODS else method


def scopes_allow(scopes: list[str] | None, method: str, path: str) -> bool:
    """Whether a key with ``scopes`` may call ``method path``.

    ``scopes=None`` (no restriction) always allows. ``method`` is the HTTP
    method, or ``"WS"`` for a WebSocket.
    """
    if scopes is None:
        return True
    raw_method = method.upper()
    method = _normalize_method(raw_method)
    path = path.rstrip("/") or "/"
    if (method, path) in _ALWAYS_ALLOWED:
        return True
    for scope in scopes:
        named = SCOPES.get(scope)
        if named is not None:
            if named.any_read and raw_method in _READ_METHODS:
                return True
            if any(rule.matches(method, path) for rule in named.rules):
                return True
            continue
        rule = _parse_rule(scope)
        if rule is not None and rule.matches(method, path):
            return True
    return False


def scopes_within(child: list[str] | None, parent: list[str] | None) -> bool:
    """Whether ``child`` grants nothing ``parent`` does not.

    Used when a scoped key creates another key: the new one cannot widen what
    the creating key can do. Deliberately literal for endpoint rules (each
    must also be in ``parent`` or be covered by one of ``parent``'s scopes for
    its exact method and path), so it errs on the side of refusing.
    """
    if parent is None:
        return True
    if child is None:
        return False
    parent_set = set(parent)
    for scope in child:
        if scope in parent_set:
            continue
        if scope in SCOPES:
            # A named scope is within the parent if every rule it has is.
            named = SCOPES[scope]
            if named.any_read:
                return False
            for rule in named.rules:
                if rule.subtree:
                    return False
                methods = rule.methods or frozenset(METHODS)
                if not all(scopes_allow(parent, m, rule.path) for m in methods):
                    return False
            continue
        rule = _parse_rule(scope)
        if rule is None or rule.subtree or rule.methods is None:
            return False
        if not all(scopes_allow(parent, m, rule.path) for m in rule.methods):
            return False
    return True


def catalog() -> list[dict]:
    """Named scopes for the panel and API clients (``GET /ocabra/auth/scopes``)."""
    return [{"id": s.id, "label": s.label, "description": s.description} for s in SCOPES.values()]
