"""Muestreo del fabricante en las ejecuciones de benchmark que lo piden.

Los runners de cada app mandan su propio muestreo (IFEval temperatura 0, BFCL
0.001…) y no se pueden tocar uno a uno. Cuando una ejecución pide
``sampling: "recommended"``, el gestor de benchmarks activa un override para el
perfil que está midiendo; este middleware lo engancha a las peticiones que
traen la clave de servicio de los benchmarks, y ``merge_profile_defaults`` lo
aplica por encima del cuerpo del cliente. Las peticiones de usuarios nunca lo
ven: la clave de servicio solo la tiene el runner.
"""

from __future__ import annotations

import hmac
import json
import re
import time
from contextvars import ContextVar
from typing import Any

# Los overrides activos de las ejecuciones en curso (puede haber varias a la
# vez, una por máquina); cada uno lleva el perfil al que se aplica.
current_sampling_override: ContextVar[list[dict[str, Any]] | dict[str, Any] | None] = ContextVar(
    "benchmark_sampling_override", default=None
)

# Solo muestreo: el tope de salida y lo demás sigue siendo el del benchmark.
OVERRIDE_KEYS = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repeat_penalty",
        "presence_penalty",
        "frequency_penalty",
        "dry_multiplier",
    }
)


def apply_override(profile_id: str, body: dict[str, Any]) -> dict[str, Any]:
    """Pisa el muestreo del cuerpo si hay override activo para este perfil."""
    active = current_sampling_override.get()
    candidates = [active] if isinstance(active, dict) else list(active or [])
    override = next((item for item in candidates if item.get("profile") == profile_id), None)
    if override is None:
        return body
    params = {
        key: value for key, value in (override.get("params") or {}).items() if key in OVERRIDE_KEYS
    }
    return {**body, **params}


def _bearer(scope: dict[str, Any]) -> str | None:
    for name, value in scope.get("headers") or []:
        if name == b"authorization":
            text = value.decode("latin-1")
            if text.lower().startswith("bearer "):
                return text[7:].strip()
    return None


def _active_overrides(manager: Any) -> list[dict[str, Any]]:
    if manager is None:
        return []
    listed = getattr(manager, "sampling_overrides", None)
    if listed is not None:
        return [item for item in listed if item]
    single = getattr(manager, "sampling_override", None)
    return [single] if single else []


# Lo que se anota en el entorno de cada intento: los parámetros de muestreo y
# de salida, para saber con qué se midió de verdad. (El contenido completo de
# las peticiones del runner se guarda aparte, comprimido: ``capture``.)
OBSERVED_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "repeat_penalty",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "max_tokens",
    "max_completion_tokens",
    "num_predict",
    "num_ctx",
    "reasoning_effort",
)
_OBSERVED_PATHS = (
    "/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/api/chat",
    "/api/generate",
)


def observed_params(body: dict[str, Any]) -> dict[str, Any]:
    """Los parámetros de muestreo de una petición (OpenAI u Ollama ``options``)."""
    out: dict[str, Any] = {}
    sources = [body]
    if isinstance(body.get("options"), dict):
        sources.append(body["options"])
    for source in sources:
        for key in OBSERVED_KEYS:
            value = source.get(key)
            numeric = isinstance(value, (int, float, bool))
            if numeric or (key == "reasoning_effort" and isinstance(value, str)):
                out[key] = value
    kwargs = body.get("chat_template_kwargs")
    if isinstance(kwargs, dict):
        if isinstance(kwargs.get("enable_thinking"), bool):
            out["enable_thinking"] = kwargs["enable_thinking"]
        # El resto de lo que lee la plantilla (reasoning_effort de las que lo
        # leen ahí, preserve_thinking…) también cambia lo que ve el modelo.
        for key, value in kwargs.items():
            if key != "enable_thinking" and isinstance(value, (str, int, float, bool)):
                out[f"chat_template_kwargs.{key}"] = value
    if isinstance(body.get("tools"), list):
        out["tools"] = True
    return out


# Todo lo que el runner pide a la API de inferencia (generación, embeddings,
# rerank…): con su clave, nunca la de un usuario.
_CAPTURED = re.compile(r"/(v1|api)/")


def _capturing_send(send, manager, captured: dict[str, Any]):
    """``send`` que además guarda la respuesta del runner al terminar."""
    from ocabra.benchmarks.capture import MAX_EXCHANGE_BYTES

    state: dict[str, Any] = {"status": None, "stream": False, "chunks": [], "size": 0, "cut": False}

    async def wrapped(message):
        try:
            if message.get("type") == "http.response.start":
                state["status"] = message.get("status")
                for name, value in message.get("headers") or []:
                    if name.lower() == b"content-type" and b"event-stream" in value.lower():
                        state["stream"] = True
            elif message.get("type") == "http.response.body":
                chunk = message.get("body") or b""
                room = MAX_EXCHANGE_BYTES - len(captured["request"]) - state["size"]
                if chunk and room > 0:
                    state["chunks"].append(chunk[:room])
                    state["size"] += min(len(chunk), room)
                if len(chunk) > room:
                    state["cut"] = True
                if not message.get("more_body"):
                    manager.capture_exchange(
                        node=captured["node"],
                        model=captured["model"],
                        path=captured["path"],
                        request=captured["request"],
                        response=b"".join(state["chunks"]),
                        status=state["status"],
                        duration_ms=int((time.monotonic() - captured["started"]) * 1000),
                        streamed=state["stream"],
                        truncated=state["cut"],
                    )
        except Exception:  # noqa: BLE001 — guardar nunca rompe la respuesta
            pass
        await send(message)

    return wrapped


def _node_of(path: str) -> str:
    if path.startswith("/_node/"):
        from urllib.parse import unquote

        return unquote(path[len("/_node/") :].split("/", 1)[0])
    return ""


class BenchmarkSamplingMiddleware:
    """Marca las peticiones del runner de benchmarks con el override activo."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        manager = getattr(getattr(scope.get("app"), "state", None), "benchmark_manager", None)
        receive, captured = await self._observe(scope, receive, manager)
        if captured is not None:
            send = _capturing_send(send, manager, captured)
        overrides = _active_overrides(manager)
        if not overrides:
            return await self.app(scope, receive, send)
        token = _bearer(scope)
        mine = [
            item
            for item in overrides
            if token
            and item.get("api_key")
            and hmac.compare_digest(token.encode(), str(item["api_key"]).encode())
        ]
        if not mine:
            return await self.app(scope, receive, send)
        marker = current_sampling_override.set(mine)
        try:
            return await self.app(scope, receive, send)
        finally:
            current_sampling_override.reset(marker)

    async def _observe(self, scope, receive, manager):
        """Lee el cuerpo de las peticiones del runner: anota su muestreo y lo
        prepara para guardarlo. Devuelve ``(receive, captura | None)``."""
        observe = getattr(manager, "observe_sampling", None)
        key = getattr(manager, "service_api_key", None)
        path = str(scope.get("path") or "")
        generative = path.endswith(_OBSERVED_PATHS)
        if (
            not callable(observe)
            or not key
            or scope.get("method") != "POST"
            or not (generative or _CAPTURED.search(path))
        ):
            return receive, None
        token = _bearer(scope)
        if not token or not hmac.compare_digest(token.encode(), str(key).encode()):
            return receive, None
        chunks: list[bytes] = []
        early: dict | None = None
        while True:
            message = await receive()
            if message.get("type") != "http.request":
                early = message  # desconexión antes del cuerpo: que la vea la app
                break
            chunks.append(message.get("body") or b"")
            if not message.get("more_body"):
                break
        body = b"".join(chunks)
        if early is not None:
            queued = [early]

            async def replay_disconnect():
                return queued.pop(0) if queued else await receive()

            return replay_disconnect, None
        model = None
        try:
            data = json.loads(body) if body else None
            if isinstance(data, dict) and isinstance(data.get("model"), str):
                model = data["model"]
                if generative:
                    observe(_node_of(path), model, observed_params(data))
        except Exception:  # noqa: BLE001 — anotar nunca rompe la petición
            pass
        captured = None
        if callable(getattr(manager, "capture_exchange", None)):
            captured = {"node": _node_of(path), "model": model, "path": path,
                        "request": body, "started": time.monotonic()}  # fmt: skip
        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        return replay, captured
