import json as _json
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx
import structlog

from ocabra.backends.base import BackendInterface, WorkerInfo
from ocabra.config import settings
from ocabra.core.fair_slot_gate import WorkerPoolFairGates
from ocabra.core.model_ref import is_llama_cpp_family
from ocabra.core.prefix_memory import PrefixMemory
from ocabra.core.request_telemetry import RequestRuntimeTelemetry, current_inflight_request_id
from ocabra.core.runtime_coordinator import estimate_prompt_tokens

logger = structlog.get_logger(__name__)

_EMPTY_THINK_PREFIX_RE = re.compile(r"^\s*<think>\s*</think>\s*", re.IGNORECASE)


def _strip_empty_think_prefix(content: Any) -> Any:
    """Remove only a leading, empty Qwen-style thinking block."""

    if not isinstance(content, str):
        return content
    return _EMPTY_THINK_PREFIX_RE.sub("", content, count=1)


def _consume_think_prefix(content: str) -> tuple[str, bool]:
    """Resolve a possibly chunked empty ``<think>`` prefix.

    Returns ``(output, resolved)``. While unresolved, callers retain the
    accumulated prefix and emit an empty content delta. A non-empty thinking
    block is released untouched; only an empty one is removed.
    """

    candidate = content.lstrip()
    lowered = candidate.lower()
    opening = "<think>"
    if not lowered or opening.startswith(lowered):
        return "", False
    if not lowered.startswith(opening):
        return content, True

    after_open = candidate[len(opening) :]
    close_at = after_open.lower().find("</think>")
    if close_at >= 0:
        if after_open[:close_at].strip():
            return content, True
        return _strip_empty_think_prefix(content), True
    if after_open.strip():
        return content, True
    return "", False


def _ollama_native_messages(messages: Any) -> tuple[list[dict[str, Any]], bool]:
    """Convert OpenAI content blocks to Ollama native chat messages.

    Ollama's OpenAI endpoint accepts ``content`` arrays, while ``/api/chat``
    requires a string plus a separate base64 ``images`` list.  Remote image
    URLs and unknown block types stay on the OpenAI endpoint because fetching
    arbitrary URLs here would both change semantics and introduce SSRF risk.
    """

    if not isinstance(messages, list):
        return [], False

    converted: list[dict[str, Any]] = []
    for raw_message in messages:
        if not isinstance(raw_message, dict):
            return [], False
        message = dict(raw_message)
        content = message.get("content")
        if not isinstance(content, list):
            converted.append(message)
            continue

        text_parts: list[str] = []
        images = list(message.get("images") or [])
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
                continue
            if not isinstance(block, dict):
                return [], False

            block_type = str(block.get("type") or "")
            text = block.get("text")
            if block_type in {"text", "input_text", "output_text"} and isinstance(text, str):
                text_parts.append(text)
                continue
            if block_type == "image_url":
                image_url = block.get("image_url")
                url = image_url.get("url") if isinstance(image_url, dict) else image_url
                if not isinstance(url, str) or not url.startswith("data:"):
                    return [], False
                marker = ";base64,"
                if marker not in url:
                    return [], False
                images.append(url.split(marker, 1)[1])
                continue
            return [], False

        message["content"] = "".join(text_parts)
        if images:
            message["images"] = images
        converted.append(message)
    return converted, True


def _coerce_tool_arguments_to_object(messages: list[dict[str, Any]]) -> None:
    """Normalize assistant tool_calls' ``arguments`` to Ollama's native format.

    OpenAI-standard clients send ``arguments`` as a JSON-encoded STRING
    (e.g. ``'{"city":"Madrid"}'``); Ollama's native ``/api/chat`` expects a
    dict. Without this coercion, the second turn of a tool loop fails with
    ``upstream_invalid_request: Value looks like object, but can't find
    closing '}' symbol`` because Ollama tries to parse the already-JSON
    string as a dict.
    """
    for message in messages:
        if not isinstance(message, dict):
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for call in tool_calls:
            if not isinstance(call, dict):
                continue
            function = call.get("function")
            if not isinstance(function, dict):
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    function["arguments"] = _json.loads(arguments) if arguments else {}
                except _json.JSONDecodeError:
                    # Leave as-is; Ollama may still handle string arguments
                    # on malformed input, otherwise the upstream error
                    # bubbles up untouched.
                    pass


def _apply_openai_tool_choice(native: dict[str, Any], tool_choice: Any) -> None:
    """Translate OpenAI's ``tool_choice`` into something Ollama can honour.

    Ollama 0.4+ does not expose a native ``tool_choice`` knob; the model
    decides. We approximate by filtering ``tools`` and injecting a system
    instruction so the model behaves as if the knob existed:

    - ``"auto"`` / unset: pass tools through, let the model decide.
    - ``"none"``: strip ``tools`` entirely; the model never sees them.
    - ``"required"``: keep tools and nudge the model to invoke one.
    - ``{"type":"function","function":{"name":"X"}}``: keep ONLY that tool
      and nudge the model to invoke it specifically.
    """
    if tool_choice in (None, "auto"):
        return
    tools = native.get("tools") or []
    messages = native.get("messages") or []
    if tool_choice == "none":
        native.pop("tools", None)
        return
    if tool_choice == "required":
        if tools:
            system_hint = (
                "You MUST call one of the provided tools to answer this "
                "turn. Do not reply with plain text."
            )
            native["messages"] = [
                {"role": "system", "content": system_hint},
                *messages,
            ]
        return
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function") or {}
        name = function.get("name")
        if isinstance(name, str) and name:
            filtered = [
                tool
                for tool in tools
                if isinstance(tool, dict) and (tool.get("function") or {}).get("name") == name
            ]
            if filtered:
                native["tools"] = filtered
            system_hint = (
                f"You MUST call the tool named '{name}' to answer this "
                "turn. Do not reply with plain text and do not call any "
                "other tool."
            )
            native["messages"] = [
                {"role": "system", "content": system_hint},
                *messages,
            ]


def _ollama_native_body(path: str, body: dict) -> tuple[str, dict, str | None]:
    """Translate Ollama's OpenAI shim requests to its native API.

    The native endpoints are required for runtime presets because Ollama's
    OpenAI-compatible endpoints ignore ``options.num_ctx`` and silently reload
    the daemon default context.
    """

    if path not in {"/v1/chat/completions", "/v1/completions"}:
        return path, body, None
    kind = "chat" if path.endswith("chat/completions") else "completion"
    native: dict[str, Any] = {
        "model": body.get("model"),
        "stream": bool(body.get("stream", False)),
    }
    if kind == "chat":
        messages, compatible = _ollama_native_messages(body.get("messages", []))
        if not compatible:
            return path, body, None
        _coerce_tool_arguments_to_object(messages)
        native["messages"] = messages
        for key in ("tools", "format", "think", "keep_alive"):
            if key in body:
                native[key] = body[key]
        _apply_openai_tool_choice(native, body.get("tool_choice"))
        native_path = "/api/chat"
    else:
        native["prompt"] = body.get("prompt", "")
        for key in ("suffix", "system", "template", "raw", "format", "think", "keep_alive"):
            if key in body:
                native[key] = body[key]
        native_path = "/api/generate"

    options = dict(body.get("options") or {})
    aliases = {
        "max_completion_tokens": "num_predict",
        "max_tokens": "num_predict",
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "stop": "stop",
        "seed": "seed",
        "frequency_penalty": "frequency_penalty",
        "presence_penalty": "presence_penalty",
    }
    for source, target in aliases.items():
        if source in body and target not in options:
            options[target] = body[source]
    native["options"] = options
    return native_path, native, kind


def _normalize_tool_calls_from_ollama(
    tool_calls: Any,
) -> list[dict[str, Any]]:
    """Reshape Ollama's tool_calls into the OpenAI wire format.

    Ollama emits each call as ``{"function": {"index": N, "name": X,
    "arguments": {...}}}``. OpenAI clients expect
    ``{"index": N, "id": "call_...", "type": "function",
    "function": {"name": X, "arguments": "<json-string>"}}`` and the AI SDK
    treats ``arguments`` as a plain string. Mismatched shapes break every
    standard client that parses on the OpenAI schema (including Vercel's
    AI SDK and openai-python).

    Returns a NEW list; the input is left untouched for the stream path
    that reuses this helper per chunk.
    """
    if not isinstance(tool_calls, list):
        return []
    normalized: list[dict[str, Any]] = []
    for position, raw in enumerate(tool_calls):
        if not isinstance(raw, dict):
            continue
        source = dict(raw)
        function = dict(source.get("function") or {})
        inner_index = function.pop("index", None)
        index = source.get("index")
        if index is None:
            index = inner_index if isinstance(inner_index, int) else position
        name = function.get("name") or ""
        arguments = function.get("arguments")
        if isinstance(arguments, (dict, list)):
            function["arguments"] = _json.dumps(arguments, ensure_ascii=False)
        elif arguments is None:
            function["arguments"] = ""
        elif not isinstance(arguments, str):
            function["arguments"] = _json.dumps(arguments, ensure_ascii=False)
        call_id = source.get("id")
        if not isinstance(call_id, str) or not call_id:
            call_id = f"call_{uuid.uuid4().hex[:12]}"
        normalized.append(
            {
                "index": int(index) if isinstance(index, (int, float)) else position,
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": function.get("arguments") or "",
                },
            }
        )
    return normalized


def _ollama_native_response(kind: str, result: dict, model: str) -> dict:
    usage = {
        "prompt_tokens": int(result.get("prompt_eval_count") or 0),
        "completion_tokens": int(result.get("eval_count") or 0),
    }
    usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    common = {
        "id": f"{kind}-{uuid.uuid4().hex}",
        "created": int(time.time()),
        "model": model,
        "usage": usage,
    }
    if kind == "chat":
        message = dict(result.get("message") or {})
        if "thinking" in message and "reasoning_content" not in message:
            message["reasoning_content"] = message.pop("thinking")
        raw_tool_calls = message.get("tool_calls")
        normalized_tool_calls = _normalize_tool_calls_from_ollama(raw_tool_calls)
        if normalized_tool_calls:
            message["tool_calls"] = normalized_tool_calls
        elif "tool_calls" in message:
            message.pop("tool_calls")
        # OpenAI contract: finish_reason MUST be "tool_calls" whenever the
        # assistant turn emits any tool_calls, regardless of Ollama's own
        # done_reason (Ollama frequently returns "stop" even when it also
        # emits a tool_call, which breaks downstream dispatchers that key
        # off this field).
        if normalized_tool_calls:
            finish_reason = "tool_calls"
        else:
            finish_reason = result.get("done_reason") or "stop"
        return {
            **common,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
        }
    return {
        **common,
        "object": "text_completion",
        "choices": [
            {
                "index": 0,
                "text": str(result.get("response") or ""),
                "finish_reason": result.get("done_reason") or "stop",
            }
        ],
    }


class InferenceTimeoutError(TimeoutError):
    """An inference worker exceeded the configured upstream timeout."""

    def __init__(self, model_id: str, path: str, timeout_s: int) -> None:
        self.model_id = model_id
        self.path = path
        self.timeout_s = timeout_s
        super().__init__(f"Inference for model '{model_id}' timed out after {timeout_s}s")


class WorkerGoneError(KeyError):
    """The worker a request was sent to no longer exists.

    Usually it was there when the request was routed and went away while the
    request waited for a fair-share slot (manual unload, a crash, a service
    claiming the GPU). A ``KeyError`` subclass so existing ``except KeyError``
    callers keep working; endpoints answer 503 (``worker_unloaded``) and
    router requests are re-routed once instead (2026-11-13).
    """

    def __init__(self, model_id: str) -> None:
        super().__init__(f"No worker found for model '{model_id}'")
        self.model_id = model_id

    def __str__(self) -> str:
        return str(self.args[0])


class VisionNoRoomError(RuntimeError):
    """An image reached a llama.cpp worker whose card has no room for the
    vision projector, and shrinking its context cannot free enough.

    2026-11-15: ``qwen3.8:27b-abliterated`` (preset ``normal``, 16k context,
    weights filling the 3090) escaped as a bare 500. Endpoints answer 503
    ``vision_no_room`` with a message that says what to do.
    """


class WorkerDegradedError(RuntimeError):
    """A worker has failed repeatedly in a way that indicates its backend
    process died (not a one-off error) — raised instead of forwarding another
    request so callers fail fast rather than queueing behind a dead worker."""

    def __init__(self, model_id: str, failure_count: int) -> None:
        self.model_id = model_id
        self.failure_count = failure_count
        super().__init__(
            f"Worker for model '{model_id}' failed {failure_count} consecutive "
            "times and looks like its backend process died; rejecting new "
            "requests until it recovers"
        )


def _take_reservation(model_id: str) -> int | None:
    """Lease reserved for this voice turn on ``model_id``, if any."""
    from ocabra.core.request_priority import current_slot_reservation

    reservation = current_slot_reservation.get()
    return reservation.take(model_id) if reservation is not None else None


@dataclass
class _ForwardPrep:
    """Preámbulo común de ``_forward_request_unfair`` y ``_forward_stream_unfair``:
    localiza el worker, deja que el backend prepare el cuerpo y las cabeceras,
    aplica la adaptación de Ollama y calcula la URL destino."""

    worker: WorkerInfo
    request_headers: dict[str, str]
    path: str
    body: dict
    url: str
    ollama_adapter: str | None
    requested_model: str
    timeout_s: int


# Substrings of a 5xx body that indicate the backend's own process died
# rather than a request-specific error (bad input, OOM on this one prompt,
# etc). Matching on these keeps the breaker from tripping on ordinary 5xx
# noise — only patterns that mean "the runner itself is gone" count.
_DEAD_BACKEND_MARKERS = (
    "no longer running",
    "connection refused",
    "connect call failed",
)


def _summarize_messages_for_log(body: dict) -> list[dict] | None:
    """Structural (not content) summary of a chat ``messages`` list for error
    logs — role, content type/length, tool_calls count, presence of
    reasoning_content — without dumping user/model text into logs. Added
    after a gemma4 worker crash (2026-10-27) that cost a debugging cycle
    purely because the triggering message shape wasn't recoverable after
    the fact; see gpu-bench README.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None
    out = []
    for m in messages:
        if not isinstance(m, dict):
            out.append({"type": type(m).__name__})
            continue
        content = m.get("content")
        out.append(
            {
                "role": m.get("role"),
                "content_type": type(content).__name__ if content is not None else "None",
                "content_len": len(content) if isinstance(content, (str, list)) else None,
                "tool_calls": len(m["tool_calls"]) if isinstance(m.get("tool_calls"), list) else 0,
                "has_reasoning_content": bool(m.get("reasoning_content")),
            }
        )
    return out


def _log_upstream_http_error(
    logger_, event: str, *, model_id: str, path: str, body: dict, exc: httpx.HTTPStatusError
) -> None:
    try:
        error_body = exc.response.text[:2000]
    except Exception:  # noqa: BLE001 — best-effort diagnostics only
        error_body = None
    logger_.warning(
        event,
        model_id=model_id,
        path=path,
        status_code=exc.response.status_code,
        error_body=error_body,
        messages=_summarize_messages_for_log(body),
    )


def _consume_progress_event(event: bytes, *, request_id: str, sink: Any, strip: bool) -> bytes:
    """Procesa un evento SSE con ``prompt_progress``; devuelve lo que reenviar."""
    text = event.decode("utf-8", errors="ignore")
    data_lines = [line[5:].lstrip() for line in text.splitlines() if line.startswith("data:")]
    if len(data_lines) != 1:
        return event
    try:
        payload = _json.loads(data_lines[0])
    except ValueError:
        return event
    if not isinstance(payload, dict):
        return event
    progress = payload.get("prompt_progress")
    if isinstance(progress, dict):

        def _int(key: str) -> int | None:
            value = progress.get(key)
            return int(value) if isinstance(value, (int, float)) else None

        try:
            sink(
                request_id,
                total=_int("total"),
                cached=_int("cache"),
                processed=_int("processed"),
                elapsed_ms=_int("time_ms"),
            )
        except Exception:  # noqa: BLE001 — telemetria, nunca rompe el stream
            logger.debug("prompt_progress_sink_failed", request_id=request_id)
    if not strip:
        return event
    payload.pop("prompt_progress", None)
    if not _sse_payload_has_output(payload):
        return b""
    return f"data: {_json.dumps(payload, ensure_ascii=False)}\n\n".encode()


def _sse_payload_has_output(payload: dict) -> bool:
    """Si un chunk OpenAI aporta algo al cliente mas alla del progreso."""
    if payload.get("timings") or payload.get("usage"):
        return True
    for choice in payload.get("choices") or []:
        if not isinstance(choice, dict):
            return True
        if choice.get("finish_reason") is not None:
            return True
        if choice.get("text"):
            return True
        delta = choice.get("delta")
        if isinstance(delta, dict) and any(
            delta.get(key) for key in ("content", "reasoning_content", "reasoning", "tool_calls")
        ):
            return True
    return False


def _status_and_text(resp: Any) -> tuple[int, str]:
    """Estado y texto de una respuesta, sin fallar si no los tiene."""
    status = getattr(resp, "status_code", 0)
    if not isinstance(status, int) or status != 400:
        return 0, ""
    try:
        text = resp.text
    except Exception:  # noqa: BLE001 - sin cuerpo legible no hay nada que aprender
        return status, ""
    return status, text if isinstance(text, str) else ""


def _effort_retry_body(model_id: str, body: dict, status: int, text: str) -> dict | None:
    """Cuerpo para reintentar un 400 de nivel de razonamiento no admitido.

    llama-server responde «reasoning_effort "medium" is not supported by the
    chat template, supported levels: low, high, xhigh». Se aprende la lista
    para ese modelo (las siguientes peticiones ya salen bien construidas) y se
    reintenta una vez con el nivel admitido más cercano.
    """
    if status != 400 or "supported levels" not in (text or ""):
        return None
    from ocabra.core.inference.reasoning import (
        learn_effort_levels_from_error,
        rewrite_effort_for_levels,
    )

    levels = learn_effort_levels_from_error(model_id, text)
    if not levels:
        return None
    retry = rewrite_effort_for_levels(body, levels)
    if retry is not None:
        logger.info(
            "reasoning_effort_adjusted",
            model_id=model_id,
            requested=body.get("reasoning_effort"),
            used=retry.get("reasoning_effort"),
            levels=list(levels),
        )
    return retry


def _looks_like_dead_backend(exc: httpx.HTTPStatusError) -> bool:
    if exc.response.status_code < 500:
        return False
    try:
        body = exc.response.text.lower()
    except Exception:  # noqa: BLE001 — body read failures just mean "no match"
        return False
    return any(marker in body for marker in _DEAD_BACKEND_MARKERS)


class WorkerPool:
    def __init__(self) -> None:
        self._backends: dict[str, BackendInterface] = {}
        self._before_prepare: Callable[[str, dict], Awaitable[None]] | None = None
        self._disabled_backends: dict[str, str] = {}
        self._workers: dict[str, WorkerInfo] = {}
        self._used_ports: set[int] = set()
        # Optional async callback (model_id) -> num_ctx cap | None, used to clamp
        # Ollama requests to a model's configured use-case context (wired in main).
        self._ollama_ctx_resolver: Any | None = None
        # Circuit breaker bookkeeping — see WorkerDegradedError.
        self._consecutive_failures: dict[str, int] = {}
        self._last_failure_at: dict[str, float] = {}
        # Per-worker fair-share admission — see fair_slot_gate.py. Only
        # engaged when a caller passes user_key/slots to forward_request /
        # forward_stream; callers that don't (embeddings, images, internal
        # proxying, ...) dispatch exactly as before.
        self._fair_gates = WorkerPoolFairGates()
        self._prefix_memory = PrefixMemory()
        # Batch-vs-interactive priority (2026-10-30) — optional, set by
        # main.py at startup. None means the feature is simply inert: the
        # fair gate still deprioritizes is_batch=True on new admissions, but
        # nothing ever preempts an already-running batch request.
        self._batch_priority: Any | None = None
        self._duration_estimator: Any | None = None
        # Destino del progreso de prefill de llama.cpp (``return_progress``):
        # ``ModelManager.update_prompt_progress``, conectado en main.py. None =
        # no se pide progreso al backend y el stream queda como siempre.
        self._prompt_progress_sink: Any | None = None

    def set_prompt_progress_sink(self, sink: Any | None) -> None:
        self._prompt_progress_sink = sink

    def set_batch_priority(self, coordinator: Any, duration_estimator: Any | None = None) -> None:
        self._batch_priority = coordinator
        self._duration_estimator = duration_estimator

    def _check_circuit_breaker(self, model_id: str) -> None:
        failures = self._consecutive_failures.get(model_id, 0)
        if failures < settings.worker_circuit_breaker_threshold:
            return
        elapsed = time.monotonic() - self._last_failure_at.get(model_id, 0.0)
        if elapsed < settings.worker_circuit_breaker_cooldown_s:
            raise WorkerDegradedError(model_id, failures)
        # Cooldown elapsed: let one probe request through (half-open) instead
        # of tripping forever on a worker that may have already recovered.

    def peek_queue_state(
        self,
        model_id: str,
        *,
        kv_tokens: int = 0,
        prompt_tokens: int = 0,
    ) -> dict[str, Any] | None:
        """Read-only snapshot of a worker's fair-share gate — ``None`` when
        no gate exists yet (nothing has used fairness on this worker).

        Used to tell a streaming client it's about to wait for a slot
        before blocking on it, same spirit as the existing model-load
        ``X-Ocabra-Expected-Wait-Seconds``/``model_loading`` SSE signal —
        that one only covers a cold model load; this covers the fair-share
        admission queue on an already-loaded model, which previously had
        zero client-visible signal (confirmed 2026-10-30: the connection
        just blocks silently, even when the wait is ~20s+).
        """
        gate = self._fair_gates.peek(model_id)
        if gate is None:
            return None
        snapshot = gate.snapshot()
        kv_free = snapshot["kv_free_tokens"]
        kv_saturated = kv_free is not None and max(0, int(kv_tokens)) > kv_free
        compute_saturated = gate.compute_saturated(prompt_tokens)
        return {
            **snapshot,
            "kv_saturated": kv_saturated,
            "compute_saturated": compute_saturated,
            "saturated": bool(snapshot["slot_saturated"] or kv_saturated or compute_saturated),
        }

    def peek_gate_priority(
        self, model_id: str, user_key: str, *, is_batch: bool = False
    ) -> tuple[int, int, int] | None:
        """Read-only priority peek for diagnostics — returns ``None`` when
        no gate exists for ``model_id`` yet (nothing has used fairness on
        it), rather than creating one just to answer a stats query."""
        gate = self._fair_gates.peek(model_id)
        if gate is None:
            return None
        return gate.peek_priority(user_key, is_batch=is_batch)

    def peek_gate_requests(self, model_id: str) -> dict[str, list[dict[str, Any]]] | None:
        """Leases y cola por peticion del gate de ``model_id`` (solo lectura).

        ``None`` si ese worker no tiene gate: no se crea uno para contestar.
        """
        gate = self._fair_gates.peek(model_id)
        if gate is None:
            return None
        return gate.requests_snapshot()

    def _gate_for(
        self,
        model_id: str,
        slots: int,
        kv_capacity_tokens: int | None,
        reuse: bool,
    ):
        """The worker's gate. ``reuse``: a caller that does not know the KV
        pool (a Realtime turn without an agent) takes the existing gate as is
        instead of resizing it."""
        if reuse:
            existing = self._fair_gates.peek(model_id)
            if existing is not None:
                return existing
        return self._fair_gate(model_id, slots, kv_capacity_tokens)

    async def reserve_slot(self, model_id: str, user_key: str, slots: int):
        """Reserve a slot of ``model_id``'s gate for a voice session's next
        turn (``core/request_priority.SlotReservation``). Batch work holding
        every slot is preempted as for any interactive caller."""
        from ocabra.core.request_priority import SlotReservation

        gate = self._gate_for(model_id, slots, None, True)
        await self._preempt_batch_if_saturated(model_id, gate, False, 0, 0)
        return SlotReservation(gate, model_id, user_key)

    def _fair_gate(
        self,
        model_id: str,
        slots: int,
        kv_capacity_tokens: int | None,
    ):
        worker = self._workers.get(model_id)
        adaptive = bool(
            worker
            and is_llama_cpp_family(worker.backend_type)
            and settings.llama_cpp_adaptive_admission_enabled
        )
        return self._fair_gates.get(
            model_id,
            slots,
            kv_capacity_tokens,
            medium_prefill_tokens=(settings.llama_cpp_medium_prefill_tokens if adaptive else None),
            medium_prefill_max_concurrency=(
                settings.llama_cpp_medium_prefill_max_concurrency if adaptive else None
            ),
            large_prefill_tokens=(settings.llama_cpp_large_prefill_tokens if adaptive else None),
            large_prefill_max_concurrency=(
                settings.llama_cpp_large_prefill_max_concurrency if adaptive else None
            ),
        )

    @staticmethod
    def _prompt_tokens(body: dict) -> int:
        try:
            return estimate_prompt_tokens(body)
        except Exception:  # noqa: BLE001 - telemetry/admission fallback must not break inference
            return 0

    def _prefill_tokens(self, model_id: str, gate, body: dict, prompt_tokens: int) -> int:
        """The part of *body*'s prompt the worker still has to prefill (estimate).

        Only for the adaptive admission (llama.cpp), which is what weighs it;
        see ``ocabra.core.prefix_memory``.
        """
        if gate.medium_prefill_tokens is None:
            return prompt_tokens
        worker = self._workers.get(model_id)
        identity = (getattr(worker, "pid", None), getattr(worker, "port", None))
        try:
            return self._prefix_memory.uncached_tokens(model_id, identity, body, prompt_tokens)
        except Exception:  # noqa: BLE001 - an estimate must never break inference
            return prompt_tokens

    @staticmethod
    def _record_admission(
        telemetry: RequestRuntimeTelemetry | None,
        admission,
        *,
        prompt_tokens: int,
        kv_tokens: int,
        prefill_tokens: int | None = None,
    ) -> None:
        if telemetry is None:
            return
        telemetry.prompt_tokens_estimate = prompt_tokens
        telemetry.prefill_tokens_estimate = prefill_tokens
        telemetry.kv_tokens_reserved = max(0, int(kv_tokens))
        telemetry.queue_ms = admission.queue_ms
        telemetry.physical_slots = admission.physical_slots
        telemetry.admission_limit = admission.admission_limit
        telemetry.admission_concurrency = admission.admission_concurrency
        telemetry.admission_lease_id = admission.lease_id

    def _record_forward_failure(self, model_id: str) -> None:
        self._consecutive_failures[model_id] = self._consecutive_failures.get(model_id, 0) + 1
        self._last_failure_at[model_id] = time.monotonic()

    def _record_forward_success(self, model_id: str) -> None:
        self._consecutive_failures.pop(model_id, None)
        self._last_failure_at.pop(model_id, None)

    def set_ollama_ctx_resolver(self, resolver: Any) -> None:
        self._ollama_ctx_resolver = resolver

    async def _clamp_ollama_ctx(self, model_id: str, path: str, body: dict) -> dict:
        """Cap ``options.num_ctx`` on native Ollama requests to the model's
        configured use-case context. Ollama reserves KV = num_ctx × slots up front,
        so an unclamped client (OpenWebUI often sends 32k+) inflates VRAM for
        everyone. Applies to native ``/api/*`` and Ollama's OpenAI-compatible
        completion paths; it is a no-op without a resolver/cap.
        """
        context_aware_path = path.startswith("/api/") or path in {
            "/v1/chat/completions",
            "/v1/completions",
        }
        if not (self._ollama_ctx_resolver and context_aware_path):
            return body
        try:
            cap = await self._ollama_ctx_resolver(model_id)
        except Exception as exc:  # noqa: BLE001 — never block a request on the clamp
            logger.warning("ollama_ctx_clamp_failed", model_id=model_id, error=str(exc))
            return body
        if not cap:
            return body
        opts = dict(body.get("options") or {})
        current = opts.get("num_ctx")
        opts["num_ctx"] = (
            min(int(current), cap) if isinstance(current, int) and current > 0 else cap
        )
        return {**body, "options": opts}

    def register_backend(self, backend_type: str, backend: BackendInterface) -> None:
        self._backends[backend_type] = backend
        # Auxiliary processes (vLLM's estimate probe, whisper.cpp's diarization
        # sidecar) take their ports from the managed range too (BUG-44).
        attach = getattr(backend, "attach_port_allocator", None)
        if callable(attach):
            attach(self.assign_port, self.release_port)
        self._disabled_backends.pop(backend_type, None)
        logger.info("backend_registered", backend_type=backend_type)

    def register_disabled_backend(self, backend_type: str, reason: str) -> None:
        self._backends.pop(backend_type, None)
        self._disabled_backends[backend_type] = reason
        logger.info("backend_disabled", backend_type=backend_type, reason=reason)

    def set_before_prepare(self, hook: Callable[[str, dict], Awaitable[None]] | None) -> None:
        """Hook awaited before a backend prepares a request (vision room)."""
        self._before_prepare = hook

    def registered_backends(self) -> dict[str, BackendInterface]:
        """Snapshot of currently registered (enabled) backends, keyed by backend_type."""
        return dict(self._backends)

    async def get_backend(self, backend_type: str) -> BackendInterface:
        if backend_type in self._disabled_backends:
            raise RuntimeError(
                f"Backend '{backend_type}' is disabled: {self._disabled_backends[backend_type]}"
            )
        if backend_type not in self._backends:
            raise KeyError(f"Backend '{backend_type}' not registered")
        return self._backends[backend_type]

    def get_worker(self, model_id: str) -> WorkerInfo | None:
        return self._workers.get(model_id)

    def set_worker(self, model_id: str, info: WorkerInfo) -> None:
        self._workers[model_id] = info
        self._used_ports.add(info.port)
        self._record_forward_success(model_id)

    def remove_worker(self, model_id: str) -> None:
        info = self._workers.pop(model_id, None)
        if info:
            self._used_ports.discard(info.port)
        self._record_forward_success(model_id)

    async def assign_port(self) -> int:
        for port in range(settings.worker_port_range_start, settings.worker_port_range_end):
            if port not in self._used_ports:
                self._used_ports.add(port)
                return port
        raise RuntimeError("No available ports in worker port range")

    def release_port(self, port: int) -> None:
        self._used_ports.discard(port)

    async def _preempt_batch_if_saturated(
        self,
        model_id: str,
        gate,
        is_batch: bool,
        kv_tokens: int = 0,
        prompt_tokens: int = 0,
    ) -> None:
        """Preempt batch work when it blocks an interactive admission.

        Blocking can come from every physical slot being held by batch work,
        or from batch KV reservations leaving too little room even though a
        physical slot remains free. Ask the coordinator to cancel according
        to its policy before the interactive caller starts waiting.
        """
        if is_batch or self._batch_priority is None:
            return
        saturated = gate.batch_blocks(kv_tokens, prompt_tokens)
        logger.info(
            "batch_priority_check",
            model_id=model_id,
            in_flight=gate._in_flight,
            in_flight_batch=gate._in_flight_batch,
            slots=gate.slots,
            saturated=saturated,
        )
        if not saturated:
            return
        try:
            n = await self._batch_priority.preempt_now(model_id, estimator=self._duration_estimator)
            logger.info("batch_priority_preempt_result", model_id=model_id, cancelled=n)
        except Exception:  # noqa: BLE001 — never let priority logic break a real request
            logger.exception("batch_priority_preempt_failed", model_id=model_id)

    async def forward_request(
        self,
        model_id: str,
        path: str,
        body: dict,
        *,
        user_key: str | None = None,
        slots: int = 1,
        is_batch: bool = False,
        kv_capacity_tokens: int | None = None,
        kv_tokens: int = 0,
        telemetry: RequestRuntimeTelemetry | None = None,
        reuse_gate: bool = False,
    ) -> Any:
        if user_key is not None:
            gate = self._gate_for(model_id, slots, kv_capacity_tokens, reuse_gate)
            prompt_tokens = self._prompt_tokens(body)
            prefill_tokens = self._prefill_tokens(model_id, gate, body, prompt_tokens)
            await self._preempt_batch_if_saturated(
                model_id, gate, is_batch, kv_tokens, prefill_tokens
            )
            async with gate.slot(
                user_key,
                is_batch=is_batch,
                kv_tokens=kv_tokens,
                prompt_tokens=prefill_tokens,
                reservation=_take_reservation(model_id),
            ) as admission:
                self._record_admission(
                    telemetry,
                    admission,
                    prompt_tokens=prompt_tokens,
                    kv_tokens=kv_tokens,
                    prefill_tokens=prefill_tokens,
                )
                return await self._forward_request_unfair(model_id, path, body)
        return await self._forward_request_unfair(model_id, path, body)

    async def _prepare_forward(self, model_id: str, path: str, body: dict) -> _ForwardPrep:
        """Resuelve el worker y prepara cuerpo, cabeceras y URL de destino.

        Preámbulo compartido por la vía bloqueante y la de streaming. Puede
        mutar ``path``/``body`` (adaptación de Ollama, preparación del backend),
        por eso devuelve los valores finales en vez de modificarlos in situ.
        """
        worker = self._workers.get(model_id)
        if not worker:
            raise WorkerGoneError(model_id)
        self._check_circuit_breaker(model_id)
        backend = self._backends.get(worker.backend_type)
        request_headers: dict[str, str] = {}
        timeout_s = int(settings.inference_request_timeout_seconds)
        if backend is not None:
            if self._before_prepare is not None:
                # Room for an on-demand vision projector on a full card: the
                # model manager shrinks the context first (see
                # ModelManager.make_room_for_vision).
                await self._before_prepare(model_id, body)
            await backend.prepare_request(worker.model_id, path, body)
            # Contract hooks (REF-04): let the backend translate the outgoing
            # body and declare its own per-request timeout. Defaults are a
            # no-op transform and the settings timeout, so this is inert for
            # every backend that doesn't override them.
            body = backend.transform_request(worker.model_id, path, body)
            override = backend.request_timeout()
            if override is not None:
                timeout_s = int(override)
            request_headers = backend.request_headers(worker.model_id)
        timeout_s = max(30, timeout_s)
        if worker.backend_type == "ollama":
            body = await self._clamp_ollama_ctx(model_id, path, body)
            requested_model = str(body.get("model") or worker.model_id)
            path, body, ollama_adapter = _ollama_native_body(path, body)
            base = (worker.endpoint_url or settings.ollama_base_url).rstrip("/")
            url = f"{base}{path}"
        else:
            ollama_adapter = None
            requested_model = worker.model_id
            url = f"http://127.0.0.1:{worker.port}{path}"
        return _ForwardPrep(
            worker=worker,
            request_headers=request_headers,
            path=path,
            body=body,
            url=url,
            ollama_adapter=ollama_adapter,
            requested_model=requested_model,
            timeout_s=timeout_s,
        )

    async def _forward_request_unfair(self, model_id: str, path: str, body: dict) -> Any:
        prep = await self._prepare_forward(model_id, path, body)
        request_headers = prep.request_headers
        path = prep.path
        body = prep.body
        url = prep.url
        ollama_adapter = prep.ollama_adapter
        requested_model = prep.requested_model
        timeout_s = prep.timeout_s
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(float(timeout_s), connect=30.0)
            ) as client:
                post_kwargs: dict[str, Any] = {"json": body}
                if request_headers:
                    post_kwargs["headers"] = request_headers
                resp = await client.post(url, **post_kwargs)
                retry = _effort_retry_body(model_id, body, *_status_and_text(resp))
                if retry is not None:
                    body = retry
                    post_kwargs["json"] = body
                    resp = await client.post(url, **post_kwargs)
                resp.raise_for_status()
                result = resp.json()
        except httpx.TimeoutException as exc:
            logger.warning(
                "inference_upstream_timeout",
                model_id=model_id,
                path=path,
                timeout_s=timeout_s,
            )
            raise InferenceTimeoutError(model_id, path, timeout_s) from exc
        except httpx.HTTPStatusError as exc:
            _log_upstream_http_error(
                logger,
                "inference_upstream_http_error",
                model_id=model_id,
                path=path,
                body=body,
                exc=exc,
            )
            if _looks_like_dead_backend(exc):
                self._record_forward_failure(model_id)
                logger.warning(
                    "worker_looks_dead",
                    model_id=model_id,
                    path=path,
                    consecutive_failures=self._consecutive_failures[model_id],
                )
            raise
        self._record_forward_success(model_id)
        if ollama_adapter is not None:
            result = _ollama_native_response(ollama_adapter, result, requested_model)
        # Normalize reasoning → reasoning_content for chat completions
        if "/chat/completions" in path:
            for choice in result.get("choices", []):
                msg = choice.get("message") or choice.get("delta")
                if msg and "reasoning" in msg:
                    msg["reasoning_content"] = msg.pop("reasoning")
                if msg and "content" in msg:
                    msg["content"] = _strip_empty_think_prefix(msg["content"])
        return result

    async def forward_stream(
        self,
        model_id: str,
        path: str,
        body: dict,
        *,
        user_key: str | None = None,
        slots: int = 1,
        is_batch: bool = False,
        kv_capacity_tokens: int | None = None,
        kv_tokens: int = 0,
        telemetry: RequestRuntimeTelemetry | None = None,
        reuse_gate: bool = False,
    ) -> AsyncIterator[bytes]:
        if user_key is None:
            async for chunk in self._forward_stream_unfair(model_id, path, body):
                yield chunk
            return
        gate = self._gate_for(model_id, slots, kv_capacity_tokens, reuse_gate)
        prompt_tokens = self._prompt_tokens(body)
        prefill_tokens = self._prefill_tokens(model_id, gate, body, prompt_tokens)
        await self._preempt_batch_if_saturated(model_id, gate, is_batch, kv_tokens, prefill_tokens)
        async with gate.slot(
            user_key,
            is_batch=is_batch,
            kv_tokens=kv_tokens,
            prompt_tokens=prefill_tokens,
            track_prefill=gate.medium_prefill_tokens is not None,
            reservation=_take_reservation(model_id),
        ) as admission:
            self._record_admission(
                telemetry,
                admission,
                prompt_tokens=prompt_tokens,
                kv_tokens=kv_tokens,
                prefill_tokens=prefill_tokens,
            )
            first_chunk = True
            async for chunk in self._forward_stream_unfair(model_id, path, body):
                if first_chunk:
                    first_chunk = False
                    await gate.mark_prefill_complete(admission.lease_id)
                yield chunk

    async def _forward_stream_unfair(
        self, model_id: str, path: str, body: dict
    ) -> AsyncIterator[bytes]:
        prep = await self._prepare_forward(model_id, path, body)
        worker = prep.worker
        request_headers = prep.request_headers
        path = prep.path
        body = prep.body
        url = prep.url
        ollama_adapter = prep.ollama_adapter
        requested_model = prep.requested_model

        # Progreso real de prefill para el dashboard (2026-11-09). llama.cpp
        # lo emite en el propio stream si se pide ``return_progress``: asi se
        # sabe de que peticion es sin emparejar slots de ``/slots``. Esos
        # chunks se consumen aqui y no llegan al cliente (salvo que los
        # pidiera el), de modo que el resto de la cadena —incluido el "primer
        # chunk = fin del prefill" del gate— ve exactamente el stream de antes:
        # sin ``return_progress`` llama-server no manda ningun dato hasta el
        # primer token.
        progress_request_id = current_inflight_request_id.get()
        track_progress = (
            self._prompt_progress_sink is not None
            and progress_request_id is not None
            and is_llama_cpp_family(worker.backend_type)
            and path.endswith("/completions")
            and bool(body.get("stream"))
        )
        client_wants_progress = bool(body.get("return_progress"))
        if track_progress and not client_wants_progress:
            body = {**body, "return_progress": True}

        async def _raw_stream() -> AsyncIterator[bytes]:
            # Cancellation contract: when the client disconnects, Starlette cancels
            # the streaming task; the CancelledError unwinds through this generator
            # and the `async with client.stream()` __aexit__ closes the upstream
            # connection, which makes vLLM / llama.cpp / Ollama abort the in-flight
            # generation and free the GPU. Keep the per-request client + `async with`
            # here — a shared/persistent client or manual iteration would break this
            # and leak orphaned generations on abandoned (e.g. agentic) requests.
            timeout_s = prep.timeout_s
            try:
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(float(timeout_s), connect=30.0)
                ) as client:
                    stream_body = body
                    for attempt in range(2):
                        stream_kwargs: dict[str, Any] = {"json": stream_body}
                        if request_headers:
                            stream_kwargs["headers"] = request_headers
                        async with client.stream("POST", url, **stream_kwargs) as resp:
                            # httpx does not buffer streaming responses. Read an
                            # error body while the response is still open so the
                            # API layer can preserve its validation detail.
                            if resp.is_error:
                                await resp.aread()
                                retry = (
                                    _effort_retry_body(model_id, stream_body, *_status_and_text(resp))
                                    if attempt == 0
                                    else None
                                )
                                if retry is not None:
                                    stream_body = retry
                                    continue
                            resp.raise_for_status()
                            async for chunk in resp.aiter_bytes():
                                yield chunk
                        break
                self._record_forward_success(model_id)
            except httpx.TimeoutException as exc:
                logger.warning(
                    "inference_upstream_stream_timeout",
                    model_id=model_id,
                    path=path,
                    timeout_s=timeout_s,
                )
                raise InferenceTimeoutError(model_id, path, timeout_s) from exc
            except httpx.HTTPStatusError as exc:
                _log_upstream_http_error(
                    logger,
                    "inference_upstream_stream_http_error",
                    model_id=model_id,
                    path=path,
                    body=body,
                    exc=exc,
                )
                if _looks_like_dead_backend(exc):
                    self._record_forward_failure(model_id)
                    logger.warning(
                        "worker_looks_dead",
                        model_id=model_id,
                        path=path,
                        consecutive_failures=self._consecutive_failures[model_id],
                    )
                raise

        # Normalize reasoning → reasoning_content for chat completions
        is_chat = "/chat/completions" in path
        source: AsyncIterator[bytes] = _raw_stream()
        if track_progress:
            # Avisa de que se ha pedido progreso: hasta el primer evento la
            # peticion espera dentro del backend, no esta en prefill.
            try:
                self._prompt_progress_sink(
                    progress_request_id, total=None, cached=None, processed=None, elapsed_ms=None
                )
            except Exception:  # noqa: BLE001 — telemetria
                pass
            source = self._strip_prompt_progress_stream(
                source,
                request_id=progress_request_id,
                sink=self._prompt_progress_sink,
                strip=not client_wants_progress,
            )
        if ollama_adapter is not None:
            source = self._ollama_native_stream(
                source,
                kind=ollama_adapter,
                model=requested_model,
            )
        elif is_chat:
            source = self._normalize_reasoning_stream(source)

        async for chunk in source:
            yield chunk

    # ------------------------------------------------------------------
    # SSE normalisation
    # ------------------------------------------------------------------

    @staticmethod
    async def _strip_prompt_progress_stream(
        raw: AsyncIterator[bytes],
        *,
        request_id: str,
        sink: Any,
        strip: bool,
    ) -> AsyncIterator[bytes]:
        """Lee ``prompt_progress`` del SSE de llama.cpp y, si ``strip``, lo quita.

        Reensambla eventos SSE completos (separados por linea en blanco),
        porque un chunk de bytes puede partir un evento. Solo se parsean los
        eventos que mencionan ``prompt_progress``; el resto pasa intacto. Un
        evento que solo traia progreso (delta vacio, sin ``finish_reason``)
        se descarta entero; si llevara contenido, se reenvia sin el campo.
        Un fallo del sink nunca corta el stream.
        """
        buf = b""
        marker = b'"prompt_progress"'
        async for chunk in raw:
            buf += chunk
            out: list[bytes] = []
            while True:
                idx = buf.find(b"\n\n")
                if idx < 0:
                    break
                event, buf = buf[: idx + 2], buf[idx + 2 :]
                if marker not in event:
                    out.append(event)
                    continue
                kept = _consume_progress_event(event, request_id=request_id, sink=sink, strip=strip)
                if kept:
                    out.append(kept)
            if out:
                yield b"".join(out)
        if buf:
            yield buf

    @staticmethod
    async def _ollama_native_stream(
        raw: AsyncIterator[bytes],
        *,
        kind: str,
        model: str,
    ) -> AsyncIterator[bytes]:
        """Convert Ollama native NDJSON to OpenAI-compatible SSE."""

        buffer = ""
        response_id = f"{kind}-{uuid.uuid4().hex}"
        created = int(time.time())
        async for chunk in raw:
            buffer += chunk.decode("utf-8", errors="ignore")
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                if not line.strip():
                    continue
                try:
                    payload = _json.loads(line)
                except _json.JSONDecodeError:
                    continue
                done = bool(payload.get("done"))
                finish_reason = payload.get("done_reason") or ("stop" if done else None)
                if kind == "chat":
                    message = dict(payload.get("message") or {})
                    delta: dict[str, Any] = {}
                    if message.get("role"):
                        delta["role"] = message["role"]
                    if "content" in message:
                        delta["content"] = message.get("content") or ""
                    if message.get("thinking"):
                        delta["reasoning_content"] = message["thinking"]
                    normalized_tool_calls = _normalize_tool_calls_from_ollama(
                        message.get("tool_calls")
                    )
                    if normalized_tool_calls:
                        delta["tool_calls"] = normalized_tool_calls
                        # Stream finish_reason must match the final shape
                        # (OpenAI emits ``"tool_calls"`` on the terminating
                        # chunk whenever the assistant produced any call).
                        if done:
                            finish_reason = "tool_calls"
                    event = {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta,
                                "finish_reason": finish_reason,
                            }
                        ],
                    }
                else:
                    event = {
                        "id": response_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "text": str(payload.get("response") or ""),
                                "finish_reason": finish_reason,
                            }
                        ],
                    }
                if done:
                    prompt_tokens = int(payload.get("prompt_eval_count") or 0)
                    completion_tokens = int(payload.get("eval_count") or 0)
                    event["usage"] = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    }
                yield f"data: {_json.dumps(event)}\n\n".encode()
                if done:
                    yield b"data: [DONE]\n\n"
                    return

    @staticmethod
    async def _normalize_reasoning_stream(
        raw: AsyncIterator[bytes],
    ) -> AsyncIterator[bytes]:
        """Normalize ``reasoning`` → ``reasoning_content`` in SSE delta chunks.

        Both vLLM and Ollama emit a non-standard ``"reasoning"`` key inside
        ``choices[].delta``.  The de-facto standard (DeepSeek / OpenAI) is
        ``"reasoning_content"``.  This pass rewrites the field name so that
        downstream clients receive a consistent schema without touching the
        actual content.

        The function reassembles byte chunks into complete SSE lines, edits
        only the JSON payload of ``data:`` lines, and re-emits valid SSE.
        """
        buf = b""
        pending_content: dict[int, str] = {}
        resolved_content: set[int] = set()
        async for chunk in raw:
            buf += chunk
            # Process all complete lines in the buffer
            while b"\n" in buf:
                line_bytes, buf = buf.split(b"\n", 1)
                line = line_bytes.rstrip(b"\r")

                if line.startswith(b"data: ") and line != b"data: [DONE]":
                    try:
                        payload = _json.loads(line[6:])
                        changed = False
                        for position, choice in enumerate(payload.get("choices", [])):
                            delta = choice.get("delta")
                            if delta and "reasoning" in delta:
                                delta["reasoning_content"] = delta.pop("reasoning")
                                changed = True
                            choice_index = int(choice.get("index", position))
                            if delta and choice_index not in resolved_content:
                                content = delta.get("content")
                                if isinstance(content, str):
                                    combined = pending_content.get(choice_index, "") + content
                                    output, resolved = _consume_think_prefix(combined)
                                    if resolved:
                                        resolved_content.add(choice_index)
                                        pending_content.pop(choice_index, None)
                                        delta["content"] = output
                                    else:
                                        pending_content[choice_index] = combined
                                        delta["content"] = ""
                                    changed = True
                                elif choice.get("finish_reason") is not None:
                                    pending = pending_content.pop(choice_index, "")
                                    if pending:
                                        delta["content"] = pending
                                        changed = True
                                    resolved_content.add(choice_index)
                        if changed:
                            line = (
                                b"data: "
                                + _json.dumps(
                                    payload,
                                    ensure_ascii=False,
                                ).encode()
                            )
                    except (_json.JSONDecodeError, KeyError, TypeError):
                        pass  # forward as-is

                yield line + b"\n"

        # Flush any remaining bytes (no trailing newline)
        if buf:
            yield buf
