"""
POST /v1/chat/completions — OpenAI chat completions endpoint.

Supports:
- Streaming (SSE)
- Tool calls
- Vision (image_url content parts)
- JSON mode (response_format)
- All standard parameters (temperature, top_p, max_tokens, stop, seed, etc.)
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Annotated, Any

import httpx
import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from ocabra.agents.chat_glue import (
    build_invoker_for_agent,
    build_subagent_runner,
    extract_per_request_headers,
    parse_allowed_tools_header,
)
from ocabra.agents.executor import AgentExecutor
from ocabra.agents.mcp_registry import get_registry as get_mcp_registry
from ocabra.agents.resolver import is_agent_model, resolve_agent
from ocabra.api._deps_auth import UserContext
from ocabra.config import settings
from ocabra.core.fair_slot_gate import KVCapacityError
from ocabra.core.federation import note_federation_fallback
from ocabra.core.inference.pipeline import (
    PipelineContext,
    RequestDescriptor,
    RequestOutcome,
    run_request,
)
from ocabra.core.output_limits import apply_declared_output_limit
from ocabra.core.privacy import preview as privacy_preview
from ocabra.core.router_resolver import NoRoutableTargetError
from ocabra.core.worker_pool import (
    VisionNoRoomError,
    WorkerGoneError,
)
from ocabra.database import AsyncSessionLocal

from ._deps import (
    STREAMING_LOAD_RESPONSE_DOC,
    build_model_status_headers,
    chat_required_capabilities,
    check_capability,
    ensure_worker_loaded,
    fairness_kv_budget,
    fairness_slots,
    fairness_user_key,
    get_federation_manager,
    get_model_manager,
    get_openai_user,
    get_profile_registry,
    is_batch_origin_request,
    keepalive_until_done,
    lookup_profile,
    merge_profile_defaults,
    note_router_resolution,
    raise_inference_dispatch_error,
    raise_upstream_http_error,
    read_json_object,
    resolve_profile,
    resolve_profile_runtime_plan,
    router_pick_error,
    sse_ocabra_event,
    stream_error_details,
    to_backend_body,
)
from ._schemas import ChatCompletionRequest, validate_body

router = APIRouter()
logger = structlog.get_logger(__name__)

# REF-01 fase B: el camino NO-streaming de /v1/chat/completions delega en el
# motor de flujo único (``run_request``). Los caminos de streaming (carga
# perezosa con keepalives, reenrutado de router, eventos de carga SSE) se quedan
# INLINE a propósito: dependen de ``api/sse.py`` y del ``RouterResolver`` y no
# caben en el motor de ``core`` sin romper capas ni arriesgar el 99% del tráfico.
#
# ``federates=True`` documenta que chat se federa, pero la federación se hace
# INLINE antes de ramificar (compartida por streaming y no-streaming), así que a
# ``run_request`` se le pasa ``federate=None``: no se vuelve a federar.
_CHAT_DESCRIPTOR = RequestDescriptor(
    request_kind="chat",
    capability="chat",
    capability_label="chat completions",
    dispatch_path="/v1/chat/completions",
    federates=True,
    streaming=False,
    applies_reasoning=True,
    honors_disconnect=True,
    applies_fair_share=True,
)


@router.post(
    "/chat/completions",
    summary="Create chat completion",
    responses=STREAMING_LOAD_RESPONSE_DOC,
)
async def chat_completions(
    request: Request,
    user: Annotated[UserContext, Depends(get_openai_user)],
) -> Any:
    """
    Generate a chat completion from a conversation history.

    **Supports**: streaming (SSE), tool/function calling, vision (image_url),
    JSON mode (`response_format`), and all standard OpenAI parameters.

    The `model` field accepts a **profile_id** (recommended) or a canonical model_id.
    Models are loaded on demand if not already in GPU.

    **Context window auto-sizing**: when the target profile has runtime
    presets, the server estimates the needed context as
    `prompt_tokens + output_reservation` and picks the smallest enabled
    preset that covers it. `output_reservation` comes from `max_tokens` /
    `max_completion_tokens` if you send them; otherwise it falls back to the
    target profile's `runtime_policy.default_output_reservation_tokens` if
    set, else a global default (4096 tokens). For
    reasoning models, `reasoning_content` counts against that same budget —
    if you don't pass `max_tokens` and the model reasons for longer than the
    default reservation covers, the response can get cut (`finish_reason:
    "length"`) with empty `content`. Send a generous `max_tokens`, cap
    reasoning with `reasoning_effort`/`reasoning_budget`, or force a
    specific preset with `"ocabra": {"context_preset": "<key>"}`.

    **Clients must always check `finish_reason`** — no upfront estimate is
    foolproof. `finish_reason == "length"` with an EMPTY `content` (as
    opposed to a `content` that just got cut mid-sentence) specifically
    means the budget ran out during reasoning, before any of the final
    answer was written. Don't render an empty response to the end user;
    retry with a larger `max_tokens` and/or a lower `reasoning_effort`.
    """
    # Permissive early validation (REF-11/BUG-18): catches a malformed body —
    # no ``model``, ``messages`` not a list — with a clear 422 before any model
    # load, without changing what a valid request forwards (extras are kept).
    body = validate_body(ChatCompletionRequest, await read_json_object(request))
    model_id: str = body.get("model", "")
    stream: bool = body.get("stream", False)

    # Before anything is forwarded (also to a federation peer): media URLs
    # may not point at private addresses (SEG-11).
    from ocabra.api.openai._media_urls import check_media_urls

    await check_media_urls(body)

    model_manager = get_model_manager(request)
    profile_registry = get_profile_registry(request)

    # --- Federation: check if request should be proxied to a remote peer ---
    federation_manager = get_federation_manager(request)
    # Agent invocations (model="agent/<slug>") are local resources and must not
    # go through federation: resolve_federated would 404 because the agent
    # slug is not a profile or model_id.
    if federation_manager is not None and not is_agent_model(model_id):
        from ocabra.config import settings as _settings

        if _settings.federation_enabled:
            from ocabra.core.federation import resolve_federated

            from ._federation import body_for_peer

            resolved: dict = {}
            target, peer = await resolve_federated(
                model_id,
                model_manager,
                federation_manager,
                profile_registry,
                resolved=resolved,
                user=user,
            )
            if target == "remote" and peer is not None:
                from ocabra.core.federation import should_fallback_to_local

                # A router is sent as the target it chose: a node without
                # that router (a pod) answered 404 to ``recomendado-*``.
                body_out, _profile = await body_for_peer(
                    peer, model_id, body, resolved, profile_registry
                )
                request.state.federation_remote_node_id = peer.peer_id
                if stream:
                    from ._federation import try_proxy_stream

                    streamed = await try_proxy_stream(
                        request,
                        peer=peer,
                        model_id=model_id,
                        body=body_out,
                        federation_manager=federation_manager,
                        logger=logger,
                    )
                    if streamed is not None:
                        return streamed
                    # The peer refused or is unreachable: serve it locally.
                else:
                    try:
                        resp = await federation_manager.proxy_request(
                            peer=peer,
                            path=request.url.path,
                            body=body_out,
                            headers=dict(request.headers),
                        )
                    except Exception as exc:
                        logger.warning(
                            "federation_peer_network_error_fallback_local",
                            peer=peer.name,
                            model_id=model_id,
                            error=str(exc),
                        )
                        request.state.federation_remote_node_id = None
                        note_federation_fallback(peer, exc)
                        resp = None
                    if resp is not None and resp.status_code < 400:
                        return Response(
                            content=resp.content,
                            status_code=resp.status_code,
                            media_type=resp.headers.get("content-type"),
                        )
                    if resp is not None and not should_fallback_to_local(resp.status_code):
                        return Response(
                            content=resp.content,
                            status_code=resp.status_code,
                            media_type=resp.headers.get("content-type"),
                        )
                    if resp is not None:
                        logger.warning(
                            "federation_peer_rejected_fallback_local",
                            peer=peer.name,
                            model_id=model_id,
                            status=resp.status_code,
                            body_preview=privacy_preview(resp.text),
                        )
                        request.state.federation_remote_node_id = None
                        note_federation_fallback(peer, resp.status_code)
                # Fall through to local processing.
    # --- End federation hook ---

    # --- Agent dispatch: model="agent/<slug>" ---
    if is_agent_model(model_id):
        return await _dispatch_agent(
            request=request,
            user=user,
            body=body,
            stream=stream,
        )

    # Diagnostic: tells us when a request lands on the legacy path with a
    # model_id that doesn't have the agent/ prefix. Helps catch stale frontend
    # bundles that send the bare slug or the base model id.
    if isinstance(model_id, str) and (model_id.startswith("task-") or "agent" in model_id.lower()):
        logger.warning(
            "agent_dispatch_skipped_no_prefix",
            model_id=model_id,
            user_id=user.user_id,
        )

    _content_kinds = _detect_message_content_kinds(body.get("messages") or [])
    worker_pool = request.app.state.worker_pool
    runtime_telemetry = getattr(request.state, "runtime_telemetry", None)
    telemetry_admission = {"telemetry": runtime_telemetry} if runtime_telemetry is not None else {}

    # Streaming path: pre-flush response headers (including
    # ``X-Ocabra-Expected-Wait-Seconds``) *before* triggering the load, so
    # clients see the wait estimate up front instead of after the cold start.
    if stream:
        try:
            profile = await lookup_profile(model_id, profile_registry, user=user)
        except HTTPException:
            # Legacy / model-id fallback paths aren't covered by lookup_profile.
            # Fall through to the regular resolve_profile path; the wait header
            # will be missing for these requests.
            profile = None

        # Bloque 20 fix (2026-09-19): the streaming path used to skip the
        # router entirely — ``lookup_profile`` returns the router profile
        # verbatim and we then loaded the router's ``base_model_id`` instead
        # of picking a target. Reproduced in production: every gemma4:26b
        # call from GLados-corrala on 19/09 went to ``ollama/gemma4:26b``
        # directly, ignoring ``ctx160k`` as target[0]. Bug hit only the
        # streaming code path (99% of real traffic — chat SDKs default to
        # stream=true), which is why bench/manual tests looked fine.
        router_resolver = getattr(request.app.state, "router_resolver", None)
        router_profile = None
        if (
            profile is not None
            and router_resolver is not None
            and router_resolver.is_router(profile)
        ):
            router_profile = profile
            try:
                resolved = await router_resolver.pick(
                    profile,
                    request_body=body,
                    required_capability=chat_required_capabilities(body, _content_kinds) or None,
                    exclude_targets=getattr(request.state, "router_excluded_targets", None),
                )
            except NoRoutableTargetError as exc:
                # Antes se escapaba como 500 en el camino de streaming.
                raise router_pick_error(exc) from exc
            target = await profile_registry.get(resolved.target_profile_id)
            if target is not None and target.profile_id != profile.profile_id:
                note_router_resolution(profile, target)
                try:
                    request.state.via_router_profile_id = profile.profile_id
                    request.state.resolved_model_id = target.profile_id
                except Exception:  # noqa: BLE001 — never break resolution
                    pass
                profile = target

        if profile is not None:
            runtime_plan = await resolve_profile_runtime_plan(
                profile,
                model_manager,
                body,
                request_state=request.state,
            )
            worker_key = runtime_plan.worker_key
            headers = {
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            }
            via_router = getattr(request.state, "via_router_profile_id", None)
            headers.update(
                await build_model_status_headers(
                    model_manager,
                    worker_key,
                    profile.base_model_id,
                    via_router_profile_id=via_router,
                    router_target_profile_id=profile.profile_id if via_router else None,
                )
            )
            return StreamingResponse(
                _stream_chat_with_load(
                    model_manager=model_manager,
                    worker_pool=worker_pool,
                    profile=profile,
                    worker_key=worker_key,
                    load_overrides=runtime_plan.load_overrides,
                    preferred_gpu=runtime_plan.preferred_gpu,
                    load_policy=runtime_plan.load_policy,
                    required_tokens=runtime_plan.required_tokens,
                    kv_reservation_tokens=runtime_plan.kv_reservation_tokens,
                    effective_context=runtime_plan.effective_context,
                    body=body,
                    content_kinds=_content_kinds,
                    user_key=fairness_user_key(user),
                    telemetry=runtime_telemetry,
                    reroute=(
                        _router_reroute(
                            request=request,
                            router_profile=router_profile,
                            router_resolver=router_resolver,
                            profile_registry=profile_registry,
                            model_manager=model_manager,
                            worker_pool=worker_pool,
                            body=body,
                            content_kinds=_content_kinds,
                            user_key=fairness_user_key(user),
                            telemetry=runtime_telemetry,
                        )
                        if router_profile is not None
                        and profile.profile_id != router_profile.profile_id
                        else None
                    ),
                ),
                media_type="text/event-stream",
                headers=headers,
            )

    if not stream:
        # --- Camino NO-streaming vía el motor de flujo único (REF-01 fase B) ---
        # La federación ya se intentó arriba (inline, compartida con streaming):
        # se pasa ``federate=None`` para no repetirla. El motor reproduce paso a
        # paso lo que hacía este handler: resolve+ACL+router, check de capacidad
        # (con la misma etiqueta "chat completions"), capacidades extra y tope de
        # salida (``_pre_dispatch``), reja de reparto justo + telemetría + KV, el
        # despacho con cancelación por desconexión, el reenrutado de router tras
        # worker caído / sin sitio para visión (``_on_dispatch_error``) y los
        # heads-up de cola en cabeceras.
        async def _pre_dispatch(ctx: PipelineContext) -> None:
            # Capacidades extra según el cuerpo, tras el check base de "chat".
            if ctx.body.get("tools"):
                check_capability(ctx.state, "tools", "tool calling")
            if "image_url" in _content_kinds:
                check_capability(ctx.state, "vision", "image input")
            if "input_audio" in _content_kinds:
                check_capability(ctx.state, "audio_input", "audio input")
            if "video_url" in _content_kinds:
                check_capability(ctx.state, "video_input", "video input")
            # El tope de salida declarado del perfil no se enviaba al backend:
            # una peticion sin max_tokens generaba sin limite (incidente
            # 2026-11-07, 132.263 tokens). Ver apply_declared_output_limit.
            apply_declared_output_limit(
                ctx.profile,
                ctx.merged_body,
                context_length=getattr(request.state, "runtime_effective_context", 0) or 0,
                fallback_limit=settings.default_max_output_tokens,
            )

        async def _on_dispatch_error(exc: Exception, ctx: PipelineContext):
            if isinstance(exc, WorkerGoneError):
                # The router chose this target when the request arrived and it
                # was unloaded while the request waited for its slot. Nothing
                # has been sent yet: resolve the router again, once.
                if getattr(request.state, "via_router_profile_id", None) and not getattr(
                    request.state, "router_rerouted", False
                ):
                    request.state.router_rerouted = True
                    logger.info("router_reroute_after_worker_gone", worker_key=ctx.worker_key)
                    return await chat_completions(request, user)
                return None
            if isinstance(exc, VisionNoRoomError):
                # The router's warm target has vision but no room for its
                # projector (2026-11-15, qwen3.8:27b-abliterated): try once
                # more without it.
                target_id = getattr(request.state, "resolved_model_id", None)
                if (
                    getattr(request.state, "via_router_profile_id", None)
                    and target_id
                    and not getattr(request.state, "router_rerouted", False)
                ):
                    request.state.router_rerouted = True
                    request.state.router_excluded_targets = {target_id}
                    logger.info("router_reroute_after_vision_no_room", target=target_id)
                    return await chat_completions(request, user)
                return None
            return None

        outcome = await run_request(
            request,
            descriptor=_CHAT_DESCRIPTOR,
            body=body,
            user=user,
            model_manager=model_manager,
            profile_registry=profile_registry,
            worker_pool=worker_pool,
            federate=None,
            pre_dispatch=_pre_dispatch,
            on_dispatch_error=_on_dispatch_error,
            router_capability=chat_required_capabilities(body, _content_kinds) or None,
        )
        if not isinstance(outcome, RequestOutcome):
            # El hook de error reenrutó y devolvió una respuesta ya lista.
            return outcome

        from fastapi.responses import JSONResponse

        resp_headers = outcome.response_headers
        # Equivalente no-streaming del comentario SSE ``ocabra.slot_queued`` — las
        # cabeceras solo se vuelcan al final aquí, así que esto informa de "has
        # esperado" en vez de "vas a esperar", pero es la única señal de cola que
        # un cliente no-streaming recibe.
        queue_state = outcome.queue_state
        if queue_state is not None and queue_state["slot_saturated"]:
            resp_headers["X-Ocabra-Slot-Queue-Saturated"] = "1"
            resp_headers["X-Ocabra-Slot-In-Flight"] = str(queue_state["in_flight"])
            resp_headers["X-Ocabra-Slot-Count"] = str(queue_state["slots"])
        if queue_state is not None and queue_state["kv_saturated"]:
            resp_headers["X-Ocabra-KV-Queue-Saturated"] = "1"
            resp_headers["X-Ocabra-KV-Capacity-Tokens"] = str(queue_state["kv_capacity_tokens"])
            resp_headers["X-Ocabra-KV-Reserved-Tokens"] = str(queue_state["kv_reserved_tokens"])
        return JSONResponse(content=outcome.result, headers=resp_headers)

    # --- Camino de FALLBACK de streaming (lookup_profile falló arriba) ---
    # Solo se alcanza con stream=True por la vía legacy / model-id: resuelve y
    # despacha en streaming inline, sin cambios respecto a antes.
    profile, state = await resolve_profile(
        model_id,
        model_manager,
        profile_registry,
        user=user,
        request_body=body,
        router_resolver=getattr(request.app.state, "router_resolver", None),
        request_state=request.state,
        required_capability=chat_required_capabilities(body, _content_kinds) or None,
    )
    check_capability(state, "chat", "chat completions")
    if body.get("tools"):
        check_capability(state, "tools", "tool calling")
    # Detect multimodal content parts inside messages and validate the model
    # advertises the matching capability. The body itself is forwarded to the
    # backend untouched: when the upstream (e.g. Ollama) starts accepting
    # ``input_audio`` / ``video_url``, oCabra will pass it through with no
    # further changes.
    if "image_url" in _content_kinds:
        check_capability(state, "vision", "image input")
    if "input_audio" in _content_kinds:
        check_capability(state, "audio_input", "audio input")
    if "video_url" in _content_kinds:
        check_capability(state, "video_input", "video input")

    merged_body = merge_profile_defaults(profile, body)
    # El tope de salida declarado del perfil no se enviaba al backend: una
    # peticion sin max_tokens generaba sin limite (incidente 2026-11-07,
    # 132.263 tokens hasta el timeout). Ver apply_declared_output_limit.
    apply_declared_output_limit(
        profile,
        merged_body,
        context_length=getattr(request.state, "runtime_effective_context", 0) or 0,
        fallback_limit=settings.default_max_output_tokens,
    )
    worker_key = state.model_id
    user_key = fairness_user_key(user)
    slots = fairness_slots(state)
    is_batch = is_batch_origin_request(request)
    kv_capacity, kv_tokens = fairness_kv_budget(
        state,
        required_tokens=getattr(request.state, "runtime_required_tokens", None),
        effective_context=getattr(request.state, "runtime_effective_context", None),
        reservation_tokens=getattr(request.state, "runtime_kv_reservation_tokens", None),
    )
    kv_admission = (
        {"kv_capacity_tokens": kv_capacity, "kv_tokens": kv_tokens}
        if kv_capacity is not None
        else {}
    )

    if stream:
        backend_body = to_backend_body(state, merged_body)
        stream_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        queue_state = (
            worker_pool.peek_queue_state(worker_key, kv_tokens=kv_tokens)
            if user_key is not None
            else None
        )
        if queue_state is not None and queue_state["saturated"]:
            # Already queued: the slot_queued heads-up has to go out before
            # the backend is even reached, so there's no way to still return
            # a clean status code here — see _stream_chat_queued.
            return StreamingResponse(
                _stream_chat_queued(
                    worker_pool,
                    worker_key,
                    backend_body,
                    user_key,
                    slots,
                    is_batch,
                    kv_capacity,
                    kv_tokens,
                    runtime_telemetry,
                ),
                media_type="text/event-stream",
                headers=stream_headers,
            )
        gen = worker_pool.forward_stream(
            worker_key,
            "/v1/chat/completions",
            backend_body,
            user_key=user_key,
            slots=slots,
            is_batch=is_batch,
            **telemetry_admission,
            **kv_admission,
        )
        first_chunk, first_exc = await _peek_first_chunk(gen)
        if first_exc is not None:
            if isinstance(first_exc, httpx.HTTPStatusError):
                raise_upstream_http_error(first_exc)
            if isinstance(first_exc, (KVCapacityError, WorkerGoneError)):
                raise_inference_dispatch_error(first_exc)
            message, code = stream_error_details(first_exc)
            raise HTTPException(
                status_code=502,
                detail={"error": {"message": message, "type": "server_error", "code": code}},
            )
        return StreamingResponse(
            _stream_chat_from(gen, first_chunk),
            media_type="text/event-stream",
            headers=stream_headers,
        )


def _sse_error(message: str, code: str) -> bytes:
    payload = json.dumps({"error": {"message": message, "type": "server_error", "code": code}})
    return f"data: {payload}\n\n".encode() + b"data: [DONE]\n\n"


async def _stream_chat_queued(
    worker_pool,
    model_id: str,
    body: dict,
    user_key: str | None,
    slots: int,
    is_batch: bool,
    kv_capacity_tokens: int | None,
    kv_tokens: int,
    telemetry=None,
) -> AsyncIterator[bytes]:
    """Fallback used only when the fair-share queue is already saturated
    (see ``chat_completions``) — the "you're queued" heads-up has to go
    out before we know whether the backend will even accept the request,
    so headers are committed to 200 before that's knowable. Everything
    else goes through the peek-first-chunk path in ``_peek_first_chunk``
    instead, which can still return a real status code.
    """
    try:
        queue_state = worker_pool.peek_queue_state(model_id, kv_tokens=kv_tokens)
        if queue_state is not None and queue_state["saturated"]:
            if queue_state["slot_saturated"]:
                yield sse_ocabra_event(
                    "slot_queued",
                    model_id=model_id,
                    in_flight=queue_state["in_flight"],
                    slots=queue_state["slots"],
                )
            if queue_state["kv_saturated"]:
                yield sse_ocabra_event(
                    "kv_queued",
                    model_id=model_id,
                    capacity_tokens=queue_state["kv_capacity_tokens"],
                    reserved_tokens=queue_state["kv_reserved_tokens"],
                    requested_tokens=kv_tokens,
                )
        async for chunk in worker_pool.forward_stream(
            model_id,
            "/v1/chat/completions",
            body,
            user_key=user_key,
            slots=slots,
            is_batch=is_batch,
            **({"telemetry": telemetry} if telemetry is not None else {}),
            **(
                {"kv_capacity_tokens": kv_capacity_tokens, "kv_tokens": kv_tokens}
                if kv_capacity_tokens is not None
                else {}
            ),
        ):
            yield chunk
    except Exception as e:
        message, code = stream_error_details(e)
        error_payload = json.dumps(
            {"error": {"message": message, "type": "server_error", "code": code}}
        )
        yield f"data: {error_payload}\n\n".encode()
        yield b"data: [DONE]\n\n"


async def _peek_first_chunk(
    gen: AsyncIterator[bytes],
) -> tuple[bytes | None, Exception | None]:
    """Advance *gen* once, before any HTTP response has been returned to
    the caller. Lets ``chat_completions`` distinguish "backend rejected
    the request outright" (nothing sent yet — can still answer with a
    real 4xx/5xx) from "backend started streaming and failed partway
    through" (status 200 already committed, must fall back to an in-band
    SSE error — see ``_stream_chat_from``).

    Found live 2026-10-30: an external OpenAI-compatible client reported
    that a rejected request (llama-server's "Missing tool call type" on
    malformed echoed tool_calls history) came back as HTTP 200 with
    ``data: {"error": ...}`` in the stream — indistinguishable from an
    empty successful response to any client that checks status before
    parsing the body, per the OpenAI API contract. ``worker_pool
    .forward_stream``'s underlying ``httpx`` call always calls
    ``raise_for_status()`` before yielding its first chunk (see
    ``WorkerPool._forward_stream_unfair``), so for the common case — the
    model is already loaded, nothing has been yielded to the client yet —
    the rejection is always known before the first byte goes out.
    """
    try:
        first_chunk = await gen.__anext__()
        return first_chunk, None
    except StopAsyncIteration:
        return None, None
    except Exception as exc:  # noqa: BLE001 — any first-attempt failure is eligible for a real status
        return None, exc


async def _stream_chat_from(
    gen: AsyncIterator[bytes],
    first_chunk: bytes | None,
) -> AsyncIterator[bytes]:
    """Continue a ``forward_stream`` generator whose first chunk is
    already known-good (see ``_peek_first_chunk``) — same in-band SSE
    error fallback ``_stream_chat`` always had, now only reachable for
    failures that happen after real content has already streamed to the
    client (where a status-code fix is impossible: headers are sent).
    """
    try:
        if first_chunk is not None:
            yield first_chunk
        async for chunk in gen:
            yield chunk
    except Exception as e:
        message, code = stream_error_details(e)
        error_payload = json.dumps(
            {"error": {"message": message, "type": "server_error", "code": code}}
        )
        yield f"data: {error_payload}\n\n".encode()
        yield b"data: [DONE]\n\n"


def _router_reroute(
    *,
    request: Request,
    router_profile,
    router_resolver,
    profile_registry,
    model_manager,
    worker_pool,
    body: dict,
    content_kinds: set[str],
    user_key: str | None,
    telemetry,
):
    """Build the ``reroute`` callable of ``_stream_chat_with_load`` for a
    router request: pick a target again (the router prefers what is loaded
    now) and stream from it, with no further reroute."""

    async def _again(exclude_current: bool = False):
        # ``exclude_current``: the target that just failed could not serve
        # this request (no room for its vision projector) and would win again
        # by being warm. A target that vanished (worker gone) needs no
        # exclusion: it is no longer loaded.
        excluded = None
        current = getattr(request.state, "resolved_model_id", None)
        if exclude_current and current:
            excluded = {current}
        try:
            resolved = await router_resolver.pick(
                router_profile,
                request_body=body,
                required_capability=chat_required_capabilities(body, content_kinds) or None,
                exclude_targets=excluded,
            )
        except NoRoutableTargetError:
            yield _sse_error(
                f"Router '{router_profile.profile_id}' has no target available right now.",
                "worker_unloaded",
            )
            return
        target = await profile_registry.get(resolved.target_profile_id)
        if target is None or target.profile_id == router_profile.profile_id:
            yield _sse_error(
                f"Router '{router_profile.profile_id}' has no target available right now.",
                "worker_unloaded",
            )
            return
        note_router_resolution(router_profile, target)
        try:
            request.state.resolved_model_id = target.profile_id
        except Exception:  # noqa: BLE001 — telemetry only
            pass
        try:
            plan = await resolve_profile_runtime_plan(
                target, model_manager, body, request_state=request.state
            )
        except HTTPException as exc:
            detail = exc.detail.get("error", {}) if isinstance(exc.detail, dict) else {}
            yield _sse_error(
                detail.get("message") or str(exc.detail),
                detail.get("code") or "router_reroute_failed",
            )
            return
        async for chunk in _stream_chat_with_load(
            model_manager=model_manager,
            worker_pool=worker_pool,
            profile=target,
            worker_key=plan.worker_key,
            load_overrides=plan.load_overrides,
            preferred_gpu=plan.preferred_gpu,
            load_policy=plan.load_policy,
            required_tokens=plan.required_tokens,
            kv_reservation_tokens=plan.kv_reservation_tokens,
            effective_context=plan.effective_context,
            body=body,
            content_kinds=content_kinds,
            user_key=user_key,
            telemetry=telemetry,
            reroute=None,
        ):
            yield chunk

    return _again


async def _stream_chat_with_load(
    *,
    model_manager,
    worker_pool,
    profile,
    worker_key: str,
    load_overrides: dict | None,
    preferred_gpu: int | None,
    load_policy: str | None,
    required_tokens: int | None,
    kv_reservation_tokens: int | None,
    effective_context: int | None = None,
    body: dict,
    content_kinds: set[str],
    user_key: str | None = None,
    telemetry=None,
    reroute=None,
):
    """SSE generator that triggers the model load lazily.

    ``reroute``: for a request that came through a router, a zero-argument
    callable returning another of these generators for a freshly picked
    target. Used once, when the chosen worker disappeared while the request
    waited for its slot (see ``WorkerGoneError``).

    The fair-share slot (see ``fair_slot_gate.py``) is only acquired once the
    model is actually loaded and generation is about to start — the cold load
    itself is already serialized by the model manager's own per-worker load
    lock, so every concurrent caller waits on that one load regardless of
    user, and holding a generation slot across it would gate on the wrong
    resource.

    Flushes HTTP response headers (including ``X-Ocabra-Expected-Wait-Seconds``)
    plus a JSON-bearing SSE comment with the load status before blocking. When
    the load finishes a second comment carries the actual ``load_duration_ms``.
    Capability checks and load errors are surfaced as SSE error events instead
    of HTTP error responses, since headers have already been sent.
    """
    pre_state = await model_manager.get_state(worker_key)
    if pre_state is None and worker_key != profile.base_model_id:
        pre_state = await model_manager.get_state(profile.base_model_id)
    pre_status = pre_state.status.value if pre_state is not None else "unknown"
    expected_wait = None
    if pre_status != "loaded":
        expected_wait = await model_manager.get_expected_load_seconds(worker_key)
        if expected_wait is None and worker_key != profile.base_model_id:
            expected_wait = await model_manager.get_expected_load_seconds(profile.base_model_id)

    # First frame: comment-only SSE event with status. Forces header flush and
    # gives clients an immediate, parseable load hint.
    yield sse_ocabra_event(
        "model_loading",
        model_id=profile.base_model_id,
        worker_key=worker_key,
        status=pre_status,
        expected_wait_seconds=expected_wait,
    )

    load_started_at = time.monotonic()
    load_task = asyncio.ensure_future(
        ensure_worker_loaded(
            model_manager,
            profile.base_model_id,
            worker_key,
            load_overrides,
            preferred_gpu=preferred_gpu,
            load_policy=load_policy,
            required_tokens=required_tokens,
        )
    )
    # Drip ``: keepalive`` comments while the load runs so reverse proxies
    # (NPM, Cloudflare, ...) don't close the connection on a 60s read timeout
    # for cold starts of large models.
    async for ka in keepalive_until_done(load_task):
        yield ka
    if load_task.exception() is not None:
        exc = load_task.exception()
        if isinstance(exc, HTTPException):
            detail = exc.detail.get("error", {}) if isinstance(exc.detail, dict) else {}
            yield _sse_error(
                detail.get("message") or str(exc.detail),
                detail.get("code") or "model_load_failed",
            )
        else:
            yield _sse_error(str(exc), "model_load_failed")
        return
    state = load_task.result()

    load_duration_ms = int((time.monotonic() - load_started_at) * 1000)
    if telemetry is not None:
        telemetry.mark_load(load_duration_ms)
    yield sse_ocabra_event(
        "model_ready",
        model_id=state.model_id,
        worker_key=worker_key,
        load_duration_ms=load_duration_ms,
        was_cold_start=(pre_status != "loaded"),
    )

    try:
        check_capability(state, "chat", "chat completions")
        if body.get("tools"):
            check_capability(state, "tools", "tool calling")
        if "image_url" in content_kinds:
            check_capability(state, "vision", "image input")
        if "input_audio" in content_kinds:
            check_capability(state, "audio_input", "audio input")
        if "video_url" in content_kinds:
            check_capability(state, "video_input", "video input")
    except HTTPException as exc:
        detail = exc.detail.get("error", {}) if isinstance(exc.detail, dict) else {}
        yield _sse_error(
            detail.get("message") or str(exc.detail),
            detail.get("code") or "model_not_capable",
        )
        return

    merged_body = merge_profile_defaults(profile, body)
    # El tope de salida declarado del perfil no se enviaba al backend: una
    # peticion sin max_tokens generaba sin limite (incidente 2026-11-07,
    # 132.263 tokens hasta el timeout). Ver apply_declared_output_limit.
    apply_declared_output_limit(
        profile,
        merged_body,
        context_length=effective_context or 0,
        fallback_limit=settings.default_max_output_tokens,
    )
    backend_body = to_backend_body(state, merged_body)
    slots = fairness_slots(state)
    kv_capacity, kv_tokens = fairness_kv_budget(
        state,
        required_tokens=required_tokens,
        reservation_tokens=kv_reservation_tokens,
    )
    kv_admission = (
        {"kv_capacity_tokens": kv_capacity, "kv_tokens": kv_tokens}
        if kv_capacity is not None
        else {}
    )
    try:
        if user_key is not None:
            queue_state = worker_pool.peek_queue_state(worker_key, kv_tokens=kv_tokens)
            if queue_state is not None and queue_state["saturated"]:
                if queue_state["slot_saturated"]:
                    yield sse_ocabra_event(
                        "slot_queued",
                        model_id=worker_key,
                        in_flight=queue_state["in_flight"],
                        slots=queue_state["slots"],
                    )
                if queue_state["kv_saturated"]:
                    yield sse_ocabra_event(
                        "kv_queued",
                        model_id=worker_key,
                        capacity_tokens=queue_state["kv_capacity_tokens"],
                        reserved_tokens=queue_state["kv_reserved_tokens"],
                        requested_tokens=kv_tokens,
                    )
        async for chunk in worker_pool.forward_stream(
            worker_key,
            "/v1/chat/completions",
            backend_body,
            user_key=user_key,
            slots=slots,
            **({"telemetry": telemetry} if telemetry is not None else {}),
            **kv_admission,
        ):
            yield chunk
    except WorkerGoneError as exc:
        # Raised before the first byte from the backend: nothing of the
        # answer has gone out, so a router request can still go to another
        # target. The router picked this one when the request arrived; it
        # was unloaded while the request waited for its turn.
        if reroute is None:
            message, code = stream_error_details(exc)
            yield _sse_error(message, code)
            return
        logger.info("router_reroute_after_worker_gone", worker_key=worker_key)
        yield sse_ocabra_event("rerouted", from_worker_key=worker_key)
        async for chunk in reroute():
            yield chunk
    except VisionNoRoomError as exc:
        # Also before the first byte: a router request goes to another target
        # with vision (the retry excludes this one).
        if reroute is None:
            message, code = stream_error_details(exc)
            yield _sse_error(message, code)
            return
        logger.info("router_reroute_after_vision_no_room", worker_key=worker_key)
        yield sse_ocabra_event("rerouted", from_worker_key=worker_key)
        async for chunk in reroute(exclude_current=True):
            yield chunk
    except Exception as exc:
        message, code = stream_error_details(exc)
        yield _sse_error(message, code)


async def _dispatch_agent(
    *,
    request: Request,
    user: UserContext,
    body: dict,
    stream: bool,
):
    """Resolve and execute an agent invocation (``model="agent/<slug>"``).

    Plan: docs/archive/agents-mcp-plan.md — Fase 2/3.
    """
    from fastapi import HTTPException
    from fastapi.responses import JSONResponse

    model_id = body.get("model", "")
    async with AsyncSessionLocal() as session:
        agent = await resolve_agent(model_id, session, user=user)
    if agent is None:
        # Log enough context to debug 404s from the Playground without
        # leaking secrets. Distinguishes "agent does not exist" from "user
        # has no access" — both map to 404 client-side to avoid info leak.
        logger.warning(
            "agent_resolve_failed",
            model_id=model_id,
            user_id=user.user_id,
            user_role=user.role,
            user_group_count=len(user.group_ids or []),
        )
        raise HTTPException(
            status_code=404,
            detail={
                "error": {
                    "message": f"The model '{model_id}' does not exist.",
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found",
                }
            },
        )

    registry = getattr(request.app.state, "mcp_registry", None) or get_mcp_registry()
    if registry is None:
        raise HTTPException(
            status_code=503,
            detail="MCP registry not available",
            headers={"Retry-After": "5"},
        )

    model_manager = get_model_manager(request)
    profile_registry = get_profile_registry(request)
    router_resolver = getattr(request.app.state, "router_resolver", None)
    is_batch = is_batch_origin_request(request)
    invoker = await build_invoker_for_agent(
        agent,
        model_manager=model_manager,
        profile_registry=profile_registry,
        user=user,
        worker_pool=request.app.state.worker_pool,
        router_resolver=router_resolver,
        is_batch=is_batch,
    )

    executor = AgentExecutor(registry)
    executor._subagent_runner = build_subagent_runner(  # noqa: SLF001
        executor,
        model_manager=model_manager,
        profile_registry=profile_registry,
        user=user,
        worker_pool=request.app.state.worker_pool,
        router_resolver=router_resolver,
        is_batch=is_batch,
    )
    messages = body.get("messages") or []
    if not isinstance(messages, list):
        raise HTTPException(status_code=400, detail="messages must be an array")

    # Root request_stat id + agent id, shared with the stats middleware (via
    # request.state) and the executor (via contextvar): the hops point at it.
    from ocabra.agents.trace import start_trace

    start_trace(request, agent.id)

    request_options = {
        k: v for k, v in body.items() if k not in ("model", "messages", "stream", "tools")
    }
    caller_tools = body.get("tools") if isinstance(body.get("tools"), list) else None
    per_request_headers = extract_per_request_headers(request)
    per_request_allowed = parse_allowed_tools_header(request.headers.get("x-ocabra-allowed-tools"))
    require_approval_override = request.headers.get("x-ocabra-require-approval")
    # oCabra tool-progress events (event: ocabra.tool_*) break strict OpenAI SSE
    # parsers, so they're opt-in: only emitted when the client asks for them
    # (the Playground sets this). Default off keeps the stream standards-clean.
    emit_ocabra_events = str(request.headers.get("x-ocabra-stream-events", "")).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )

    if stream:
        from fastapi.responses import StreamingResponse as _SR

        agen = executor.run_stream(
            agent,
            messages,
            request_options,
            user,
            invoker,
            per_request_headers=per_request_headers,
            per_request_allowed_tools=per_request_allowed,
            caller_tools=caller_tools,
            require_approval_override=require_approval_override,
            emit_ocabra_events=emit_ocabra_events,
        )
        return _SR(
            agen,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    result = await executor.run(
        agent,
        messages,
        request_options,
        user,
        invoker,
        per_request_headers=per_request_headers,
        per_request_allowed_tools=per_request_allowed,
        caller_tools=caller_tools,
        require_approval_override=require_approval_override,
    )
    return JSONResponse(content=result.openai_response)


def _detect_message_content_kinds(messages: list) -> set[str]:
    """Return the set of multimodal content-part types used by the messages.

    Walks the OpenAI ``content`` arrays looking for ``{type: ...}`` parts.
    Recognised kinds: ``"image_url"``, ``"input_audio"``, ``"video_url"``.
    Plain string content is ignored.
    """
    kinds: set[str] = set()
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind in ("image_url", "input_audio", "video_url"):
                kinds.add(kind)
    return kinds
