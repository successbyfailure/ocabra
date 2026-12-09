"""
WebSocket endpoint for the OpenAI Realtime API.

    GET /v1/realtime?model=<model_id>

Upgrades to WebSocket and runs a :class:`RealtimeSession` that coordinates
the bidirectional audio pipeline (STT -> LLM -> TTS).

Authentication follows the same pattern as the internal WebSocket endpoint:
checks ``Authorization: Bearer <key>`` header (or, for browsers, the
``openai-insecure-api-key.<key>`` subprotocol), ``ocabra_session`` cookie,
or allows anonymous access when ``require_api_key_openai`` is disabled.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from datetime import UTC, datetime

import structlog
from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from ocabra.agents.resolver import is_agent_model
from ocabra.api._deps_auth import UserContext
from ocabra.core.realtime_session import RealtimeSession
from ocabra.stats.collector import record_realtime_request

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["OpenAI Realtime"])


_KEY_SUBPROTOCOL = "openai-insecure-api-key."


def _offered_subprotocols(websocket: WebSocket) -> list[str]:
    raw = websocket.headers.get("sec-websocket-protocol", "")
    return [item.strip() for item in raw.split(",") if item.strip()]


def _subprotocol_key(websocket: WebSocket) -> str:
    """The API key a browser client sends as ``openai-insecure-api-key.<key>``."""
    for item in _offered_subprotocols(websocket):
        if item.startswith(_KEY_SUBPROTOCOL):
            return item[len(_KEY_SUBPROTOCOL) :]
    return ""


def _accepted_subprotocol(websocket: WebSocket) -> str | None:
    """The subprotocol to answer with: never the one carrying the key.

    A browser that offers subprotocols drops the connection unless the server
    picks one of them; OpenAI's clients offer ``realtime``.
    """
    offered = [p for p in _offered_subprotocols(websocket) if not p.startswith(_KEY_SUBPROTOCOL)]
    if "realtime" in offered:
        return "realtime"
    return offered[0] if offered else None


async def _authenticate_ws(websocket: WebSocket) -> UserContext | None:
    """Authenticate a WebSocket connection.

    Checks, in order:
    1. ``Authorization: Bearer <key>`` header
    2. ``ocabra_session`` cookie (JWT)
    3. Anonymous access if ``require_api_key_openai`` is disabled

    Returns the resolved identity when authorized, otherwise ``None``. Raw
    credentials are never retained on the WebSocket or written to logs.
    """
    from ocabra.config import settings

    # 1. Bearer token from the header, or (browsers cannot set headers on a
    # WebSocket) from the subprotocol OpenAI uses for that. The ``?api_key=``
    # query parameter is no longer read (SEG-18): URLs end up in proxy and
    # access logs.
    auth_header = websocket.headers.get("authorization", "")
    bearer_token = ""
    if auth_header.startswith("Bearer "):
        bearer_token = auth_header[len("Bearer ") :]
    if not bearer_token:
        bearer_token = _subprotocol_key(websocket)

    if bearer_token:
        from ocabra.api._deps_auth import _resolve_api_key
        from ocabra.core.api_key_scopes import scopes_allow
        from ocabra.database import AsyncSessionLocal

        async with AsyncSessionLocal() as session:
            ctx = await _resolve_api_key(bearer_token, session)
        if ctx is not None and not scopes_allow(ctx.key_scopes, "WS", "/v1/realtime"):
            logger.info("realtime_api_key_scope_denied", api_key_name=ctx.api_key_name)
            return None
        return ctx

    # 2. JWT cookie
    cookie_token = websocket.cookies.get("ocabra_session")
    if cookie_token:
        from ocabra.api._deps_auth import _resolve_jwt_cookie
        from ocabra.database import AsyncSessionLocal

        async with AsyncSessionLocal() as session:
            return await _resolve_jwt_cookie(cookie_token, session)

    # 3. Anonymous access
    if not settings.require_api_key_openai:
        from ocabra.api._deps_auth import _build_anonymous_context
        from ocabra.database import AsyncSessionLocal

        async with AsyncSessionLocal() as session:
            return await _build_anonymous_context(session)

    return None


async def resolve_realtime_model_id(
    model: str,
    *,
    profile_registry,
    model_manager,
    router_resolver: object | None = None,
    exclude_session_id: str | None = None,
) -> str | None:
    """Map the ``model`` query parameter to a canonical model id.

    Profiles resolve to their base model; *router* profiles (no ``base_model_id`` of their own)
    are resolved through the :class:`RouterResolver` like the REST endpoints do; anything else
    falls back to a legacy id/backend-id match. Returns ``None`` when nothing loadable is found.

    ``exclude_session_id`` — pass the CALLING Realtime session's own id so a
    re-resolution (e.g. ``session.update`` resending the same router STT
    model right after connect) doesn't veto the worker that session itself
    already holds (see ``SessionRegistry.has_active_session_holding``).
    """
    profile = await profile_registry.get(model)
    if profile and profile.enabled:
        if profile.base_model_id is not None:
            return profile.base_model_id
        if router_resolver is not None and router_resolver.is_router(profile):
            try:
                picked = await router_resolver.pick(
                    profile, request_body=None, exclude_session_id=exclude_session_id
                )
            except Exception as exc:  # noqa: BLE001 - includes NoRoutableTargetError
                logger.warning("realtime_router_pick_failed", model=model, error=str(exc))
                return None
            target = await profile_registry.get(picked.target_profile_id)
            if target is not None and target.base_model_id is not None:
                return target.base_model_id
        return None
    if "/" in model and profile_registry is not None:
        # A canonical id is served through its profiles, as on the REST
        # endpoints (``has no enabled profile``): a deployment whose profiles
        # are all disabled — a retired one, like ollama/gemma4:26b — must not
        # be loadable here either. Until 0.186.17 Realtime loaded it anyway,
        # next to the live one and mostly in RAM (2026-12-08, Playground).
        lister = getattr(profile_registry, "list_by_model", None)
        profiles = lister(model) if lister is not None else None
        if inspect.isawaitable(profiles):
            profiles = await profiles
            if (
                isinstance(profiles, list)
                and profiles
                and not any(getattr(p, "enabled", False) for p in profiles)
            ):
                logger.info("realtime_model_without_enabled_profile", model=model)
                return None
    if "/" not in model:
        # Not a profile and not a canonical id: the same legacy match as the
        # REST endpoints. Taking the first state that matched made the answer
        # depend on dict order (``gemma4:26b`` is both an Ollama tag and the
        # backend reference of the llama.cpp deployment); ``resolve_model``
        # prefers the default deployment (BUG-22). The ACL is checked
        # separately, by ``user_may_use_realtime_model``.
        from ocabra.api.openai._deps import resolve_model

        resolved_id, state = await resolve_model(model_manager, model)
        if state is not None:
            return resolved_id
    return model


async def user_may_use_realtime_model(
    user: UserContext | None,
    requested: str,
    resolved: str | None,
    *,
    profile_registry,
) -> bool:
    """Group ACL for a model named in a Realtime session.

    Same rule as the REST endpoints (``resolve_profile``): the caller needs a
    grant for the requested profile or for its base model. ``user=None`` (a
    session built directly, as in tests) is not restricted.
    """
    if user is None or user.can_access_model(requested, resolved):
        return True
    profile = await profile_registry.get(requested) if profile_registry is not None else None
    return profile is not None and user.can_access_model(profile.profile_id, profile.base_model_id)


async def resolve_realtime_llm_runtime_plan(
    base_model_id: str,
    *,
    profile_registry,
    model_manager,
) -> tuple[str, dict | None, int | None, str | None]:
    """Resolve the worker key a realtime session should actually load/call.

    ``base_model_id`` (from :func:`resolve_realtime_model_id`) names the
    profile's canonical model, not the specific preset-derived worker a
    multi-preset backend (llama_cpp/vllm/sglang) serves it under — REST
    endpoints resolve that via ``plan_profile_runtime`` before loading.
    Without this, a realtime session loaded the bare base id as its own
    separate, untracked worker instance, orphaned from whatever preset
    instance REST traffic was already using — on a single GPU that doesn't
    fit both, so each new realtime session evicted the other and cold-
    started again. Reproduced live 2026-10-29.

    Returns ``(worker_key, load_overrides, preferred_gpu, load_policy)``.
    Falls back to ``(base_model_id, None, None, None)`` — today's prior
    behaviour — for profiles without runtime presets or if anything in
    this resolution fails; never raises.
    """
    try:
        from ocabra.core.runtime_coordinator import plan_profile_runtime

        candidates = await profile_registry.list_by_model(base_model_id)
        profile = next((p for p in candidates if p.is_default), None) or (
            candidates[0] if candidates else None
        )
        if profile is not None and getattr(profile, "runtime_presets", None):
            plan = await plan_profile_runtime(profile, model_manager, None)
            return plan.worker_key, plan.load_overrides, plan.preferred_gpu, plan.load_policy
    except Exception as exc:  # noqa: BLE001 — never block a session on this
        logger.warning("realtime_runtime_plan_failed", model_id=base_model_id, error=str(exc))
    return base_model_id, None, None, None


async def build_realtime_agent(websocket: WebSocket, model: str, user: UserContext):
    """Prepare ``model=agent/<slug>`` for a Realtime session.

    Returns ``(base_model_ref, agent_stream)`` or ``None`` when the agent does
    not exist, the caller's groups don't grant it, or its base model is not
    available to them (same answer in all three cases, so nothing about a
    hidden agent is confirmed). ``agent_stream(messages, chat_body)`` runs one
    turn of the agent's tool loop and yields OpenAI SSE bytes: agent tools run
    server-side, the session's own functions (``chat_body["tools"]``) come
    back as ``tool_calls`` for the client to execute.
    """
    from fastapi import HTTPException

    from ocabra.agents.chat_glue import (
        build_subagent_runner,
        extract_per_request_headers,
        lazy_invoker_for_agent,
    )
    from ocabra.agents.executor import AgentExecutor
    from ocabra.agents.mcp_registry import get_registry as get_mcp_registry
    from ocabra.agents.resolver import resolve_agent
    from ocabra.database import AsyncSessionLocal

    app_state = websocket.app.state
    async with AsyncSessionLocal() as db:
        agent = await resolve_agent(model, db, user=user)
    registry = getattr(app_state, "mcp_registry", None) or get_mcp_registry()
    if agent is None or registry is None:
        logger.info("realtime_agent_unavailable", model=model, user_id=user.user_id)
        return None
    router_resolver = getattr(app_state, "router_resolver", None)
    try:
        # Lazy: resolving the model here loaded it, and the session (with its
        # STT/TTS) waited for that. The session loads its LLM in the
        # background; the base model's access is checked by the caller.
        invoker = lazy_invoker_for_agent(
            agent,
            model_manager=app_state.model_manager,
            profile_registry=app_state.profile_registry,
            user=user,
            worker_pool=app_state.worker_pool,
            router_resolver=router_resolver,
        )
    except HTTPException as exc:
        logger.info("realtime_agent_base_model_unavailable", model=model, status=exc.status_code)
        return None
    executor = AgentExecutor(registry)
    executor._subagent_runner = build_subagent_runner(  # noqa: SLF001
        executor,
        model_manager=app_state.model_manager,
        profile_registry=app_state.profile_registry,
        user=user,
        worker_pool=app_state.worker_pool,
        router_resolver=router_resolver,
    )
    per_request_headers = extract_per_request_headers(websocket)

    async def agent_stream(messages: list[dict], chat_body: dict):
        options = {
            k: v for k, v in chat_body.items() if k not in ("messages", "tools", "stream", "model")
        }
        caller_tools = chat_body.get("tools") or None
        async for piece in executor.run_stream(
            agent,
            messages,
            options,
            user,
            invoker,
            per_request_headers=per_request_headers,
            caller_tools=caller_tools,
            emit_ocabra_events=False,
            progress_events=True,  # tool start/end, for the waiting sounds
        ):
            yield piece

    agent_stream.request_defaults = dict(agent.request_defaults or {})  # type: ignore[attr-defined]
    return (agent.profile_id or agent.base_model_id), agent_stream


@router.websocket("/realtime")
async def realtime_ws(
    websocket: WebSocket,
    model: str = Query(
        ...,
        description="Model ID: the LLM for the session (a model, a router or an agent as agent/<slug>), or the Whisper STT model when intent=transcription",
    ),
    intent: str = Query(
        default="",
        description="Set to 'transcription' for a transcription-only session (audio -> transcript events, no LLM/TTS).",
    ),
    conversation_id: str = Query(
        default="",
        description="Resume the speaker namespace of a prior transcription session (reconnections) — stable speaker ids across sessions of the same audio.",
    ),
    num_speakers: int = Query(
        default=0,
        description="Expected distinct speakers; caps the diarization namespace to avoid id drift in long sessions (0 = unbounded).",
    ),
) -> None:
    """OpenAI Realtime API WebSocket endpoint.

    Establishes a bidirectional audio session. The client sends PCM16 audio
    and receives transcriptions, LLM text, and synthesized audio back.

    Query params:
        model: Canonical model ID for the LLM (required).

    Protocol:
        Client events: session.update, input_audio_buffer.append,
            input_audio_buffer.commit, input_audio_buffer.clear,
            response.create, response.cancel, conversation.item.create,
            conversation.item.truncate, conversation.item.delete.
        Server events: session.created, session.updated,
            input_audio_buffer.speech_started, input_audio_buffer.speech_stopped,
            input_audio_buffer.committed, conversation.item.created,
            conversation.item.truncated, conversation.item.deleted,
            response.created, response.output_item.added,
            response.audio.delta, response.audio.done,
            response.audio_transcript.delta, response.audio_transcript.done,
            response.function_call_arguments.delta,
            response.function_call_arguments.done, response.done, error.
        oCabra extensions (clients that do not know them can ignore them):
            ``session.model_status`` {role: stt|llm|tts, model, status:
            loading|ready|failed, error?} on every change of each model of
            the session; ``session.loading`` while a turn waits for one;
            ``response.thinking`` {response_id, status: started|done, source:
            reasoning|waiting} while the LLM thinks before its first words.
        ``session.update`` (or ``response.create`` for one response):
        ``thinking_audio`` ``"on"``/``"off"`` — while it thinks, say
        ``thinking_phrases`` in order in the session's voice, one every
        ``thinking_phrase_interval_s`` seconds, over ``thinking_sound``
        (``music``/``tone``/``none``), at playback speed until the answer
        starts, as ``response.audio.delta`` with ``filler: true`` (never in the
        transcript); then ``answer_cue`` (``chime``/``none``, ``answer_cue:
        true``) marks where the answer begins. ``reasoning_effort`` defaults
        to ``low`` in Realtime. ``thinking_sound="adaptive"`` makes the
        waiting music follow the request's state (``response.stage`` events:
        transcribing, stt_loading, queued, loading, prefill, reasoning, tool)
        and opens the response at commit (an empty turn closes it as
        ``cancelled`` / ``turn_ignored``); ``status_phrases`` (bool or
        {stage: text}) says a phrase per state and ``error_cue``
        (descend/none) sounds when a response fails, which now ends
        ``failed`` instead of an empty ``completed``. ``thinking_min_wait_s``
        (default 5): no waiting sounds when the answer is expected to start
        sooner (duration estimator), unless the wait runs longer or the model
        is loading/queued.
        ``speed`` (0.25-4.0; GA: ``audio.output.speed``)
        sets the voice speed, also per response; by default the TTS profile's
        ``request_defaults.speed``, else ``realtime_default_tts_speed``.
        Server defaults: Settings → General → Realtime API.
        Audio is accepted from the first message: ``session.created`` does
        not wait for any model, appends are buffered and run through the
        VAD, and a commit waits for the STT. A committed turn always gets a
        closing event: ``conversation.item.input_audio_transcription.failed``
        when the STT fails, or ``…transcription.completed`` with an empty
        ``transcript`` and ``ignored_reason`` (``no_speech`` /
        ``hallucination``) when there is nothing to answer.

    Note:
        Tool/function calling is supported: set ``tools``/``tool_choice`` via
        session.update or per-turn in response.create's ``response`` object.
        After a ``response.done`` whose output includes a
        ``type: "function_call"`` item, execute the function and send
        ``conversation.item.create`` with
        ``{"type": "function_call_output", "call_id": ..., "output": ...}``
        followed by a new ``response.create`` to continue.
        ``conversation.item.truncate`` is acknowledged but a no-op — this
        session doesn't keep a separately replayable per-item audio buffer.
    """
    # Authenticate before accepting the WebSocket
    user = await _authenticate_ws(websocket)
    if user is None:
        await websocket.close(code=1008, reason="Authentication required")
        return

    websocket.state.auth_user = user
    await websocket.accept(subprotocol=_accepted_subprotocol(websocket))

    worker_pool = websocket.app.state.worker_pool
    model_manager = websocket.app.state.model_manager
    profile_registry = websocket.app.state.profile_registry
    router_resolver = getattr(websocket.app.state, "router_resolver", None)

    transcription_only = intent.strip().lower() == "transcription"
    agent_model: str | None = None
    agent_stream = None
    llm_model = model
    if not transcription_only and is_agent_model(model):
        agent_setup = await build_realtime_agent(websocket, model, user)
        if agent_setup is None:
            await websocket.send_json(
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "code": "model_not_found",
                        "message": f"Model '{model}' does not resolve to a loadable model",
                        "param": "model",
                    },
                }
            )
            await websocket.close(code=1008, reason="Model not resolvable")
            return
        agent_model = model
        llm_model, agent_stream = agent_setup

    # Resolve profile_id → canonical model_id (same as REST endpoints)
    resolved_model_id = await resolve_realtime_model_id(
        llm_model,
        profile_registry=profile_registry,
        model_manager=model_manager,
        router_resolver=router_resolver,
    )
    if resolved_model_id is not None and not await user_may_use_realtime_model(
        user, llm_model, resolved_model_id, profile_registry=profile_registry
    ):
        # Same answer as an unknown model, so the name of a model outside the
        # caller's groups is not confirmed.
        logger.info("realtime_model_access_denied", model=model, user_id=user.user_id)
        resolved_model_id = None
    if resolved_model_id is None:
        # A router with no routable target (or a profile without a base model) used to start a
        # session with model=None that waited for an LLM forever. Fail loudly instead.
        await websocket.send_json(
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "code": "model_not_found",
                    "message": f"Model '{model}' does not resolve to a loadable model",
                    "param": "model",
                },
            }
        )
        await websocket.close(code=1008, reason="Model not resolvable")
        return

    llm_worker_key, llm_load_overrides, llm_preferred_gpu, llm_load_policy = (
        (resolved_model_id, None, None, None)
        if intent.strip().lower() == "transcription"
        else await resolve_realtime_llm_runtime_plan(
            resolved_model_id,
            profile_registry=profile_registry,
            model_manager=model_manager,
        )
    )

    async def _record_realtime(**kwargs: object) -> None:
        try:
            await record_realtime_request(websocket, **kwargs)  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001 - stats must not break Realtime
            logger.warning(
                "realtime_stats_record_failed",
                model_id=resolved_model_id,
                request_kind=kwargs.get("request_kind"),
                error=str(exc),
            )

    session = RealtimeSession(
        ws=websocket,
        model_id=resolved_model_id,
        worker_pool=worker_pool,
        model_manager=model_manager,
        user=user,
        transcription_only=transcription_only,
        request_recorder=_record_realtime,
        llm_worker_key=llm_worker_key,
        llm_load_overrides=llm_load_overrides,
        llm_preferred_gpu=llm_preferred_gpu,
        llm_load_policy=llm_load_policy,
        profile_registry=profile_registry,
        router_resolver=router_resolver,
        agent_model=agent_model,
        agent_stream=agent_stream,
        agent_request_defaults=getattr(agent_stream, "request_defaults", None),
        duration_estimator=getattr(websocket.app.state, "duration_estimator", None),
    )
    # Bloque 20 — wire the SessionRegistry so the scheduler and router know
    # this session is holding its workers. Missing registry means the app
    # started before Etapa 4 shipped — session still runs, just no veto.
    session_registry = getattr(websocket.app.state, "session_registry", None)
    if session_registry is not None:
        session.set_session_registry(session_registry)

    # Auto-enable diarization when a transcription session is opened with a diarized
    # whisper profile (matches the batch endpoint behaviour); the client can still
    # override via session.update input_audio_transcription.diarize.
    if session.transcription_only:
        try:
            from ocabra.backends.whisper_backend import _should_enable_diarization

            # Bug in the pre-existing router-resolution refactor: ``profile``
            # was a local variable inside resolve_realtime_model_id(), not in
            # scope here — this `except Exception: pass` silently swallowed
            # the resulting NameError on every transcription-only session,
            # so diarization auto-detection never actually ran. Re-fetch it.
            stt_profile = await profile_registry.get(model)
            overrides = (stt_profile.load_overrides if stt_profile else None) or {}
            if _should_enable_diarization(model, overrides):
                session._stt_diarize = True  # noqa: SLF001
        except Exception:  # noqa: BLE001 — never block the session on this
            pass
        if num_speakers and num_speakers > 0:
            session._max_speakers = num_speakers  # noqa: SLF001
        if conversation_id.strip():
            session._conversation_id = conversation_id.strip()  # noqa: SLF001
            session._load_registry()  # noqa: SLF001

    logger.info(
        "realtime_session_started",
        model=model,
        resolved_model_id=resolved_model_id,
        session_id=session._session_id,
        username=user.username,
        api_key_name=user.api_key_name,
        client_addr=websocket.client.host if websocket.client else None,
        intent="transcription" if session.transcription_only else "conversation",
    )

    session_started_at = datetime.now(UTC)
    session_started_monotonic = time.monotonic()
    session_status = 101
    session_error: str | None = None
    try:
        await session.run()
    except WebSocketDisconnect:
        logger.info(
            "realtime_session_disconnected",
            session_id=session._session_id,
            username=user.username,
            api_key_name=user.api_key_name,
        )
    except RuntimeError as exc:
        # Starlette raises ``RuntimeError('WebSocket is not connected. Need
        # to call "accept" first.')`` when the client closes the socket
        # before we get a chance to receive/send on it (race between our
        # accept and the client's premature close, or an aborted upgrade
        # handshake). It's semantically a disconnect, not a server bug —
        # record it as such and log at INFO instead of polluting stats
        # with a 500 that misleads the debug session.
        if "not connected" in str(exc).lower():
            logger.info(
                "realtime_session_disconnected_early",
                session_id=session._session_id,
                username=user.username,
                api_key_name=user.api_key_name,
                detail=str(exc),
            )
        else:
            session_status = 500
            session_error = str(exc)
            logger.warning(
                "realtime_session_error",
                session_id=session._session_id,
                username=user.username,
                api_key_name=user.api_key_name,
                error=str(exc),
            )
    except asyncio.CancelledError:
        session_status = 499
        session_error = "Realtime session cancelled"
        raise
    except Exception as exc:
        session_status = 500
        session_error = str(exc)
        logger.warning(
            "realtime_session_error",
            session_id=session._session_id,
            username=user.username,
            api_key_name=user.api_key_name,
            error=str(exc),
        )
    finally:
        # Cancel any in-progress response and partial-transcription loop
        if session._response_task and not session._response_task.done():
            session._response_task.cancel()
        if session._partial_task and not session._partial_task.done():
            session._partial_task.cancel()
        if session._background_load_task and not session._background_load_task.done():
            session._background_load_task.cancel()
        await _record_realtime(
            session_id=session._session_id,
            model_id=resolved_model_id,
            started_at=session_started_at,
            duration_ms=(time.monotonic() - session_started_monotonic) * 1000,
            request_kind="realtime_session",
            status_code=session_status,
            error_message=session_error,
            input_tokens=None,
            output_tokens=None,
        )
        logger.info(
            "realtime_session_ended",
            session_id=session._session_id,
            username=user.username,
            api_key_name=user.api_key_name,
        )
