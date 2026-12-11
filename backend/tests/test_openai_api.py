"""
Tests for OpenAI API compatibility layer.

Uses FastAPI TestClient with mocked ModelManager and WorkerPool.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ocabra.api.openai._deps import fairness_kv_budget, fairness_slots
from ocabra.config import settings


@pytest.fixture(autouse=True)
def _sin_agentes(monkeypatch):
    """Aisla el listado de agentes de ``GET /v1/models``.

    El endpoint anexa los agentes leyendo ``AsyncSessionLocal`` directamente,
    no a traves de ``app.state``, asi que el ModelManager simulado no los
    sustituye: donde hay base de datos alcanzable (Docker, CI) se colaban los
    agentes reales y los tests de listado contaban 6 modelos esperando 1.
    Estos fallos solo aparecian con base de datos, asi que en un portatil sin
    ella pasaban desapercibidos.
    """
    monkeypatch.setattr(
        "ocabra.api.openai.models._list_agent_model_entries",
        AsyncMock(return_value=[]),
    )


# ---------------------------------------------------------------------------
# Profile helpers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_output_limit_error_names_max_tokens_instead_of_context_pressure(
    monkeypatch,
) -> None:
    from fastapi import HTTPException

    # resolve_profile_runtime_plan lives in core.inference.resolution (REF-06),
    # which binds plan_profile_runtime in its own namespace.
    from ocabra.core.inference import resolution as _deps
    from ocabra.core.runtime_coordinator import OutputTokenLimitError

    monkeypatch.setattr(
        _deps,
        "plan_profile_runtime",
        AsyncMock(
            side_effect=OutputTokenLimitError(
                parameter="max_tokens",
                requested=500_000,
                maximum=262_144,
            )
        ),
    )

    with pytest.raises(HTTPException) as raised:
        await _deps.resolve_profile_runtime_plan(
            SimpleNamespace(),
            SimpleNamespace(),
            {"max_tokens": 500_000},
        )

    error = raised.value.detail["error"]
    assert raised.value.status_code == 400
    assert error["param"] == "max_tokens"
    assert error["code"] == "max_tokens_exceeded"


def test_fairness_kv_budget_only_enables_weighting_for_unified_llama_cpp():
    enabled = SimpleNamespace(
        backend_type="llama_cpp",
        extra_config={
            "llama_cpp": {"kvUnified": True},
            "_runtime": {
                "preset_key": "shared-24k",
                "effective_context": 24_000,
                "parallelism": 4,
            },
        },
    )
    disabled = SimpleNamespace(
        backend_type="llama_cpp",
        extra_config={
            "llama_cpp": {"kv_unified": False},
            "_runtime": {"effective_context": 96_000},
        },
    )
    other_backend = SimpleNamespace(backend_type="vllm", extra_config={})
    fixed_config = SimpleNamespace(
        backend_type="llama_cpp",
        extra_config={"llama_cpp": {"kv_unified": True, "ctx_size": 131_072}},
    )
    adaptive_pool = SimpleNamespace(
        backend_type="llama_cpp",
        extra_config={
            "llama_cpp": {"kv_unified": True},
            "_runtime": {
                "preset_key": "normal",
                "effective_context": 98_304,
                "parallelism": 4,
                "context_is_pool": True,
            },
        },
    )

    assert fairness_kv_budget(enabled, required_tokens=12_000) == (96_000, 12_000)
    assert fairness_kv_budget(fixed_config, required_tokens=12_000) == (131_072, 12_000)
    assert fairness_kv_budget(adaptive_pool, required_tokens=12_000) == (98_304, 12_000)
    assert fairness_kv_budget(disabled, required_tokens=12_000) == (None, 0)
    assert fairness_kv_budget(other_backend, required_tokens=12_000) == (None, 0)


def test_fairness_slots_reads_fixed_llama_cpp_parallelism_without_presets():
    state = SimpleNamespace(
        backend_type="llama_cpp",
        extra_config={"llama_cpp": {"parallelSlots": 4}},
    )

    assert fairness_slots(state) == 4


def _make_test_profile(profile_id, base_model_id, category="llm", **kwargs):
    """Create a SimpleNamespace that mimics a ModelProfile for tests."""
    return SimpleNamespace(
        profile_id=profile_id,
        base_model_id=base_model_id,
        display_name=kwargs.get("display_name", profile_id),
        description=None,
        category=category,
        load_overrides=kwargs.get("load_overrides", {}),
        request_defaults=kwargs.get("request_defaults", {}),
        assets=kwargs.get("assets", {}),
        enabled=True,
        is_default=True,
    )


class FakeProfileRegistry:
    def __init__(self, profiles=None):
        self._profiles = {p.profile_id: p for p in (profiles or [])}

    async def get(self, profile_id):
        return self._profiles.get(profile_id)

    async def list_enabled(self):
        return [p for p in self._profiles.values() if p.enabled]

    async def list_by_model(self, base_model_id):
        return [p for p in self._profiles.values() if p.base_model_id == base_model_id]

    async def list_all(self):
        return list(self._profiles.values())


# ---------------------------------------------------------------------------
# Test app factory
# ---------------------------------------------------------------------------


def _make_app(model_state=None, worker_result=None):
    """Create a minimal FastAPI app with mocked state."""
    from ocabra.api._deps_auth import UserContext, get_current_user
    from ocabra.api.openai import router as openai_router
    from ocabra.api.openai._deps import get_openai_user
    from ocabra.backends.base import BackendCapabilities
    from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

    _admin_ctx = UserContext(
        user_id=None,
        username=None,
        role="system_admin",
        group_ids=[],
        accessible_model_ids=set(),
        is_anonymous=False,
    )

    app = FastAPI()
    app.include_router(openai_router, prefix="/v1")

    # Override both auth callables so no real DB/Redis is needed
    async def _fake_user():
        return _admin_ctx

    app.dependency_overrides[get_current_user] = _fake_user
    app.dependency_overrides[get_openai_user] = _fake_user

    # Mock model manager
    mm = MagicMock()
    if model_state is None:
        caps = BackendCapabilities(
            chat=True,
            completion=True,
            tools=True,
            streaming=True,
            embeddings=False,
            image_generation=False,
            audio_transcription=False,
            tts=False,
            context_length=8192,
        )
        model_state = ModelState(
            model_id="test-model",
            display_name="Test Model",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=caps,
        )

    mm.get_state = AsyncMock(return_value=model_state)
    mm.list_states = AsyncMock(return_value=[model_state])
    mm.load = AsyncMock(return_value=model_state)
    mm.touch_last_request_at = AsyncMock()
    mm.make_room_for_whisper = AsyncMock()

    # Mock worker pool
    wp = MagicMock()
    wp.forward_request = AsyncMock(return_value=worker_result or {})
    wp.forward_stream = AsyncMock(
        return_value=_async_gen([b"data: chunk\n\n", b"data: [DONE]\n\n"])
    )
    worker = MagicMock()
    worker.port = 18001
    wp.get_worker = MagicMock(return_value=worker)

    app.state.model_manager = mm
    app.state.worker_pool = wp

    # Build a default profile that matches the model state
    profile = _make_test_profile(
        profile_id=model_state.model_id,
        base_model_id=model_state.model_id,
        category="llm",
    )
    app.state.profile_registry = FakeProfileRegistry([profile])

    return app


async def _async_gen(items):
    for item in items:
        yield item


def test_to_backend_body_requests_stream_usage() -> None:
    from ocabra.api.openai._deps import to_backend_body
    from ocabra.backends.base import BackendCapabilities
    from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

    state = ModelState(
        model_id="vllm/demo",
        backend_model_id="demo",
        display_name="Demo",
        backend_type="vllm",
        status=ModelStatus.LOADED,
        load_policy=LoadPolicy.ON_DEMAND,
        capabilities=BackendCapabilities(chat=True, streaming=True),
    )

    payload = to_backend_body(state, {"model": "vllm/demo", "stream": True})

    assert payload["model"] == "demo"
    assert payload["stream_options"] == {"include_usage": True}


def test_to_backend_body_preserves_existing_stream_options() -> None:
    from ocabra.api.openai._deps import to_backend_body
    from ocabra.backends.base import BackendCapabilities
    from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

    state = ModelState(
        model_id="vllm/demo",
        backend_model_id="demo",
        display_name="Demo",
        backend_type="vllm",
        status=ModelStatus.LOADED,
        load_policy=LoadPolicy.ON_DEMAND,
        capabilities=BackendCapabilities(chat=True, streaming=True),
    )

    payload = to_backend_body(
        state,
        {"model": "vllm/demo", "stream": True, "stream_options": {"foo": "bar"}},
    )

    assert payload["stream_options"] == {"foo": "bar", "include_usage": True}


def _ollama_state():
    from ocabra.backends.base import BackendCapabilities
    from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

    return ModelState(
        model_id="ollama/gemma4:26b",
        backend_model_id="gemma4:26b",
        display_name="Gemma 4 26B",
        backend_type="ollama",
        status=ModelStatus.LOADED,
        load_policy=LoadPolicy.ON_DEMAND,
        capabilities=BackendCapabilities(chat=True, streaming=True),
    )


def _vllm_state():
    from ocabra.backends.base import BackendCapabilities
    from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

    return ModelState(
        model_id="vllm/demo",
        backend_model_id="demo",
        display_name="Demo",
        backend_type="vllm",
        status=ModelStatus.LOADED,
        load_policy=LoadPolicy.ON_DEMAND,
        capabilities=BackendCapabilities(chat=True, streaming=True),
    )


def _llama_cpp_state():
    from ocabra.backends.base import BackendCapabilities
    from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

    return ModelState(
        model_id="llama_cpp/gemma4-26b",
        backend_model_id="gemma4-26b",
        display_name="Gemma 4 26B (llama.cpp nativo)",
        backend_type="llama_cpp",
        status=ModelStatus.LOADED,
        load_policy=LoadPolicy.WARM,
        capabilities=BackendCapabilities(chat=True, streaming=True, reasoning=True),
    )


def _tts_state():
    from ocabra.backends.base import BackendCapabilities
    from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

    return ModelState(
        model_id="piper/test-voice",
        backend_model_id="test-voice",
        display_name="Test TTS voice",
        backend_type="piper",
        status=ModelStatus.LOADED,
        load_policy=LoadPolicy.WARM,
        capabilities=BackendCapabilities(tts=True, streaming=True),
    )


def _make_tts_app():
    state = _tts_state()
    app = _make_app(model_state=state)
    app.state.profile_registry = FakeProfileRegistry(
        [
            _make_test_profile(
                profile_id=state.model_id,
                base_model_id=state.model_id,
                category="tts",
            )
        ]
    )
    return app


class TestOpenAITTSStreamingErrors:
    def test_missing_input_is_a_real_400_before_stream_starts(self):
        app = _make_tts_app()
        client = TestClient(app)

        response = client.post(
            "/v1/audio/speech",
            json={"model": "piper/test-voice", "voice": "alloy"},
        )

        assert response.status_code == 400
        assert response.json()["detail"]["error"] == {
            "message": "The 'input' field is required and must be a non-empty string.",
            "type": "invalid_request_error",
            "param": "input",
            "code": "invalid_input",
        }

    def test_worker_error_is_propagated_before_stream_starts(self):
        app = _make_tts_app()
        client = TestClient(app)
        upstream = httpx.Response(
            400,
            json={"detail": "invalid voice"},
            request=httpx.Request("POST", "http://worker/synthesize/stream"),
        )

        with patch.object(httpx.AsyncClient, "send", new=AsyncMock(return_value=upstream)):
            response = client.post(
                "/v1/audio/speech",
                json={
                    "model": "piper/test-voice",
                    "input": "Hello",
                    "voice": "missing",
                    "response_format": "mp3",
                },
            )

        assert response.status_code == 400
        assert "invalid voice" in response.json()["detail"]["error"]["message"]
        assert response.content

    def test_text_alias_produces_audio_and_is_forwarded_as_input(self):
        app = _make_tts_app()
        client = TestClient(app)
        upstream = httpx.Response(
            200,
            content=b"fake-mp3-bytes",
            headers={"content-type": "audio/mpeg"},
            request=httpx.Request("POST", "http://worker/synthesize/stream"),
        )
        send = AsyncMock(return_value=upstream)

        with patch.object(httpx.AsyncClient, "send", new=send):
            response = client.post(
                "/v1/audio/speech",
                json={
                    "model": "piper/test-voice",
                    "text": "Hello through alias",
                    "voice": "alloy",
                    "response_format": "mp3",
                },
            )

        assert response.status_code == 200
        assert response.content == b"fake-mp3-bytes"
        sent_request = send.await_args.args[0]
        assert b'"input":"Hello through alias"' in sent_request.content

    def test_engine_controls_are_forwarded_to_the_worker(self):
        """Chatterbox (exaggeration, cfg_weight, temperature) y Qwen3-TTS
        (max_new_tokens) reciben sus controles; los ausentes no se mandan."""
        app = _make_tts_app()
        client = TestClient(app)
        upstream = httpx.Response(
            200,
            content=b"fake-mp3-bytes",
            headers={"content-type": "audio/mpeg"},
            request=httpx.Request("POST", "http://worker/synthesize/stream"),
        )
        send = AsyncMock(return_value=upstream)

        with patch.object(httpx.AsyncClient, "send", new=send):
            response = client.post(
                "/v1/audio/speech",
                json={
                    "model": "piper/test-voice",
                    "input": "oye cabra",
                    "response_format": "mp3",
                    "exaggeration": 0.7,
                    "max_new_tokens": 60,
                },
            )

        assert response.status_code == 200
        body = json.loads(send.await_args.args[0].content)
        assert body["exaggeration"] == 0.7
        assert body["max_new_tokens"] == 60
        assert "cfg_weight" not in body
        assert "temperature" not in body


class TestOpenAITTSWorkerAndFederationErrors:
    """BUG-14 / BUG-18 (revisión 2026-11-16): errores de /v1/audio/speech."""

    _BODY = {"model": "piper/test-voice", "input": "Hola", "voice": "alloy"}

    def test_worker_unreachable_streaming_is_a_retryable_503(self):
        client = TestClient(_make_tts_app())
        with patch.object(
            httpx.AsyncClient, "send", new=AsyncMock(side_effect=httpx.ConnectError("refused"))
        ):
            response = client.post(
                "/v1/audio/speech", json={**self._BODY, "response_format": "mp3"}
            )

        assert response.status_code == 503
        assert response.json()["detail"]["error"]["code"] == "worker_unavailable"
        assert response.headers["Retry-After"] == "10"

    def test_worker_unreachable_wav_is_a_retryable_503(self):
        client = TestClient(_make_tts_app())
        with patch.object(
            httpx.AsyncClient, "post", new=AsyncMock(side_effect=httpx.ConnectError("refused"))
        ):
            response = client.post(
                "/v1/audio/speech", json={**self._BODY, "response_format": "wav"}
            )

        assert response.status_code == 503
        assert response.json()["detail"]["error"]["code"] == "worker_unavailable"
        assert "Retry-After" in response.headers

    def test_worker_read_timeout_is_a_504(self):
        client = TestClient(_make_tts_app())
        with patch.object(
            httpx.AsyncClient, "send", new=AsyncMock(side_effect=httpx.ReadTimeout("slow"))
        ):
            response = client.post(
                "/v1/audio/speech", json={**self._BODY, "response_format": "mp3"}
            )

        assert response.status_code == 504
        assert response.json()["detail"]["error"]["code"] == "generation_timeout"

    def test_wav_worker_4xx_is_an_invalid_request_error(self):
        client = TestClient(_make_tts_app())
        upstream = httpx.Response(
            400,
            json={"detail": "invalid voice"},
            request=httpx.Request("POST", "http://worker/synthesize"),
        )
        with patch.object(httpx.AsyncClient, "post", new=AsyncMock(return_value=upstream)):
            response = client.post(
                "/v1/audio/speech", json={**self._BODY, "response_format": "wav"}
            )

        assert response.status_code == 400
        error = response.json()["detail"]["error"]
        assert error["type"] == "invalid_request_error"
        assert "invalid voice" in error["message"]

    def test_wav_worker_5xx_stays_a_server_error(self):
        client = TestClient(_make_tts_app())
        upstream = httpx.Response(
            503,
            json={"detail": "Model not loaded"},
            request=httpx.Request("POST", "http://worker/synthesize"),
        )
        with patch.object(httpx.AsyncClient, "post", new=AsyncMock(return_value=upstream)):
            response = client.post(
                "/v1/audio/speech", json={**self._BODY, "response_format": "wav"}
            )

        assert response.status_code == 503
        assert response.json()["detail"]["error"]["type"] == "server_error"

    @pytest.mark.parametrize("speed", ["fast", [1], {"x": 1}, "nan", "inf", "-Infinity"])
    def test_non_numeric_speed_is_a_400_naming_the_param(self, speed):
        client = TestClient(_make_tts_app())
        send = AsyncMock()
        with patch.object(httpx.AsyncClient, "send", new=send):
            response = client.post("/v1/audio/speech", json={**self._BODY, "speed": speed})

        assert response.status_code == 400
        error = response.json()["detail"]["error"]
        assert error["type"] == "invalid_request_error"
        assert error["param"] == "speed"
        send.assert_not_awaited()

    def test_null_speed_takes_the_default(self):
        client = TestClient(_make_tts_app())
        upstream = httpx.Response(
            200,
            content=b"mp3",
            request=httpx.Request("POST", "http://worker/synthesize/stream"),
        )
        send = AsyncMock(return_value=upstream)
        with patch.object(httpx.AsyncClient, "send", new=send):
            response = client.post("/v1/audio/speech", json={**self._BODY, "speed": None})

        assert response.status_code == 200
        assert b'"speed":1.0' in send.await_args.args[0].content

    @staticmethod
    def _federated_app(monkeypatch, peer):
        import ocabra.core.federation as federation_mod

        app = _make_tts_app()
        app.state.openai_tts_compat = SimpleNamespace(
            resolve=lambda model, voice: "piper/test-voice" if model == "tts-1" else None
        )
        fed = MagicMock()
        seen: list[dict] = []

        async def _proxy_stream(*, peer, path, body, headers):
            seen.append(body)
            yield b"remote-audio"

        fed.proxy_stream = _proxy_stream
        app.state.federation_manager = fed
        monkeypatch.setattr(settings, "federation_enabled", True)
        resolve = AsyncMock(return_value=("remote", peer))
        monkeypatch.setattr(federation_mod, "resolve_federated", resolve)
        return app, seen, resolve

    def test_federation_sends_the_peer_the_resolved_model_not_the_alias(self, monkeypatch):
        peer = SimpleNamespace(peer_id="peer-1", name="peer", models=[])
        app, seen, resolve = self._federated_app(monkeypatch, peer)

        response = TestClient(app).post(
            "/v1/audio/speech", json={"model": "tts-1", "input": "Hola", "voice": "alloy"}
        )

        assert response.status_code == 200
        assert response.content == b"remote-audio"
        assert resolve.await_args.args[0] == "piper/test-voice"
        assert seen[0]["model"] == "piper/test-voice"

    def test_federation_remote_without_peer_falls_back_to_local(self, monkeypatch):
        app, seen, _ = self._federated_app(monkeypatch, None)
        upstream = httpx.Response(
            200,
            content=b"local-audio",
            request=httpx.Request("POST", "http://worker/synthesize/stream"),
        )
        with patch.object(httpx.AsyncClient, "send", new=AsyncMock(return_value=upstream)):
            response = TestClient(app).post("/v1/audio/speech", json=self._BODY)

        assert response.status_code == 200
        assert response.content == b"local-audio"
        assert seen == []


def test_to_backend_body_ollama_never_injects_reasoning_knobs() -> None:
    # Ollama's /v1 can't disable reasoning via params (a string `reasoning`
    # 400s upstream); oCabra must not inject any knob and must drop the
    # vLLM-only chat_template_kwargs.
    from ocabra.api.openai._deps import to_backend_body

    payload = to_backend_body(
        _ollama_state(),
        {
            "model": "gemma4:26b",
            "think": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [],
        },
    )

    assert "reasoning" not in payload
    assert "reasoning_effort" not in payload
    assert "chat_template_kwargs" not in payload


def test_to_backend_body_vllm_translates_think_false_to_enable_thinking() -> None:
    from ocabra.api.openai._deps import to_backend_body

    payload = to_backend_body(
        _vllm_state(),
        {"model": "vllm/demo", "think": False, "messages": []},
    )

    assert payload["chat_template_kwargs"] == {"enable_thinking": False}


def test_to_backend_body_vllm_preserves_explicit_chat_template_kwargs() -> None:
    from ocabra.api.openai._deps import to_backend_body

    payload = to_backend_body(
        _vllm_state(),
        {
            "model": "vllm/demo",
            "chat_template_kwargs": {"enable_thinking": False, "custom": 1},
            "messages": [],
        },
    )

    assert payload["chat_template_kwargs"] == {"enable_thinking": False, "custom": 1}


def test_to_backend_body_vllm_leaves_thinking_on_by_default() -> None:
    from ocabra.api.openai._deps import to_backend_body

    payload = to_backend_body(_vllm_state(), {"model": "vllm/demo", "messages": []})

    assert "chat_template_kwargs" not in payload


class TestLlamaCppReasoningControls:
    """gemma4:26b / qwen3.8:27b run on the native llama_cpp backend.
    llama-server accepts 'reasoning_effort' directly as a per-request JSON
    body field (mirroring its own --reasoning-effort CLI flag). oCabra's
    'reasoning_budget' client-facing field translates to the server's own
    'reasoning_budget_tokens' wire key — NOT a 1:1 name mirror of the CLI
    flag; confirmed by reading libllama-server-impl.so's strings after an
    initial implementation that forwarded 'reasoning_budget' verbatim was
    silently ignored (verified live: budget=200 still reasoned for
    thousands of tokens). With the correct key, live verification showed
    budget=200 -> 674 chars of reasoning, finish_reason 'stop'.
    2026-10-29: previously silently dropped entirely, so neither model had
    any way to cap how long a client's request could make it think."""

    def test_reasoning_effort_level_enables_thinking_for_request(self) -> None:
        from ocabra.api.openai._deps import to_backend_body

        payload = to_backend_body(
            _llama_cpp_state(),
            {"model": "gemma4:26b", "reasoning_effort": "low", "messages": []},
        )

        assert payload["reasoning_effort"] == "low"
        # El nivel va tambien dentro de chat_template_kwargs: es el unico sitio
        # desde el que llama-server lo pasa a la plantilla.
        assert payload["chat_template_kwargs"] == {
            "enable_thinking": True,
            "reasoning_effort": "low",
        }
        assert payload["reasoning_format"] == "deepseek"

    def test_reasoning_effort_off_disables_thinking_for_request(self) -> None:
        from ocabra.api.openai._deps import to_backend_body

        payload = to_backend_body(
            _llama_cpp_state(),
            {"model": "gemma4:26b", "reasoning_effort": "off", "messages": []},
        )

        assert payload["reasoning_effort"] == "none"
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}

    def test_reasoning_effort_default_applies_global_default(self) -> None:
        """2026-11-05: 'default' (or omitting the field) now resolves to the
        global defaultReasoningEffort setting ('medium' out of the box)
        instead of leaving the request fully unbounded — see
        _resolve_default_reasoning_effort."""
        from ocabra.api.openai._deps import to_backend_body

        payload = to_backend_body(
            _llama_cpp_state(),
            {"model": "gemma4:26b", "reasoning_effort": "default", "messages": []},
        )

        assert payload["reasoning_effort"] == "medium"
        assert payload["chat_template_kwargs"] == {
            "enable_thinking": True,
            "reasoning_effort": "medium",
        }
        assert payload["reasoning_format"] == "deepseek"

    def test_reasoning_effort_default_uses_per_model_override(self) -> None:
        from ocabra.api.openai._deps import to_backend_body

        state = _llama_cpp_state()
        state.extra_config = {"default_reasoning_effort": "low"}
        payload = to_backend_body(state, {"model": "gemma4:26b", "messages": []})

        assert payload["reasoning_effort"] == "low"

    def test_reasoning_effort_default_off_disables_thinking(self) -> None:
        from ocabra.api.openai._deps import to_backend_body

        state = _llama_cpp_state()
        state.extra_config = {"default_reasoning_effort": "off"}
        payload = to_backend_body(state, {"model": "gemma4:26b", "messages": []})

        assert payload["reasoning_effort"] == "none"
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}

    def test_reasoning_effort_default_not_applied_without_reasoning_capability(self) -> None:
        from ocabra.api.openai._deps import to_backend_body

        state = _llama_cpp_state()
        state.capabilities.reasoning = False
        payload = to_backend_body(state, {"model": "gemma4:26b", "messages": []})

        assert "reasoning_effort" not in payload
        assert "chat_template_kwargs" not in payload

    def test_reasoning_budget_forwarded_as_reasoning_budget_tokens(self) -> None:
        from ocabra.api.openai._deps import to_backend_body

        payload = to_backend_body(
            _llama_cpp_state(),
            {"model": "gemma4:26b", "reasoning_budget": 8192, "messages": []},
        )

        assert payload["reasoning_budget_tokens"] == 8192
        assert "reasoning_budget" not in payload

    def test_reasoning_budget_dropped_for_backends_without_native_support(self) -> None:
        from ocabra.api.openai._deps import to_backend_body

        payload = to_backend_body(
            _ollama_state(),
            {"model": "gemma4:26b", "reasoning_budget": 8192, "messages": []},
        )

        assert "reasoning_budget" not in payload
        assert "reasoning_budget_tokens" not in payload

    def test_reasoning_budget_non_numeric_is_dropped_not_forwarded(self) -> None:
        from ocabra.api.openai._deps import to_backend_body

        payload = to_backend_body(
            _llama_cpp_state(),
            {"model": "gemma4:26b", "reasoning_budget": "not-a-number", "messages": []},
        )

        assert "reasoning_budget" not in payload
        assert "reasoning_budget_tokens" not in payload

    def test_no_reasoning_fields_still_caps_reasoning_effort(self) -> None:
        """Una peticion sin campos de razonamiento sale con nivel por defecto Y
        con tope duro.

        El 2026-11-05 se decidio que ``reasoning_budget_tokens`` fuese opt-in y
        que bastase con enviar el nivel. No basto: el nivel viaja como
        ``reasoning_effort`` y como ``chat_template_kwargs.enable_thinking``,
        que son sugerencias, y la plantilla de gemma4 **no menciona**
        ``reasoning_effort`` (comprobado en la que publica llama-server en
        ``/props``), asi que "low", "medium" y "high" daban resultados
        identicos. El 2026-11-07 una peticion por esta misma ruta genero
        132.263 tokens en 26 minutos hasta morir con un 504. El nivel ahora se
        traduce al unico tope que corta de verdad.
        """
        from ocabra.api.openai._deps import to_backend_body
        from ocabra.config import settings

        payload = to_backend_body(_llama_cpp_state(), {"model": "gemma4:26b", "messages": []})

        assert payload["reasoning_effort"] == "medium"
        # Sin nivel pedido: el tope por defecto, no el de "medium" (2026-11-11).
        assert payload["reasoning_budget_tokens"] == settings.reasoning_budget_default_tokens
        # La extension de oCabra se consume, no se reenvia.
        assert "reasoning_budget" not in payload
        assert "reasoning" not in payload


# ---------------------------------------------------------------------------
# Cold-model capability display (cache + declared fallback)
# ---------------------------------------------------------------------------


def _make_state(backend_type, model_id, *, status=None, capabilities=None, extra_config=None):
    from ocabra.backends.base import BackendCapabilities
    from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

    return ModelState(
        model_id=model_id,
        backend_model_id=model_id.split("/", 1)[-1],
        display_name=model_id,
        backend_type=backend_type,
        status=status or ModelStatus.CONFIGURED,
        load_policy=LoadPolicy.ON_DEMAND,
        capabilities=capabilities or BackendCapabilities(),
        extra_config=extra_config or {},
    )


def test_backend_capabilities_from_dict_roundtrip():
    from ocabra.backends.base import BackendCapabilities

    caps = BackendCapabilities(chat=True, vision=True, context_length=8192)
    restored = BackendCapabilities.from_dict({**caps.to_dict(), "bogus_key": 1})
    assert restored == caps


def test_declared_capabilities_llm_and_variants():
    from ocabra.core.model_manager import declared_capabilities

    chat = declared_capabilities(_make_state("vllm", "vllm/Qwen/Qwen3-8B"))
    assert chat.chat and chat.completion and chat.streaming and not chat.vision

    vl = declared_capabilities(_make_state("ollama", "ollama/qwen3-vl:8b"))
    assert vl.vision and vl.chat

    embed = declared_capabilities(_make_state("ollama", "ollama/qwen3-embedding:8b"))
    assert embed.embeddings and embed.pooling and not embed.chat

    rerank = declared_capabilities(_make_state("vllm", "vllm/BAAI/bge-reranker-v2-m3"))
    assert rerank.rerank and rerank.score and not rerank.chat

    tts = declared_capabilities(_make_state("chatterbox", "chatterbox/ResembleAI/chatterbox"))
    assert tts.tts and not tts.chat

    stt = declared_capabilities(_make_state("whisper", "whisper/large-v3"))
    assert stt.audio_transcription


def test_declared_capabilities_uses_context_length_fallback():
    from ocabra.core.model_manager import declared_capabilities

    state = _make_state(
        "vllm", "vllm/Qwen/Qwen3-8B", extra_config={"vllm": {"max_model_len": 32768}}
    )
    assert declared_capabilities(state).context_length == 32768


def test_declared_capabilities_separates_reasoning_support_from_default() -> None:
    from ocabra.core.model_manager import (
        configured_reasoning_default,
        declared_capabilities,
        resolve_display_capabilities,
    )

    state = _make_state(
        "llama_cpp",
        "llama_cpp/Qwen/Qwen3.8-27B",
        extra_config={"llama_cpp": {"reasoning": "off"}},
    )

    assert declared_capabilities(state).reasoning is True
    capabilities, _source = resolve_display_capabilities(state)
    assert capabilities["reasoning"] is True
    assert configured_reasoning_default(state) == "off"


def test_resolve_display_capabilities_sources():
    from ocabra.backends.base import BackendCapabilities
    from ocabra.core.model_manager import ModelStatus, resolve_display_capabilities

    # Loaded → live (authoritative)
    loaded = _make_state(
        "vllm",
        "vllm/demo",
        status=ModelStatus.LOADED,
        capabilities=BackendCapabilities(chat=True, context_length=4096),
    )
    caps, source = resolve_display_capabilities(loaded)
    assert source == "live" and caps["chat"] is True

    # Cold but retaining last-known caps → cached
    cached = _make_state(
        "vllm",
        "vllm/demo",
        status=ModelStatus.UNLOADED,
        capabilities=BackendCapabilities(chat=True, context_length=4096),
    )
    caps, source = resolve_display_capabilities(cached)
    assert source == "cached" and caps["context_length"] == 4096

    # Cold, never loaded → declared heuristic
    cold = _make_state("vllm", "vllm/Qwen/Qwen3-8B")
    caps, source = resolve_display_capabilities(cold)
    assert source == "declared" and caps["chat"] is True


# ---------------------------------------------------------------------------
# GET /v1/models
# ---------------------------------------------------------------------------


class TestListModels:
    def test_returns_loaded_models(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        caps = BackendCapabilities(chat=True, streaming=True, context_length=8192)
        state = ModelState(
            model_id="llama-3-8b",
            display_name="Llama 3 8B",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.WARM,
            capabilities=caps,
            current_gpu=[1],
            vram_used_mb=8192,
        )
        app = _make_app(model_state=state)
        client = TestClient(app)

        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "list"
        assert len(data["data"]) == 1
        model = data["data"][0]
        assert model["id"] == "llama-3-8b"
        assert model["owned_by"] == "ocabra"
        assert model["ocabra"]["status"] == "loaded"
        assert "max_output_tokens" not in model["ocabra"]["capabilities"]
        assert model["ocabra"]["capabilities"]["recommended_output_tokens"] == 4096
        assert model["ocabra"]["capabilities"]["recommended_input_tokens"] == 4096

    def test_includes_unloaded_models(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="ghost-model",
            display_name="Ghost",
            backend_type="vllm",
            status=ModelStatus.UNLOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(),
        )
        app = _make_app(model_state=state)
        client = TestClient(app)

        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["data"]) == 1
        assert data["data"][0]["id"] == "ghost-model"
        assert data["data"][0]["ocabra"]["status"] == "unloaded"


# ---------------------------------------------------------------------------
# POST /v1/chat/completions
# ---------------------------------------------------------------------------


class TestChatCompletions:
    def test_non_stream_returns_json(self):
        fake_response = {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "choices": [{"message": {"role": "assistant", "content": "Hello!"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        app = _make_app(worker_result=fake_response)
        client = TestClient(app)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        assert resp.status_code == 200
        assert resp.json()["object"] == "chat.completion"

    def test_model_not_found_returns_404(self):
        app = _make_app()
        app.state.model_manager.get_state = AsyncMock(return_value=None)
        client = TestClient(app)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "nonexistent",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        assert resp.status_code == 404
        assert resp.json()["detail"]["error"]["code"] == "model_not_found"

    def test_capability_check_fails_for_embedding_model(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        # Embedding model — no chat capability
        state = ModelState(
            model_id="bert-base",
            display_name="BERT",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(embeddings=True),
        )
        app = _make_app(model_state=state)
        client = TestClient(app)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "bert-base",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["code"] == "model_not_capable"

    def test_on_demand_load_triggered(self):
        """A CONFIGURED model should be loaded on first request."""
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        configured_state = ModelState(
            model_id="lazy-model",
            display_name="Lazy",
            backend_type="vllm",
            status=ModelStatus.CONFIGURED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(chat=True, streaming=True),
        )
        loaded_state = ModelState(
            model_id="lazy-model",
            display_name="Lazy",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(chat=True, streaming=True),
        )
        app = _make_app(
            model_state=configured_state,
            worker_result={"object": "chat.completion", "choices": []},
        )

        current_state = configured_state

        async def _get_state(_model_id):
            return current_state

        async def _load(_model_id):
            nonlocal current_state
            current_state = loaded_state
            return current_state

        app.state.model_manager.get_state = AsyncMock(side_effect=_get_state)
        app.state.model_manager.load = AsyncMock(side_effect=_load)

        client = TestClient(app)
        client.post(
            "/v1/chat/completions",
            json={
                "model": "lazy-model",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        app.state.model_manager.load.assert_called_once_with("lazy-model")

    def test_loaded_request_updates_last_request_timestamp(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="test-model",
            display_name="Test",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(chat=True, streaming=True),
        )
        assert state.last_request_at is None
        app = _make_app(
            model_state=state, worker_result={"object": "chat.completion", "choices": []}
        )
        client = TestClient(app)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        assert resp.status_code == 200
        assert state.last_request_at is not None
        app.state.model_manager.touch_last_request_at.assert_awaited_once()

    def test_alias_backend_model_id_resolves_to_canonical_model(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="ollama/mistral:7b",
            backend_model_id="mistral:7b",
            display_name="Mistral 7B",
            backend_type="ollama",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(chat=True, completion=True, streaming=True),
        )
        app = _make_app(
            model_state=state, worker_result={"object": "chat.completion", "choices": []}
        )
        # Add a profile with a slug-friendly id that maps to the model
        profile = _make_test_profile(
            profile_id="mistral-7b",
            base_model_id="ollama/mistral:7b",
        )
        app.state.profile_registry = FakeProfileRegistry([profile])
        client = TestClient(app)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "mistral-7b",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

        assert resp.status_code == 200
        called = app.state.worker_pool.forward_request.await_args
        assert called.args[0] == "ollama/mistral:7b"


class TestModelLookupAliases:
    def test_get_model_by_backend_model_id_alias(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="ollama/mistral:7b",
            backend_model_id="mistral:7b",
            display_name="Mistral 7B",
            backend_type="ollama",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(chat=True, completion=True, streaming=True),
        )
        app = _make_app(model_state=state)
        # Add a profile with slug-friendly id for retrieval
        profile = _make_test_profile(
            profile_id="mistral-7b",
            base_model_id="ollama/mistral:7b",
        )
        app.state.profile_registry = FakeProfileRegistry([profile])
        client = TestClient(app)

        resp = client.get("/v1/models/mistral-7b")
        assert resp.status_code == 200
        assert resp.json()["id"] == "mistral-7b"

    def test_upstream_400_is_propagated_not_500(self):
        app = _make_app()
        req = httpx.Request("POST", "http://127.0.0.1:18000/v1/chat/completions")
        upstream_payload = {
            "error": {
                "message": "chat template missing",
                "type": "BadRequestError",
                "code": 400,
            }
        }
        resp = httpx.Response(400, request=req, json=upstream_payload)
        app.state.worker_pool.forward_request = AsyncMock(
            side_effect=httpx.HTTPStatusError(
                "Client error '400 Bad Request'",
                request=req,
                response=resp,
            )
        )
        client = TestClient(app)

        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        assert r.status_code == 400
        assert r.json()["detail"]["error"]["message"] == "chat template missing"

    def test_streaming_upstream_400_preserves_error_body(self):
        app = _make_app()
        req = httpx.Request("POST", "http://127.0.0.1:18000/v1/chat/completions")
        resp = httpx.Response(
            400,
            request=req,
            json={
                "error": {
                    "message": "assistant message has an invalid tool_calls sequence",
                    "type": "BadRequestError",
                    "code": 400,
                }
            },
        )
        upstream_error = httpx.HTTPStatusError(
            "Client error '400 Bad Request'",
            request=req,
            response=resp,
        )

        async def _failing_stream(*_args, **_kwargs):
            raise upstream_error
            yield b""  # pragma: no cover

        app.state.worker_pool.forward_stream = _failing_stream
        client = TestClient(app)

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

        assert response.status_code == 200
        assert "assistant message has an invalid tool_calls sequence" in response.text
        assert '"code": "upstream_invalid_request"' in response.text
        assert "data: [DONE]" in response.text


class TestPoolingEndpoints:
    def test_pooling_forwards_request(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="e5-base",
            display_name="E5",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(embeddings=True, pooling=True, score=True),
        )
        app = _make_app(model_state=state, worker_result={"data": [{"object": "pooling"}]})
        client = TestClient(app)

        resp = client.post("/v1/pooling", json={"model": "e5-base", "input": "hola"})

        assert resp.status_code == 200
        app.state.worker_pool.forward_request.assert_called_once_with(
            "e5-base", "/pooling", {"model": "e5-base", "input": "hola"}
        )

    def test_score_requires_capability(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="e5-base",
            display_name="E5",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(embeddings=True, pooling=True, score=False),
        )
        app = _make_app(model_state=state)
        client = TestClient(app)

        resp = client.post("/v1/score", json={"model": "e5-base", "text_1": "a", "text_2": "b"})

        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["code"] == "model_not_capable"

    def test_score_normalizes_legacy_pair_aliases(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="e5-base",
            display_name="E5",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(embeddings=True, pooling=True, score=True),
        )
        app = _make_app(model_state=state, worker_result={"data": [{"score": 0.91}]})
        client = TestClient(app)

        resp = client.post("/v1/score", json={"model": "e5-base", "text_1": "a", "text_2": "b"})

        assert resp.status_code == 200
        app.state.worker_pool.forward_request.assert_called_once_with(
            "e5-base",
            "/score",
            {"model": "e5-base", "queries": "a", "documents": "b", "truncate_prompt_tokens": -1},
        )

    def test_score_accepts_batch_queries_and_documents(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="e5-base",
            display_name="E5",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(embeddings=True, pooling=True, score=True),
        )
        payload = {
            "model": "e5-base",
            "queries": ["q1", "q2"],
            "documents": ["d1", "d2"],
        }
        app = _make_app(model_state=state, worker_result={"data": [{"score": 0.9}, {"score": 0.8}]})
        client = TestClient(app)

        resp = client.post("/v1/score", json=payload)

        assert resp.status_code == 200
        app.state.worker_pool.forward_request.assert_called_once_with(
            "e5-base", "/score", {**payload, "truncate_prompt_tokens": -1}
        )

    def test_score_rejects_mismatched_batch_lengths(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="e5-base",
            display_name="E5",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(embeddings=True, pooling=True, score=True),
        )
        app = _make_app(model_state=state)
        client = TestClient(app)

        resp = client.post(
            "/v1/score",
            json={"model": "e5-base", "queries": ["q1", "q2"], "documents": ["d1"]},
        )

        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["code"] == "mismatched_batch_length"

    def test_score_rejects_mixed_scalar_and_batch_shapes(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="e5-base",
            display_name="E5",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(embeddings=True, pooling=True, score=True),
        )
        app = _make_app(model_state=state)
        client = TestClient(app)

        resp = client.post(
            "/v1/score",
            json={"model": "e5-base", "queries": "q1", "documents": ["d1"]},
        )

        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["code"] == "invalid_score_shape"

    def test_rerank_forwards_request(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="bge-reranker",
            display_name="BGE Reranker",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(pooling=True, rerank=True, score=True),
        )
        payload = {
            "model": "bge-reranker",
            "query": "best retrieval model",
            "documents": ["alpha", "beta"],
        }
        app = _make_app(
            model_state=state, worker_result={"results": [{"index": 0, "relevance_score": 0.9}]}
        )
        client = TestClient(app)

        resp = client.post("/v1/rerank", json=payload)

        assert resp.status_code == 200
        app.state.worker_pool.forward_request.assert_called_once_with(
            "bge-reranker", "/rerank", {**payload, "truncate_prompt_tokens": -1}
        )

    def test_rerank_uses_profile_id_advertised_by_warm_peer(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.config import settings
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        canonical_id = "vllm/BAAI/bge-reranker-v2-m3"
        state = ModelState(
            model_id=canonical_id,
            display_name="BGE Reranker",
            backend_type="vllm",
            status=ModelStatus.UNLOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(pooling=True, rerank=True, score=True),
        )
        app = _make_app(model_state=state)
        app.state.profile_registry = FakeProfileRegistry(
            [_make_test_profile("bge-reranker", canonical_id)]
        )
        peer = SimpleNamespace(
            peer_id="peer-1",
            name="mapache",
            models=[
                {
                    "model_id": canonical_id,
                    "status": "loaded",
                    "profiles": ["bge-reranker"],
                }
            ],
        )
        federation_manager = MagicMock()
        federation_manager.proxy_request = AsyncMock(
            return_value=httpx.Response(
                200,
                json={"results": [{"index": 0, "relevance_score": 0.9}]},
                headers={"content-type": "application/json"},
            )
        )
        app.state.federation_manager = federation_manager
        client = TestClient(app)

        with (
            patch.object(settings, "federation_enabled", True),
            patch(
                "ocabra.core.federation.resolve_federated",
                new=AsyncMock(return_value=("remote", peer)),
            ),
        ):
            resp = client.post(
                "/v1/rerank",
                json={
                    "model": "bge-reranker",
                    "query": "best retrieval model",
                    "documents": ["alpha", "beta"],
                },
            )

        assert resp.status_code == 200
        forwarded = federation_manager.proxy_request.await_args.kwargs
        assert forwarded["path"] == "/v1/rerank"
        assert forwarded["body"]["model"] == "bge-reranker"
        app.state.worker_pool.forward_request.assert_not_called()

    def test_rerank_normalizes_document_objects(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="bge-reranker",
            display_name="BGE Reranker",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(pooling=True, rerank=True, score=True),
        )
        app = _make_app(model_state=state, worker_result={"results": []})
        client = TestClient(app)

        resp = client.post(
            "/v1/rerank",
            json={
                "model": "bge-reranker",
                "query": "best retrieval model",
                "documents": [{"text": "alpha"}, {"text": "beta"}],
                "top_n": 1,
            },
        )

        assert resp.status_code == 200
        app.state.worker_pool.forward_request.assert_called_once_with(
            "bge-reranker",
            "/rerank",
            {
                "model": "bge-reranker",
                "query": "best retrieval model",
                "documents": ["alpha", "beta"],
                "top_n": 1,
                "truncate_prompt_tokens": -1,
            },
        )

    def test_rerank_rejects_invalid_top_n(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="bge-reranker",
            display_name="BGE Reranker",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(pooling=True, rerank=True, score=True),
        )
        app = _make_app(model_state=state)
        client = TestClient(app)

        resp = client.post(
            "/v1/rerank",
            json={
                "model": "bge-reranker",
                "query": "best retrieval model",
                "documents": ["alpha", "beta"],
                "top_n": 3,
            },
        )

        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["code"] == "invalid_top_n"

    def test_classify_requires_capability(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="classifier",
            display_name="Classifier",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(pooling=True, classification=False),
        )
        app = _make_app(model_state=state)
        client = TestClient(app)

        resp = client.post("/v1/classify", json={"model": "classifier", "input": "hola"})

        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["code"] == "model_not_capable"

    def test_classify_forwards_request(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="classifier",
            display_name="Classifier",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(pooling=True, classification=True),
        )
        payload = {"model": "classifier", "input": ["positivo", "negativo"]}
        app = _make_app(model_state=state, worker_result={"data": [{"label": "positive"}]})
        client = TestClient(app)

        resp = client.post("/v1/classify", json=payload)

        assert resp.status_code == 200
        app.state.worker_pool.forward_request.assert_called_once_with(
            "classifier", "/classify", payload
        )

    def test_classify_accepts_string_input(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="classifier",
            display_name="Classifier",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(pooling=True, classification=True),
        )
        payload = {"model": "classifier", "input": "positivo"}
        app = _make_app(model_state=state, worker_result={"data": [{"label": "positive"}]})
        client = TestClient(app)

        resp = client.post("/v1/classify", json=payload)

        assert resp.status_code == 200
        app.state.worker_pool.forward_request.assert_called_once_with(
            "classifier", "/classify", payload
        )

    def test_classify_rejects_empty_input_list(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="classifier",
            display_name="Classifier",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(pooling=True, classification=True),
        )
        app = _make_app(model_state=state)
        client = TestClient(app)

        resp = client.post("/v1/classify", json={"model": "classifier", "input": []})

        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["code"] == "invalid_input"

    def test_on_demand_load_insufficient_vram_returns_409(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus
        from ocabra.core.scheduler import InsufficientVRAMError

        configured_state = ModelState(
            model_id="lazy-model",
            display_name="Lazy",
            backend_type="vllm",
            status=ModelStatus.CONFIGURED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(chat=True, streaming=True),
        )
        # Use the pooling endpoint since it also calls resolve_profile
        app = _make_app(model_state=configured_state)
        app.state.model_manager.get_state = AsyncMock(return_value=configured_state)
        app.state.model_manager.load = AsyncMock(
            side_effect=InsufficientVRAMError("GPU 0 has low free memory")
        )
        client = TestClient(app)

        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "lazy-model",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        assert r.status_code == 409
        assert r.json()["detail"]["error"]["code"] == "insufficient_vram"

    def test_streaming_load_failure_returns_sse_error(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus
        from ocabra.core.scheduler import InsufficientVRAMError

        configured_state = ModelState(
            model_id="lazy-model",
            display_name="Lazy",
            backend_type="vllm",
            status=ModelStatus.CONFIGURED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(chat=True, streaming=True),
        )
        app = _make_app(model_state=configured_state)
        app.state.model_manager.get_state = AsyncMock(return_value=configured_state)
        app.state.model_manager.get_expected_load_seconds = AsyncMock(return_value=None)
        app.state.model_manager.load = AsyncMock(
            side_effect=InsufficientVRAMError("GPU 1 has low free memory")
        )
        client = TestClient(app)

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "lazy-model",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

        assert response.status_code == 200
        assert '"code": "insufficient_vram"' in response.text
        assert "data: [DONE]" in response.text

    def test_on_demand_load_generic_failure_returns_503(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        configured_state = ModelState(
            model_id="lazy-model",
            display_name="Lazy",
            backend_type="vllm",
            status=ModelStatus.CONFIGURED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(chat=True, streaming=True),
        )
        app = _make_app(model_state=configured_state)
        app.state.model_manager.get_state = AsyncMock(return_value=configured_state)
        app.state.model_manager.load = AsyncMock(side_effect=RuntimeError("boom"))
        client = TestClient(app)

        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "lazy-model",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        assert r.status_code == 503
        assert r.json()["detail"]["error"]["code"] == "model_load_failed"
        # 2026-10-27: a generic load failure is a transient condition (worker
        # crash, I/O hiccup) — clients should be told to retry rather than
        # treat it as a hard stop.
        assert r.headers.get("retry-after") == "10"

    def test_model_stuck_in_error_status_returns_503_without_retry_hint(self):
        """A model whose last load attempt left it in ModelStatus.ERROR needs
        a human to look at it — unlike the transient statuses above, don't
        tell the client to retry on a timer (2026-10-27)."""
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        error_state = ModelState(
            model_id="broken-model",
            display_name="Broken",
            backend_type="vllm",
            status=ModelStatus.ERROR,
            load_policy=LoadPolicy.ON_DEMAND,
            error_message="repeated crash on load",
            capabilities=BackendCapabilities(chat=True, streaming=True),
        )
        app = _make_app(model_state=error_state)
        app.state.model_manager.get_state = AsyncMock(return_value=error_state)
        client = TestClient(app)

        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "broken-model",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        assert r.status_code == 503
        assert r.json()["detail"]["error"]["code"] == "model_unavailable"
        assert "retry-after" not in r.headers


# ---------------------------------------------------------------------------
# POST /v1/embeddings
# ---------------------------------------------------------------------------


class TestEmbeddings:
    def test_embeddings_success(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="bert-base",
            display_name="BERT",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(embeddings=True),
        )
        fake_response = {
            "object": "list",
            "data": [{"object": "embedding", "embedding": [0.1, 0.2, 0.3], "index": 0}],
            "usage": {"prompt_tokens": 5, "total_tokens": 5},
        }
        app = _make_app(model_state=state, worker_result=fake_response)
        client = TestClient(app)

        resp = client.post(
            "/v1/embeddings",
            json={
                "model": "bert-base",
                "input": "Hello world",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["object"] == "list"

    def test_embeddings_marks_worker_time_as_prefill(self):
        # Con ese tiempo el middleware de stats guarda los tokens/s del
        # embedding (2026-11-12: antes no se guardaba ninguna velocidad).
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus
        from ocabra.core.request_telemetry import RequestRuntimeTelemetry

        state = ModelState(
            model_id="bert-base",
            display_name="BERT",
            backend_type="vllm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(embeddings=True),
        )
        fake_response = {
            "object": "list",
            "data": [{"object": "embedding", "embedding": [0.1], "index": 0}],
            "usage": {"prompt_tokens": 5, "total_tokens": 5},
        }
        app = _make_app(model_state=state, worker_result=fake_response)
        seen: list[RequestRuntimeTelemetry] = []

        @app.middleware("http")
        async def _telemetry(request, call_next):
            telemetry = RequestRuntimeTelemetry(started_monotonic=0.0)
            request.state.runtime_telemetry = telemetry
            seen.append(telemetry)
            return await call_next(request)

        resp = TestClient(app).post(
            "/v1/embeddings", json={"model": "bert-base", "input": "Hello world"}
        )
        assert resp.status_code == 200
        assert seen and seen[0].prefill_ms is not None and seen[0].prefill_ms >= 0

    def test_embeddings_proxy_uses_canonical_model_id_for_local_alias(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.config import settings
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        canonical_id = "ollama/qwen3-embedding:0.6b"
        state = ModelState(
            model_id=canonical_id,
            display_name="Qwen3 Embedding",
            backend_type="ollama",
            status=ModelStatus.UNLOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(embeddings=True),
        )
        app = _make_app(model_state=state)
        app.state.profile_registry = FakeProfileRegistry(
            [_make_test_profile("qwen3-embedding:0.6b", canonical_id)]
        )
        peer = SimpleNamespace(peer_id="peer-1", name="mapache")
        federation_manager = MagicMock()
        federation_manager.proxy_request = AsyncMock(
            return_value=httpx.Response(
                200,
                json={"object": "list", "data": []},
                headers={"content-type": "application/json"},
            )
        )
        app.state.federation_manager = federation_manager
        client = TestClient(app)

        with (
            patch.object(settings, "federation_enabled", True),
            patch(
                "ocabra.core.federation.resolve_federated",
                new=AsyncMock(return_value=("remote", peer)),
            ),
        ):
            resp = client.post(
                "/v1/embeddings",
                json={"model": "qwen3-embedding:0.6b", "input": "Hello"},
            )

        assert resp.status_code == 200
        forwarded = federation_manager.proxy_request.await_args.kwargs
        assert forwarded["path"] == "/v1/embeddings"
        assert forwarded["body"] == {"model": canonical_id, "input": "Hello"}
        app.state.worker_pool.forward_request.assert_not_called()

    def test_chat_model_cannot_embed(self):
        app = _make_app()  # default state has chat=True, embeddings=False
        client = TestClient(app)

        resp = client.post(
            "/v1/embeddings",
            json={
                "model": "test-model",
                "input": "Hello",
            },
        )
        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["code"] == "model_not_capable"


# ---------------------------------------------------------------------------
# POST /v1/images/generations
# ---------------------------------------------------------------------------


class TestImageGenerations:
    def test_size_parsing(self):
        from ocabra.api.openai.images import _parse_size

        assert _parse_size("1024x1024") == (1024, 1024)
        assert _parse_size("1792x1024") == (1792, 1024)
        assert _parse_size("1024x1792") == (1024, 1792)
        assert _parse_size("256x256") == (256, 256)
        assert _parse_size("unknown") == (1024, 1024)

    def test_image_generation_requires_capability(self):
        app = _make_app()  # default has image_generation=False
        client = TestClient(app)

        resp = client.post(
            "/v1/images/generations",
            json={
                "model": "test-model",
                "prompt": "a cat",
            },
        )
        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["code"] == "model_not_capable"

    def _diffusers_app(self, tmp_path):
        """An app whose mocked worker returns a 1×1 transparent PNG."""
        from ocabra.backends.base import BackendCapabilities
        from ocabra.config import settings
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        # 1×1 transparent PNG
        png_b64 = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR4nGNg"
            "YAAAAAMAASsJTYQAAAAASUVORK5CYII="
        )
        state = ModelState(
            model_id="sdxl",
            display_name="SDXL",
            backend_type="diffusers",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(image_generation=True),
        )
        app = _make_app(
            model_state=state,
            worker_result={"images": [{"b64_json": png_b64}]},
        )
        settings.image_outputs_dir = str(tmp_path)
        settings.public_url = "https://api.test.local"
        return app, png_b64

    def test_image_generation_default_returns_b64(self, tmp_path):
        app, png_b64 = self._diffusers_app(tmp_path)
        client = TestClient(app)
        resp = client.post(
            "/v1/images/generations",
            json={
                "model": "sdxl",
                "prompt": "a cat",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"][0]["b64_json"] == png_b64
        # Nothing written to disk in b64 mode
        assert list(tmp_path.iterdir()) == []

    def test_image_generation_url_persists_and_serves(self, tmp_path):
        app, _ = self._diffusers_app(tmp_path)
        client = TestClient(app)
        resp = client.post(
            "/v1/images/generations",
            json={
                "model": "sdxl",
                "prompt": "a cat",
                "response_format": "url",
            },
        )
        assert resp.status_code == 200
        url = resp.json()["data"][0]["url"]
        assert url.startswith("https://api.test.local/v1/images/files/")
        name = url.rsplit("/", 1)[-1]
        assert (tmp_path / name).is_file()

        # The serving route returns the PNG bytes.
        served = client.get(f"/v1/images/files/{name}")
        assert served.status_code == 200
        assert served.headers["content-type"] == "image/png"
        assert served.content == (tmp_path / name).read_bytes()

    def test_image_generation_rejects_invalid_response_format(self, tmp_path):
        app, _ = self._diffusers_app(tmp_path)
        client = TestClient(app)
        resp = client.post(
            "/v1/images/generations",
            json={
                "model": "sdxl",
                "prompt": "a cat",
                "response_format": "html",
            },
        )
        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["param"] == "response_format"

    def test_image_files_route_blocks_path_traversal(self, tmp_path):
        app, _ = self._diffusers_app(tmp_path)
        client = TestClient(app)
        # Any name that isn't a bare <uuid>.png must 404 without touching disk.
        for bad in ("../etc/passwd", "foo.png", "a/b.png", "evil.txt"):
            resp = client.get(f"/v1/images/files/{bad}")
            assert resp.status_code == 404, bad

    def test_image_files_route_404_when_expired(self, tmp_path):
        app, _ = self._diffusers_app(tmp_path)
        client = TestClient(app)
        # Well-formed name but file isn't there → 404 (mimics post-TTL state).
        import uuid as _uuid

        resp = client.get(f"/v1/images/files/{_uuid.uuid4()}.png")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# POST /v1/images/edits
# ---------------------------------------------------------------------------


class TestImageEdits:
    _PNG_B64 = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR4nGNg"
        "YAAAAAMAASsJTYQAAAAASUVORK5CYII="
    )

    def _png_bytes(self) -> bytes:
        import base64

        return base64.b64decode(self._PNG_B64)

    def _diffusers_app(self, tmp_path):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.config import settings
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="sdxl",
            display_name="SDXL",
            backend_type="diffusers",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(
                image_generation=True,
                image_editing=True,
            ),
        )
        app = _make_app(
            model_state=state,
            worker_result={"images": [{"b64_json": self._PNG_B64}]},
        )
        settings.image_outputs_dir = str(tmp_path)
        settings.public_url = "https://api.test.local"
        return app

    def test_edit_requires_capability(self):
        app = _make_app()  # default capabilities → image_generation=False
        client = TestClient(app)
        resp = client.post(
            "/v1/images/edits",
            data={"model": "test-model", "prompt": "make it red"},
            files={"image": ("in.png", self._png_bytes(), "image/png")},
        )
        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["code"] == "model_not_capable"

    def test_edit_requires_prompt(self, tmp_path):
        app = self._diffusers_app(tmp_path)
        client = TestClient(app)
        resp = client.post(
            "/v1/images/edits",
            data={"model": "sdxl"},
            files={"image": ("in.png", self._png_bytes(), "image/png")},
        )
        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["param"] == "prompt"

    def test_edit_b64_roundtrip_forwards_image_to_worker(self, tmp_path):
        import base64

        app = self._diffusers_app(tmp_path)
        client = TestClient(app)

        resp = client.post(
            "/v1/images/edits",
            data={"model": "sdxl", "prompt": "make it red"},
            files={"image": ("in.png", self._png_bytes(), "image/png")},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["data"][0]["b64_json"] == self._PNG_B64

        # Worker received the image as base64 on /edit, no mask field.
        forward = app.state.worker_pool.forward_request
        forward.assert_awaited_once()
        args, _ = forward.await_args
        worker_key, path, worker_body = args
        assert path == "/edit"
        assert "mask_b64" not in worker_body
        assert base64.b64decode(worker_body["image_b64"]) == self._png_bytes()
        assert worker_body["prompt"] == "make it red"

    def test_edit_forwards_mask_when_provided(self, tmp_path):
        import base64

        app = self._diffusers_app(tmp_path)
        client = TestClient(app)
        png = self._png_bytes()

        resp = client.post(
            "/v1/images/edits",
            data={"model": "sdxl", "prompt": "erase the cat"},
            files={
                "image": ("in.png", png, "image/png"),
                "mask": ("mask.png", png, "image/png"),
            },
        )
        assert resp.status_code == 200, resp.text
        worker_body = app.state.worker_pool.forward_request.await_args.args[2]
        assert base64.b64decode(worker_body["mask_b64"]) == png

    def test_edit_url_response_persists_file(self, tmp_path):
        app = self._diffusers_app(tmp_path)
        client = TestClient(app)
        resp = client.post(
            "/v1/images/edits",
            data={
                "model": "sdxl",
                "prompt": "make it red",
                "response_format": "url",
            },
            files={"image": ("in.png", self._png_bytes(), "image/png")},
        )
        assert resp.status_code == 200, resp.text
        url = resp.json()["data"][0]["url"]
        assert url.startswith("https://api.test.local/v1/images/files/")
        name = url.rsplit("/", 1)[-1]
        assert (tmp_path / name).is_file()

    def test_edit_rejects_invalid_response_format(self, tmp_path):
        app = self._diffusers_app(tmp_path)
        client = TestClient(app)
        resp = client.post(
            "/v1/images/edits",
            data={
                "model": "sdxl",
                "prompt": "p",
                "response_format": "html",
            },
            files={"image": ("in.png", self._png_bytes(), "image/png")},
        )
        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["param"] == "response_format"

    def test_edit_returns_mask_unsupported_when_worker_rejects_mask(self, tmp_path):
        """Worker returns HTTP 400 → API surfaces ``mask_unsupported``.

        Mirrors what happens with distilled FLUX.2 Klein / Z-Image-Turbo where
        diffusers has no inpainting auto-mapping for the loaded pipeline.
        """
        app = self._diffusers_app(tmp_path)
        client = TestClient(app)

        async def _raise_400(*args, **kwargs):
            req = httpx.Request("POST", "http://worker/edit")
            resp = httpx.Response(
                400,
                text="Inpainting (mask edit) is not supported for pipeline 'ZImagePipeline'",
                request=req,
            )
            raise httpx.HTTPStatusError("400", request=req, response=resp)

        app.state.worker_pool.forward_request = AsyncMock(side_effect=_raise_400)

        resp = client.post(
            "/v1/images/edits",
            data={"model": "sdxl", "prompt": "edit"},
            files={
                "image": ("in.png", self._png_bytes(), "image/png"),
                "mask": ("mask.png", self._png_bytes(), "image/png"),
            },
        )
        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["code"] == "mask_unsupported"

    def test_edit_proxies_to_federation_peer_when_remote(self, tmp_path):
        """When the federation manager flags the model as remote, ``proxy_multipart``
        is called with image + mask and the peer's body is returned verbatim."""
        import httpx as _httpx

        from ocabra.config import settings as _settings

        app = self._diffusers_app(tmp_path)
        client = TestClient(app)

        peer_body = b'{"created": 1, "data": [{"b64_json": "ZZZ"}]}'
        peer_response = _httpx.Response(
            200,
            content=peer_body,
            headers={"content-type": "application/json"},
        )

        fm = MagicMock()
        peer = SimpleNamespace(peer_id="p1", name="peer-1", url="http://peer")

        async def _resolve(*a, **kw):
            return ("remote", peer)

        fm.proxy_multipart = AsyncMock(return_value=peer_response)
        app.state.federation_manager = fm

        original_enabled = _settings.federation_enabled
        _settings.federation_enabled = True
        try:
            with patch(
                "ocabra.core.federation.resolve_federated", new=AsyncMock(side_effect=_resolve)
            ):
                resp = client.post(
                    "/v1/images/edits",
                    data={"model": "sdxl", "prompt": "edit"},
                    files={
                        "image": ("in.png", self._png_bytes(), "image/png"),
                        "mask": ("mask.png", self._png_bytes(), "image/png"),
                    },
                )
        finally:
            _settings.federation_enabled = original_enabled

        assert resp.status_code == 200, resp.text
        assert resp.content == peer_body
        fm.proxy_multipart.assert_awaited_once()
        call_kwargs = fm.proxy_multipart.await_args.kwargs
        assert call_kwargs["path"] == "/v1/images/edits"
        assert set(call_kwargs["files"]) == {"image", "mask"}
        # Local worker should never have been called.
        app.state.worker_pool.forward_request.assert_not_called()

    def test_edit_returns_edit_unsupported_when_worker_rejects_img2img(self, tmp_path):
        """Same path without a mask → ``edit_unsupported`` instead."""
        app = self._diffusers_app(tmp_path)
        client = TestClient(app)

        async def _raise_400(*args, **kwargs):
            req = httpx.Request("POST", "http://worker/edit")
            resp = httpx.Response(
                400,
                text="Image-to-image editing is not supported for pipeline 'Flux2KleinPipeline'",
                request=req,
            )
            raise httpx.HTTPStatusError("400", request=req, response=resp)

        app.state.worker_pool.forward_request = AsyncMock(side_effect=_raise_400)

        resp = client.post(
            "/v1/images/edits",
            data={"model": "sdxl", "prompt": "edit"},
            files={"image": ("in.png", self._png_bytes(), "image/png")},
        )
        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["code"] == "edit_unsupported"


class TestBackendAgnosticRouting:
    def test_chat_routes_for_sglang_backend(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="sglang/HuggingFaceTB/SmolLM2-135M-Instruct",
            backend_model_id="HuggingFaceTB/SmolLM2-135M-Instruct",
            display_name="SmolLM2",
            backend_type="sglang",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(chat=True, completion=True, streaming=True),
        )
        app = _make_app(
            model_state=state, worker_result={"object": "chat.completion", "choices": []}
        )
        client = TestClient(app)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "sglang/HuggingFaceTB/SmolLM2-135M-Instruct",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

        assert resp.status_code == 200
        app.state.worker_pool.forward_request.assert_called_once_with(
            "sglang/HuggingFaceTB/SmolLM2-135M-Instruct",
            "/v1/chat/completions",
            {
                "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
                "messages": [{"role": "user", "content": "Hi"}],
                # El tope de salida se inyecta cuando el cliente no pone
                # ninguno: sin perfil que lo declare entra el respaldo global
                # (settings.default_max_output_tokens). Antes esta peticion
                # salia sin limite de generacion.
                "max_tokens": settings.default_max_output_tokens,
            },
            user_key="anonymous",
            slots=1,
            is_batch=False,
        )

    def test_completions_routes_for_llama_cpp_backend(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="llama_cpp/Qwen/Qwen2.5-0.5B-Instruct-GGUF::qwen2.5-0.5b-instruct-q4_k_m",
            backend_model_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF::qwen2.5-0.5b-instruct-q4_k_m",
            display_name="Qwen2.5 GGUF",
            backend_type="llama_cpp",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(chat=True, completion=True, streaming=True),
        )
        app = _make_app(
            model_state=state, worker_result={"object": "text_completion", "choices": []}
        )
        client = TestClient(app)

        resp = client.post(
            "/v1/completions",
            json={
                "model": state.model_id,
                "prompt": "Hello",
            },
        )

        assert resp.status_code == 200
        app.state.worker_pool.forward_request.assert_called_once_with(
            state.model_id,
            "/v1/completions",
            {
                "model": state.backend_model_id,
                "prompt": "Hello",
                # Igual que en chat: el tope de salida se inyecta cuando el
                # cliente no pone ninguno (respaldo global).
                "max_tokens": settings.default_max_output_tokens,
            },
            user_key="anonymous",
            slots=1,
            is_batch=False,
        )

    def test_completions_forwards_weighted_kv_admission_to_worker_pool(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="llama_cpp/demo",
            backend_model_id="demo",
            display_name="Demo",
            backend_type="llama_cpp",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(completion=True, streaming=True),
        )
        app = _make_app(
            model_state=state,
            worker_result={"object": "text_completion", "choices": []},
        )
        client = TestClient(app)

        # REF-01 fase C: el camino no-streaming de /v1/completions pasa por el
        # motor (``run_request``), que lee ``fairness_kv_budget`` de
        # ``core.inference.admission`` (no del alias re-exportado en
        # ``completions``). Se parchea ahí, donde el motor lo resuelve.
        with patch(
            "ocabra.core.inference.admission.fairness_kv_budget",
            return_value=(96_000, 12_000),
        ):
            resp = client.post(
                "/v1/completions",
                json={"model": state.model_id, "prompt": "Hello"},
            )

        assert resp.status_code == 200
        assert app.state.worker_pool.forward_request.call_args.kwargs == {
            "user_key": "anonymous",
            "slots": 1,
            "is_batch": False,
            "kv_capacity_tokens": 96_000,
            "kv_tokens": 12_000,
        }

    def test_embeddings_routes_for_tensorrt_backend(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="tensorrt_llm/BAAI/bge-small-en-v1.5",
            backend_model_id="BAAI/bge-small-en-v1.5",
            display_name="BGE Small",
            backend_type="tensorrt_llm",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(embeddings=True, completion=False, streaming=False),
        )
        app = _make_app(model_state=state, worker_result={"object": "list", "data": []})
        client = TestClient(app)

        resp = client.post(
            "/v1/embeddings",
            json={
                "model": state.model_id,
                "input": "hola",
            },
        )

        assert resp.status_code == 200
        app.state.worker_pool.forward_request.assert_called_once_with(
            state.model_id,
            "/v1/embeddings",
            {
                "model": state.backend_model_id,
                "input": "hola",
            },
        )


class TestFairnessGateWiring:
    """/v1/chat/completions and /v1/completions must pass user_key/slots
    through to the worker pool so the fair-share admission gate
    (core/fair_slot_gate.py) can round-robin between users — same wiring
    as /api/chat and /api/generate, see gpu-bench README 2026-10-28."""

    def test_chat_completions_forwards_fairness_user_key_and_slots(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="llama_cpp/qwen3.8-27b",
            backend_model_id="qwen3.8-27b",
            display_name="Qwen3.8 27b",
            backend_type="llama_cpp",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(chat=True, streaming=True),
            extra_config={"_runtime": {"parallelism": 3}},
        )
        app = _make_app(
            model_state=state, worker_result={"object": "chat.completion", "choices": []}
        )
        client = TestClient(app)

        resp = client.post(
            "/v1/chat/completions",
            json={"model": state.model_id, "messages": [{"role": "user", "content": "Hi"}]},
        )

        assert resp.status_code == 200
        assert app.state.worker_pool.forward_request.await_args.kwargs["user_key"] == "anonymous"
        assert app.state.worker_pool.forward_request.await_args.kwargs["slots"] == 3

    def test_chat_non_streaming_response_is_byte_identical(self):
        """REF-01 fase B: el camino no-streaming pasa por el motor pero la
        respuesta JSON es exactamente la del worker (migración invisible)."""
        worker_result = {
            "id": "chatcmpl-abc",
            "object": "chat.completion",
            "choices": [{"message": {"role": "assistant", "content": "Hola!"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        app = _make_app(worker_result=worker_result)
        client = TestClient(app)

        resp = client.post(
            "/v1/chat/completions",
            json={"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]},
        )

        assert resp.status_code == 200
        assert resp.json() == worker_result
        # El despacho fue al endpoint de chat, con el cuerpo traducido al backend.
        call = app.state.worker_pool.forward_request.await_args
        assert call.args[1] == "/v1/chat/completions"

    def test_chat_non_streaming_detects_batch_origin(self):
        """REF-01 fase B: una petición del procesador de batches sigue entrando
        con la clase batch (is_batch=True llega a forward_request)."""
        from ocabra.api._deps_auth import INTERNAL_TOKEN

        app = _make_app(worker_result={"object": "chat.completion", "choices": []})
        client = TestClient(app)

        resp = client.post(
            "/v1/chat/completions",
            json={"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]},
            headers={
                "X-Ocabra-Internal-Token": INTERNAL_TOKEN,
                "X-Internal-Request-Origin": "batch",
            },
        )

        assert resp.status_code == 200
        assert app.state.worker_pool.forward_request.await_args.kwargs["is_batch"] is True

    def test_completions_forwards_fairness_user_key_and_slots(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        state = ModelState(
            model_id="llama_cpp/qwen3.8-27b",
            backend_model_id="qwen3.8-27b",
            display_name="Qwen3.8 27b",
            backend_type="llama_cpp",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(completion=True, streaming=True),
            extra_config={"_runtime": {"parallelism": 2}},
        )
        app = _make_app(
            model_state=state, worker_result={"object": "text_completion", "choices": []}
        )
        client = TestClient(app)

        resp = client.post(
            "/v1/completions",
            json={"model": state.model_id, "prompt": "Hello"},
        )

        assert resp.status_code == 200
        assert app.state.worker_pool.forward_request.await_args.kwargs["user_key"] == "anonymous"
        assert app.state.worker_pool.forward_request.await_args.kwargs["slots"] == 2

    def test_stream_chat_with_load_acquires_fairness_slot_only_after_load(self):
        """The cold-load SSE path must not pass user_key to the load step
        itself (there's no gate call during loading — see the docstring on
        _stream_chat_with_load) but must pass it to the forward_stream call
        once the model is actually loaded and generation starts."""
        import asyncio

        from ocabra.api.openai.chat import _stream_chat_with_load
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        loaded_state = ModelState(
            model_id="llama_cpp/qwen3.8-27b",
            backend_model_id="qwen3.8-27b",
            display_name="Qwen3.8 27b",
            backend_type="llama_cpp",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(chat=True, streaming=True),
            extra_config={"_runtime": {"parallelism": 4}},
        )

        model_manager = MagicMock()
        model_manager.get_state = AsyncMock(return_value=None)
        model_manager.get_expected_load_seconds = AsyncMock(return_value=None)

        worker_pool = MagicMock()
        worker_pool.forward_stream = MagicMock(return_value=_async_gen([b"data: [DONE]\n\n"]))

        profile = _make_test_profile(
            profile_id="qwen3.8-27b", base_model_id="llama_cpp/qwen3.8-27b"
        )

        async def _fake_ensure_worker_loaded(*args, **kwargs):
            return loaded_state

        with patch(
            "ocabra.api.openai.chat.ensure_worker_loaded",
            side_effect=_fake_ensure_worker_loaded,
        ):

            async def _drain():
                chunks = []
                async for chunk in _stream_chat_with_load(
                    model_manager=model_manager,
                    worker_pool=worker_pool,
                    profile=profile,
                    worker_key=loaded_state.model_id,
                    load_overrides=None,
                    preferred_gpu=None,
                    load_policy=None,
                    required_tokens=None,
                    kv_reservation_tokens=None,
                    body={"messages": [{"role": "user", "content": "Hi"}]},
                    content_kinds=set(),
                    user_key="luis",
                ):
                    chunks.append(chunk)
                return chunks

            asyncio.run(_drain())

        worker_pool.forward_stream.assert_called_once()
        kwargs = worker_pool.forward_stream.call_args.kwargs
        assert kwargs["user_key"] == "luis"
        assert kwargs["slots"] == 4


class TestModelErrorRecovery:
    def test_error_state_triggers_reload_attempt(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        error_state = ModelState(
            model_id="whisper/openai/whisper-large-v3-turbo::diarize",
            display_name="Whisper diarize",
            backend_type="whisper",
            status=ModelStatus.ERROR,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(chat=True, streaming=True),
            error_message="startup timeout",
        )
        loaded_state = ModelState(
            model_id="whisper/openai/whisper-large-v3-turbo::diarize",
            display_name="Whisper diarize",
            backend_type="whisper",
            status=ModelStatus.LOADED,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(chat=True, streaming=True),
        )

        app = _make_app(
            model_state=loaded_state, worker_result={"object": "chat.completion", "choices": []}
        )
        current_state = error_state

        async def _get_state(_model_id):
            return current_state

        async def _load(_model_id):
            nonlocal current_state
            current_state = loaded_state
            return current_state

        app.state.model_manager.get_state = AsyncMock(side_effect=_get_state)
        app.state.model_manager.load = AsyncMock(side_effect=_load)

        client = TestClient(app)
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "whisper/openai/whisper-large-v3-turbo::diarize",
                "messages": [{"role": "user", "content": "hola"}],
            },
        )

        assert resp.status_code == 200
        app.state.model_manager.load.assert_called_once_with(
            "whisper/openai/whisper-large-v3-turbo::diarize"
        )

    def test_error_state_load_failure_returns_explicit_message(self):
        from ocabra.backends.base import BackendCapabilities
        from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

        error_state = ModelState(
            model_id="whisper/openai/whisper-large-v3-turbo::diarize",
            display_name="Whisper diarize",
            backend_type="whisper",
            status=ModelStatus.ERROR,
            load_policy=LoadPolicy.ON_DEMAND,
            capabilities=BackendCapabilities(chat=True, streaming=True),
            error_message="status probe failed",
        )

        # Profile is auto-created by _make_app matching model_state.model_id
        app = _make_app(model_state=error_state)
        # get_state is called multiple times: _ensure_worker_loaded (1st) + _do_ensure_loaded (2nd)
        app.state.model_manager.get_state = AsyncMock(return_value=error_state)
        app.state.model_manager.load = AsyncMock(side_effect=RuntimeError("worker startup timeout"))

        client = TestClient(app)
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "whisper/openai/whisper-large-v3-turbo::diarize",
                "messages": [{"role": "user", "content": "hola"}],
            },
        )

        assert resp.status_code == 503
        detail = resp.json()["detail"]["error"]
        assert detail["code"] == "model_load_failed"
        assert "worker startup timeout" in detail["message"]


@pytest.mark.asyncio
async def test_unloaded_derived_worker_refreshes_mutable_base_config() -> None:
    """A reused preset worker must not restart with stale vision settings."""
    from ocabra.api.openai._deps import _ensure_worker_loaded
    from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

    base_id = "llama_cpp/gemma4-26b"
    worker_id = f"{base_id}::64k"
    base_state = ModelState(
        model_id=base_id,
        backend_model_id="gemma4-26b",
        display_name="Gemma 4 26B",
        backend_type="llama_cpp",
        status=ModelStatus.UNLOADED,
        load_policy=LoadPolicy.PIN,
        preferred_gpu=1,
        extra_config={
            "llama_cpp": {
                "vision_mode": "disabled",
                "mmproj_model_id": "/models/mmproj.gguf",
            }
        },
    )
    derived_state = ModelState(
        model_id=worker_id,
        backend_model_id="gemma4-26b",
        display_name="Gemma 4 26B (override)",
        backend_type="llama_cpp",
        status=ModelStatus.UNLOADED,
        load_policy=LoadPolicy.ON_DEMAND,
        preferred_gpu=0,
        extra_config={
            "llama_cpp": {
                "vision_mode": "on_demand",
                "mmproj_model_id": "/models/mmproj.gguf",
            },
            "use_case": {"context": 65536},
        },
    )

    class FakeModelManager:
        async def get_state(self, model_id: str):
            return {base_id: base_state, worker_id: derived_state}.get(model_id)

        async def load(self, model_id: str):
            assert model_id == worker_id
            derived_state.status = ModelStatus.LOADED
            return derived_state

        async def touch_last_request_at(self, model_id: str, request_at):
            assert model_id == worker_id

    resolved = await _ensure_worker_loaded(
        FakeModelManager(),
        base_id,
        worker_id,
        {"use_case": {"context": 65536}},
        preferred_gpu=1,
        load_policy="pin",
    )

    assert resolved.extra_config["llama_cpp"]["vision_mode"] == "disabled"
    assert resolved.extra_config["use_case"] == {"context": 65536}
    assert resolved.preferred_gpu == 1
    assert resolved.load_policy == LoadPolicy.PIN


# ---------------------------------------------------------------------------
# POST /v1/audio/transcriptions — diarize=true capability gate
# ---------------------------------------------------------------------------


def _audio_state(backend_type: str):
    from ocabra.backends.base import BackendCapabilities
    from ocabra.core.model_manager import LoadPolicy, ModelState, ModelStatus

    return ModelState(
        model_id=f"{backend_type}/demo-stt",
        backend_model_id="demo-stt",
        display_name="Demo STT",
        backend_type=backend_type,
        status=ModelStatus.LOADED,
        load_policy=LoadPolicy.ON_DEMAND,
        capabilities=BackendCapabilities(audio_transcription=True, streaming=False),
    )


class TestTranscriptionDiarizeCapabilityGate:
    """2026-11-05: an agent reported that whisper.cpp profiles accepted
    diarize=true and silently returned zero speakers. whisper.cpp now forwards
    diarization to a dedicated pyannote sidecar (WhisperCppBackend, same day
    fix) — VibeASR still has no speaker-diarization code at all, so it must
    keep failing loudly instead of pretending diarization ran."""

    def test_diarize_true_allowed_for_whispercpp(self):
        # The capability gate must not block it — whisper_cpp forwards
        # diarization to its sidecar now (see WhisperCppBackend).
        app = _make_app(model_state=_audio_state("whisper_cpp"))
        self._wire_unhealthy_backend(app)
        client = TestClient(app)

        resp = client.post(
            "/v1/audio/transcriptions",
            data={"model": "whisper_cpp/demo-stt", "diarize": "true"},
            files={"file": ("audio.wav", b"RIFF....", "audio/wav")},
        )

        assert resp.status_code != 400 or resp.json()["detail"]["error"]["code"] != (
            "diarization_not_supported"
        )

    def test_diarize_true_rejected_for_vibeasr(self):
        app = _make_app(model_state=_audio_state("vibeasr"))
        client = TestClient(app)

        resp = client.post(
            "/v1/audio/transcriptions",
            data={"model": "vibeasr/demo-stt", "diarize": "true"},
            files={"file": ("audio.wav", b"RIFF....", "audio/wav")},
        )

        assert resp.status_code == 400
        assert resp.json()["detail"]["error"]["code"] == "diarization_not_supported"

    @staticmethod
    def _wire_unhealthy_backend(app) -> None:
        # Enough to get the gate check evaluated and past the
        # await worker_pool.get_backend(...) call without a real worker
        # process — the request still 503s downstream (no live worker),
        # which is fine: the gate check runs strictly before that.
        backend = MagicMock()
        backend.health_check = AsyncMock(return_value=False)
        app.state.worker_pool.get_backend = AsyncMock(return_value=backend)
        app.state.model_manager.unload = AsyncMock()

    def test_diarize_false_allowed_for_whispercpp(self):
        # The capability gate must not block it (no diarization_not_supported
        # 400) — whatever happens downstream against the fake worker is not
        # what this test is about.
        app = _make_app(model_state=_audio_state("whisper_cpp"))
        self._wire_unhealthy_backend(app)
        client = TestClient(app)

        resp = client.post(
            "/v1/audio/transcriptions",
            data={"model": "whisper_cpp/demo-stt", "diarize": "false"},
            files={"file": ("audio.wav", b"RIFF....", "audio/wav")},
        )

        assert resp.status_code != 400 or resp.json()["detail"]["error"]["code"] != (
            "diarization_not_supported"
        )

    def test_diarize_true_allowed_for_faster_whisper(self):
        app = _make_app(model_state=_audio_state("whisper"))
        self._wire_unhealthy_backend(app)
        client = TestClient(app)

        resp = client.post(
            "/v1/audio/transcriptions",
            data={"model": "whisper/demo-stt", "diarize": "true"},
            files={"file": ("audio.wav", b"RIFF....", "audio/wav")},
        )

        assert resp.status_code != 400 or resp.json()["detail"]["error"]["code"] != (
            "diarization_not_supported"
        )


class TestTranscriptionDiarizeRouting:
    """2026-11-05: the capability gate alone wasn't enough — the endpoint's
    main path posts directly to the worker's own /transcribe (bypassing
    backend.run_transcription() entirely), which is where WhisperCppBackend's
    diarization-sidecar orchestration actually lives. Caught live: diarize=true
    against a loaded whisper_cpp model returned 200 with whisper.cpp's own
    native 'speaker: "?"' stub, never touching the sidecar at all, because the
    endpoint's direct-call path has no idea the sidecar exists. Must route
    through backend.run_transcription() specifically when backend_type is
    whisper_cpp and diarize is requested; every other combination keeps using
    the original direct call unchanged."""

    @staticmethod
    def _make_whispercpp_app(diarize_result: object):
        app = _make_app(model_state=_audio_state("whisper_cpp"))
        backend = MagicMock()
        backend.health_check = AsyncMock(return_value=True)
        backend.run_transcription = AsyncMock(return_value=diarize_result)
        app.state.worker_pool.get_backend = AsyncMock(return_value=backend)
        return app, backend

    def test_diarize_true_routes_through_backend_run_transcription(self):
        app, backend = self._make_whispercpp_app(
            {"text": "[SPEAKER_00] hola", "segments": [], "speakers": ["SPEAKER_00"]}
        )
        client = TestClient(app)

        resp = client.post(
            "/v1/audio/transcriptions",
            data={
                "model": "whisper_cpp/demo-stt",
                "diarize": "true",
                "response_format": "verbose_json",
            },
            files={"file": ("audio.wav", b"RIFF....", "audio/wav")},
        )

        assert resp.status_code == 200
        assert resp.json()["speakers"] == ["SPEAKER_00"]
        backend.run_transcription.assert_awaited_once()
        call_args = backend.run_transcription.await_args
        # Regression: WhisperCppBackend (like AceStep) keys its own _processes
        # by backend_model_id (the short suffix), not the canonical
        # worker_key — passing worker_key here raised a live KeyError
        # ("No whisper.cpp worker for model ...") the first time this was
        # tried against the real API, which this test's earlier version
        # didn't catch because it never asserted on args[0].
        assert call_args.args[0] == "demo-stt"
        assert call_args.args[1] == "/transcribe"
        body = call_args.args[2]
        assert body["diarize"] == "true"
        assert body["response_format"] == "verbose_json"

    def test_diarize_true_plain_text_result_returned_as_plain_text(self):
        app, backend = self._make_whispercpp_app("[SPEAKER_00] hola")
        client = TestClient(app)

        resp = client.post(
            "/v1/audio/transcriptions",
            data={
                "model": "whisper_cpp/demo-stt",
                "diarize": "true",
                "response_format": "text",
            },
            files={"file": ("audio.wav", b"RIFF....", "audio/wav")},
        )

        assert resp.status_code == 200
        assert resp.text == "[SPEAKER_00] hola"

    def test_diarize_false_does_not_route_through_backend_run_transcription(self):
        app, backend = self._make_whispercpp_app({"text": "hola"})
        # The direct-call path targets a real port nothing is listening on in
        # this test — only asserting that run_transcription is never reached,
        # not that the round trip itself succeeds, so just let its transport
        # failure take the existing reload-and-retry branch without erroring.
        app.state.model_manager.unload = AsyncMock()
        app.state.model_manager.load = AsyncMock()
        client = TestClient(app)

        client.post(
            "/v1/audio/transcriptions",
            data={"model": "whisper_cpp/demo-stt", "diarize": "false"},
            files={"file": ("audio.wav", b"RIFF....", "audio/wav")},
        )

        backend.run_transcription.assert_not_awaited()
