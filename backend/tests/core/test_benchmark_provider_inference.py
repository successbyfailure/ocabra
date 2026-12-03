import json
import uuid
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr

from ocabra.api.internal import benchmarks
from ocabra.benchmarks.provider_inference import ProviderInference
from ocabra.benchmarks.providers import ProviderConnection


@pytest.mark.asyncio
async def test_external_suite_dispatches_chat_and_keeps_auxiliary_embeddings_local(monkeypatch):
    called = []
    captured = []
    run_id = uuid.uuid4()

    async def upstream(request: httpx.Request) -> httpx.Response:
        called.append(
            (str(request.url), request.headers["authorization"], json.loads(request.content))
        )
        if request.url.host == "provider.invalid":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                text=(
                    'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                    'data: {"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\n'
                    "data: [DONE]\n\n"
                ),
            )
        return httpx.Response(200, json={"data": [{"embedding": [1.0]}]})

    client_class = httpx.AsyncClient
    transport = httpx.MockTransport(upstream)
    async with client_class(transport=transport) as upstream_client:
        inference = ProviderInference(
            ProviderConnection(
                "Provider",
                "https://provider.invalid/v1/chat/completions",
                SecretStr("provider-key"),
            ),
            "vendor/model",
            "http://hub.invalid",
            "local-key",
            target="api/test",
            attempt=(run_id, run_id),
            allow_embeddings=True,
            client=upstream_client,
        )
        manager = SimpleNamespace(
            provider_inference={run_id: inference},
            capture_exchange=lambda **kwargs: captured.append(kwargs),
        )
        monkeypatch.setattr(benchmarks, "_manager", lambda request: manager)
        monkeypatch.setattr(
            httpx, "AsyncClient", lambda **kwargs: client_class(transport=transport, **kwargs)
        )
        app = FastAPI()
        app.include_router(benchmarks.router, prefix="/ocabra")
        async with client_class(
            transport=httpx.ASGITransport(app=app),
            base_url=f"http://hub.invalid/ocabra/benchmarks/inference/{run_id}",
        ) as client:
            assert (
                await client.post("/v1/chat/completions", json={"model": "vendor/model"})
            ).status_code == 404
            client.headers["authorization"] = f"Bearer {inference.token}"
            assert (
                await client.post("/v1/chat/completions", json={"model": "wrong"})
            ).status_code == 400
            reply = await client.post(
                "/v1/chat/completions", json={"model": "vendor/model", "stream": True}
            )
            assert "data: [DONE]" in reply.text
            reply = await client.post(
                "/v1/embeddings", json={"model": "qwen3-embedding:0.6b", "input": "reference"}
            )
            assert reply.json()["data"][0]["embedding"] == [1.0]

    assert [(url, key) for url, key, _ in called] == [
        ("https://provider.invalid/v1/chat/completions", "Bearer provider-key"),
        ("http://hub.invalid/v1/embeddings", "Bearer local-key"),
    ]
    assert inference.usage()["inputTokens"] == 10
    assert inference.usage()["outputTokens"] == 2
    assert captured[0]["attempt"] == (run_id, run_id) and captured[0]["node"] == "api/test"
    assert inference.auxiliary and inference.successes == 1 and len(captured) == 1


def test_external_battery_preserves_quality_suite_identity():
    provider_id = uuid.uuid4()
    items = [benchmarks.BenchmarkBatteryItem(app="escriba", suite="llm")]
    body = benchmarks.BenchmarkRunCreate(
        app="ifeval", suite="full", models=["vendor/model"], provider_id=provider_id, battery=items
    )
    assert benchmarks._external_battery(body)
    assert [(app, suite) for app, suite, _ in body.battery_items()] == [
        ("ifeval", "full"),
        ("escriba", "llm"),
    ]
    upload_suite = body.model_copy(
        update={"battery": [benchmarks.BenchmarkBatteryItem(app="escriba", suite="stt")]}
    )
    assert not benchmarks.supports_api("escriba", "stt")
    with pytest.raises(benchmarks.HTTPException, match="suites de chat"):
        benchmarks._external_battery(upload_suite)


def _inference(client, run_id, **kwargs):
    async def no_wait(seconds):
        waits.append(seconds)

    waits = []
    inference = ProviderInference(
        ProviderConnection(
            "Provider", "https://provider.invalid/v1/chat/completions", SecretStr("k")
        ),
        "vendor/model",
        "http://hub.invalid",
        "local-key",
        target="api/test",
        attempt=(run_id, run_id),
        client=client,
        sleep=no_wait,
        **kwargs,
    )
    return inference, waits


@pytest.mark.asyncio
async def test_provider_rate_limits_are_retried_before_reaching_the_runner():
    statuses = iter([429, 503, 200])
    run_id = uuid.uuid4()

    async def upstream(request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        if status == 200:
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
        return httpx.Response(status, headers={"Retry-After": "7"} if status == 429 else {})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        inference, waits = _inference(client, run_id)
        manager = SimpleNamespace(capture_exchange=lambda **kwargs: None)
        reply = await inference.forward(
            "chat/completions", json.dumps({"model": "vendor/model"}).encode(), manager
        )
        assert reply.status_code == 200
        async for _chunk in reply.body_iterator:
            pass
    # Retry-After del 429 y la espera progresiva del 503.
    assert waits == [7.0, 5.0]
    assert inference.retries == 2 and inference.errors == 0 and inference.successes == 1
    assert inference.usage()["retries"] == 2


@pytest.mark.asyncio
async def test_provider_that_keeps_failing_is_counted_once_without_rejecting():
    run_id = uuid.uuid4()

    async def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate limit"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        inference, waits = _inference(client, run_id, max_retries=2)
        manager = SimpleNamespace(capture_exchange=lambda **kwargs: None)
        reply = await inference.forward(
            "chat/completions", json.dumps({"model": "vendor/model"}).encode(), manager
        )
        assert reply.status_code == 429
        async for _chunk in reply.body_iterator:
            pass
    assert len(waits) == 2 and inference.errors == 1 and inference.rejection is None


def test_retry_delay_caps_retry_after_and_ignores_dates():
    from ocabra.benchmarks.provider_inference import MAX_RETRY_AFTER_S, RETRY_DELAYS_S, retry_delay

    assert retry_delay(0, "3") == 3
    assert retry_delay(0, "9999") == MAX_RETRY_AFTER_S
    assert retry_delay(1, "Wed, 21 Oct 2026 07:28:00 GMT") == RETRY_DELAYS_S[1]
    assert retry_delay(99, None) == RETRY_DELAYS_S[-1]


def test_provider_errors_after_retries_invalidate_the_score():
    from ocabra.benchmarks.manager import provider_failure_message

    assert provider_failure_message({"count": 1391, "errors": 1}) is None
    assert provider_failure_message({"count": 100, "errors": 2}) is None
    message = provider_failure_message({"count": 36, "errors": 35, "retries": 210})
    assert "35 de 36" in message and "210 reintentos" in message
    assert provider_failure_message({"count": 0, "errors": 0}) is None


def test_los_reintentos_aguantan_unos_diez_minutos_de_caida():
    from ocabra.benchmarks.provider_inference import RETRY_DELAYS_S

    assert 540 <= sum(RETRY_DELAYS_S) <= 900


async def _send(inference, body: dict) -> int:
    manager = SimpleNamespace(capture_exchange=lambda **kwargs: None)
    reply = await inference.forward("chat/completions", json.dumps(body).encode(), manager)
    async for _chunk in reply.body_iterator:
        pass
    return reply.status_code


@pytest.mark.asyncio
async def test_nivel_de_razonamiento_rechazado_pasa_al_mas_cercano():
    """Mistral Large 4 en Nvidia NIM: 400 a reasoning_effort «none» (02/12)."""
    sent = []

    async def upstream(request: httpx.Request) -> httpx.Response:
        effort = json.loads(request.content).get("reasoning_effort")
        sent.append(effort)
        if effort == "none":
            return httpx.Response(400, json={"message": "Invalid request"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        inference, _ = _inference(client, uuid.uuid4())
        none = {"model": "vendor/model", "reasoning_effort": "none"}
        assert await _send(inference, none) == 200
        assert await _send(inference, none) == 200
        assert await _send(inference, {**none, "reasoning_effort": "medium"}) == 200
    # La segunda ya va directa con «low»: el proveedor ya dijo que no admite «none».
    assert sent == ["none", "low", "low", "medium"]
    assert inference.errors == 0 and inference.rejection is None
    assert inference.usage()["reasoningEffortDowngrades"] == {"none→low": 2}


@pytest.mark.asyncio
async def test_un_400_por_otra_cosa_sigue_siendo_rechazo():
    sent = []

    async def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content).get("reasoning_effort"))
        return httpx.Response(400, json={"message": "Invalid request"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        inference, _ = _inference(client, uuid.uuid4())
        assert await _send(inference, {"model": "vendor/model", "reasoning_effort": "none"}) == 400
        assert await _send(inference, {"model": "vendor/model"}) == 400
    assert sent == ["none", "low", None]
    assert inference.rejection == 400 and "reasoningEffortDowngrades" not in inference.usage()
