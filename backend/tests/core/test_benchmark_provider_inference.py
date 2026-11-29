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
