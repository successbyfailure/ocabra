"""Lo que se guarda de cada prueba: intercambios del runner y ficheros del intento."""

from __future__ import annotations

import io
import json
import os
import tarfile
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from ocabra.benchmarks.capture import archive_attempt, pack_exchange, unpack_exchange
from ocabra.benchmarks.sampling_override import BenchmarkSamplingMiddleware
from tests.conftest import requires_db


def test_un_intercambio_se_guarda_entero_y_comprimido() -> None:
    request = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hola " * 500}]}).encode()
    response = json.dumps({"choices": [{"message": {"content": "x", "reasoning_content": "pienso " * 200},
                                        "finish_reason": "stop"}]}).encode()  # fmt: skip
    data, raw = pack_exchange(request, response)
    assert raw == len(request) + len(response) and len(data) < raw / 5
    back = unpack_exchange(data)
    assert back["request"]["messages"][0]["content"].startswith("hola")
    assert back["response"]["choices"][0]["message"]["reasoning_content"].startswith("pienso")
    # Un stream SSE se guarda tal cual, como texto.
    sse, _ = pack_exchange(request, b"data: {\"x\": 1}\n\ndata: [DONE]\n\n")
    assert unpack_exchange(sse)["response"].startswith("data:")


def test_se_archiva_lo_que_la_suite_escribio_no_el_entorno(tmp_path: Path) -> None:
    old = tmp_path / "source" / "dataset.jsonl"
    old.parent.mkdir(parents=True)
    old.write_text("de antes")
    since = time.time() + 1
    os.utime(old, (since - 100, since - 100))
    results = tmp_path / "source" / "results_2026-11-29"
    results.mkdir()
    (results / "runs.jsonl").write_text('{"case": 1}\n')
    (tmp_path / "runner.log").write_text("log")
    venv = tmp_path / "source" / ".venv" / "lib"
    venv.mkdir(parents=True)
    (venv / "pesado.py").write_text("x")
    (tmp_path / "source" / "modelo.gguf").write_text("x")
    for path in (results / "runs.jsonl", tmp_path / "runner.log", venv / "pesado.py", tmp_path / "source" / "modelo.gguf"):
        os.utime(path, (since + 5, since + 5))

    packed = archive_attempt(tmp_path, since)
    assert packed is not None
    data, files, _raw = packed
    names = sorted(item["path"] for item in files)
    assert names == ["runner.log", "source/results_2026-11-29/runs.jsonl"]
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        assert tar.extractfile("source/results_2026-11-29/runs.jsonl").read() == b'{"case": 1}\n'
    assert archive_attempt(tmp_path / "no-existe", since) is None


@pytest.mark.asyncio
async def test_el_middleware_guarda_peticion_y_respuesta_solo_del_runner() -> None:
    stored: list[dict] = []

    async def app(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json")]})  # fmt: skip
        await send({"type": "http.response.body", "body": b'{"choices": [', "more_body": True})
        await send({"type": "http.response.body", "body": b"]}", "more_body": False})

    manager = SimpleNamespace(
        sampling_overrides=[],
        service_api_key="sk-runner",
        observe_sampling=lambda *args: None,
        capture_exchange=lambda **kwargs: stored.append(kwargs),
    )
    body = json.dumps({"model": "qwen3-embedding:0.6b", "input": ["a"]}).encode()

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    sent: list = []

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        # Un auxiliar de la suite (embeddings) también se guarda.
        "path": "/_node/ocabra-bench-x/v1/embeddings",
        "headers": [(b"authorization", b"Bearer sk-runner")],
        "app": SimpleNamespace(state=SimpleNamespace(benchmark_manager=manager)),
    }
    await BenchmarkSamplingMiddleware(app)(scope, receive, send)
    assert len(sent) == 3  # el cliente recibe la respuesta intacta
    (item,) = stored
    assert item["node"] == "ocabra-bench-x" and item["model"] == "qwen3-embedding:0.6b"
    assert item["request"] == body and item["response"] == b'{"choices": []}'
    assert item["status"] == 200 and item["streamed"] is False

    # Una petición de un usuario no se guarda.
    stored.clear()
    scope["headers"] = [(b"authorization", b"Bearer sk-usuario")]
    await BenchmarkSamplingMiddleware(app)(scope, receive, send)
    assert stored == []


@requires_db
@pytest.mark.asyncio
async def test_lo_capturado_se_enlaza_al_intento_y_se_borra_con_el_boton(tmp_path: Path) -> None:
    from ocabra.api.internal.benchmarks import (
        benchmark_captures_summary,
        delete_benchmark_captures,
    )
    from tests.core.test_benchmark_cloud import FakeCloud, _delete, _manager, _new_run

    manager = _manager(FakeCloud())
    run = await _new_run(tmp_path)
    attempt_id = uuid.uuid4()
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.benchmarks import BenchmarkAttempt

    async with AsyncSessionLocal() as session:
        session.add(BenchmarkAttempt(id=attempt_id, run_id=run.id, model="m", attempt_number=1,
                                     status="running", workspace_path="w", log_path="l",
                                     started_at=__import__("datetime").datetime.now(__import__("datetime").UTC)))  # fmt: skip
        await session.commit()
    try:
        manager._active_by_node["pod-1"] = (run.id, attempt_id)
        manager.capture_exchange(node="POD-1", model="m", path="/v1/chat/completions",
                                 request=b'{"model": "m"}', response=b'{"ok": 1}', status=200,
                                 duration_ms=5, streamed=False)  # fmt: skip
        for task in list(manager._capture_tasks):
            await task
        summary = await benchmark_captures_summary()
        assert summary["runs"][str(run.id)]["captures"] == 1
        assert await delete_benchmark_captures(run_id=run.id) == {"captures": 1, "artifacts": 0}
        assert str(run.id) not in (await benchmark_captures_summary())["runs"]
    finally:
        await _delete(run.id)
