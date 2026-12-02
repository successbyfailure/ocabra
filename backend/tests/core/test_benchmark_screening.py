import json
import sys
from types import SimpleNamespace

import pytest

from ocabra.benchmarks.runners import deployment
from ocabra.benchmarks.screening import concurrency_limit, screening_decision


def stage(app, suite, values):
    return SimpleNamespace(
        app=app,
        suite=suite,
        models=["a", "b"],
        current_model_index=0,
        status="queued",
        result=values,
    )


def test_final_requires_same_models_clean_scores_and_includes_threshold():
    smoke = stage("ocabra", "criba", {"a": {"threshold": 0.5}})
    short = stage("ifeval", "criba", {})
    final = stage("bfcl", "core", {})
    assert screening_decision(final, [smoke, short]) == "waiting"
    assert screening_decision(short, [smoke, short]) == "ready"
    short.result["a"] = {"metrics": {"strict_prompt_accuracy": 0.5}}
    assert screening_decision(final, [smoke, short]) == "ready"
    smoke.result["a"]["threshold"] = 0.51
    assert "50.0%" in screening_decision(final, [smoke, short])
    final.current_model_index = 1
    assert screening_decision(final, [smoke, short]) == "waiting"
    smoke.status = "failed"
    assert "Sin resultado" in screening_decision(final, [smoke, short])
    assert screening_decision(final, [short]) == "ready"


def test_concurrency_respects_slots_and_explicit_limit():
    assert concurrency_limit(None, ["--concurrency", "16"]) == (16, [])
    assert concurrency_limit({}, []) == (1, [])
    snapshot = {"presets": [{"effectiveParallelism": 3}, {"parallelism": 1, "enabled": False}]}
    assert concurrency_limit(snapshot, ["--limit", "12"]) == (3, ["--limit", "12"])
    assert concurrency_limit(snapshot, ["--concurrency=2"]) == (2, [])
    with pytest.raises(ValueError):
        concurrency_limit(snapshot, ["--concurrency", "0"])


# Respuesta por caso de fuentes. La 1.ª va envuelta en ```json con un número y
# corchetes (contenido correcto, formato no estricto); «Miércoles» con mayúscula
# también es correcta; «No consta» no es JSON.
SOURCE_ANSWERS = {
    "plazo-aprobado": '```json\n{"respuesta": 15, "evidencia": "[A1]"}\n```',
    "plazo-propuesto": '{"respuesta":"15","evidencia":"A1"}',
    "plazo-sustituido": '{"respuesta":"30","evidencia":"A1"}',
    "importe-otro-proyecto": '{"respuesta":null,"evidencia":null}',
    "dia-acordado": '{"respuesta":"Miércoles","evidencia":"C2"}',
    "dia-pendiente": "No consta",
}


def _source_measure(model, messages, limit):
    prompt = messages[0]["content"]
    case = next(c for c in deployment.SOURCE_CASES if c.excerpts in prompt)
    response = SOURCE_ANSWERS.get(case.id, '{"respuesta":null,"evidencia":null}')
    return {"response": response, "duration_s": 1, "finish_reason": "stop"}


@pytest.mark.parametrize(
    ("mode", "count", "repeats"), [("screen_sources", 6, 1), ("sources", 12, 3)]
)
def test_sources_score_content_apart_from_format(mode, count, repeats, tmp_path, monkeypatch):
    monkeypatch.setattr(deployment, "measure_case", _source_measure)
    monkeypatch.setattr(
        sys, "argv", ["probe", "--source-root", str(tmp_path), "--mode", mode, "--models", "m"]
    )
    deployment.main()
    output = tmp_path / "results_deployment"
    result = json.loads((output / "results.json").read_text())
    assert result["cases"] == count * repeats
    assert result["repeats"] == repeats
    assert result["dataset_revision"] == "fuentes-v2"
    assert result["scoring_revision"] == "contenido-v2"
    if count == 6:
        expected = {
            "grounded_accuracy": 2 / 3,
            "abstention_accuracy": 1 / 3,
            "unsupported_answer_rate": 1 / 3,
            "over_abstention_rate": 0,
            "invalid_format_rate": 1 / 6,
            "strict_format_rate": 4 / 6,
            "truncated_rate": 0,
            "timeout_rate": 0,
        }
    else:
        expected = {
            "grounded_accuracy": 2 / 6,
            "abstention_accuracy": 4 / 6,
            "unsupported_answer_rate": 1 / 6,
            "over_abstention_rate": 3 / 6,
            "invalid_format_rate": 1 / 12,
            "strict_format_rate": 10 / 12,
            "truncated_rate": 0,
            "timeout_rate": 0,
            "always_passed_rate": 6 / 12,
            "unstable_case_rate": 0,
        }
    assert result["metrics"] == pytest.approx(expected)
    first = [row for row in result["samples"] if row["repeat"] == 0][:6]
    assert [row["passed"] for row in first] == [True, False, False, True, True, False]
    assert first[0]["strict_format"] is False and first[0]["answer"] == {
        "respuesta": 15,
        "evidencia": "[A1]",
    }
    assert result["usage"]["count"] == count * repeats
    assert "response" not in result["samples"][0]
    rows = [json.loads(line) for line in (output / "runs.jsonl").read_text().splitlines()]
    assert len(rows) == count * repeats
    # Las filas guardadas bastan para repuntuar sin repetir la ejecución.
    assert deployment.regrade(mode, rows)[1] == pytest.approx(result["metrics"])


@pytest.mark.parametrize(
    ("mode", "count", "per_category", "repeats"),
    [("screen_capabilities", 6, 1, 1), ("capabilities", 18, 3, 3)],
)
def test_capability_map_scores_six_explicit_categories(
    mode, count, per_category, repeats, tmp_path, monkeypatch
):
    by_messages = {
        json.dumps(case.messages): json.dumps(case.expected, ensure_ascii=False)
        for case in deployment.CAPABILITY_CASES
    }
    fenced = deployment.CAPABILITY_CASES[0]
    by_messages[json.dumps(fenced.messages)] = (
        "```json\n" + json.dumps(fenced.expected, ensure_ascii=False) + "\n```"
    )

    def respond(model, messages, limit):
        key = json.dumps(tuple((m["role"], m["content"]) for m in messages))
        return {"response": by_messages[key], "duration_s": 1, "finish_reason": "stop"}

    monkeypatch.setattr(deployment, "measure_case", respond)
    monkeypatch.setattr(
        sys, "argv", ["probe", "--source-root", str(tmp_path), "--mode", mode, "--models", "m"]
    )

    deployment.main()

    result = json.loads((tmp_path / "results_deployment/results.json").read_text())
    assert result["dataset_revision"] == "capacidades-v2"
    assert result["cases"] == count * repeats
    assert result["metrics"]["overall_accuracy"] == 1
    assert result["metrics"]["invalid_format_rate"] == 0
    assert result["metrics"]["strict_format_rate"] == pytest.approx((count - 1) / count)
    categories = [key for key in result["metrics"] if key.endswith("_accuracy")]
    assert len(categories) == 7
    assert all(result["metrics"][key] == 1 for key in categories)
    assert all(
        sum(sample["category"] == category for sample in result["samples"])
        == per_category * repeats
        for category in {sample["category"] for sample in result["samples"]}
    )


@pytest.mark.parametrize(
    ("text", "value", "strict"),
    [
        ('{"a": 1}', {"a": 1}, True),
        ('```json\n{"a": 1}\n```', {"a": 1}, False),
        ('```\n{"a": 1}\n```', {"a": 1}, False),
        ('Aquí tienes: {"a": 1}. Saludos', {"a": 1}, False),
        ("No consta", None, False),
        ("", None, False),
        (None, None, False),
    ],
)
def test_parse_json_answer_tolerates_markdown_but_marks_it(text, value, strict):
    assert deployment.parse_json_answer(text) == (value, strict)


def test_same_value_normalizes_text_and_numbers_but_not_types():
    assert deployment.same_value("Miércoles.", "miércoles")
    assert deployment.same_value({"x": 246.84}, {"x": 246.84000001})
    assert deployment.same_value({"x": 5.0}, {"x": 5})
    assert not deployment.same_value({"x": 243.96}, {"x": 246.84})
    assert not deployment.same_value(True, 1)
    assert not deployment.same_value(None, "null")
    assert not deployment.same_value({"a": 1, "b": 2}, {"a": 1})
    case = next(c for c in deployment.CAPABILITY_CASES if c.id == "preferencia-persistente")
    assert deployment.grade_capability(case, '{"fecha":"2027-02-03","formato":"ISO 8601"}')[
        "passed"
    ]


def test_truncated_answers_are_reported_apart():
    case = deployment.SOURCE_CASES[0]
    rows = [
        {**deployment.grade_source(case, ""), "finish_reason": "length"},
        {
            **deployment.grade_source(case, '{"respuesta":"15","evidencia":"A1"}'),
            "finish_reason": "stop",
        },
    ]
    metrics = deployment.source_metrics(rows)
    assert metrics["truncated_rate"] == 0.5
    assert metrics["invalid_format_rate"] == 0.5


def test_document_key_counts_inside_a_sentence():
    assert deployment.grade_document("La clave es abc123.", "abc123") == {
        "passed": True,
        "score": 1,
        "strict_format": False,
    }
    assert deployment.grade_document("abc123", "abc123")["strict_format"] is True
    assert deployment.grade_document("", "abc123")["passed"] is False


@pytest.mark.parametrize(("mode", "count"), [("quick", 1), ("speed", 19), ("documents", 9)])
def test_streamed_suite_writes_observed_timings_and_exact_retrieval(
    mode, count, tmp_path, monkeypatch
):
    import re
    from io import BytesIO

    calls = []

    def respond(request, timeout):
        body = json.loads(request.data)
        prompt = body["messages"][0]["content"]
        calls.append(prompt)
        needle = re.search(r"Clave de auditoría: (\w+)", prompt)
        text = needle[1] if needle else "Enero"
        chunks = [
            {"choices": [{"delta": {"content": text}}]},
            {
                "choices": [],
                "usage": {"prompt_tokens": 100, "completion_tokens": 3},
                "timings": {"prompt_per_second": 80, "predicted_per_second": 25},
            },
        ]
        return BytesIO(
            ("".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n").encode()
        )

    monkeypatch.setenv("OPENAI_COMPATIBLE_URL", "http://example.invalid")
    monkeypatch.setenv("OPENAI_COMPATIBLE_KEY", "test")
    monkeypatch.setattr(deployment.urllib.request, "urlopen", respond)
    monkeypatch.setattr(
        sys, "argv", ["probe", "--source-root", str(tmp_path), "--mode", mode, "--models", "m"]
    )
    deployment.main()
    result = json.loads((tmp_path / "results_deployment/results.json").read_text())
    assert result["cases"] == count
    assert len(calls) == count + int(mode == "speed")
    if mode == "speed":
        assert [batch["concurrency"] for batch in result["parallel_batches"]] == [1, 2, 3, 4]
        assert all(batch["requests"] == 4 for batch in result["parallel_batches"])
        assert all(0 < batch["batch_elapsed_s"] for batch in result["parallel_batches"])
        assert result["usage"]["inputTokens"] == 2000
    if mode == "documents":
        assert result["metrics"]["retrieval_accuracy"] == 1
    else:
        assert result["metrics"]["prefill_tok_s"] == 80
        assert result["metrics"]["decode_tok_s"] == 25


@pytest.mark.requires_db
@pytest.mark.asyncio
async def test_queue_waits_for_short_cases_and_records_rejection_without_a_runner(tmp_path):
    import uuid
    from datetime import UTC, datetime, timedelta

    from ocabra.database import AsyncSessionLocal
    from ocabra.db.benchmarks import BenchmarkRun
    from tests.core.test_benchmark_cloud import FakeCloud, _delete, _load, _manager

    manager = _manager(FakeCloud())
    batch = uuid.uuid4()
    runs = []
    async with AsyncSessionLocal() as session:
        for i, (app, suite) in enumerate(
            [("bfcl", "core"), ("ifeval", "criba"), ("ocabra", "criba")]
        ):
            run = BenchmarkRun(
                app=app,
                suite=suite,
                models=["m"],
                suite_args=[],
                batch_id=batch,
                node="benchmark-test",
                workspace_path=str(tmp_path),
                auto_pause=False,
                created_at=datetime.now(UTC) - timedelta(days=30 - i),
            )
            session.add(run)
            runs.append(run)
        await session.commit()
    final, short, smoke = runs
    try:
        assert (await manager._next_queued(set()))[0] == smoke.id
        await manager._advance_run(smoke.id, "m", {"threshold": 0.5})
        assert (await manager._next_queued(set()))[0] == short.id
        await manager._advance_run(short.id, "m", {"metrics": {"strict_prompt_accuracy": 0.4}})
        await manager._execute_run(final.id)
        saved = await _load(final.id)
        assert saved.status == "completed"
        assert saved.result["m"]["status"] == "screened_out"
        assert "40.0%" in saved.result["m"]["reason"]
    finally:
        for run in runs:
            await _delete(run.id)


def test_external_speed_sends_bearer_and_measures_overlapping_requests(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from time import sleep

    lock = threading.Lock()
    active = 0
    peak_by_level = {}
    credentials = set()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            nonlocal active
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = request["messages"][0]["content"]
            level = prompt.splitlines()[0].removeprefix("Referencia de prueba ").split("-")[0]
            with lock:
                credentials.add((self.path, self.headers["Authorization"], request["model"]))
                active += 1
                peak_by_level[level] = max(active, peak_by_level.get(level, 0))
            sleep(0.08)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                b'data: {"choices":[{"delta":{"content":"uno"}}],"usage":{"prompt_tokens":12,"completion_tokens":1}}\n\ndata: [DONE]\n\n'
            )
            with lock:
                active -= 1

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, ThreadPoolExecutor() as pool:
        task = pool.submit(server.serve_forever)
        try:
            monkeypatch.setenv("OPENAI_COMPATIBLE_URL", "http://example.invalid")
            monkeypatch.setenv("OPENAI_COMPATIBLE_KEY", "external-test")
            monkeypatch.setenv(
                "OCABRA_BENCHMARK_CHAT_URL",
                f"http://127.0.0.1:{server.server_port}/custom/chat/completions",
            )
            rows, batches = deployment.parallel_batches("external/model")
        finally:
            server.shutdown()
            task.result()
    assert credentials == {("/custom/chat/completions", "Bearer external-test", "external/model")}
    assert peak_by_level == {"01": 1, "02": 2, "03": 3, "04": 4}
    assert len(rows) == 16
    assert batches[-1]["batch_elapsed_s"] < batches[0]["batch_elapsed_s"]
    assert batches[-1]["request_time_s"] > batches[-1]["batch_elapsed_s"]


def test_embedding_speed_measures_native_batches_and_http_concurrency(tmp_path, monkeypatch):
    from io import BytesIO

    calls = []

    def respond(request, timeout):
        body = json.loads(request.data)
        calls.append((request.full_url, request.headers["Authorization"], body))
        vectors = [
            {"index": index, "embedding": [0.1, 0.2, 0.3, 0.4]}
            for index in range(len(body["input"]))
        ]
        return BytesIO(
            json.dumps(
                {
                    "data": vectors,
                    "usage": {
                        "prompt_tokens": len(vectors) * 10,
                        "total_tokens": len(vectors) * 10,
                    },
                }
            ).encode()
        )

    monkeypatch.setenv("OPENAI_COMPATIBLE_URL", "http://example.invalid")
    monkeypatch.setenv("OPENAI_COMPATIBLE_KEY", "embedding-test")
    monkeypatch.setattr(deployment.urllib.request, "urlopen", respond)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            "--source-root",
            str(tmp_path),
            "--mode",
            "embeddings_speed",
            "--models",
            "embed",
        ],
    )

    deployment.main()

    result = json.loads((tmp_path / "results_deployment/results.json").read_text())
    assert len(calls) == 26  # warmup + 9 lotes nativos + 16 peticiones concurrentes
    assert {call[0] for call in calls} == {"http://example.invalid/v1/embeddings"}
    assert {call[1] for call in calls} == {"Bearer embedding-test"}
    assert {len(call[2]["input"]) for call in calls} == {1, 4, 8, 32}
    assert result["benchmark"] == "embeddings_speed"
    assert result["cases"] == 25
    assert result["metrics"]["embedding_dimension"] == 4
    assert result["metrics"]["embedding_items_s"] > 0
    assert [batch["concurrency"] for batch in result["parallel_batches"]] == [1, 2, 3, 4]
    assert all(batch["requests"] == 4 for batch in result["parallel_batches"])
    assert result["usage"]["count"] == 26
    assert result["usage"]["errors"] == 0
    assert result["usage"]["inputTokens"] == sum(len(call[2]["input"]) * 10 for call in calls)


def test_embedding_speed_keeps_partial_parallel_results(monkeypatch):
    calls = 0

    def measure(_model, inputs):
        nonlocal calls
        calls += 1
        if len(inputs) == 8 and calls == 14:
            raise RuntimeError("worker disconnected")
        return {
            "batch_size": len(inputs),
            "duration_s": 0.1,
            "items": len(inputs),
            "input_tokens": len(inputs) * 10,
            "dimension": 4,
            "items_s": len(inputs) * 10,
            "tokens_s": len(inputs) * 100,
        }

    monkeypatch.setattr(deployment, "measure_embeddings", measure)
    _warmup, samples, batches = deployment.embedding_speed("embed")

    assert len(samples) == 25
    failed = [sample for sample in samples if sample.get("status") == "error"]
    assert failed == [
        {
            "case_id": "parallel-1-3",
            "concurrency": 1,
            "batch_size": 8,
            "status": "error",
            "error": "worker disconnected",
        }
    ]
    assert batches[0]["completed_requests"] == 3
    assert batches[0]["errors"] == 1


def test_embedding_speed_keeps_partial_native_batch_results(tmp_path, monkeypatch):
    calls = 0

    def measure(_model, inputs):
        nonlocal calls
        calls += 1
        if len(inputs) == 32:
            raise RuntimeError("worker disconnected")
        return {
            "batch_size": len(inputs),
            "duration_s": 0.1,
            "items": len(inputs),
            "input_tokens": len(inputs) * 10,
            "prompt_tokens": len(inputs) * 10,
            "completion_tokens": 0,
            "compute_ms": None,
            "dimension": 4,
            "items_s": len(inputs) * 10,
            "tokens_s": len(inputs) * 100,
        }

    monkeypatch.setattr(deployment, "measure_embeddings", measure)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            "--source-root",
            str(tmp_path),
            "--mode",
            "embeddings_speed",
            "--models",
            "embed",
        ],
    )

    deployment.main()

    result = json.loads((tmp_path / "results_deployment/results.json").read_text())
    failed = [sample for sample in result["samples"] if sample.get("status") == "error"]
    assert [sample["case_id"] for sample in failed] == ["batch-32-0", "batch-32-1", "batch-32-2"]
    assert result["metrics"]["embedding_dimension"] == 4
    assert result["usage"]["count"] == 23
    assert result["usage"]["errors"] == 3


def test_external_catalog_and_battery_require_configured_provider(monkeypatch):
    from fastapi import HTTPException
    from pydantic import AnyHttpUrl, SecretStr

    from ocabra.api.internal.benchmarks import BenchmarkRunCreate, _external_battery
    from ocabra.benchmarks.catalog import catalog_payload
    from ocabra.config import settings

    body = BenchmarkRunCreate(app="api", suite="velocidad", models=["provider/model"])
    monkeypatch.setattr(settings, "benchmark_external_chat_url", None)
    monkeypatch.setattr(settings, "benchmark_external_api_key", None)
    assert "api" not in {item["app"] for item in catalog_payload()}
    with pytest.raises(HTTPException, match="Selecciona un proveedor"):
        _external_battery(body)
    monkeypatch.setattr(
        settings,
        "benchmark_external_chat_url",
        AnyHttpUrl("https://example.invalid/v1/chat/completions"),
    )
    monkeypatch.setattr(settings, "benchmark_external_api_key", SecretStr("fixture"))
    assert _external_battery(body)
    with pytest.raises(HTTPException, match="solo admite las suites de chat"):
        _external_battery(body.model_copy(update={"node": "peer"}))


@pytest.mark.requires_db
@pytest.mark.asyncio
async def test_provider_keys_are_encrypted_and_resolved_per_saved_id(monkeypatch):
    from uuid import UUID

    from fastapi import HTTPException

    from ocabra.api._deps_auth import UserContext
    from ocabra.api.internal.benchmarks import (
        BenchmarkProviderInput,
        create_benchmark_provider,
        delete_benchmark_provider,
        list_benchmark_providers,
        update_benchmark_provider,
    )
    from ocabra.benchmarks.providers import provider_connection
    from ocabra.config import settings
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.benchmarks import BenchmarkProvider

    monkeypatch.setattr(settings, "ocabra_secrets_key", "test-only-encryption-key")
    admin = UserContext(None, "admin", "system_admin")
    manager = UserContext(None, "manager", "model_manager")
    first = await create_benchmark_provider(
        BenchmarkProviderInput(
            name="Uno", chat_url="https://one.invalid/v1/chat/completions", api_key="one-key"
        ),
        admin,
    )
    second = await create_benchmark_provider(
        BenchmarkProviderInput(
            name="Dos", chat_url="https://two.invalid/v1/chat/completions", api_key="two-key"
        ),
        admin,
    )
    first_id, second_id = UUID(first["id"]), UUID(second["id"])
    try:
        async with AsyncSessionLocal() as session:
            row = await session.get(BenchmarkProvider, first_id)
            assert row.api_key_encrypted != "one-key"
        listed = await list_benchmark_providers(manager)
        entries = {item["id"]: item for item in listed["providers"]}
        assert entries[first["id"]] == {"id": first["id"], "name": "Uno", "chatUrl": None}
        assert "apiKey" not in first
        assert (await provider_connection(second_id)).api_key.get_secret_value() == "two-key"
        with pytest.raises(HTTPException, match="nuevo endpoint"):
            await update_benchmark_provider(
                first_id,
                BenchmarkProviderInput(name="Uno", chat_url="https://new.invalid/chat"),
                admin,
            )
        await update_benchmark_provider(
            first_id,
            BenchmarkProviderInput(name="Renombrado", chat_url=first["chatUrl"]),
            admin,
        )
        assert (await provider_connection(first_id)).api_key.get_secret_value() == "one-key"
    finally:
        await delete_benchmark_provider(first_id, admin)
        await delete_benchmark_provider(second_id, admin)


@pytest.mark.asyncio
async def test_provider_catalog_uses_sibling_url_and_bearer(monkeypatch):
    import httpx
    from pydantic import SecretStr

    from ocabra.benchmarks.providers import ProviderConnection, provider_models

    async def handle(request):
        assert str(request.url) == "https://provider.invalid/openai/v1/models?api-version=1"
        assert request.headers["Authorization"] == "Bearer example-key"
        return httpx.Response(
            200, json={"data": [{"id": "vendor/b"}, {"id": "vendor/a"}, {"id": "vendor/b"}, {}]}
        )

    client_type = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: client_type(transport=httpx.MockTransport(handle), **kwargs),
    )
    connection = ProviderConnection(
        "Example",
        "https://provider.invalid/openai/v1/?api-version=1",
        SecretStr("example-key"),
    )
    assert await provider_models(connection) == ["vendor/a", "vendor/b"]


def test_regrade_reads_stored_runs_and_keeps_previous_metrics():
    import io
    import tarfile

    from ocabra.benchmarks import regrade

    assert regrade.suite_mode("ocabra", "fuentes", []) == "sources"
    assert regrade.suite_mode("ocabra", "criba_capacidades", None) == "screen_capabilities"
    assert regrade.suite_mode("api", "documentos", []) == "documents"
    assert regrade.suite_mode("ocabra", "velocidad", []) is None
    assert regrade.suite_mode("bfcl", "core", []) is None

    case = deployment.SOURCE_CASES[0]
    stored = [
        {
            "case_id": case.id,
            "messages": [],
            "response": '```json\n{"respuesta": "15", "evidencia": "A1"}\n```',
            "finish_reason": "stop",
        }
    ]
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        data = "".join(json.dumps(row) + "\n" for row in stored).encode()
        info = tarfile.TarInfo(regrade.RUNS_PATH)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    rows = regrade.read_rows(buffer.getvalue())
    assert rows == stored

    old = {"metrics": {"grounded_accuracy": 0, "invalid_format_rate": 1}, "samples": []}
    new = regrade.regraded_result(old, "screen_sources", rows)
    assert new["metrics_before"] == old["metrics"]
    assert new["metrics"]["grounded_accuracy"] == 1
    assert new["metrics"]["strict_format_rate"] == 0
    assert new["dataset_revision"] == "fuentes-v2"
    assert new["scoring_revision"] == deployment.SCORING_REVISION
    assert "response" not in new["samples"][0]
    # Repuntuar otra vez conserva la nota original, no la intermedia.
    assert regrade.regraded_result(new, "screen_sources", rows)["metrics_before"] == old["metrics"]


def test_case_that_never_answers_counts_as_failed_without_killing_the_suite(monkeypatch):
    calls = []

    def hung(model, messages, limit, *, allow_empty=False, timeout=600):
        calls.append(timeout)
        raise TimeoutError("timed out")

    monkeypatch.setattr(deployment, "measure_messages", hung)
    row = deployment.measure_case("m", [{"role": "user", "content": "x"}], 10)
    assert row["finish_reason"] == "timeout" and row["response"] == ""
    assert calls == [deployment.CASE_TIMEOUT_S] * (1 + deployment.CASE_TIMEOUT_RETRIES)
    grade = deployment.grade_source(deployment.SOURCE_CASES[0], row["response"])
    metrics = deployment.source_metrics([{**grade, "finish_reason": "timeout"}])
    assert metrics["timeout_rate"] == 1 and metrics["grounded_accuracy"] == 0

    def other_error(model, messages, limit, *, allow_empty=False, timeout=600):
        raise RuntimeError("El servidor devolvió un error durante el streaming")

    monkeypatch.setattr(deployment, "measure_messages", other_error)
    with pytest.raises(RuntimeError):
        deployment.measure_case("m", [{"role": "user", "content": "x"}], 10)
