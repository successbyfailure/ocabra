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
    assert concurrency_limit({}, []) == (1, [])
    snapshot = {"presets": [{"effectiveParallelism": 3}, {"parallelism": 1, "enabled": False}]}
    assert concurrency_limit(snapshot, ["--limit", "12"]) == (3, ["--limit", "12"])
    assert concurrency_limit(snapshot, ["--concurrency=2"]) == (2, [])
    with pytest.raises(ValueError):
        concurrency_limit(snapshot, ["--concurrency", "0"])


@pytest.mark.parametrize(("mode", "count"), [("quick", 1), ("speed", 3), ("documents", 9)])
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
