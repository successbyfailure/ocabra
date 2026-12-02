import io
import json
import tarfile
from datetime import UTC, datetime

from ocabra.benchmarks.catalog import attempt_issue
from ocabra.benchmarks.invalidate import classify, ifeval_cut_rate

LATE = datetime(2026, 11, 30, tzinfo=UTC)


def _classify(**overrides):
    values = {
        "app": "corrala",
        "suite": "criba",
        "model": "m",
        "result": {"metrics": {}},
        "provider": False,
        "pod": False,
        "finished_at": LATE,
        "capture_status": [],
        "archive": None,
    }
    return classify(**{**values, **overrides})


def _ifeval_archive(rows):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        data = "".join(json.dumps(row) + "\n" for row in rows).encode()
        info = tarfile.TarInfo("source/instruction_following_eval/ocabra_results_m/runs.jsonl")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_provider_errors_above_two_percent_invalidate_only_external_models():
    errors = [429] * 35 + [200]
    assert _classify(provider=True, capture_status=errors)[0] == "proveedor"
    assert "35 de 36" in _classify(provider=True, capture_status=errors)[1]
    # Una de 1391 (nemotron-super en BFCL core) no cambia la nota.
    assert _classify(provider=True, capture_status=[500] + [200] * 1390) is None
    # En local, los errores ya los valora la comprobación del propio gestor.
    assert _classify(provider=False, capture_status=errors) is None


def test_old_output_limit_invalidates_cut_answers():
    regraded = {"metrics": {"truncated_rate": 0.5}, "metrics_before": {}}
    assert _classify(app="ocabra", suite="fuentes", result=regraded)[0] == "tope"
    # Con el tope nuevo, una respuesta cortada es un desbocamiento del modelo.
    assert (
        _classify(app="ocabra", suite="fuentes", result={"metrics": {"truncated_rate": 0.5}})
        is None
    )

    cut = [{"finish_reason": "length", "response": ""}] * 3 + [
        {"finish_reason": "stop", "response": "ok"}
    ] * 9
    assert ifeval_cut_rate(_ifeval_archive(cut)) == (0.25, 12)
    assert _classify(app="ifeval", suite="criba", archive=_ifeval_archive(cut))[0] == "tope"
    few = [{"finish_reason": "length", "response": "x"}] + [
        {"finish_reason": "stop", "response": "ok"}
    ] * 49
    assert _classify(app="ifeval", suite="full", archive=_ifeval_archive(few)) is None
    one_in_twelve = [{"finish_reason": "length", "response": "x"}] + [
        {"finish_reason": "stop", "response": "ok"}
    ] * 11
    assert _classify(app="ifeval", suite="criba", archive=_ifeval_archive(one_in_twelve)) is None
    new_limit = {"metrics": {}, "output_limit": 16384}
    assert (
        _classify(app="ifeval", suite="full", result=new_limit, archive=_ifeval_archive(cut))
        is None
    )
    assert _classify(app="ifeval", suite="quick", model="ollama/gemma4:26b")[0] == "ollama-ifeval"


def test_pods_before_profile_defaults_do_not_compare():
    early = datetime(2026, 11, 26, 22, tzinfo=UTC)
    assert _classify(pod=True, finished_at=early)[0] == "pod-sin-perfil"
    assert _classify(pod=False, finished_at=early) is None
    assert _classify(pod=True, finished_at=LATE) is None


def test_attempt_issue_reads_the_mark_and_escriba_without_quality():
    assert attempt_issue("ifeval", "full", "m", {"invalid": {"reason": "cortadas"}}) == {
        "reason": "cortadas"
    }
    no_quality = {"m": {"quality": {"default": {"tok_s": 90, "claims": 30}}}}
    assert "no puntuó la calidad" in attempt_issue("escriba", "llm", "m", no_quality)["reason"]
    timeout = {"m": {"quality": {"default": {"error": "HTTP 0", "detail": "timed out"}}}}
    assert "HTTP 0" in attempt_issue("escriba", "criba", "m", timeout)["reason"]
    unavailable = {"m": {"status": "UNAVAILABLE"}}
    assert "UNAVAILABLE" in attempt_issue("escriba", "llm", "m", unavailable)["reason"]
    good = {"m": {"quality": {"default": {"precision": 0.6, "coverage": 0.5}}}}
    assert attempt_issue("escriba", "llm", "m", good) is None
    assert attempt_issue("bfcl", "core", "m", {"metrics": {}}) is None
    assert attempt_issue("bfcl", "core", "m", None) is None


def test_benchmark_version_reads_the_common_field_then_corrala_then_ours():
    from ocabra.benchmarks.catalog import benchmark_version

    assert benchmark_version({"benchmark_version": "2.1", "dataset": {"version": "1.0"}}) == "2.1"
    assert benchmark_version({"dataset": {"version": "1.0", "fingerprint": "x"}}) == "1.0"
    assert benchmark_version({"dataset_revision": "fuentes-v2"}) == "fuentes-v2"
    assert benchmark_version({"dataset": {"fingerprint": "x"}}) is None
    assert benchmark_version({"benchmark_version": ""}) is None
    assert benchmark_version(None) is None


def test_attempt_issue_flags_too_many_timeouts():
    assert attempt_issue("ifeval", "full", "m", {"metrics": {"timeout_rate": 0.002}}) is None
    issue = attempt_issue("ocabra", "documentos", "m", {"metrics": {"timeout_rate": 0.25}})
    assert "25%" in issue["reason"]


def test_escriba_model_failure_is_a_zero_not_a_missing_score():
    runaway = {
        "m": {"quality": {"default": {"claims": 0, "valid_json": False, "out_tokens": 16384}}}
    }
    assert attempt_issue("escriba", "llm", "m", runaway) is None
    no_embeddings = {"m": {"quality": {"default": {"claims": 40, "valid_json": True}}}}
    assert "no puntuó la calidad" in attempt_issue("escriba", "llm", "m", no_embeddings)["reason"]


def test_bfcl_cases_left_in_error_invalidate_above_two_percent():
    assert attempt_issue("bfcl", "core", "m", {"metrics": {"inference_error_rate": 0.0036}}) is None
    issue = attempt_issue("bfcl", "core", "m", {"metrics": {"inference_error_rate": 0.045}})
    assert "BFCL" in issue["reason"]


def test_bfcl_resume_repeats_only_the_errored_cases(tmp_path):
    import json

    from ocabra.benchmarks.runners import bfcl

    raw = tmp_path / "model" / "non_live"
    raw.mkdir(parents=True)
    rows = [
        {"id": "irrelevance_0", "result": "Error during inference: 429"},
        {"id": "irrelevance_1", "result": [{"f": "{}"}]},
    ]
    (raw / "BFCL_v4_irrelevance_result.json").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    assert bfcl._drop_errored_results(tmp_path) == 1
    kept = (raw / "BFCL_v4_irrelevance_result.json").read_text().splitlines()
    assert [json.loads(line)["id"] for line in kept] == ["irrelevance_1"]
    assert bfcl._drop_errored_results(tmp_path / "no-existe") == 0


def test_proxy_error_rule_only_for_runners_that_score_errors():
    from ocabra.benchmarks.manager import PROVIDER_ERRORS_SCORED_AS_ANSWERS

    assert "corrala" in PROVIDER_ERRORS_SCORED_AS_ANSWERS
    assert (
        not {"ifeval", "bfcl", "fulcrum", "escriba", "ocabra"} & PROVIDER_ERRORS_SCORED_AS_ANSWERS
    )


def test_resumed_attempt_without_requests_is_not_a_provider_failure():
    from types import SimpleNamespace

    from ocabra.benchmarks.manager import provider_rejection_message

    def inference(durations, successes, rejection=None):
        return SimpleNamespace(durations=durations, successes=successes, rejection=rejection)

    assert provider_rejection_message(inference([], 0)) is None
    assert provider_rejection_message(inference([10, 20], 1)) is None
    assert "no completó" in provider_rejection_message(inference([10], 0))
    assert "HTTP 403" in provider_rejection_message(inference([10], 5, 403))
