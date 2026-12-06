"""Entrenamientos: eventos del entrenador, job.json, artefactos y la operación de docker-agent."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from ocabra.core import training_manager as tm
from ocabra.db.training import TrainingDataset, TrainingJob


def _job(**kw) -> TrainingJob:
    job = TrainingJob(
        id=uuid.UUID("12345678-1234-1234-1234-123456789abc"),
        name="gemma 12b · tool calling v1",
        base_model="unsloth/gemma-4-12b-it",
        served_model_id="llamacpp_mks/gemma4:12b",
        params={"lora": {"r": 32}, "train": {"epochs": 2}},
        target="local",
        target_spec={"gpu": 1},
        status="launching",
    )
    for key, value in kw.items():
        setattr(job, key, value)
    return job


def test_eventos_del_entrenador_y_del_constructor():
    assert tm.parse_event('@@ {"event": "phase", "phase": "training"}') == {
        "event": "phase",
        "phase": "training",
    }
    assert tm.parse_event('{"event": "progress", "done": 3}') == {"event": "progress", "done": 3}
    assert tm.parse_event("Unsloth: Will patch your computer") is None
    assert tm.parse_event("@@ {roto") is None
    assert tm.parse_event('{"sin": "evento"}') is None


def test_progreso_curva_informe_y_error():
    job = _job()
    tm.apply_job_event(job, {"event": "phase", "phase": "training", "total_steps": 500})
    assert job.status == "running" and job.phase == "training"
    assert job.progress == {"total_steps": 500}
    tm.apply_job_event(
        job, {"event": "progress", "step": 10, "total_steps": 500, "loss": 1.2345678}
    )
    tm.apply_job_event(job, {"event": "progress", "step": 200, "eval_loss": 0.9})
    assert job.progress["step"] == 200 and job.progress["loss"] == 1.2345678
    assert job.curve == {"loss": [[10, 1.23457]], "eval_loss": [[200, 0.9]]}
    tm.apply_job_event(job, {"event": "metric", "peak_vram_gib": 18.7})
    tm.apply_job_event(job, {"event": "done", "report": {"train_loss": 0.4}})
    assert job.report == {"peak_vram_gib": 18.7, "train_loss": 0.4}
    tm.apply_job_event(job, {"event": "error", "message": "CUDA out of memory"})
    assert job.error == "CUDA out of memory"


def test_la_curva_no_crece_sin_limite():
    points = [[i, 1.0] for i in range(3000)]
    thinned = tm.thin(points, 2000)
    assert len(thinned) <= 2250 and thinned[-1] == [2999, 1.0]
    assert tm.thin(points[:10], 2000) == points[:10]


def test_dataset_progreso_y_estadisticas():
    dataset = TrainingDataset(name="x", recipe={})
    tm.apply_dataset_event(dataset, {"event": "progress", "phase": "download", "done": 10})
    assert dataset.progress == {"phase": "download", "done": 10}
    tm.apply_dataset_event(dataset, {"event": "done", "stats": {"total": 5}})
    assert dataset.stats == {"total": 5}


def test_job_json_para_el_entrenador():
    data = tm.build_job_file(_job())
    assert data["base_model"] == "unsloth/gemma-4-12b-it"
    assert data["name"] == "gemma-12b-tool-calling-v1"
    assert data["chat_template"] == "gemma-4" and data["lora"] == {"r": 32}
    assert data["gguf"] == {"convert": True}
    assert data["dataset"] == {"train": "data/train.jsonl", "eval": "data/eval.jsonl"}


def test_artefactos_que_puede_subir_un_pod():
    for ok in (
        "report.json",
        "gemma-12b-lora-f16.gguf",
        "lora/adapter_model.safetensors",
        "lora/adapter_config.json",
    ):
        assert tm.ARTIFACT_RE.match(ok)
    for bad in ("../job.json", "lora/../../x.gguf", "out/x.gguf", "train.py", "a b.gguf"):
        assert not tm.ARTIFACT_RE.match(bad)


def test_artefacto_por_trozos(tmp_path: Path):
    path = tmp_path / "x.gguf.part"
    tm._write_at(path, 0, b"abc")
    tm._write_at(path, 3, b"def")
    tm._write_at(path, 3, b"DEF")  # un trozo repetido tras un corte
    assert path.read_bytes() == b"abcDEF"
    with pytest.raises(tm.TrainingError):
        tm._write_at(path, 20, b"x")


def test_token_del_pod_no_se_guarda_en_claro():
    assert tm.token_hash("abc") != "abc" and len(tm.token_hash("abc")) == 64


def test_operacion_training_run_de_docker_agent(monkeypatch):
    from ocabra.docker_agent import ops

    monkeypatch.setattr(ops.settings, "hf_token", "")
    argv = ops._training_argv(
        "job", "12345678-1234-1234-1234-123456789abc", 1, "/srv/ocabra/data/training"
    )
    assert argv[:3] == ["docker", "run", "--rm"]
    assert (
        "device=1" in argv
        and "/srv/ocabra/data/training/jobs/12345678-1234-1234-1234-123456789abc:/work" in argv
    )
    assert argv[-3:] == ["/work/train.py", "--job", "/work/job.json"]
    build = ops._training_argv("dataset", "12345678-1234-1234-1234-123456789abc", None, "/srv/t")
    assert "--gpus" not in build and "CUDA_VISIBLE_DEVICES=" in build
    assert "/srv/t/datasets/12345678-1234-1234-1234-123456789abc:/work" in build
    # El token de HF va por entorno, nunca en la línea de órdenes.
    monkeypatch.setattr(ops.settings, "hf_token", "hf_secreto")
    with_token = ops._training_argv("job", "12345678-1234-1234-1234-123456789abc", 0, "/srv/t")
    assert "HF_TOKEN" in with_token and not any("hf_secreto" in a for a in with_token)


@pytest.mark.asyncio
async def test_training_run_rechaza_argumentos_fuera_de_lo_permitido():
    from ocabra.docker_agent import ops

    async def first(gen):
        async for line in gen:
            return line

    for args in (
        {"kind": "shell", "id": "12345678-1234-1234-1234-123456789abc", "gpu": 0},
        {"kind": "job", "id": "../../etc", "gpu": 0},
        {"kind": "job", "id": "12345678-1234-1234-1234-123456789abc", "gpu": "all"},
    ):
        with pytest.raises(ops.OpError):
            await first(ops.stream("training.run", args))


def test_montaje_de_la_api():
    from ocabra.docker_agent import ops

    mounts = [
        {"Destination": "/data/models", "Source": "/srv/models"},
        {"Destination": "/data/training/", "Source": "/srv/ocabra/data/training"},
    ]
    assert ops._mount_source(mounts, "/data/training") == "/srv/ocabra/data/training"
    assert ops._mount_source(mounts, "/data/otra") is None


def test_no_se_entrena_lo_que_devuelve_la_herramienta():
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_script", tm.SCRIPTS_DIR / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    # modelo: <|tool_call>(48) call(7) <tool_call|>(49) <|tool_response>(50) resp(8) resp(9) <tool_response|>(51) texto(10)
    ids = [105, 48, 7, 49, 50, 8, 9, 51, 10, 106]
    labels = [-100, 48, 7, 49, 50, 8, 9, 51, 10, 106]
    assert train.mask_spans(ids, labels, 50, 51) == [-100, 48, 7, 49, 50, -100, -100, -100, 10, 106]
    assert train.mask_spans([1, 2], [1, 2], 50, 51) == [1, 2]


def test_evento_de_progreso_con_las_claves_del_trainer():
    import importlib.util
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("train_script", tm.SCRIPTS_DIR / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    state = SimpleNamespace(global_step=5, max_steps=30, epoch=0.0123456)
    event = train.progress_event(
        {"loss": 1.5, "epoch": 0.01, "grad_norm": 2.0, "flag": True}, state, 2**31
    )
    assert event == {
        "loss": 1.5,
        "epoch": 0.012,
        "grad_norm": 2.0,
        "step": 5,
        "total_steps": 30,
        "vram_gib": 2.0,
    }
    tm.parse_event("@@ " + __import__("json").dumps({"event": "progress", **event}))


def test_secretos_del_pod_solo_mientras_entrena(monkeypatch):
    manager = tm.TrainingManager(app=None)
    monkeypatch.setattr(tm.settings, "hf_token", "hf_x")
    assert manager.pod_secrets(_job(status="running")) == {"hf_token": "hf_x"}
    for status in ("completed", "failed", "cancelled", "uploading"):
        with pytest.raises(tm.TrainingError):
            manager.pod_secrets(_job(status=status))


def test_repo_sin_cuantizar_para_convertir_a_gguf():
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_script", tm.SCRIPTS_DIR / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    assert (
        train.unquantized_repo("unsloth/gemma-4-E2B-it-unsloth-bnb-4bit")
        == "unsloth/gemma-4-E2B-it"
    )
    assert train.unquantized_repo("unsloth/gemma-3-12b-it-bnb-4bit") == "unsloth/gemma-3-12b-it"
    assert train.unquantized_repo("unsloth/gemma-4-12b-it") == "unsloth/gemma-4-12b-it"


def test_el_pod_recibe_los_textos_preparados_y_no_el_dataset_en_crudo(tmp_path: Path):
    import tarfile

    (tmp_path / "data").mkdir()
    for name, body in (
        ("job.json", "{}"),
        ("train.py", "# trainer"),
        ("data/train.jsonl", "x" * 1000),
        ("data/prepared_train.jsonl", '{"text": "a"}\n'),
        ("data/prepared_eval.jsonl", '{"text": "b"}\n'),
        ("data/check.jsonl", '{"messages": []}\n'),
    ):
        (tmp_path / name).write_text(body)
    tm._write_bundle(tmp_path)
    with tarfile.open(tmp_path / "bundle.tgz") as tar:
        names = sorted(tar.getnames())
    assert names == [
        "data/check.jsonl",
        "data/prepared_eval.jsonl",
        "data/prepared_train.jsonl",
        "job.json",
        "train.py",
    ]


def test_la_validacion_corre_sin_gpu():
    from ocabra.docker_agent import ops

    argv = ops._training_argv("validate", "12345678-1234-1234-1234-123456789abc", None, "/srv/t")
    assert "--gpus" not in argv and "CUDA_VISIBLE_DEVICES=" in argv
    assert argv[-4:] == ["/work/train.py", "--job", "/work/job.json", "--validate"]
    assert "/srv/t/jobs/12345678-1234-1234-1234-123456789abc:/work" in argv


def _train_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_script", tm.SCRIPTS_DIR / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    return train


def test_velocidad_y_tokens_del_entrenamiento():
    train = _train_module()

    class FakeDataset(list):
        column_names = ["input_ids", "labels"]

    ds = FakeDataset(
        [
            {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]},
            {"input_ids": [5, 6], "labels": [-100, 6]},
        ]
    )
    tokens = train.token_stats(ds)
    assert tokens == {"examples": 2, "input_tokens": 6, "trained_tokens": 3}
    out = train.throughput(
        {"train_runtime": 100.0, "train_loss": 1.2, "total_flos": 9e18},
        10,
        4,
        {"examples": 40, "input_tokens": 40000},
    )
    # 10 pasos × 4 ejemplos × 1000 tokens de media = 40.000 tokens en 100 s
    assert (
        out["s_per_step"] == 10.0 and out["tokens_seen"] == 40000 and out["tokens_per_s"] == 400.0
    )
    assert "total_flos" not in out
    assert isinstance(train.library_versions(), dict)


def test_checkpoint_para_reanudar(tmp_path: Path):
    import tarfile

    assert tm.ARTIFACT_RE.match("checkpoint.tar.gz")
    # Checkpoint local (carpeta) → pod: se empaqueta en resume/.
    src = tmp_path / "old" / "checkpoint-400"
    src.mkdir(parents=True)
    (src / "adapter_model.safetensors").write_bytes(b"x" * 10)
    pod_job = tmp_path / "pod"
    tm._place_checkpoint(src, 400, pod_job, "pod")
    with tarfile.open(pod_job / "resume" / "checkpoint.tar.gz") as tar:
        assert "checkpoint-400/adapter_model.safetensors" in tar.getnames()
    # Checkpoint de un pod (tar) → local: se desempaqueta en out/checkpoints/.
    local_job = tmp_path / "local"
    tm._place_checkpoint(pod_job / "resume" / "checkpoint.tar.gz", 400, local_job, "local")
    assert (local_job / "out/checkpoints/checkpoint-400/adapter_model.safetensors").exists()
    # Y job.json apunta a él.
    job = _job(params={"resume": {"job": "x", "step": 400, "path": str(src)}})
    assert tm.build_job_file(job)["resume_from"] == "out/checkpoints/checkpoint-400"
    assert "resume_from" not in tm.build_job_file(_job())


def test_no_se_entrena_el_bloque_de_pensamiento_vacio_pero_si_el_razonamiento():
    """03/12: el primer LoRA de gemma4:12b se entrenó solo en modo sin razonar y rompía el modo «pensando»."""
    train = _train_module()
    empty = [100, 45518, 107, 101]  # <|channel> thought \n <channel|>
    # Sin razonar: el bloque vacío (lo pone el servidor en el prompt) no se entrena.
    ids = [105, 4368, 107, *empty, 21529, 106]
    assert train.mask_sequence(ids, list(ids), empty) == [
        105,
        4368,
        107,
        -100,
        -100,
        -100,
        -100,
        21529,
        106,
    ]
    # Con razonamiento: el canal lleva texto, no coincide con el patrón y se entrena.
    thinking = [105, 4368, 107, 100, 45518, 107, 777, 888, 107, 101, 21529, 106]
    assert train.mask_sequence(thinking, list(thinking), empty) == thinking


def test_modo_pensando_segun_el_ejemplo():
    train = _train_module()
    assert train.has_reasoning(
        [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "y", "reasoning_content": "z"},
        ]
    )
    assert not train.has_reasoning(
        [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]
    )


def test_batch_automatico_conserva_el_efectivo():
    train = _train_module()
    assert train.batch_candidates(8) == [8, 4, 2, 1]
    assert train.batch_candidates(12) == [12, 6, 4, 3, 2, 1]
    auto = {"batch_size": "auto", "effective_batch": 8}
    assert (train.batch_of(auto), train.accum_of(auto), train.effective_batch_of(auto)) == (1, 8, 8)
    manual = {"batch_size": 2, "grad_accum": 4}
    assert (train.batch_of(manual), train.accum_of(manual), train.effective_batch_of(manual)) == (
        2,
        4,
        8,
    )
    # Elegido por la sonda: el efectivo no cambia.
    chosen = {"batch_size": 4, "grad_accum": 2, "effective_batch": 8}
    assert (
        train.effective_batch_of(chosen) == 8
        and train.batch_of(chosen) * train.accum_of(chosen) == 8
    )


def test_nan_e_infinito_no_llegan_a_postgres():
    """04/12: un NaN en el progreso daba 500 en cada lote y el pod los reenviaba en bucle."""
    job = _job()
    tm.apply_job_event(
        job, {"event": "progress", "step": 10, "loss": float("nan"), "grad_norm": float("inf")}
    )
    assert job.progress["loss"] is None and job.progress["grad_norm"] is None
    assert job.curve == {}  # una loss que no es número no entra en la gráfica
    assert tm.finite({"a": [1.0, float("-inf")], "b": "x"}) == {"a": [1.0, None], "b": "x"}


def test_smoke_verdict_detects_the_failures_of_v1_and_v2():
    train = _train_module()
    case = {"id": "parallel", "expect_calls": 2}
    good = (
        '<|channel>thought\nTwo cities.<channel|><|tool_call>call:get_weather{city:<|"|>Bilbao<|"|>}'
        '<tool_call|><|tool_call>call:get_weather{city:<|"|>Seville<|"|>}<tool_call|><turn|>'
    )
    assert train.smoke_verdict(case, True, good, False)["ok"]
    # v1 en modo «pensando»: bucle del canal sin terminar.
    loop = "<|channel>thought<|channel>thought<|channel>thought"
    assert set(train.smoke_verdict(case, True, loop, True)["problems"]) >= {
        "loop_channel",
        "no_end",
    }
    # v2: bloque vacío siempre.
    empty = "<|channel>thought\n<channel|>" + good.split("<channel|>", 1)[1]
    assert train.smoke_verdict(case, True, empty, False)["problems"] == ["empty_thought"]
    assert train.smoke_verdict(case, False, empty, False)["ok"]
    # Sobre-rechazo y JSON roto.
    jcase = {"id": "json", "expect_calls": 0, "expect_json": True}
    assert set(
        train.smoke_verdict(jcase, False, "I'm unable to provide the JSON.<turn|>", False)[
            "problems"
        ]
    ) == {
        "refusal",
        "invalid_json",
    }
    assert train.smoke_verdict(
        jcase, False, '```json\n{"name": "Ana", "age": 31}\n```<turn|>', False
    )["ok"]
    summary = train.smoke_summary(
        [
            train.smoke_verdict(case, True, good, False),
            train.smoke_verdict(case, True, empty, False),
        ]
    )
    assert summary["modes"] == {"thinking": {"ok": 1, "total": 2}} and summary["ok"] is False


def test_thinking_history_is_not_trained():
    train = _train_module()
    think, turn = 98, [105, 7]
    # system(<|think|>) user model(h1) user model(final)
    ids = [2, think, 3, 105, 7, 40, 41, 106, 4, 105, 7, 50, 51, 106]
    labels = [-100, -100, -100, -100, -100, 40, 41, 106, -100, -100, -100, 50, 51, 106]
    out = train.mask_thinking_history(ids, labels, think, turn)
    assert out == [-100] * 9 + [-100, -100, 50, 51, 106]
    # Sin <|think|> (modo sin razonar) se entrenan todos los turnos.
    plain = [2, 3, 105, 7, 40, 106, 105, 7, 50, 106]
    assert train.mask_thinking_history(plain, list(plain), think, turn) == plain
    assert train.find_last([1, 2, 1, 2], [1, 2]) == 2 and train.find_last([1], [3]) == -1


def test_smoke_verdict_rejects_a_channel_without_thought():
    train = _train_module()
    case = {"id": "irrelevant", "expect_calls": 0}
    # Salida real del v2 en modo «pensando» (05/12): abre el canal y no escribe «thought».
    bad = "<|channel>s. No hay nada que traducir.<turn|>"
    assert "bad_channel" in train.smoke_verdict(case, True, bad, False)["problems"]
    unclosed = "<|channel>thought\nPienso sin cerrar"
    assert "unclosed_channel" in train.smoke_verdict(case, True, unclosed, True)["problems"]


def test_pod_silent_only_while_running():
    seen: dict = {}
    limit = tm.POD_SILENCE_MINUTES * 60
    assert not tm.pod_silent(seen, "j", "running", 1000.0)  # primera vez: se apunta
    assert not tm.pod_silent(seen, "j", "running", 1000.0 + limit - 1)
    assert tm.pod_silent(seen, "j", "running", 1000.0 + limit + 1)
    # Arrancando no cuenta y borra el registro.
    assert not tm.pod_silent(seen, "j", "launching", 1e9) and "j" not in seen


def test_render_follows_the_thinking_flag():
    train = _train_module()
    seen = {}

    class Tok:
        def apply_chat_template(self, messages, **kwargs):
            seen.update(kwargs)
            return "<bos>x"

    row = {
        "messages": [{"role": "user", "content": "hola"}, {"role": "assistant", "content": "hola"}]
    }
    train.render(Tok(), {**row, "thinking": True}, "gemma-4")
    assert seen["enable_thinking"] is True
    train.render(Tok(), row, "gemma-4")
    assert seen["enable_thinking"] is False


def test_copy_local_inputs(tmp_path):
    inputs, folder = tmp_path / "inputs", tmp_path / "ds"
    inputs.mkdir()
    folder.mkdir()
    (inputs / "distilled.jsonl").write_text("{}\n")
    recipe = {"sources": [{"loader": {"type": "local", "file": "input/distilled.jsonl"}},
                          {"loader": {"type": "jsonl", "file": "data/x.jsonl"}}]}  # fmt: skip
    assert tm.copy_local_inputs(recipe, inputs, folder) == ["distilled.jsonl"]
    assert (folder / "input" / "distilled.jsonl").read_text() == "{}\n"
    for bad in ("../x.jsonl", "input/../../etc/passwd", "otra/x.jsonl"):
        with pytest.raises(tm.TrainingError):
            tm.copy_local_inputs(
                {"sources": [{"loader": {"type": "local", "file": bad}}]}, inputs, folder
            )
    with pytest.raises(tm.TrainingError):
        tm.copy_local_inputs(
            {"sources": [{"loader": {"type": "local", "file": "input/nada.jsonl"}}]}, inputs, folder
        )


def test_open_thought_after_tools_only_in_the_last_model_turn():
    train = _train_module()
    text = (
        "<|turn>model\n<|tool_call>call:a{}<tool_call|><|tool_response>r<tool_response|>hola<turn|>\n"
        "<|turn>user\nmás<turn|>\n"
        "<|turn>model\n<|tool_call>call:a{}<tool_call|><|tool_response>r<tool_response|>"
        "<|tool_call>call:b{}<tool_call|><|tool_response>s<tool_response|>"
        "<|channel>thought\nya razonado<channel|>fin<turn|>\n"
    )
    out = train.open_thought_after_tools(text)
    first, last = out.split("<|turn>user\n")
    assert "<|channel>" not in first  # la historia queda como al servir
    # Tras la 1.ª herramienta del último turno se abre y cierra vacío; tras la 2.ª ya había razonamiento.
    assert last.count(train.EMPTY_THOUGHT) == 1
    assert "<tool_response|>" + train.EMPTY_THOUGHT + "<|tool_call>call:b" in last


def test_unmask_close_after_tools_trains_only_the_closing_token():
    train = _train_module()
    end, empty = 51, [100, 7, 107, 101]  # <tool_response|>, <|channel> thought \n <channel|>
    ids = [105, 50, 9, 51, 100, 7, 107, 101, 30, 105, 100, 7, 107, 101, 31]
    labels = train.mask_sequence(ids, list(ids), empty)
    out = train.unmask_close_after_tools(ids, labels, empty, end)
    assert out[4:8] == [-100, -100, -100, 101]  # tras la herramienta: solo se entrena el cierre
    assert out[10:14] == [-100, -100, -100, -100]  # el del principio del turno sigue enmascarado
