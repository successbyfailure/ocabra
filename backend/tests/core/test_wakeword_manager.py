"""Palabras de activación: job.json, eventos, docker-agent, subidas y ruta pública."""

from __future__ import annotations

import asyncio
import io
import json
import uuid
import wave
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from ocabra.core import wakeword_manager as wm
from ocabra.db.wakeword import WakewordJob, WakewordSampleSet

JOB_ID = "12345678-1234-1234-1234-123456789abc"
KEY = "sk-ocabra-" + "a" * 32


def _wav(path: Path, seconds: float, rate: int = 16000) -> Path:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * int(rate * seconds))
    return path


class _FakeSession:
    """Lo justo de AsyncSession para el gestor: ``get``, ``commit``, ``refresh``."""

    def __init__(self, rows: dict) -> None:
        self.rows = rows

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, _model, ident):
        return self.rows.get(ident)

    async def commit(self):
        return None

    async def refresh(self, _row):
        return None


class _FakeRows:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return self._rows


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(wm.settings, "training_data_dir", str(tmp_path))
    manager = wm.WakewordManager(SimpleNamespace(state=SimpleNamespace()))
    for sub in ("samples", "jobs", "served", "tmp"):
        (manager.root / sub).mkdir(parents=True)
    return manager


async def test_reinicio_reanuda_preparacion_pero_no_entrenamiento(manager, monkeypatch):
    preparing = WakewordJob(
        status="preparing",
        phase="clones",
        progress={"done": 75, "total": 2620},
        started_at=wm.datetime.now(wm.UTC),
    )
    training = WakewordJob(status="training", phase="training")
    # 08/12: esperaba la GPU (TensorFlow sin empezar): se reanuda, no falla
    reserving = WakewordJob(status="training", phase="reserving")

    class Session(_FakeSession):
        async def execute(self, _query):
            return _FakeRows([preparing, training, reserving])

    monkeypatch.setattr(wm, "AsyncSessionLocal", lambda: Session({}))

    await manager._recover()

    assert preparing.status == "queued"
    assert preparing.started_at is None and preparing.finished_at is None
    assert preparing.progress["done"] == 75
    assert "reanudará sola" in preparing.progress["waiting"]["reason"]
    assert reserving.status == "queued" and reserving.phase is None
    assert training.status == "failed"
    assert "reinició durante el entrenamiento" in training.error
    assert manager._wake.is_set()


# ── job.json y eventos ──


def test_job_json_para_el_entrenador():
    job = WakewordJob(
        id=uuid.UUID(JOB_ID),
        name="Oye Cabra v2",
        wake_word="oye cabra",
        language="es",
        config={
            "phrases": ["oye cabra"],
            "sources": {"piper": {"enabled": True, "count": 3000}, "user_sets": ["x"]},
            "target_faph": 0.5,
            # No puede pisar la identidad del trabajo.
            "wake_word": "otra",
            "id": "otro",
        },
    )
    spec = wm.build_job_file(job)
    assert spec["id"] == JOB_ID and spec["name"] == "Oye Cabra v2"
    assert spec["wake_word"] == "oye cabra" and spec["language"] == "es"
    assert spec["phrases"] == ["oye cabra"] and spec["target_faph"] == 0.5
    assert spec["sources"]["piper"]["count"] == 3000


def test_eventos_fase_progreso_curva_informe_y_error():
    job = WakewordJob(status="training", progress=None, curve=None, report=None)
    wm.apply_event(job, {"event": "phase", "phase": "training", "total_steps": 25000})
    assert job.phase == "training" and job.progress == {"total_steps": 25000}
    assert job.status == "training"
    wm.apply_event(
        job,
        {"event": "progress", "step": 100, "loss": 0.5, "recall": 0.9, "ambient_faph": 1.5},
    )
    wm.apply_event(job, {"event": "progress", "step": 200, "loss": float("nan"), "recall": 0.95})
    assert job.curve["loss"] == [[100, 0.5]]
    assert job.curve["recall"] == [[100, 0.9], [200, 0.95]]
    assert job.curve["ambient_faph"] == [[100, 1.5]]
    assert job.progress["step"] == 200 and job.progress["loss"] is None
    wm.apply_event(job, {"event": "metric", "voices": ["a"]})
    wm.apply_event(job, {"event": "done", "report": {"slug": "oye_cabra", "expected_faph": 0.4}})
    assert job.report == {"voices": ["a"], "slug": "oye_cabra", "expected_faph": 0.4}
    wm.apply_event(job, {"event": "error", "message": "x" * 5000})
    assert len(job.error) == 4000


def test_la_subtarea_no_pasa_a_la_etapa_siguiente():
    job = WakewordJob(status="preparing", progress=None, curve=None, report=None)
    wm.apply_event(job, {"event": "phase", "phase": "clones"})
    wm.apply_event(
        job,
        {
            "event": "progress",
            "stage": "clones",
            "done": 50,
            "total": 120,
            "task": 2,
            "tasks": 3,
            "task_label": "Clones de prueba",
        },
    )
    assert job.progress["task"] == 2 and job.progress["task_label"] == "Clones de prueba"
    wm.apply_event(job, {"event": "phase", "phase": "filtering"})
    assert "task" not in job.progress and "tasks" not in job.progress
    assert "task_label" not in job.progress and job.progress["done"] == 50


def test_mezcla_profunda_para_iterar():
    base = {"sources": {"piper": {"count": 3000, "enabled": True}}, "target_faph": 0.5}
    merged = wm.deep_merge(base, {"sources": {"piper": {"count": 6000}}, "target_faph": 0.3})
    assert merged == {"sources": {"piper": {"count": 6000, "enabled": True}}, "target_faph": 0.3}
    assert base["sources"]["piper"]["count"] == 3000


# ── docker-agent ──


def test_argv_de_preparar_y_entrenar(monkeypatch):
    from ocabra.docker_agent import ops

    monkeypatch.setattr(ops.settings, "hf_token", "")
    monkeypatch.setattr(ops.settings, "wakeword_cache_host_dir", "")
    monkeypatch.setattr(ops.settings, "wakeword_training_image", "ocabra-wakeword-trainer:latest")
    monkeypatch.setattr(ops.settings, "wakeword_tf_memory_mb", 4096)
    prep = ops._wakeword_argv("wakeword-prepare", JOB_ID, None, "/srv/t", "apicontainer")
    assert prep[:3] == ["docker", "run", "--rm"] and "--shm-size=8g" in prep
    assert "--gpus" not in prep and "CUDA_VISIBLE_DEVICES=" in prep
    assert "--network=container:apicontainer" in prep
    assert "OCABRA_API_URL=http://127.0.0.1:8000" in prep and "OCABRA_API_KEY" in prep
    assert f"/srv/t/wakeword/jobs/{JOB_ID}:/work" in prep
    assert "/srv/t/cache/wakeword:/cache/wakeword" in prep
    assert "WAKEWORD_CACHE=/cache/wakeword" in prep and "TQDM_DISABLE=1" in prep
    assert prep[-5:] == [
        "/work/wakeword_train.py",
        "--job",
        "/work/job.json",
        "--stop-after",
        "generating",
    ]
    assert "ocabra-wakeword-trainer:latest" in prep

    monkeypatch.setattr(ops.settings, "wakeword_cache_host_dir", "/mnt/big/wakeword")
    train = ops._wakeword_argv("wakeword-train", JOB_ID, 1, "/srv/t", None)
    assert "device=1" in train and "WAKEWORD_TF_MEMORY_MB=4096" in train
    assert not any(a.startswith("--network") for a in train)
    assert "OCABRA_API_KEY" not in train
    assert "/mnt/big/wakeword:/cache/wakeword" in train
    assert train[-3:] == ["/work/wakeword_train.py", "--job", "/work/job.json"]


async def test_la_clave_va_por_entorno_y_no_en_la_linea_de_ordenes(monkeypatch):
    from ocabra.docker_agent import ops

    seen: dict = {}

    async def fake_attached(argv, name, *, env=None):
        seen.update(argv=argv, name=name, env=env)
        yield f"{ops.EXIT_MARKER}0"

    async def fake_api():
        return "apicontainer"

    async def fake_mount(_dest):
        return "/srv/t"

    monkeypatch.setattr(ops, "_attached_container", fake_attached)
    monkeypatch.setattr(ops, "_api_container", fake_api)
    monkeypatch.setattr(ops, "_api_mount_source", fake_mount)
    monkeypatch.setattr(ops.settings, "hf_token", "")
    lines = [
        line
        async for line in ops.stream(
            "training.run", {"kind": "wakeword-prepare", "id": JOB_ID, "api_key": KEY}
        )
    ]
    assert lines == [f"{ops.EXIT_MARKER}0"]
    assert seen["env"] == {"OCABRA_API_KEY": KEY}
    assert not any(KEY in a for a in seen["argv"])
    assert seen["name"] == "ocabra-wakeword-prepare-12345678"


async def test_wakeword_rechaza_argumentos_fuera_de_lo_permitido():
    from ocabra.docker_agent import ops

    async def first(gen):
        async for line in gen:
            return line

    for args in (
        {"kind": "wakeword-prepare", "id": JOB_ID},
        {"kind": "wakeword-prepare", "id": JOB_ID, "api_key": ""},
        {"kind": "wakeword-prepare", "id": JOB_ID, "api_key": "a b; rm -rf /" * 3},
        {"kind": "wakeword-train", "id": JOB_ID, "gpu": "all"},
        {"kind": "wakeword-train", "id": "../../etc", "gpu": 0},
        {"kind": "wakeword-shell", "id": JOB_ID},
    ):
        with pytest.raises(ops.OpError) as info:
            await first(ops.stream("training.run", args))
        assert KEY not in str(info.value)


def test_los_tipos_lora_no_cambian():
    from ocabra.docker_agent import ops

    assert set(ops._TRAINING_KINDS) == {"job", "validate", "dataset"}


# ── nombres, ZIP y conversión ──


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("toma 1.mp3", "toma-1.wav"),
        ("../../etc/passwd", "passwd.wav"),
        ("..\\..\\win.ini", "win.wav"),
        ("/abs/path/x.webm", "x.wav"),
        ("..", "toma.wav"),
        ("", "toma.wav"),
        ("ñandú.ogg", "and.wav"),
    ],
)
def test_nombres_de_toma_seguros(original, expected):
    name = wm.safe_sample_name(original)
    assert name == expected
    assert wm.valid_sample_name(name)


@pytest.mark.parametrize("name", ["../x.wav", "a/b.wav", ".hidden.wav", "x.mp3", "..wav", ""])
def test_nombres_no_validos(name):
    assert not wm.valid_sample_name(name)


def test_zip_sin_rutas_y_con_tope(tmp_path):
    archive = tmp_path / "in.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../../evil.wav", b"RIFF")
        handle.writestr("dir/ok.mp3", b"ID3")
        handle.writestr("notes.txt", b"hola")
        handle.writestr("__MACOSX/._ok.mp3", b"x")
    dest = tmp_path / "out"
    dest.mkdir()
    files = wm.unzip_audio(archive, dest)
    assert [f.parent for f in files] == [dest, dest]
    assert {f.with_suffix(f.suffix + ".name").read_text() for f in files} == {
        "../../evil.wav",
        "dir/ok.mp3",
    }
    assert not (tmp_path / "evil.wav").exists()

    big = tmp_path / "big.zip"
    with zipfile.ZipFile(big, "w", zipfile.ZIP_DEFLATED) as handle:
        handle.writestr("a.wav", b"\x00" * 10_000)
    with pytest.raises(wm.WakewordError):
        wm.unzip_audio(big, dest, limit_bytes=1000)
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"no es un zip")
    with pytest.raises(wm.WakewordError):
        wm.unzip_audio(bad, dest)


async def test_conversion_con_ffmpeg(tmp_path, monkeypatch):
    calls: list[tuple] = []

    class _Proc:
        def __init__(self, code):
            self.returncode = code

        async def communicate(self):
            return b"", b"Invalid data found when processing input"

    async def fake_exec(*argv, **_kw):
        calls.append(argv)
        if "bad" in argv[argv.index("-i") + 1]:
            return _Proc(1)
        _wav(Path(argv[-1]), 1.5)
        return _Proc(0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    seconds = await wm.convert_to_wav16k(tmp_path / "in.mp3", tmp_path / "out.wav", 30)
    assert seconds == 1.5
    argv = calls[0]
    assert argv[0] == "ffmpeg" and "-nostdin" in argv
    assert argv[argv.index("-ar") + 1] == "16000" and argv[argv.index("-ac") + 1] == "1"
    assert argv[argv.index("-sample_fmt") + 1] == "s16"
    with pytest.raises(wm.WakewordError, match="Invalid data"):
        await wm.convert_to_wav16k(tmp_path / "bad.mp3", tmp_path / "bad.wav", 30)


async def test_subida_convierte_rechaza_largas_y_cuenta(manager, tmp_path, monkeypatch):
    set_id = uuid.uuid4()
    row = WakewordSampleSet(id=set_id, name="casa", kind="positive", speakers=[])
    refreshed: list[dict] = []

    async def fake_get(_sid):
        return row

    async def fake_refresh(_sid, index):
        refreshed.append(dict(index))

    async def fake_convert(src, dest, _limit):
        seconds = 45.0 if "larga" in src.name or "larga" in str(src) else 1.2
        _wav(dest, 0.1)
        return seconds

    monkeypatch.setattr(manager, "get_sample_set", fake_get)
    monkeypatch.setattr(manager, "_refresh_set", fake_refresh)
    monkeypatch.setattr(wm, "convert_to_wav16k", fake_convert)

    a = tmp_path / "a.mp3"
    a.write_bytes(b"x")
    larga = tmp_path / "larga.mp3"
    larga.write_bytes(b"x")
    txt = tmp_path / "x.txt"
    txt.write_bytes(b"x")
    archive = tmp_path / "z.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../../toma.wav", b"x")
    result = await manager.add_files(
        set_id,
        [("../../a.mp3", a), ("larga.mp3", larga), ("x.txt", txt), ("z.zip", archive)],
        "Javi",
    )
    names = [item["name"] for item in result["added"]]
    assert names == ["a.wav", "toma.wav"]
    reasons = {item["name"]: item["reason"] for item in result["rejected"]}
    assert "30 s" in reasons["larga.mp3"] and "Formato" in reasons["x.txt"]
    folder = manager.sample_dir(set_id)
    assert sorted(p.name for p in folder.glob("*.wav")) == ["a.wav", "toma.wav"]
    assert refreshed[-1]["a.wav"]["speaker"] == "Javi"
    # Nombre repetido: no pisa la toma anterior.
    again = await manager.add_files(set_id, [("a.mp3", a)], None)
    assert again["added"][0]["name"] == "a-2.wav"
    # Las tomas se leen y borran solo por nombre válido.
    with pytest.raises(wm.WakewordError) as info:
        await manager.sample_file(set_id, "../index.json")
    assert info.value.status == 400
    assert (await manager.sample_file(set_id, "a.wav")).name == "a.wav"
    # Nada queda en tmp.
    assert list((manager.root / "tmp").iterdir()) == []


# ── resultado y ruta pública ──


def _finished_job(manager, report: dict, files=True) -> WakewordJob:
    job = WakewordJob(
        id=uuid.UUID(JOB_ID),
        name="oye",
        wake_word="oye cabra",
        language="es",
        config={"target_faph": 0.5},
        status="training",
        report=None,
    )
    out = manager.job_dir(job.id) / "out"
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(report))
    if files:
        (out / "oye_cabra.tflite").write_bytes(b"\x01" * 2048)
        (out / "oye_cabra.json").write_text(json.dumps({"model": "oye_cabra.tflite"}))
    return job


async def test_finalizar_copia_el_resultado_y_da_token(manager, monkeypatch):
    job = _finished_job(manager, {"slug": "oye_cabra", "probability_cutoff": 0.97, "roc": []})
    monkeypatch.setattr(wm, "AsyncSessionLocal", lambda: _FakeSession({job.id: job}))
    await manager._finalize(job.id, ok=True, error=None)
    assert job.status == "completed" and job.phase is None and job.finished_at
    assert job.artifacts["slug"] == "oye_cabra" and job.artifacts["tflite_kb"] == 2.0
    assert job.public_token and len(job.public_token) >= 32
    served = manager.served_dir(job.id)
    assert (served / "oye_cabra.tflite").is_file() and (served / "oye_cabra.json").is_file()

    path = await manager.public_file(job.id, job.public_token, "oye_cabra.json")
    assert path == served / "oye_cabra.json"
    for token, name in (
        ("malo", "oye_cabra.json"),
        ("", "oye_cabra.json"),
        (job.public_token, "otro.json"),
        (job.public_token, "../report.json"),
        (job.public_token, "oye_cabra.wav"),
    ):
        with pytest.raises(wm.WakewordError) as info:
            await manager.public_file(job.id, token, name)
        assert info.value.status == 404
    data = manager.artifacts_zip(job)
    assert set(zipfile.ZipFile(io.BytesIO(data)).namelist()) == {
        "oye_cabra.tflite",
        "oye_cabra.json",
        "report.json",
    }


async def test_finalizar_sin_ficheros_falla(manager, monkeypatch):
    job = _finished_job(manager, {"slug": "oye_cabra"}, files=False)
    monkeypatch.setattr(wm, "AsyncSessionLocal", lambda: _FakeSession({job.id: job}))
    await manager._finalize(job.id, ok=True, error=None)
    assert job.status == "failed" and "oye_cabra.tflite" in job.error
    assert job.public_token is None


async def test_un_trabajo_cancelado_no_se_reabre(manager, monkeypatch):
    job = _finished_job(manager, {"slug": "oye_cabra"})
    job.status = "cancelled"
    monkeypatch.setattr(wm, "AsyncSessionLocal", lambda: _FakeSession({job.id: job}))
    assert await manager._set(job.id, status="training") is None
    await manager._finalize(job.id, ok=True, error=None)
    assert job.status == "cancelled" and job.public_token is None


def test_token_en_tiempo_constante():
    assert wm.token_matches("abc", "abc")
    assert not wm.token_matches("abc", "abd")
    assert not wm.token_matches(None, "abc")
    assert not wm.token_matches("abc", "")


async def test_carpeta_del_trabajo(manager, monkeypatch, tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "wakeword_train.py").write_text("print('hola')")
    (scripts / "wakeword_voices.py").write_text("")
    monkeypatch.setattr(wm, "SCRIPTS_DIR", scripts)
    user_set, ambient_set = uuid.uuid4(), uuid.uuid4()
    for set_id in (user_set, ambient_set):
        manager.sample_dir(set_id).mkdir(parents=True)
        _wav(manager.sample_dir(set_id) / "t1.wav", 0.5)
        (manager.sample_dir(set_id) / "index.json").write_text("{}")
    job = WakewordJob(
        id=uuid.UUID(JOB_ID),
        name="oye",
        wake_word="oye cabra",
        language="es",
        config={
            "sources": {"user_sets": [str(user_set)]},
            "negatives": {"ambient_sets": [str(ambient_set)]},
        },
    )
    folder = await manager.prepare_folder(job)
    assert (folder / "wakeword_train.py").is_file() and (folder / "wakeword_voices.py").is_file()
    assert (folder / "samples" / "user" / str(user_set) / "t1.wav").is_file()
    assert (folder / "samples" / "ambient" / str(ambient_set) / "t1.wav").is_file()
    assert not (folder / "samples" / "user" / str(user_set) / "index.json").exists()
    assert json.loads((folder / "job.json").read_text())["wake_word"] == "oye cabra"
    assert (folder / "out").is_dir()


# ── catálogo ──


def test_catalogo_de_recursos(tmp_path):
    (tmp_path / "negatives" / "speech").mkdir(parents=True)
    for name in ("speech", "dinner_party", "no_speech", "dinner_party_eval"):
        (tmp_path / "negatives" / name).mkdir(parents=True, exist_ok=True)
        (tmp_path / "negatives" / name / ".ok").write_text("")
    (tmp_path / "refs" / "mls").mkdir(parents=True)
    (tmp_path / "refs" / "mls" / "index.json").write_text("[]")
    catalog = wm.resources_catalog("es", tmp_path)
    voices = {v["id"] for v in catalog["piper"]["voices"]}
    assert "es_ES-davefx-medium" in voices and "es_AR-daniela-high" in voices
    assert not voices & set(wm.BROKEN_PIPER_VOICES)
    corpora = {c["id"]: c for c in catalog["corpora"]}
    assert set(corpora) == {"mls", "voxpopuli", "google-ar", "google-cl", "google-co"}
    assert corpora["mls"]["cached"] is True and corpora["voxpopuli"]["cached"] is False
    negatives = {n["id"]: n for n in catalog["negatives"]}
    assert negatives["microwakeword"]["cached"] is True
    assert negatives["microwakeword"]["non_commercial"] is True
    assert negatives["mls_speech"]["cached"] is False
    assert all("markers" not in n for n in catalog["negatives"])
    unknown = wm.resources_catalog("es", None)
    assert all(n["cached"] is None for n in unknown["negatives"])
    assert all(c["cached"] is None for c in unknown["corpora"])
    assert wm.resources_catalog("xx", None)["piper"]["voices"] == []


def test_motores_de_clonacion():
    assert wm.is_clone_engine("qwen3-tts-1.7b-base", "tts", "tts/Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    assert not wm.is_clone_engine(
        "qwen3-tts-1.7b-customvoice", "tts", "tts/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    )
    assert wm.is_clone_engine(
        "chatterbox-multilingual", "chatterbox", "chatterbox/ResembleAI/chatterbox-multilingual"
    )
    assert not wm.is_clone_engine(
        "chatterbox-turbo", "chatterbox", "chatterbox/ResembleAI/chatterbox-turbo"
    )
    assert not wm.is_clone_engine("piper-es-es-davefx-medium", "piper", "piper/x")


def test_yaml_de_esphome():
    assert "model: https://h/wakewords/x/t/oye.json" in wm.esphome_yaml(
        "https://h/wakewords/x/t/oye.json"
    )


# ── docker-agent caído al arrancar ──


def _wire_run(manager, monkeypatch, error):
    """``_run`` con todo simulado salvo el manejo de errores; ``error`` sale del
    flujo de la preparación. Devuelve (sets, finals)."""
    job = SimpleNamespace(id=None, gpu=None, config={})
    sets: list[dict] = []
    finals: list[dict] = []

    async def claim(_id):
        return job

    async def prepare(_job):
        return manager.root / "jobs"

    async def mint(_job):
        return "k", uuid.uuid4()

    async def nothing(*a, **k):
        return None

    async def stream(*a, **k):
        raise error

    async def record_set(_id, **fields):
        sets.append(fields)
        return job

    async def finalize(_id, **kwargs):
        finals.append(kwargs)

    monkeypatch.setattr(wm, "AGENT_RETRY_S", 0)
    monkeypatch.setattr(manager, "_claim", claim)
    monkeypatch.setattr(manager, "prepare_folder", prepare)
    monkeypatch.setattr(manager, "_mint_job_key", mint)
    monkeypatch.setattr(manager, "_revoke_key", nothing)
    monkeypatch.setattr(manager, "_apply_events", nothing)
    monkeypatch.setattr(manager, "_stream", stream)
    monkeypatch.setattr(manager, "_set", record_set)
    monkeypatch.setattr(manager, "_finalize", finalize)
    return sets, finals


async def test_una_preparacion_cortada_vuelve_a_la_cola_hasta_el_tope(manager, monkeypatch):
    """07/12: al reiniciar el api el flujo se cortó antes de que llegara la
    cancelación y el trabajo de Turri quedó fallido con 1.975 clones hechos."""
    from ocabra.core import docker_ops

    cut = docker_ops.AgentUnavailable("docker agent stream for training.run was cut")
    sets, finals = _wire_run(manager, monkeypatch, cut)
    job_id = uuid.uuid4()
    for _ in range(wm.MAX_CUT_RETRIES):
        await manager._run(job_id)
    assert finals == []
    assert sum(1 for f in sets if f.get("status") == "queued") == wm.MAX_CUT_RETRIES
    await manager._run(job_id)  # un corte que se repite acaba fallando
    assert len(finals) == 1 and finals[0]["ok"] is False


async def test_sin_docker_agent_el_trabajo_vuelve_a_la_cola(manager, monkeypatch):
    """07/12: un despliegue recreó docker-agent justo cuando arrancaba el trabajo
    de otro usuario y falló sin llegar a empezar. Ahora vuelve a la cola."""
    from ocabra.core import docker_ops

    job_id = uuid.uuid4()
    job = SimpleNamespace(id=job_id, gpu=None, config={})
    sets: list[dict] = []
    finals: list[dict] = []

    async def claim(_id):
        return job

    async def prepare(_job):
        return manager.root / "jobs"

    async def mint(_job):
        return "k", uuid.uuid4()

    async def nothing(*a, **k):
        return None

    async def stream(*a, **k):
        raise docker_ops.AgentNotStarted("docker agent stream for training.run unavailable")

    async def record_set(_id, **fields):
        sets.append(fields)
        return job

    async def finalize(_id, **kwargs):
        finals.append(kwargs)

    monkeypatch.setattr(wm, "AGENT_RETRY_S", 0)
    monkeypatch.setattr(manager, "_claim", claim)
    monkeypatch.setattr(manager, "prepare_folder", prepare)
    monkeypatch.setattr(manager, "_mint_job_key", mint)
    monkeypatch.setattr(manager, "_revoke_key", nothing)
    monkeypatch.setattr(manager, "_apply_events", nothing)
    monkeypatch.setattr(manager, "_stream", stream)
    monkeypatch.setattr(manager, "_set", record_set)
    monkeypatch.setattr(manager, "_finalize", finalize)
    await manager._run(job_id)
    assert finals == []
    assert {"status": "queued", "phase": None, "started_at": None} in sets


def test_un_stream_cortado_no_es_lo_mismo_que_uno_que_no_empezo():
    from ocabra.core import docker_ops

    assert issubclass(docker_ops.AgentNotStarted, docker_ops.AgentUnavailable)


def test_mejoras_del_entrenador_desde_un_trabajo():
    assert wm.trainer_updates({}) and wm.trainer_updates({})[0]["version"] == 2
    assert wm.trainer_updates({}) == wm.trainer_updates({"_trainer": 1})
    assert wm.trainer_updates({"_trainer": wm.TRAINER_VERSION}) == []
    assert all("text" in u and "needs_user_takes" in u for u in wm.trainer_updates(None))


def _parent_with_features(manager, trainer: int, user_files: dict[str, bytes]):
    parent = WakewordJob(
        id=uuid.uuid4(),
        wake_word="oye cabra",
        language="es",
        config={"phrases": ["oye cabra"], "_trainer": trainer, "sources": {"user_sets": []}},
        status="completed",
    )
    root = manager.job_dir(parent.id)
    samples = root / "samples"
    samples.mkdir(parents=True)
    (samples / ".ok").write_text("")
    for name, data in user_files.items():
        path = samples / "user" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for feat in ("positive", "adversarial", "user_positive", "speech_es"):
        (root / "features" / feat).mkdir(parents=True)
        (root / "features" / feat / ".ok").write_text("")
    return parent


def test_mejorar_con_tomas_nuevas_reutiliza_lo_sintetico_desde_el_entrenador_3(manager):
    """Vuestras tomas van en características propias: al añadir más solo se
    rehacen esas (antes se rehacían todas las positivas, miles de sintéticas)."""
    set_id = uuid.uuid4()
    child_cfg = {"phrases": ["oye cabra"], "sources": {"user_sets": [str(set_id)]}}
    # El conjunto del usuario ahora tiene una toma más que lo que usó el anterior.
    folder = manager.sample_dir(set_id)
    folder.mkdir(parents=True)
    (folder / "a.wav").write_bytes(b"x" * 10)
    (folder / "b.wav").write_bytes(b"y" * 10)

    new = _parent_with_features(manager, 3, {f"{set_id}/a.wav": b"x" * 10})
    plan = manager._reuse_decision(new, (child_cfg, "oye cabra", "es"), child_cfg)
    assert "positive" in plan["features"] and "adversarial" in plan["features"]
    assert "user_positive" not in plan["features"]

    old = _parent_with_features(manager, 1, {f"{set_id}/a.wav": b"x" * 10})
    plan = manager._reuse_decision(old, (child_cfg, "oye cabra", "es"), child_cfg)
    assert "positive" not in plan["features"]  # llevaba las tomas mezcladas
