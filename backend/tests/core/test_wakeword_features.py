"""Palabras de activación, segunda tanda en el gestor: casi palabras por LLM,
estimación, umbral servido, probar el modelo, reutilizar muestras y pods."""

from __future__ import annotations

import json
import shutil
import uuid
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from ocabra.core import wakeword_manager as wm
from ocabra.db.wakeword import WakewordJob

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "wakeword"
PARENT = uuid.UUID("11111111-1111-1111-1111-111111111111")
CHILD = uuid.UUID("22222222-2222-2222-2222-222222222222")


class _FakeSession:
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


def _profile(pid, kind="execution", category="llm", base="b"):
    return SimpleNamespace(
        profile_id=pid,
        profile_kind=kind,
        category=category,
        base_model_id=None if kind == "router" else base,
        display_name=None,
        backend=None,
    )


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(wm.settings, "training_data_dir", str(tmp_path))
    monkeypatch.setattr(wm.settings, "wakeword_suggest_model", "")
    manager = wm.WakewordManager(SimpleNamespace(state=SimpleNamespace()))
    for sub in ("samples", "jobs", "served", "tmp"):
        (manager.root / sub).mkdir(parents=True)
    return manager


# ── casi palabras ──


async def test_elige_router_de_chat_recomendado_y_respeta_permisos(manager, monkeypatch):
    profiles = [
        (_profile("zeta-router", "router"), None, None),
        (_profile("recomendado-stt", "router", "stt"), None, None),
        (_profile("recomendado-sota", "router"), None, None),
        (_profile("recomendado-ha-chatbots", "router"), None, None),
        (_profile("gemma"), "llama_cpp", SimpleNamespace(status="loaded")),
    ]

    async def fake_profiles():
        return profiles

    monkeypatch.setattr(manager, "_profiles", fake_profiles)
    assert await manager.suggest_model() == "recomendado-ha-chatbots"
    owner = SimpleNamespace(can_access_model=lambda pid, base: pid in ("recomendado-sota",))
    assert await manager.suggest_model(owner) == "recomendado-sota"
    nobody = SimpleNamespace(can_access_model=lambda *_: False)
    assert await manager.suggest_model(nobody) is None
    # Sin routers: un perfil de chat cargado.
    profiles[:] = profiles[4:]
    assert await manager.suggest_model() == "gemma"
    monkeypatch.setattr(wm.settings, "wakeword_suggest_model", "fijo")
    assert await manager.suggest_model() == "fijo"


class _FakeResponse:
    def __init__(self, status: int, payload: dict) -> None:
        self.status_code = status
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


def _fake_client(response, calls: list):
    class Client:
        def __init__(self, **kwargs):
            calls.append({"init": kwargs})

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json=None):
            calls.append({"url": url, "json": json})
            if isinstance(response, Exception):
                raise response
            return response

    return Client


async def test_casi_palabras_con_las_credenciales_de_quien_pide(manager, monkeypatch):
    import httpx

    async def fake_model(_owner=None):
        return "recomendado-ha-chatbots"

    monkeypatch.setattr(manager, "suggest_model", fake_model)
    content = '```json\n{"suggestions": ["Oye cobra", "oye kabra", "hoy cabra", "oshe cabra"]}\n```'
    calls: list = []
    response = _FakeResponse(200, {"choices": [{"message": {"content": content}}]})
    monkeypatch.setattr(httpx, "AsyncClient", _fake_client(response, calls))
    out = await manager.near_misses(
        phrase="oye cabra",
        language="es",
        variants=["oshe cabra"],
        auth_headers={"authorization": "Bearer sk-x"},
    )
    assert out == {"suggestions": ["oye cobra", "hoy cabra"], "model": "recomendado-ha-chatbots"}
    assert calls[0]["init"]["headers"] == {"authorization": "Bearer sk-x"}
    assert calls[1]["url"] == "/v1/chat/completions"
    assert calls[1]["json"]["model"] == "recomendado-ha-chatbots"


async def test_casi_palabras_errores_claros(manager, monkeypatch):
    import httpx

    with pytest.raises(wm.WakewordError) as exc:
        await manager.near_misses(phrase="x", language="es", auth_headers={})
    assert exc.value.status == 401

    async def no_model(_owner=None):
        return None

    monkeypatch.setattr(manager, "suggest_model", no_model)
    with pytest.raises(wm.WakewordError) as exc:
        await manager.near_misses(phrase="x", language="es", auth_headers={"cookie": "c"})
    assert exc.value.status == 503

    async def model(_owner=None):
        return "m"

    monkeypatch.setattr(manager, "suggest_model", model)
    monkeypatch.setattr(httpx, "AsyncClient", _fake_client(httpx.ReadTimeout("lento"), []))
    with pytest.raises(wm.WakewordError) as exc:
        await manager.near_misses(phrase="x", language="es", auth_headers={"cookie": "c"})
    assert exc.value.status == 504
    busy = _FakeResponse(503, {"error": {"message": "sin VRAM"}})
    monkeypatch.setattr(httpx, "AsyncClient", _fake_client(busy, []))
    with pytest.raises(wm.WakewordError) as exc:
        await manager.near_misses(phrase="x", language="es", auth_headers={"cookie": "c"})
    assert exc.value.status == 503 and "sin VRAM" in str(exc.value)


# ── estimación ──


async def test_estimacion_usa_historia_y_gpu(manager, monkeypatch):
    config = {"sources": {"piper": {"count": 100}, "libritts": {"enabled": False}},
              "train": {"steps": 2800}}  # fmt: skip
    expected = wm_planning_seconds(config)

    async def history():
        return [{"config": config, "gpu": 0, "stage_seconds": {"training": expected * 1.5}}]

    async def states():
        return [SimpleNamespace(index=0, name="NVIDIA GeForce RTX 3060")]

    manager._app.state.gpu_manager = SimpleNamespace(get_all_states=states)
    monkeypatch.setattr(manager, "_history", history)
    out = await manager.estimate(config, 0, "es")
    training = next(s for s in out["stages"] if s["stage"] == "training")
    assert training == {"stage": "training", "seconds": round(expected * 1.5), "basis": "measured"}
    assert out["basis"] == "mixed"


def wm_planning_seconds(config):
    from ocabra.core.wakeword_planning import model_seconds

    return model_seconds(config, "NVIDIA GeForce RTX 3060", 0)["training"]


async def test_eventos_guardan_tiempos_y_cierre_de_ejecucion(manager, monkeypatch):
    job = WakewordJob(id=CHILD, status="preparing", progress=None, report=None)
    monkeypatch.setattr(wm, "AsyncSessionLocal", lambda: _FakeSession({CHILD: job}))
    clock = iter([100.0, 130.0, 400.0])
    monkeypatch.setattr(wm.time, "time", lambda: next(clock))
    await manager._apply_events(CHILD, [{"event": "phase", "phase": "assets"}])
    await manager._apply_events(CHILD, [{"event": "phase", "phase": "generating"}])
    await manager._apply_events(CHILD, [{"event": wm.STAGE_END, "ok": True}], force=True)
    assert job.report["stage_seconds"] == {"assets": 30.0, "generating": 270.0}


# ── umbral servido ──


def _completed(manager) -> WakewordJob:
    job = WakewordJob(
        id=PARENT,
        name="oye",
        wake_word="oye cabra",
        language="es",
        config={},
        status="completed",
        report={"slug": "oye_cabra", "probability_cutoff": 0.98,
                "roc": [{"cutoff": 0.9, "frr": 0.2, "faph": 0.4}]},
        artifacts={"slug": "oye_cabra"},
        public_token="t" * 30,
    )  # fmt: skip
    manifest = {"model": "oye_cabra.tflite",
                "micro": {"probability_cutoff": 0.98, "sliding_window_size": 5}}  # fmt: skip
    served = manager.served_dir(PARENT)
    out = manager.job_dir(PARENT) / "out"
    for folder in (served, out):
        folder.mkdir(parents=True)
        (folder / "oye_cabra.json").write_text(json.dumps(manifest))
        shutil.copy2(FIXTURES / "oye_cabra.tflite", folder / "oye_cabra.tflite")
    return job


async def test_guardar_umbral_reescribe_manifiestos(manager, monkeypatch):
    job = _completed(manager)
    monkeypatch.setattr(wm, "AsyncSessionLocal", lambda: _FakeSession({PARENT: job}))
    row = await manager.set_cutoff(PARENT, 0.9, 3)
    for path in (manager.served_dir(PARENT), manager.job_dir(PARENT) / "out"):
        micro = json.loads((path / "oye_cabra.json").read_text())["micro"]
        assert micro == {"probability_cutoff": 0.9, "sliding_window_size": 3}
    assert row.report["served_cutoff"]["expected_faph"] == 0.4
    assert row.report["probability_cutoff"] == 0.98  # el entrenado no cambia
    # La descarga sirve el fichero reescrito.
    assert (
        json.loads(manager.artifact(row, "json").read_text())["micro"]["sliding_window_size"] == 3
    )
    with pytest.raises(wm.WakewordError):
        await manager.set_cutoff(PARENT, 0.3)
    job.status = "failed"
    with pytest.raises(wm.WakewordError) as exc:
        await manager.set_cutoff(PARENT, 0.9)
    assert exc.value.status == 409


# ── probar el modelo ──


async def test_probar_el_modelo_con_un_audio(manager, monkeypatch):
    pytest.importorskip("ai_edge_litert")
    pytest.importorskip("pymicro_features")
    job = _completed(manager)

    async def fake_get(_jid):
        return job

    async def fake_convert(src, dest, max_seconds):
        shutil.copy2(src, dest)
        with wave.open(str(dest)) as handle:
            return handle.getnframes() / handle.getframerate()

    monkeypatch.setattr(manager, "get_job", fake_get)
    monkeypatch.setattr(wm, "convert_to_wav16k", fake_convert)
    result = await manager.test_model(PARENT, FIXTURES / "positive_piper.wav")
    assert result["cutoff"] == 0.98 and result["window"] == 5
    assert result["detections"] and result["max_smoothed"] >= 0.98
    quiet = await manager.test_model(PARENT, FIXTURES / "near_miss_piper.wav")
    assert quiet["detections"] == []

    async def too_long(src, dest, max_seconds):
        return 16.0

    monkeypatch.setattr(wm, "convert_to_wav16k", too_long)
    with pytest.raises(wm.WakewordError, match="15 s"):
        await manager.test_model(PARENT, FIXTURES / "positive_piper.wav")


# ── reutilizar muestras ──

CONFIG = {
    "phrases": ["oye cabra"],
    "sources": {"piper": {"enabled": True, "count": 200}, "libritts": {"enabled": False},
                "user_sets": []},
    "negatives": {"ambient_sets": []},
    "train": {"steps": 1500},
}  # fmt: skip


def _parent_folder(manager, user_set: uuid.UUID) -> Path:
    folder = manager.job_dir(PARENT)
    samples = folder / "samples"
    for sub in ("seen", "holdout", "adversarial", f"user/{user_set}", "_ambient_test"):
        (samples / sub).mkdir(parents=True)
    (samples / "seen" / "piper_00000.wav").write_bytes(b"RIFF1")
    (samples / "seen" / "usr-1111-t1_0000.wav").write_bytes(b"USER")
    (samples / "user" / str(user_set) / "t1.wav").write_bytes(b"USER")
    (samples / ".ok").touch()
    for name in ("positive", "adversarial", "speech_es"):
        (folder / "features" / name).mkdir(parents=True)
        (folder / "features" / name / "data").write_bytes(b"x")
        (folder / "features" / name / ".ok").touch()
    (folder / "trained").mkdir()
    return folder


async def test_iterar_reutiliza_muestras_y_caracteristicas(manager, monkeypatch, tmp_path):
    user_set = uuid.uuid4()
    manager.sample_dir(user_set).mkdir(parents=True)
    (manager.sample_dir(user_set) / "t1.wav").write_bytes(b"USER")
    config = json.loads(json.dumps(CONFIG))
    config["sources"]["user_sets"] = [str(user_set)]
    parent = WakewordJob(id=PARENT, wake_word="oye cabra", language="es", config=config,
                         status="completed")  # fmt: skip
    _parent_folder(manager, user_set)

    async def fake_get(jid):
        return {PARENT: parent}[jid]

    monkeypatch.setattr(manager, "get_job", fake_get)
    monkeypatch.setattr(wm, "SCRIPTS_DIR", tmp_path / "noscripts")
    child_cfg = {**config, "train": {"steps": 5000}, "reuse_samples_from": str(PARENT)}
    child = WakewordJob(id=CHILD, wake_word="oye cabra", language="es", config=child_cfg)
    folder = await manager.prepare_folder(child)
    samples = folder / "samples"
    assert (samples / ".ok").exists() and (samples / ".replace_user").exists()
    copied = samples / "seen" / "piper_00000.wav"
    original = manager.job_dir(PARENT) / "samples" / "seen" / "piper_00000.wav"
    assert copied.read_bytes() == b"RIFF1" and copied.stat().st_ino == original.stat().st_ino
    assert not (samples / "_ambient_test").exists()
    assert (samples / "user" / str(user_set) / "t1.wav").exists()  # las pone el gestor
    for name in ("positive", "adversarial", "speech_es"):
        assert (folder / "features" / name / ".ok").exists()
    assert not (folder / "trained").exists()

    # Una toma nueva en el conjunto: las características positivas no sirven.
    (manager.sample_dir(user_set) / "t2.wav").write_bytes(b"USER2")
    other = WakewordJob(id=uuid.uuid4(), wake_word="oye cabra", language="es", config=child_cfg)
    folder2 = await manager.prepare_folder(other)
    assert not (folder2 / "features" / "positive").exists()
    assert (folder2 / "features" / "adversarial" / ".ok").exists()

    # Más Piper: se copian pero se rellenan (sin .ok) y sin características.
    more = json.loads(json.dumps(child_cfg))
    more["sources"]["piper"]["count"] = 400
    third = WakewordJob(id=uuid.uuid4(), wake_word="oye cabra", language="es", config=more)
    folder3 = await manager.prepare_folder(third)
    assert (folder3 / "samples" / "seen" / "piper_00000.wav").exists()
    assert not (folder3 / "samples" / ".ok").exists()
    assert not (folder3 / "features").exists()

    # Otra frase: nada.
    changed = {**child_cfg, "phrases": ["hola cabra"]}
    fourth = WakewordJob(id=uuid.uuid4(), wake_word="hola cabra", language="es", config=changed)
    folder4 = await manager.prepare_folder(fourth)
    assert not (folder4 / "samples" / "seen").exists()


async def test_iterar_apunta_al_padre_por_defecto(manager, monkeypatch):
    parent = WakewordJob(id=PARENT, name="p", wake_word="oye cabra", language="es",
                         config=dict(CONFIG, reuse_samples_from="otro"), gpu=0)  # fmt: skip
    created: list = []

    async def fake_get(_jid):
        return parent

    async def fake_create(data, user_id, parent_id=None, owner=None):
        created.append(data)
        return data

    monkeypatch.setattr(manager, "get_job", fake_get)
    monkeypatch.setattr(manager, "create_job", fake_create)
    await manager.iterate_job(PARENT, {"config": {"train": {"steps": 9}}}, None)
    assert created[-1]["config"]["reuse_samples_from"] == str(PARENT)
    await manager.iterate_job(PARENT, {"config": {"reuse_samples_from": None}}, None)
    assert created[-1]["config"]["reuse_samples_from"] is None


async def test_comprobar_reutilizacion_al_crear(manager, monkeypatch):
    async def fake_get(jid):
        if jid != PARENT:
            raise wm.WakewordError("Trabajo no encontrado", 404)
        return SimpleNamespace(id=PARENT)

    monkeypatch.setattr(manager, "get_job", fake_get)
    config = {"reuse_samples_from": None}
    await manager._check_reuse(config)
    assert "reuse_samples_from" not in config
    config = {"reuse_samples_from": str(PARENT)}
    await manager._check_reuse(config)
    with pytest.raises(wm.WakewordError):
        await manager._check_reuse({"reuse_samples_from": "no-es-uuid"})
    with pytest.raises(wm.WakewordError):
        await manager._check_reuse({"reuse_samples_from": str(CHILD)})


# ── pods ──


async def test_paquete_para_pod_del_gestor(manager, monkeypatch, tmp_path):
    import tarfile

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "wakeword_train.py").write_text("print()")
    monkeypatch.setattr(wm, "SCRIPTS_DIR", scripts)
    job = WakewordJob(id=CHILD, name="x", wake_word="oye cabra", language="es", config={})

    async def fake_get(_jid):
        return job

    monkeypatch.setattr(manager, "get_job", fake_get)
    info = await manager.pod_bundle(CHILD)
    with tarfile.open(info["path"]) as archive:
        assert {"wakeword_train.py", "job.json", "bundle.json"} <= set(archive.getnames())
