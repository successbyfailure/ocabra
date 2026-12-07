"""Rutas de palabras de activación: pública para ESPHome, subidas, recursos y forma del trabajo."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ocabra.api._deps_auth import UserContext, get_current_user
from ocabra.core import wakeword_manager as wm
from ocabra.db.wakeword import WakewordJob, WakewordSampleSet

JOB_ID = uuid.UUID("12345678-1234-1234-1234-123456789abc")


@pytest.fixture
def setup(tmp_path, monkeypatch):
    from ocabra.api.internal.wakeword import public_router, router

    monkeypatch.setattr(wm.settings, "training_data_dir", str(tmp_path))
    monkeypatch.setattr(wm.settings, "wakeword_public_base_url", "")
    app = FastAPI()
    app.include_router(router, prefix="/ocabra")
    app.include_router(public_router)
    app.dependency_overrides[get_current_user] = lambda: UserContext(
        user_id=None, username="admin", role="model_manager"
    )
    manager = wm.WakewordManager(app)
    for sub in ("samples", "jobs", "served", "tmp"):
        (manager.root / sub).mkdir(parents=True)
    app.state.wakeword_manager = manager
    return app, manager


def _completed(manager) -> WakewordJob:
    job = WakewordJob(
        id=JOB_ID,
        name="oye",
        wake_word="oye cabra",
        language="es",
        config={"target_faph": 0.5},
        status="completed",
        report={"slug": "oye_cabra", "roc": [{"cutoff": 0.9, "frr": 0.1, "faph": 0.3}]},
        artifacts={"slug": "oye_cabra"},
        public_token="tok_" + "x" * 30,
    )
    served = manager.served_dir(JOB_ID)
    served.mkdir(parents=True)
    (served / "oye_cabra.tflite").write_bytes(b"TFL3")
    (served / "oye_cabra.json").write_text('{"model": "oye_cabra.tflite"}')
    return job


def test_ruta_publica_solo_con_el_token(setup, monkeypatch):
    app, manager = setup
    job = _completed(manager)

    async def fake_public(job_id, token, filename):
        assert job_id == JOB_ID
        if not wm.token_matches(job.public_token, token):
            raise wm.WakewordError("No encontrado", 404)
        if filename not in ("oye_cabra.json", "oye_cabra.tflite"):
            raise wm.WakewordError("No encontrado", 404)
        return manager.artifact(job, filename.rsplit(".", 1)[1])

    monkeypatch.setattr(manager, "public_file", fake_public)
    client = TestClient(app)
    ok = client.get(f"/wakewords/{JOB_ID}/{job.public_token}/oye_cabra.json")
    assert ok.status_code == 200 and ok.json() == {"model": "oye_cabra.tflite"}
    model = client.get(f"/wakewords/{JOB_ID}/{job.public_token}/oye_cabra.tflite")
    assert model.status_code == 200 and model.content == b"TFL3"
    assert client.get(f"/wakewords/{JOB_ID}/malo/oye_cabra.json").status_code == 404
    assert client.get(f"/wakewords/no-uuid/{job.public_token}/oye_cabra.json").status_code == 404
    assert client.get(f"/wakewords/{JOB_ID}/{job.public_token}/..%2Freport.json").status_code == 404


def test_forma_del_trabajo_y_url_publica(setup):
    from ocabra.api.internal.wakeword import job_dict

    _app, manager = setup
    job = _completed(manager)
    full = job_dict(job, "https://ocabra.example")
    assert full["public_url"] == (
        f"https://ocabra.example/wakewords/{JOB_ID}/{job.public_token}/oye_cabra.json"
    )
    assert full["slug"] == "oye_cabra" and full["report"]["roc"]
    assert full["report"]["target_faph"] == 0.5
    assert "micro_wake_word" in full["esphome_yaml"]
    short = job_dict(job, None, full=False)
    assert "roc" not in short["report"] and short["public_url"].startswith("/wakewords/")
    job.status = "failed"
    assert job_dict(job, "https://x")["public_url"] is None
    assert job_dict(job, "https://x")["public_token"] is None


def test_subida_multipart(setup, monkeypatch):
    app, manager = setup
    set_id = uuid.uuid4()
    row = WakewordSampleSet(
        id=set_id, name="casa", kind="positive", sample_count=0, total_seconds=0.0, speakers=[]
    )
    got: dict = {}

    async def fake_get(_sid):
        return row

    async def fake_add(sid, uploads, speaker):
        got.update(
            sid=sid,
            names=[name for name, _ in uploads],
            data=[p.read_bytes() for _, p in uploads],
            speaker=speaker,
            in_tmp=all(manager.root / "tmp" in p.parents for _, p in uploads),
        )
        return {"added": [], "rejected": []}

    monkeypatch.setattr(manager, "get_sample_set", fake_get)
    monkeypatch.setattr(manager, "add_files", fake_add)
    client = TestClient(app)
    resp = client.post(
        f"/ocabra/training/wakeword/sample-sets/{set_id}/files",
        files=[
            ("files", ("../../a.wav", b"AAA", "audio/wav")),
            ("files", ("b.webm", b"BB", "audio/webm")),
            ("file", ("c.mp3", b"C", "audio/mpeg")),
            # El navegador repite ``file``: entran todos, no solo el primero.
            ("file", ("d.ogg", b"D", "audio/ogg")),
        ],
        data={"speaker": "Javi"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["set"]["id"] == str(set_id)
    assert got["names"] == ["../../a.wav", "b.webm", "c.mp3", "d.ogg"]
    assert got["data"] == [b"AAA", b"BB", b"C", b"D"] and got["speaker"] == "Javi"
    assert got["in_tmp"]
    # Los temporales se borran al terminar.
    assert list((manager.root / "tmp").iterdir()) == []
    empty = client.post(f"/ocabra/training/wakeword/sample-sets/{set_id}/files", data={})
    assert empty.status_code in (400, 422)


def test_recursos(setup, monkeypatch):
    app, manager = setup
    profiles = [
        SimpleNamespace(
            profile_id="qwen3-tts-1.7b-base",
            display_name="Qwen3-TTS Base",
            base_model_id="tts/Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            backend=None,
        ),
        SimpleNamespace(
            profile_id="chatterbox-multilingual",
            display_name=None,
            base_model_id="chatterbox/ResembleAI/chatterbox-multilingual",
            backend=None,
        ),
        SimpleNamespace(
            profile_id="piper-es-es-davefx-medium",
            display_name=None,
            base_model_id="piper/piper-es-es-davefx-medium",
            backend=None,
        ),
        SimpleNamespace(
            profile_id="gemma4:26b", display_name=None, base_model_id="llama_cpp/g", backend=None
        ),
    ]

    class _Registry:
        async def list_enabled(self):
            return profiles

    class _MM:
        async def get_state(self, model_id):
            status = SimpleNamespace(value="loaded" if "Qwen" in model_id else "configured")
            return SimpleNamespace(backend_type=model_id.split("/", 1)[0], status=status)

    app.state.profile_registry = _Registry()
    app.state.model_manager = _MM()
    body = TestClient(app).get("/ocabra/training/wakeword/resources?language=es").json()
    assert {e["model_id"]: e["loaded"] for e in body["clone_engines"]} == {
        "qwen3-tts-1.7b-base": True,
        "chatterbox-multilingual": False,
    }
    assert body["piper"]["installed"] == ["piper-es-es-davefx-medium"]
    assert body["piper"]["voices"] and body["corpora"] and body["negatives"]
    assert body["libritts"]["available"] is True


def test_escucha_previa_sin_piper_da_409(setup, monkeypatch):
    app, manager = setup

    class _Registry:
        async def list_enabled(self):
            return []

    app.state.profile_registry = _Registry()
    resp = TestClient(app).post(
        "/ocabra/training/wakeword/preview",
        json={"phrase": "oye cabra", "language": "es", "source": "piper", "count": 3},
        headers={"Authorization": "Bearer sk-ocabra-usuario"},
    )
    assert resp.status_code == 409 and "Piper" in resp.json()["detail"]
    resp = TestClient(app).post(
        "/ocabra/training/wakeword/preview",
        json={"phrase": "oye cabra", "source": "clone", "engine": "no-existe"},
        headers={"Authorization": "Bearer sk-ocabra-usuario"},
    )
    assert resp.status_code == 409


async def test_escucha_previa_usa_las_credenciales_de_quien_pregunta(setup, monkeypatch):
    """Sin identidad de servicio: los clips se piden con la clave o la sesión
    de quien escucha (sus permisos, sus estadísticas)."""
    app, manager = setup
    sent: list = []
    used: list = []

    async def fake_engines():
        return [{"model_id": "qwen3-tts-1.7b-base"}]

    async def fake_synth(requests, auth_headers):
        sent.extend(requests)
        used.append(auth_headers)
        return [{"label": label, "audio_b64": "AAA", "mime": "audio/wav"} for label, _ in requests]

    monkeypatch.setattr(manager, "clone_engines", fake_engines)
    monkeypatch.setattr(manager, "_synthesize", fake_synth)
    clips = await manager.preview(
        phrase="oye cabra",
        language="es",
        source="clone",
        engine="qwen3-tts-1.7b-base",
        count=9,
        auth_headers={"authorization": "Bearer sk-ocabra-usuario"},
    )
    assert len(clips) == 6
    assert sent[0][1] == {"model": "qwen3-tts-1.7b-base", "input": "oye cabra", "language": "es"}
    assert used == [{"authorization": "Bearer sk-ocabra-usuario"}]
    with pytest.raises(Exception, match="credenciales"):
        await manager.preview(
            phrase="x", language="es", source="clone", engine="qwen3-tts-1.7b-base"
        )


def test_nodo_zero_data_no_ofrece_palabras_de_activacion(monkeypatch):
    """En zero_data no se guardan grabaciones ni modelos: 403 zero_data_mode."""
    from fastapi.testclient import TestClient

    from ocabra.config import settings
    from ocabra.main import app

    monkeypatch.setattr(settings, "privacy_mode", "zero_data")
    client = TestClient(app)
    for path in (
        "/ocabra/training/wakeword/resources",
        "/wakewords/00000000-0000-0000-0000-000000000000/t/x.json",
    ):
        resp = client.get(path)
        assert resp.status_code == 403, path
        assert resp.json()["detail"]["error"]["code"] == "zero_data_mode"
        assert resp.status_code == 403, path
        assert resp.json()["detail"]["error"]["code"] == "zero_data_mode"


# ── segunda tanda ──


def test_rutas_de_la_segunda_tanda(setup, monkeypatch):
    app, manager = setup
    got: dict = {}

    async def fake_near(**kwargs):
        got["near"] = kwargs
        return {"suggestions": ["oye cobra"], "model": "recomendado-x"}

    async def fake_estimate(config, gpu, language):
        got["estimate"] = (config, gpu, language)
        return {"stages": [], "total_seconds": 0, "basis": "defaults"}

    job = _completed(manager)

    async def fake_cutoff(job_id, cutoff, window):
        got["cutoff"] = (job_id, cutoff, window)
        return job

    async def fake_test(job_id, path):
        got["test"] = (job_id, path.read_bytes())
        return {"probabilities": [[0.1, 0.5]], "detections": [], "cutoff": 0.9, "window": 5}

    monkeypatch.setattr(manager, "near_misses", fake_near)
    monkeypatch.setattr(manager, "estimate", fake_estimate)
    monkeypatch.setattr(manager, "set_cutoff", fake_cutoff)
    monkeypatch.setattr(manager, "test_model", fake_test)
    client = TestClient(app)
    base = "/ocabra/training/wakeword"
    r = client.post(
        f"{base}/near-misses",
        json={"phrase": "oye cabra", "variants": ["oshe cabra"]},
        headers={"Authorization": "Bearer sk-quien-pide"},
    )
    assert r.status_code == 200 and r.json()["suggestions"] == ["oye cobra"]
    assert got["near"]["auth_headers"] == {"authorization": "Bearer sk-quien-pide"}
    assert got["near"]["variants"] == ["oshe cabra"]
    r = client.post(f"{base}/estimate", json={"config": {"train": {"steps": 9}}, "gpu": 1})
    assert r.status_code == 200 and got["estimate"] == ({"train": {"steps": 9}}, 1, "es")
    r = client.patch(f"{base}/jobs/{JOB_ID}/cutoff", json={"probability_cutoff": 0.9})
    assert r.status_code == 200 and got["cutoff"] == (JOB_ID, 0.9, None)
    assert r.json()["id"] == str(JOB_ID)
    bad = client.patch(f"{base}/jobs/{JOB_ID}/cutoff", json={"probability_cutoff": 0.2})
    assert bad.status_code == 422
    bad = client.patch(
        f"{base}/jobs/{JOB_ID}/cutoff",
        json={"probability_cutoff": 0.9, "sliding_window_size": 11},
    )
    assert bad.status_code == 422
    r = client.post(f"{base}/jobs/{JOB_ID}/test", files={"file": ("voz.webm", b"AUDIO")})
    assert r.status_code == 200 and got["test"] == (JOB_ID, b"AUDIO")
    assert r.json()["probabilities"] == [[0.1, 0.5]]


def test_casi_palabras_sin_modelo_da_503(setup, monkeypatch):
    app, manager = setup

    async def no_model(**_kwargs):
        raise wm.WakewordError("No hay ningún modelo de chat", 503)

    monkeypatch.setattr(manager, "near_misses", no_model)
    r = TestClient(app).post(
        "/ocabra/training/wakeword/near-misses",
        json={"phrase": "oye cabra"},
        headers={"Authorization": "Bearer x"},
    )
    assert r.status_code == 503


def test_base_publica_usa_public_url_si_no_hay_otra(monkeypatch):
    """Sin WAKEWORD_PUBLIC_BASE_URL vale la PUBLIC_URL del servidor; sin ninguna,
    la de la petición (antes salía http://localhost:8484/…)."""
    from starlette.requests import Request

    from ocabra.api.internal.wakeword import public_base
    from ocabra.config import settings

    req = Request(
        {
            "type": "http",
            "headers": [(b"host", b"localhost:8484")],
            "scheme": "http",
            "path": "/",
            "server": ("localhost", 8484),
            "query_string": b"",
        }
    )
    monkeypatch.setattr(settings, "wakeword_public_base_url", "")
    monkeypatch.setattr(settings, "public_url", "https://ocabra.example.org/")
    assert public_base(req) == "https://ocabra.example.org"
    monkeypatch.setattr(settings, "wakeword_public_base_url", "https://voz.example.org")
    assert public_base(req) == "https://voz.example.org"
    monkeypatch.setattr(settings, "wakeword_public_base_url", "")
    monkeypatch.setattr(settings, "public_url", "")
    assert public_base(req) == "http://localhost:8484"


def test_escuchar_clips_del_trabajo(setup, monkeypatch):
    app, manager = setup
    job = _completed(manager)

    async def fake_get(job_id):
        if job_id != JOB_ID:
            raise wm.WakewordError("Trabajo no encontrado", 404)
        return job

    monkeypatch.setattr(manager, "get_job", fake_get)
    samples = manager.job_dir(JOB_ID) / "samples"
    (samples / "holdout").mkdir(parents=True)
    (samples / "holdout" / "qw-0001.wav").write_bytes(b"RIFFwav")
    (manager.job_dir(JOB_ID) / "secreto.wav").write_bytes(b"NO")
    client = TestClient(app)
    base = f"/ocabra/training/wakeword/jobs/{JOB_ID}/samples"
    ok = client.get(f"{base}/holdout/qw-0001.wav")
    assert ok.status_code == 200 and ok.content == b"RIFFwav"
    assert ok.headers["content-type"] == "audio/wav"
    assert client.get(f"{base}/holdout/falta.wav").status_code == 404
    assert client.get(f"{base}/otra/qw-0001.wav").status_code == 422
    assert client.get(f"{base}/holdout/..%2Fsecreto.wav").status_code in (400, 404)
    assert client.get(f"{base}/holdout/qw-0001.txt").status_code == 400
    other = uuid.UUID("87654321-1234-1234-1234-123456789abc")
    assert (
        client.get(
            f"/ocabra/training/wakeword/jobs/{other}/samples/holdout/qw-0001.wav"
        ).status_code
        == 404
    )


def test_renombrar_trabajo_y_conjunto(setup, monkeypatch):
    app, manager = setup
    job = _completed(manager)
    got: dict = {}

    async def fake_rename_job(job_id, name):
        got["job"] = (job_id, name)
        job.name = name.strip()
        return job

    async def fake_rename_set(set_id, name):
        got["set"] = (set_id, name)
        return WakewordSampleSet(id=set_id, name=name.strip(), kind="positive", speakers=[])

    client = TestClient(app)
    base = "/ocabra/training/wakeword"
    # Con el gestor real: solo espacios es un nombre vacío (400) sin tocar la BD
    blank = client.patch(f"{base}/jobs/{JOB_ID}", json={"name": "   "})
    assert blank.status_code == 400
    monkeypatch.setattr(manager, "rename_job", fake_rename_job)
    monkeypatch.setattr(manager, "rename_sample_set", fake_rename_set)
    r = client.patch(f"{base}/jobs/{JOB_ID}", json={"name": "  Oye Cabra v2 "})
    assert r.status_code == 200 and r.json()["name"] == "Oye Cabra v2"
    assert client.patch(f"{base}/jobs/{JOB_ID}", json={"name": ""}).status_code == 422
    assert client.patch(f"{base}/jobs/{JOB_ID}", json={"name": "x" * 121}).status_code == 422
    set_id = uuid.uuid4()
    r = client.patch(f"{base}/sample-sets/{set_id}", json={"name": "Casa"})
    assert r.status_code == 200 and r.json()["name"] == "Casa"
    assert got["set"] == (set_id, "Casa")


def test_nombre_limpio():
    assert wm._clean_name("  hola ") == "hola"
    with pytest.raises(wm.WakewordError):
        wm._clean_name(" ")
    with pytest.raises(wm.WakewordError):
        wm._clean_name("x" * 121)
