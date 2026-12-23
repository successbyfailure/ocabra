"""PiperBackend: cómo lanza ``piper_worker.py``, cuándo lo da por listo y cómo lo para.

Sin proceso real ni voz descargada: ``create_subprocess_exec`` y el cliente de
salud se sustituyen por dobles que registran lo que reciben.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from ocabra.backends import piper_backend as pb
from ocabra.backends.piper_backend import PiperBackend
from ocabra.config import settings

MODEL = "piper/es_ES-davefx-medium"


class _FakeProcess:
    def __init__(
        self, pid: int = 4321, *, exits_with: int | None = None, ignores_term: bool = False
    ):
        self.pid = pid
        self.returncode = exits_with
        self.ignores_term = ignores_term
        self.signals: list[str] = []

    def terminate(self):
        self.signals.append("term")
        if not self.ignores_term:
            self.returncode = -15

    def kill(self):
        self.signals.append("kill")
        self.returncode = -9

    async def wait(self):
        # Sin SIGTERM atendido nunca acaba: el test sustituye wait_for.
        if self.returncode is None:
            await asyncio.Event().wait()
        return self.returncode


class _HealthClient:
    def __init__(self, status: int | Exception = 200):
        self.status = status
        self.urls: list[str] = []

    async def get(self, url, **_kw):
        self.urls.append(url)
        if isinstance(self.status, Exception):
            raise self.status
        return SimpleNamespace(status_code=self.status)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Settings apuntando a tmp, lanzador y salud simulados."""
    monkeypatch.setattr(settings, "models_dir", str(tmp_path / "models"))
    monkeypatch.setattr(settings, "backends_dir", str(tmp_path / "backends"))
    monkeypatch.setattr(settings, "piper_python_bin", "")
    monkeypatch.setattr(settings, "hf_token", "")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(pb, "_worker_log_path", lambda mid: str(tmp_path / "piper.log"))
    monkeypatch.setattr(pb.asyncio, "sleep", _no_sleep)

    state = SimpleNamespace(launches=[], process=_FakeProcess(), health=_HealthClient())

    async def _exec(*args, **kwargs):
        state.launches.append({"args": list(args), **kwargs})
        return state.process

    monkeypatch.setattr(pb.asyncio, "create_subprocess_exec", _exec)
    monkeypatch.setattr(pb, "health_client", lambda: state.health)
    state.tmp = tmp_path
    return state


_real_sleep = asyncio.sleep


async def _no_sleep(_s):
    await _real_sleep(0)


def _flag(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


# ── Arranque ───────────────────────────────────────────────────────────────


async def test_lanza_el_worker_en_cpu_con_la_voz_del_nombre_del_modelo(env) -> None:
    backend = PiperBackend()

    info = await backend.load(MODEL, [0, 1], port=18123, env={"EXTRA": "1"})

    (launch,) = env.launches
    args = launch["args"]
    assert args[0] == sys.executable  # sin venv propio instalado
    assert args[1] == str(pb.WORKER_PATH)
    assert _flag(args, "--model-id") == MODEL
    assert _flag(args, "--voice") == "es_ES-davefx-medium"  # sin el prefijo piper/
    assert _flag(args, "--voices-dir") == str(env.tmp / "models" / "piper")
    assert _flag(args, "--host") == "127.0.0.1"
    assert _flag(args, "--port") == "18123"
    assert "--onnx-path" not in args and "--config-path" not in args
    child_env = launch["env"]
    # Solo CPU: nunca se le asigna GPU, aunque el planificador pase índices.
    assert "CUDA_VISIBLE_DEVICES" not in child_env
    assert child_env["PYTHONUNBUFFERED"] == "1"
    assert child_env["EXTRA"] == "1"
    assert info.backend_type == "piper"
    assert info.gpu_indices == []
    assert info.vram_used_mb == 0
    assert info.port == 18123
    assert info.pid == 4321
    assert env.health.urls[-1] == "http://127.0.0.1:18123/health"


async def test_extra_config_fija_voz_y_ficheros_onnx(env) -> None:
    extra = {
        "piper": {
            "voice": "en_US-amy-low",
            "onnx_path": "/data/voces/amy.onnx",
            "config_path": "/data/voces/amy.onnx.json",
        }
    }

    await PiperBackend().load(MODEL, [], port=18124, extra_config=extra)

    args = env.launches[0]["args"]
    assert _flag(args, "--voice") == "en_US-amy-low"
    assert _flag(args, "--onnx-path") == "/data/voces/amy.onnx"
    assert _flag(args, "--config-path") == "/data/voces/amy.onnx.json"


async def test_usa_el_python_del_backend_instalado(env) -> None:
    venv_python = env.tmp / "venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("")
    meta = env.tmp / "backends" / "piper" / "metadata.json"
    meta.parent.mkdir(parents=True)
    meta.write_text(json.dumps({"python_bin": str(venv_python)}))

    await PiperBackend().load(MODEL, [], port=18125)

    assert env.launches[0]["args"][0] == str(venv_python)


async def test_python_de_metadatos_inexistente_cae_al_configurado(env, monkeypatch) -> None:
    configured = env.tmp / "piper-python"
    configured.write_text("")
    monkeypatch.setattr(settings, "piper_python_bin", str(configured))
    meta = env.tmp / "backends" / "piper" / "metadata.json"
    meta.parent.mkdir(parents=True)
    meta.write_text(json.dumps({"python_bin": "/no/existe/python"}))

    await PiperBackend().load(MODEL, [], port=18126)

    assert env.launches[0]["args"][0] == str(configured)


async def test_pasa_el_token_de_hf_para_descargar_la_voz(env, monkeypatch) -> None:
    monkeypatch.setattr(settings, "hf_token", "hf_secreto")
    monkeypatch.delenv("HF_TOKEN", raising=False)

    await PiperBackend().load(MODEL, [], port=18127)

    assert env.launches[0]["env"]["HF_TOKEN"] == "hf_secreto"


async def test_sin_puerto_no_lanza_nada(env) -> None:
    with pytest.raises(ValueError, match="port"):
        await PiperBackend().load(MODEL, [])
    assert env.launches == []


async def test_segunda_carga_con_el_worker_vivo_no_relanza(env) -> None:
    backend = PiperBackend()
    first = await backend.load(MODEL, [], port=18128)
    second = await backend.load(MODEL, [], port=18129)

    assert second is first
    assert len(env.launches) == 1


async def test_si_el_worker_muere_al_arrancar_falla_y_lo_limpia(env) -> None:
    env.process = _FakeProcess(exits_with=1)
    env.health.status = httpx.ConnectError("refused")
    backend = PiperBackend()

    with pytest.raises(RuntimeError, match="failed to start"):
        await backend.load(MODEL, [], port=18130)

    assert MODEL not in backend._workers
    # Después de un fallo, una carga nueva vuelve a lanzar.
    env.process = _FakeProcess(pid=99)
    env.health.status = 200
    info = await backend.load(MODEL, [], port=18131)
    assert info.pid == 99
    assert len(env.launches) == 2


async def test_si_nunca_responde_se_termina_el_proceso(env) -> None:
    env.health.status = 503
    backend = PiperBackend()

    with pytest.raises(RuntimeError, match="failed to start"):
        await backend.load(MODEL, [], port=18132)

    assert env.process.signals == ["term"]
    assert MODEL not in backend._workers


# ── Salud y parada ─────────────────────────────────────────────────────────


async def test_health_check(env) -> None:
    backend = PiperBackend()
    assert await backend.health_check(MODEL) is False  # sin worker

    await backend.load(MODEL, [], port=18133)
    assert await backend.health_check(MODEL) is True

    env.health.status = httpx.ReadTimeout("lento")
    assert await backend.health_check(MODEL) is False

    env.health.status = 200
    env.process.returncode = 0  # el proceso ha muerto: ni se pregunta
    calls = len(env.health.urls)
    assert await backend.health_check(MODEL) is False
    assert len(env.health.urls) == calls


async def test_unload_termina_el_proceso_y_cierra_el_log(env) -> None:
    backend = PiperBackend()
    await backend.load(MODEL, [], port=18134)
    log_file = backend._workers[MODEL].log_file

    await backend.unload(MODEL)

    assert env.process.signals == ["term"]
    assert log_file.closed
    assert MODEL not in backend._workers
    await backend.unload(MODEL)  # idempotente


async def test_unload_mata_si_no_atiende_a_sigterm(env, monkeypatch) -> None:
    env.process = _FakeProcess(ignores_term=True)
    backend = PiperBackend()
    await backend.load(MODEL, [], port=18135)

    async def _timeout(aw, **_kw):
        aw.close()
        raise TimeoutError

    monkeypatch.setattr(pb.asyncio, "wait_for", _timeout)
    await backend.unload(MODEL)

    assert env.process.signals == ["term", "kill"]


# ── Capacidades ────────────────────────────────────────────────────────────


async def test_capacidades_y_vram() -> None:
    backend = PiperBackend()
    caps = await backend.get_capabilities(MODEL)
    assert caps.tts is True and caps.streaming is True
    assert caps.chat is False and caps.image_generation is False
    assert await backend.get_vram_estimate_mb(MODEL, {"piper": {"voice": "x"}}) == 0
    assert PiperBackend.supported_modalities() == {pb.ModalityType.AUDIO_SPEECH}
    spec = backend.install_spec
    assert not any(p.startswith("torch") for p in spec.pip_packages)
    assert not spec.pip_extra_index_urls


def test_tipo_de_contenido_por_formato() -> None:
    assert pb._content_type_for_format("WAV") == "audio/wav"
    assert pb._content_type_for_format("opus") == "audio/opus"
    assert pb._content_type_for_format("desconocido") == "audio/mpeg"


def test_ruta_del_log_no_lleva_barras_ni_dos_puntos() -> None:
    path = pb._worker_log_path("piper/es:ES voz")
    assert Path(path).name == "piper-worker-piper__es_ES_voz.log"
