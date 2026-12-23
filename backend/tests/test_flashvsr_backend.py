"""FlashVSRBackend: lanzamiento de ``flashvsr_worker.py``, parada y envío de segmentos.

Sin GPU ni pesos: el lanzador, la espera y la parada son dobles; el worker
HTTP de ``/upscale`` se simula con ``httpx.MockTransport``.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from ocabra.backends import flashvsr_backend as fb
from ocabra.backends.base import WorkerInfo
from ocabra.backends.flashvsr_backend import FlashVSRBackend
from ocabra.config import settings

MODEL = "JunhaoZhuang/FlashVSR-v1.1"


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    models = tmp_path / "models"
    (models / MODEL).mkdir(parents=True)
    monkeypatch.setattr(settings, "models_dir", str(models))
    monkeypatch.setattr(settings, "backends_dir", str(tmp_path / "backends"))
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)

    state = SimpleNamespace(
        launches=[],
        waits=[],
        stopped=[],
        process=SimpleNamespace(pid=555, returncode=None),
        health_error=None,
        nvidia_ld="",
        tmp=tmp_path,
        model_dir=models / MODEL,
    )

    async def _exec(*args, **kwargs):
        state.launches.append({"args": list(args), **kwargs})
        return state.process

    async def _wait(**kwargs):
        state.waits.append(kwargs)
        if state.health_error is not None:
            raise state.health_error

    async def _stop(process, **_kw):
        state.stopped.append(process)

    monkeypatch.setattr(fb.asyncio, "create_subprocess_exec", _exec)
    monkeypatch.setattr(fb, "wait_until_healthy", _wait)
    monkeypatch.setattr(fb, "stop_process", _stop)
    monkeypatch.setattr(
        fb,
        "open_worker_log",
        lambda name: (SimpleNamespace(name=name), str(tmp_path / f"{name}.log")),
    )
    monkeypatch.setattr(fb, "venv_nvidia_ld_library_path", lambda _d, _b: state.nvidia_ld)
    return state


def _flag(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


# ── Arranque ───────────────────────────────────────────────────────────────


async def test_lanza_el_worker_con_su_codigo_fuente_y_reserva_vram_fija(env) -> None:
    info = await FlashVSRBackend().load(MODEL, [1], port=18300)

    (launch,) = env.launches
    args = launch["args"]
    assert args[0] == sys.executable
    assert args[1].endswith("workers/flashvsr_worker.py")
    assert _flag(args, "--model-id") == MODEL
    assert _flag(args, "--model-path") == str(env.model_dir)
    # El repo clonado por el instalador, que el worker añade a sys.path.
    assert _flag(args, "--src-dir") == str(env.tmp / "backends" / "flashvsr" / "src")
    assert _flag(args, "--port") == "18300"
    assert launch["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert launch["start_new_session"] is True
    assert launch["stderr"].name == f"flashvsr_worker_{MODEL}"
    assert env.waits[0]["timeout_s"] == 600
    assert info.backend_type == "flashvsr"
    assert info.gpu_indices == [1]
    assert info.vram_used_mb == 20480


async def test_python_del_venv_y_libs_nvidia_por_delante(env, monkeypatch) -> None:
    meta = env.tmp / "backends" / "flashvsr" / "metadata.json"
    meta.parent.mkdir(parents=True)
    meta.write_text(json.dumps({"python_bin": "/data/backends/flashvsr/venv/bin/python"}))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib/host")
    env.nvidia_ld = "/venv/nvidia/cudnn/lib"

    await FlashVSRBackend().load(MODEL, [0], port=18301)

    launch = env.launches[0]
    assert launch["args"][0] == "/data/backends/flashvsr/venv/bin/python"
    assert launch["env"]["LD_LIBRARY_PATH"] == "/venv/nvidia/cudnn/lib:/usr/lib/host"


@pytest.mark.parametrize(
    ("model", "gpus", "kwargs", "exc"),
    [
        (MODEL, [], {"port": 18302}, ValueError),
        (MODEL, [0], {}, ValueError),
        ("org/no-descargado", [0], {"port": 18302}, FileNotFoundError),
    ],
)
async def test_no_lanza_sin_gpu_puerto_o_pesos(env, model, gpus, kwargs, exc) -> None:
    with pytest.raises(exc):
        await FlashVSRBackend().load(model, gpus, **kwargs)
    assert env.launches == []


@pytest.mark.parametrize("error", [TimeoutError("timed out after 600s"), asyncio.CancelledError()])
async def test_fallo_o_cancelacion_al_arrancar_para_el_proceso(env, error) -> None:
    env.health_error = error
    backend = FlashVSRBackend()

    with pytest.raises(type(error)):
        await backend.load(MODEL, [0], port=18303)

    assert env.stopped == [env.process]
    assert MODEL not in backend._processes
    assert await backend.health_check(MODEL) is False


async def test_unload_para_el_proceso_una_sola_vez(env) -> None:
    backend = FlashVSRBackend()
    await backend.load(MODEL, [0], port=18304)

    await backend.unload(MODEL)
    await backend.unload(MODEL)

    assert env.stopped == [env.process]
    assert MODEL not in backend._workers


async def test_health_check_pregunta_al_puerto_del_worker(env, monkeypatch) -> None:
    ports = []

    async def _check(port, **_kw):
        ports.append(port)
        return False

    monkeypatch.setattr(fb, "health_check_port", _check)
    backend = FlashVSRBackend()
    await backend.load(MODEL, [0], port=18305)

    assert await backend.health_check(MODEL) is False
    assert ports == [18305]


async def test_capacidades_y_vram() -> None:
    backend = FlashVSRBackend()
    caps = await backend.get_capabilities(MODEL)
    assert caps.video_upscaling is True
    assert caps.streaming is False
    assert caps.image_generation is False
    # La VRAM la fija la resolución de salida, no el modelo ni la duración.
    assert await backend.get_vram_estimate_mb("cualquiera") == 20480
    assert FlashVSRBackend.supported_modalities() == {fb.ModalityType.VIDEO_UPSCALING}
    spec = backend.install_spec
    assert spec.post_install_script == "backend/scripts/install_flashvsr.sh"
    assert "ninja-build" in spec.apt_packages


# ── upscale_video ──────────────────────────────────────────────────────────


def _with_worker(port: int = 18310) -> FlashVSRBackend:
    backend = FlashVSRBackend()
    backend._workers[MODEL] = WorkerInfo(
        backend_type="flashvsr",
        model_id=MODEL,
        gpu_indices=[0],
        port=port,
        pid=1,
        vram_used_mb=20480,
    )
    return backend


@pytest.fixture
def worker_http(monkeypatch: pytest.MonkeyPatch):
    seen = SimpleNamespace(requests=[], timeouts=[], response=None)

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.requests.append(request)
        return seen.response or httpx.Response(
            200,
            content=b"mp4-escalado",
            headers={
                "Content-Type": "video/mp4",
                "X-Ocabra-Input-Frames": "48",
                "X-Ocabra-Seconds": "14.9",
                "Server": "uvicorn",
            },
        )

    real_client = httpx.AsyncClient

    def _client(*args, **kwargs):
        seen.timeouts.append(kwargs.get("timeout"))
        return real_client(transport=httpx.MockTransport(_handler))

    monkeypatch.setattr(fb.httpx, "AsyncClient", _client)
    return seen


async def test_upscale_envia_el_segmento_y_devuelve_las_estadisticas(worker_http) -> None:
    body, stats = await _with_worker().upscale_video(
        MODEL, b"mp4-original", target_height=1080, crf=18, tile=None
    )

    assert body == b"mp4-escalado"
    # Solo las cabeceras del worker para oCabra, no las del servidor HTTP.
    assert {k.lower(): v for k, v in stats.items()} == {
        "x-ocabra-input-frames": "48",
        "x-ocabra-seconds": "14.9",
    }
    (req,) = worker_http.requests
    assert req.method == "POST"
    assert req.url.host == "127.0.0.1" and req.url.port == 18310
    assert req.url.path == "/upscale"
    # Los None no viajan; el resto, como texto.
    assert dict(req.url.params) == {"target_height": "1080", "crf": "18"}
    content = req.read()
    assert b'name="file"; filename="segment.mp4"' in content
    assert b"video/mp4" in content and b"mp4-original" in content
    # Un segmento largo puede tardar minutos: el límite es de una hora.
    assert worker_http.timeouts == [3600.0]


async def test_upscale_propaga_el_error_del_worker(worker_http) -> None:
    worker_http.response = httpx.Response(500, text="CUDA out of memory")
    with pytest.raises(httpx.HTTPStatusError):
        await _with_worker().upscale_video(MODEL, b"x")


async def test_upscale_sin_worker_cargado_es_keyerror(worker_http) -> None:
    with pytest.raises(KeyError, match=MODEL):
        await FlashVSRBackend().upscale_video(MODEL, b"x")
    assert worker_http.requests == []
