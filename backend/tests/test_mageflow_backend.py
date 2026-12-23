"""MageFlowBackend: lanzamiento de ``mageflow_worker.py``, espera, parada y VRAM.

Sin GPU ni pesos: el lanzador, la espera de salud y la parada se sustituyen por
dobles que registran lo que reciben; el «modelo» es una carpeta en tmp.
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ocabra.backends import mageflow_backend as mb
from ocabra.backends.mageflow_backend import MageFlowBackend
from ocabra.config import settings

MODEL = "microsoft/Mage-Flow-4B-Turbo"


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    models = tmp_path / "models"
    (models / MODEL).mkdir(parents=True)
    monkeypatch.setattr(settings, "models_dir", str(models))
    monkeypatch.setattr(settings, "backends_dir", str(tmp_path / "backends"))
    for var in (
        "MAGE_DEFAULT_STEPS",
        "MAGE_DEFAULT_CFG",
        "LD_LIBRARY_PATH",
        "CUDA_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(var, raising=False)

    state = SimpleNamespace(
        launches=[],
        waits=[],
        stopped=[],
        process=SimpleNamespace(pid=777, returncode=None),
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

    monkeypatch.setattr(mb.asyncio, "create_subprocess_exec", _exec)
    monkeypatch.setattr(mb, "wait_until_healthy", _wait)
    monkeypatch.setattr(mb, "stop_process", _stop)
    monkeypatch.setattr(
        mb,
        "open_worker_log",
        lambda name: (SimpleNamespace(name=name), str(tmp_path / f"{name}.log")),
    )
    monkeypatch.setattr(mb, "venv_nvidia_ld_library_path", lambda _d, _b: state.nvidia_ld)
    return state


def _flag(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


# ── Arranque ───────────────────────────────────────────────────────────────


async def test_lanza_el_worker_en_la_primera_gpu_con_ruta_y_puerto(env) -> None:
    (env.model_dir / "dit.safetensors").write_bytes(b"\0" * 2048)

    info = await MageFlowBackend().load(MODEL, [1, 0], port=18200)

    (launch,) = env.launches
    args = launch["args"]
    assert args[0] == sys.executable
    assert args[1].endswith("workers/mageflow_worker.py")
    assert _flag(args, "--model-id") == MODEL
    assert _flag(args, "--model-path") == str(env.model_dir)
    assert _flag(args, "--port") == "18200"
    assert launch["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    # Checkpoint Turbo: 4 pasos y cfg 1.0 salvo que el entorno diga otra cosa.
    assert launch["env"]["MAGE_DEFAULT_STEPS"] == "4"
    assert launch["env"]["MAGE_DEFAULT_CFG"] == "1.0"
    assert "LD_LIBRARY_PATH" not in launch["env"]
    # En su propio grupo para que stop_process mate también a sus hijos.
    assert launch["start_new_session"] is True
    assert launch["stderr"].name == f"mageflow_worker_{MODEL}"
    (wait,) = env.waits
    assert wait["port"] == 18200 and wait["process"] is env.process
    assert wait["timeout_s"] == 300
    assert info.backend_type == "mage"
    assert info.gpu_indices == [1]
    assert info.pid == 777
    assert info.vram_used_mb == math.ceil(2048 / (1024 * 1024) * 1.1)


async def test_respeta_los_pasos_del_entorno_y_antepone_las_libs_nvidia(env, monkeypatch) -> None:
    monkeypatch.setenv("MAGE_DEFAULT_STEPS", "8")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib/host")
    env.nvidia_ld = "/venv/nvidia/cublas/lib"

    await MageFlowBackend().load(MODEL, [0], port=18201)

    child = env.launches[0]["env"]
    assert child["MAGE_DEFAULT_STEPS"] == "8"
    assert child["LD_LIBRARY_PATH"] == "/venv/nvidia/cublas/lib:/usr/lib/host"


async def test_usa_el_python_del_venv_de_mage(env) -> None:
    meta = env.tmp / "backends" / "mage" / "metadata.json"
    meta.parent.mkdir(parents=True)
    meta.write_text(json.dumps({"python_bin": "/data/backends/mage/venv/bin/python"}))

    await MageFlowBackend().load(MODEL, [0], port=18202)

    assert env.launches[0]["args"][0] == "/data/backends/mage/venv/bin/python"


async def test_metadatos_corruptos_caen_al_python_del_api(env) -> None:
    meta = env.tmp / "backends" / "mage" / "metadata.json"
    meta.parent.mkdir(parents=True)
    meta.write_text("{no es json")

    await MageFlowBackend().load(MODEL, [0], port=18203)

    assert env.launches[0]["args"][0] == sys.executable


@pytest.mark.parametrize(
    ("gpus", "kwargs", "exc"),
    [
        ([], {"port": 18204}, ValueError),
        ([0], {}, ValueError),
    ],
)
async def test_sin_gpu_o_sin_puerto_no_lanza(env, gpus, kwargs, exc) -> None:
    with pytest.raises(exc):
        await MageFlowBackend().load(MODEL, gpus, **kwargs)
    assert env.launches == []


async def test_sin_pesos_descargados_no_lanza(env) -> None:
    with pytest.raises(FileNotFoundError, match="no-descargado"):
        await MageFlowBackend().load("org/no-descargado", [0], port=18205)
    assert env.launches == []


@pytest.mark.parametrize("error", [RuntimeError("exited with code 1"), asyncio.CancelledError()])
async def test_fallo_o_cancelacion_al_arrancar_para_el_proceso(env, error) -> None:
    env.health_error = error
    backend = MageFlowBackend()

    with pytest.raises(type(error)):
        await backend.load(MODEL, [0], port=18206)

    assert env.stopped == [env.process]
    assert MODEL not in backend._processes
    assert MODEL not in backend._workers
    assert await backend.health_check(MODEL) is False


async def test_unload_mientras_carga_encuentra_el_proceso(env, monkeypatch) -> None:
    backend = MageFlowBackend()
    seen = {}

    async def _wait(**kwargs):
        seen["registered"] = backend._processes.get(MODEL) is env.process
        await backend.unload(MODEL)
        raise RuntimeError("worker exited")

    monkeypatch.setattr(mb, "wait_until_healthy", _wait)
    with pytest.raises(RuntimeError):
        await backend.load(MODEL, [0], port=18207)

    assert seen["registered"] is True
    assert env.stopped == [env.process, env.process]  # unload + limpieza del load


# ── Salud, parada y capacidades ────────────────────────────────────────────


async def test_health_check_pregunta_al_puerto_del_worker(env, monkeypatch) -> None:
    ports = []

    async def _check(port, **_kw):
        ports.append(port)
        return True

    monkeypatch.setattr(mb, "health_check_port", _check)
    backend = MageFlowBackend()
    assert await backend.health_check(MODEL) is False
    assert ports == []

    await backend.load(MODEL, [0], port=18208)
    assert await backend.health_check(MODEL) is True
    assert ports == [18208]


async def test_unload_para_el_proceso_y_olvida_el_worker(env) -> None:
    backend = MageFlowBackend()
    await backend.load(MODEL, [0], port=18209)

    await backend.unload(MODEL)
    await backend.unload(MODEL)  # la segunda no hace nada

    assert env.stopped == [env.process]
    assert MODEL not in backend._workers


async def test_vram_suma_todos_los_pesos_con_margen(env) -> None:
    (env.model_dir / "transformer").mkdir()
    (env.model_dir / "transformer" / "dit.safetensors").write_bytes(b"\0" * (3 * 1024 * 1024))
    (env.model_dir / "text_encoder.safetensors").write_bytes(b"\0" * (2 * 1024 * 1024))
    (env.model_dir / "notas.txt").write_bytes(b"\0" * (50 * 1024 * 1024))  # no cuenta

    backend = MageFlowBackend()
    assert await backend.get_vram_estimate_mb(MODEL) == math.ceil(5 * 1.1)
    assert await backend.get_vram_estimate_mb("org/no-descargado") == 0


async def test_capacidades() -> None:
    caps = await MageFlowBackend().get_capabilities(MODEL)
    assert caps.image_generation is True
    assert caps.streaming is False
    assert caps.chat is False
    assert MageFlowBackend.supported_modalities() == {mb.ModalityType.IMAGE_GENERATION}
