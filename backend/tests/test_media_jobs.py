"""Trabajos del Playground con historial (/ocabra/jobs), 05/12.

Antes la música, el 3D y el escalado se perdían al recargar el navegador
aunque el servidor terminara: ahora se encolan y el resultado queda 24 h.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from ocabra.core import media_jobs as mj
from tests.conftest import requires_db


def _target_app(calls: list[dict]) -> FastAPI:
    app = FastAPI()

    @app.post("/v1/audio/generate")
    async def music(request: Request):
        body = await request.json()
        calls.append({"body": body, "node": request.headers.get("x-ocabra-node")})
        if body.get("prompt") == "falla":
            return JSONResponse({"error": {"message": "sin VRAM"}}, status_code=503)
        if body.get("prompt") == "lento":
            await asyncio.sleep(30)
        return Response(b"ID3-mp3", media_type="audio/mpeg", headers={"X-Ocabra-Seconds": "12.5"})

    return app


async def _wait(manager, job_id, statuses=("completed", "failed", "cancelled")):
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.media_jobs import MediaJob

    for _ in range(200):
        async with AsyncSessionLocal() as session:
            job = await session.get(MediaJob, job_id)
        if job.status in statuses:
            return job
        await asyncio.sleep(0.05)
    raise AssertionError(f"job stuck in {job.status}")


@pytest.fixture
async def manager(tmp_path, monkeypatch):
    from ocabra.config import settings
    from ocabra.database import AsyncSessionLocal

    monkeypatch.setattr(settings, "openai_files_dir", str(tmp_path))
    calls: list[dict] = []
    m = mj.MediaJobManager(_target_app(calls), AsyncSessionLocal)
    await m.start()
    m.calls = calls
    yield m
    await m.stop()


@requires_db
async def test_el_trabajo_llama_al_endpoint_y_guarda_el_resultado(manager):
    job = await manager.create(
        kind="music",
        model="acestep/turbo",
        label="rock · 30 s",
        user_id=None,
        body=b'{"model": "acestep/turbo", "prompt": "rock"}',
        headers={"content-type": "application/json", "x-ocabra-node": "local", "x-otra": "no"},
    )
    done = await _wait(manager, job.id)
    assert done.status == "completed" and done.mime == "audio/mpeg" and done.bytes == 7
    assert done.meta["x-ocabra-seconds"] == "12.5" and done.expires_at is not None
    data = await asyncio.to_thread(lambda: open(done.storage_path, "rb").read())  # noqa: SIM115
    assert data == b"ID3-mp3"
    # El cuerpo llega tal cual, con el nodo elegido en el Playground.
    assert manager.calls == [
        {"body": {"model": "acestep/turbo", "prompt": "rock"}, "node": "local"}
    ]
    # La entrada no se guarda en la fila.
    assert "rock" not in str(done.to_dict()).replace("rock · 30 s", "")


@requires_db
async def test_un_error_del_endpoint_queda_como_fallido_con_su_mensaje(manager):
    job = await manager.create(
        kind="music",
        model=None,
        label=None,
        user_id=None,
        body=b'{"prompt": "falla"}',
        headers={"content-type": "application/json"},
    )
    done = await _wait(manager, job.id)
    assert done.status == "failed" and "503" in done.error and "sin VRAM" in done.error


@requires_db
async def test_cancelar_corta_el_trabajo_en_curso(manager):
    job = await manager.create(
        kind="music",
        model=None,
        label=None,
        user_id=None,
        body=b'{"prompt": "lento"}',
        headers={"content-type": "application/json"},
    )
    await _wait(manager, job.id, statuses=("in_progress",))
    await manager.cancel(job.id, "music")
    done = await _wait(manager, job.id)
    assert done.status == "cancelled"
