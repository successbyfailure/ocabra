"""Rutas de las placas grabadoras de palabras de activación."""

from __future__ import annotations

import json
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from ocabra.api._deps_auth import UserContext, get_current_user
from ocabra.api.internal import wakeword_devices as api
from ocabra.core import wakeword_devices as wd


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api.settings, "training_data_dir", str(tmp_path))
    app = FastAPI()
    app.include_router(api.router, prefix="/ocabra")
    app.include_router(api.device_router, prefix="/ocabra")
    app.dependency_overrides[get_current_user] = lambda: UserContext(
        user_id=str(uuid.uuid4()), username="turri", role="model_manager"
    )
    return TestClient(app), tmp_path


def _publish(tmp_path, board: str) -> None:
    folder = tmp_path / "wakeword" / "firmware" / board
    folder.mkdir(parents=True)
    (folder / "firmware.factory.bin").write_bytes(b"\xe9" + b"\x00" * 31)
    (folder / "meta.json").write_text(
        json.dumps({"version": "0.1.0", "nvs_offset": 0xF90000, "nvs_size": 0x70000})
    )


def test_catalogo_de_placas_dice_cuales_tienen_firmware(client):
    http, tmp_path = client
    boards = {b["id"]: b for b in http.get("/ocabra/training/wakeword/devices/boards").json()}
    assert set(boards) == set(wd.BOARDS)
    assert boards["esp32-s3-box-3"]["available"] is False
    _publish(tmp_path, "esp32-s3-box-3")
    boards = {b["id"]: b for b in http.get("/ocabra/training/wakeword/devices/boards").json()}
    assert boards["esp32-s3-box-3"]["available"] is True
    assert boards["esp32-s3-box-3"]["version"] == "0.1.0"
    # El INMP441 pide pines al usuario
    assert boards["esp32-inmp441"]["pins"] is True


def test_firmware_con_su_particion_nvs(client):
    http, tmp_path = client
    assert http.get("/ocabra/training/wakeword/devices/firmware/esp32-s3-box-3").status_code == 404
    _publish(tmp_path, "esp32-s3-box-3")
    res = http.get("/ocabra/training/wakeword/devices/firmware/esp32-s3-box-3")
    assert res.status_code == 200 and res.content[:1] == b"\xe9"
    assert res.headers["x-nvs-offset"] == str(0xF90000)
    assert http.get("/ocabra/training/wakeword/devices/firmware/../../etc").status_code == 404


@pytest.mark.parametrize("headers", [{}, {"authorization": "Bearer otra-cosa"}])
def test_el_websocket_rechaza_sin_token_de_placa(client, headers):
    http, _ = client
    with pytest.raises(WebSocketDisconnect) as err:
        with http.websocket_connect("/ocabra/training/wakeword/devices/ws", headers=headers) as ws:
            ws.receive_text()
    assert err.value.code == 1008


def test_escuchar_en_directo_detecta_la_palabra(client, monkeypatch):
    """Una placa simulada responde a «graba» con el clip de «oye cabra» y el
    SSE trae la detección, como la vería ESPHome."""
    pytest.importorskip("ai_edge_litert")
    pytest.importorskip("pymicro_features")
    import asyncio
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np

    from ocabra.core import wakeword_inference as wi

    http, tmp_path = client
    app = http.app
    fixtures = Path(__file__).parent / "fixtures" / "wakeword"
    pcm = wi.read_wav_pcm16(fixtures / "positive_piper.wav")
    pad = np.zeros(16000, dtype=np.int16)
    audio = np.concatenate([pad, pcm, pad]).astype(np.int16).tobytes()

    device_id = uuid.uuid4()
    hub = wd.DeviceHub()
    app.state.wakeword_devices = hub

    class Socket:
        async def send_text(self, text):
            cmd = json.loads(text)
            if cmd["type"] == "record":
                conn = hub.get(device_id)

                async def play():
                    for i in range(0, len(audio), 3200):
                        hub._on_audio(conn, audio[i : i + 3200])
                        await asyncio.sleep(0)
                    hub._end_recording(conn.recording, None)

                asyncio.get_running_loop().create_task(play())

    hub._connections[device_id] = wd.DeviceConnection(device_id=device_id, websocket=Socket())
    manifest = tmp_path / "m.json"
    manifest.write_text(
        json.dumps({"micro": {"probability_cutoff": 0.98, "sliding_window_size": 5}})
    )
    artifacts = {"tflite": fixtures / "oye_cabra.tflite", "json": manifest}
    app.state.wakeword_manager = SimpleNamespace(
        get_job=lambda _id: asyncio.sleep(0, result=object()),
        artifact=lambda _job, kind: artifacts[kind],
    )

    async def own(_device_id, _user):
        return SimpleNamespace(id=device_id)

    monkeypatch.setattr(api, "_own_device", own)
    res = http.get(
        f"/ocabra/training/wakeword/devices/{device_id}/listen?job_id={uuid.uuid4()}&seconds=5"
    )
    assert res.status_code == 200
    events = [
        block.split("\n")[0].removeprefix("event: ") for block in res.text.strip().split("\n\n")
    ]
    assert events[0] == "start" and events[-1] == "end"
    assert "detection" in events and "score" in events
