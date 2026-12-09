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


class _FakeSession:
    """Sesión mínima sobre un dict: ``get`` y ``commit`` (sin Postgres)."""

    def __init__(self, rows: dict) -> None:
        self.rows = rows

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, _model, key):
        return self.rows.get(key)

    async def commit(self) -> None:
        return None


def _fake_device(monkeypatch, user_id: str, board: str):
    from ocabra.db.wakeword import WakewordDevice

    row = WakewordDevice(
        id=uuid.uuid4(),
        name="GLaDOS",
        board=board,
        token_hash=wd.hash_token("owd_viejo"),
        created_by=uuid.UUID(user_id),
    )
    rows = {row.id: row}
    monkeypatch.setattr(api, "AsyncSessionLocal", lambda: _FakeSession(rows))
    return row


@pytest.fixture
def owner_client(tmp_path, monkeypatch):
    monkeypatch.setattr(api.settings, "training_data_dir", str(tmp_path))
    monkeypatch.setattr(api.settings, "wakeword_public_base_url", "https://ocabra.example.org")
    user_id = str(uuid.uuid4())
    app = FastAPI()
    app.include_router(api.router, prefix="/ocabra")
    app.dependency_overrides[get_current_user] = lambda: UserContext(
        user_id=user_id, username="turri", role="model_manager"
    )
    return TestClient(app), tmp_path, user_id


def test_glados_es_una_placa_de_firmware_propio(client):
    http, tmp_path = client
    spec = wd.BOARDS["glados-box3"]
    assert spec["label"] == "GLaDOS (ESP32-S3-BOX-3, firmware propio)"
    assert spec["chip"] == "ESP32-S3" and spec["pins"] is False and spec["firmware"] is None
    assert not wd.has_recorder_firmware("glados-box3")
    assert wd.has_recorder_firmware("esp32-s3-box-3")
    # Aunque alguien deje una imagen publicada con ese nombre, no se ofrece.
    _publish(tmp_path, "glados-box3")
    boards = {b["id"]: b for b in http.get("/ocabra/training/wakeword/devices/boards").json()}
    assert boards["glados-box3"]["available"] is False
    assert boards["glados-box3"]["custom_firmware"] is True
    assert boards["esp32-s3-box-3"]["custom_firmware"] is False
    assert http.get("/ocabra/training/wakeword/devices/firmware/glados-box3").status_code == 404


@pytest.mark.parametrize("board", ["glados-box3", "esp32-s3-box-3"])
def test_token_nuevo_sin_firmware_publicado(owner_client, monkeypatch, board):
    http, _tmp, user_id = owner_client
    row = _fake_device(monkeypatch, user_id, board)
    res = http.post(f"/ocabra/training/wakeword/devices/{row.id}/token")
    assert res.status_code == 200
    body = res.json()
    assert body["url"] == "wss://ocabra.example.org/ocabra/training/wakeword/devices/ws"
    assert body["token"].startswith(wd.TOKEN_PREFIX)
    assert row.token_hash == wd.hash_token(body["token"])
    # Otro token invalida el anterior.
    again = http.post(f"/ocabra/training/wakeword/devices/{row.id}/token").json()
    assert again["token"] != body["token"]
    assert row.token_hash == wd.hash_token(again["token"])


def test_token_de_placa_ajena_no_existe(owner_client, monkeypatch):
    http, _tmp, _user = owner_client
    row = _fake_device(monkeypatch, str(uuid.uuid4()), "glados-box3")
    assert http.post(f"/ocabra/training/wakeword/devices/{row.id}/token").status_code == 404
    assert row.token_hash == wd.hash_token("owd_viejo")


def test_install_no_vale_para_firmware_propio(owner_client, monkeypatch):
    http, tmp_path, user_id = owner_client
    _publish(tmp_path, "glados-box3")
    row = _fake_device(monkeypatch, user_id, "glados-box3")
    res = http.post(f"/ocabra/training/wakeword/devices/{row.id}/install", json={"ssid": "casa"})
    assert res.status_code == 409 and "/token" in res.json()["detail"]
    assert row.token_hash == wd.hash_token("owd_viejo")
