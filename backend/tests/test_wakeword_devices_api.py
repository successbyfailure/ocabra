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
