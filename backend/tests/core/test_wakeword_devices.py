"""Placas grabadoras de palabras de activación (core/wakeword_devices.py)."""

from __future__ import annotations

import asyncio
import json
import uuid
import wave

import pytest

from ocabra.core import wakeword_devices as wd


class FakeSocket:
    """WebSocket de una placa: lo que oCabra le manda va a ``sent``; lo que
    la placa «dice» se mete con ``push``."""

    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.closed = False

    async def send_text(self, text: str) -> None:
        self.sent.append(json.loads(text))

    async def receive(self) -> dict:
        return await self.inbox.get()

    async def close(self, code: int = 1000) -> None:
        self.closed = True
        await self.inbox.put({"type": "websocket.disconnect"})

    def push_text(self, data: dict) -> None:
        self.inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(data)})

    def push_bytes(self, data: bytes) -> None:
        self.inbox.put_nowait({"type": "websocket.receive", "bytes": data})


async def _connected(hub: wd.DeviceHub, device_id: uuid.UUID) -> tuple[FakeSocket, asyncio.Task]:
    sock = FakeSocket()
    task = asyncio.create_task(hub.serve(device_id, sock))
    sock.push_text({"type": "hello", "board": "esp32-s3-box-3", "fw": "0.1.0", "mac": "AA"})
    for _ in range(50):
        if hub.get(device_id) is not None and hub.get(device_id).info:
            break
        await asyncio.sleep(0.01)
    return sock, task


def test_nvs_lleva_la_configuracion_en_el_espacio_ocabra():
    image = wd.nvs_image(
        {"url": "wss://x/ws", "token": "owd_abc", "ssid": "casa", "pass": ""}, 0x6000
    )
    assert len(image) == 0x6000
    # Página activa (versión 2) y los valores en claro dentro de la imagen.
    assert image[8] == 0xFE
    for value in (b"ocabra", b"wss://x/ws", b"owd_abc", b"casa"):
        assert value in image


def test_token_y_hash():
    token = wd.new_token()
    assert token.startswith(wd.TOKEN_PREFIX) and len(token) > 30
    assert wd.hash_token(token) == wd.hash_token(token) != token


@pytest.mark.asyncio
async def test_graba_lo_pedido_y_recorta_lo_que_sobra():
    hub = wd.DeviceHub()
    device_id = uuid.uuid4()
    sock, task = await _connected(hub, device_id)
    assert hub.status(device_id)["info"]["board"] == "esp32-s3-box-3"

    async def device():
        for _ in range(100):
            if sock.sent:
                break
            await asyncio.sleep(0.01)
        cmd = sock.sent[-1]
        assert cmd["type"] == "record" and cmd["ms"] == 500
        expected = cmd["ms"] * wd.BYTES_PER_MS
        sock.push_bytes(b"\x01\x00" * (expected // 2))
        sock.push_bytes(b"\xff\xff" * 100)  # de más: se descarta
        sock.push_text({"type": "recorded", "id": cmd["id"], "bytes": expected})

    pcm, _ = await asyncio.gather(hub.record(device_id, 500), device())
    assert len(pcm) == 500 * wd.BYTES_PER_MS
    assert set(pcm[:4]) == {0x01, 0x00}
    await sock.close()
    await task
    assert hub.get(device_id) is None


@pytest.mark.asyncio
async def test_si_la_placa_se_desconecta_la_grabacion_falla_con_409():
    hub = wd.DeviceHub()
    device_id = uuid.uuid4()
    sock, task = await _connected(hub, device_id)

    async def drop():
        await asyncio.sleep(0.05)
        await sock.close()

    with pytest.raises(wd.DeviceError) as err:
        await asyncio.gather(hub.record(device_id, 1000), drop())
    assert err.value.status == 409
    await task


@pytest.mark.asyncio
async def test_sin_conexion_no_graba_y_una_reconexion_sustituye_a_la_vieja():
    hub = wd.DeviceHub()
    device_id = uuid.uuid4()
    with pytest.raises(wd.DeviceError):
        await hub.record(device_id, 1000)
    old, old_task = await _connected(hub, device_id)
    new, new_task = await _connected(hub, device_id)
    await old_task
    assert old.closed and hub.get(device_id).websocket is new
    await new.close()
    await new_task


@pytest.mark.asyncio
async def test_nivel_del_microfono():
    hub = wd.DeviceHub()
    device_id = uuid.uuid4()
    sock, task = await _connected(hub, device_id)
    await hub.set_monitor(device_id, True)
    assert sock.sent[-1] == {"type": "monitor", "on": True}
    sock.push_text({"type": "level", "dbfs": -42.5})
    await asyncio.sleep(0.05)
    assert hub.status(device_id)["level_dbfs"] == -42.5
    await sock.close()
    await task


def test_pcm_a_wav(tmp_path):
    path = tmp_path / "toma.wav"
    wd.pcm_to_wav(b"\x00\x00" * 16000, path)
    with wave.open(str(path)) as handle:
        assert handle.getframerate() == 16000 and handle.getnframes() == 16000
