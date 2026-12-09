"""Placas ESP que graban muestras de palabras de activación con su micrófono.

El firmware grabadora (``firmware/wakeword-recorder``) se instala desde el
navegador. oCabra genera para cada placa una partición NVS con el WiFi, la URL
del WebSocket y un token propio; la placa se conecta sola a
``/ocabra/training/wakeword/devices/ws`` y espera órdenes:

* ``{"type":"record","id":..,"ms":..}`` → manda ese audio en tramas binarias
  (PCM 16 bits LE, mono, 16 kHz) y después ``{"type":"recorded",..}``.
* ``{"type":"monitor","on":true}`` → manda ``{"type":"level","dbfs":..}``
  cada 250 ms (el medidor de la interfaz).

Las conexiones viven en memoria (``DeviceHub``): el api corre en un solo
proceso. Una placa solo graba para quien la instaló o un administrador.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import secrets
import time
import uuid
import wave
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

SAMPLE_RATE = 16000
BYTES_PER_MS = SAMPLE_RATE * 2 // 1000
MAX_RECORD_MS = 120_000
TOKEN_PREFIX = "owd_"
#: Margen sobre la duración pedida para recibir el audio (red, arranque del micro).
RECORD_SLACK_S = 8.0
#: Un nivel más viejo que esto ya no se muestra.
LEVEL_FRESH_S = 2.0

#: Placas con firmware. ``nvs`` es la partición que se genera (offset y tamaño
#: de la tabla de ESPHome); ``ready`` = hay firmware compilado y probado.
BOARDS: dict[str, dict[str, Any]] = {
    "esp32-s3-box-3": {
        "label": "ESP32-S3-BOX-3",
        "chip": "ESP32-S3",
        "pins": False,
        "ready": True,
    },
    "waveshare-s3-audio": {
        "label": "Waveshare ESP32-S3-AUDIO-Board",
        "chip": "ESP32-S3",
        "pins": False,
        "ready": False,
    },
    "atom-echo": {"label": "M5Stack Atom Echo", "chip": "ESP32", "pins": False, "ready": False},
    "esp32-inmp441": {
        "label": "ESP32 con micrófono INMP441",
        "chip": "ESP32",
        "pins": True,
        "ready": False,
    },
    "esp32s3-inmp441": {
        "label": "ESP32-S3 con micrófono INMP441",
        "chip": "ESP32-S3",
        "pins": True,
        "ready": False,
    },
}


class DeviceError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def new_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def nvs_image(entries: dict[str, str], size: int) -> bytes:
    """Partición NVS (formato v2 de ESP-IDF) con ``entries`` en el espacio ``ocabra``.

    La lee el componente ``ocabra_recorder`` al arrancar. ``size`` es el de la
    partición ``nvs`` de la tabla del firmware.
    """
    from esp_idf_nvs_partition_gen import nvs_partition_gen as gen

    buffer = io.BytesIO()
    # Como el CLI (``check_size``): una página de 4 KB queda reservada y el
    # generador la añade al final; sin restarla la imagen se pasa de tamaño.
    nvs = gen.nvs_open(buffer, size - 0x1000, version=gen.Page.VERSION2)
    gen.write_entry(nvs, "ocabra", "namespace", "", "")
    for key, value in entries.items():
        if value:
            gen.write_entry(nvs, key, "data", "string", value)
    gen.nvs_close(nvs)
    image = buffer.getvalue()
    if len(image) > size:
        raise DeviceError("La configuración no cabe en la partición NVS")
    return image


def wav_bytes(pcm: bytes) -> bytes:
    """PCM de la placa (16 bits LE, mono, 16 kHz) como WAV."""
    out = io.BytesIO()
    with wave.open(out, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm)
    return out.getvalue()


@dataclass
class _Recording:
    id: str
    expected: int
    #: Trozos de audio según llegan; ``None`` al terminar y una ``DeviceError``
    #: si se corta (``DeviceHub.stream``).
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    received: int = 0
    done: bool = False


@dataclass
class DeviceConnection:
    device_id: uuid.UUID
    websocket: Any
    info: dict[str, Any] = field(default_factory=dict)
    connected_at: float = field(default_factory=time.time)
    level_dbfs: float | None = None
    level_at: float = 0.0
    monitor: bool = False
    recording: _Recording | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def send(self, message: dict[str, Any]) -> None:
        async with self.send_lock:
            await self.websocket.send_text(json.dumps(message))


class DeviceHub:
    """Las placas conectadas ahora mismo (``device_id → DeviceConnection``)."""

    def __init__(self) -> None:
        self._connections: dict[uuid.UUID, DeviceConnection] = {}

    def get(self, device_id: uuid.UUID) -> DeviceConnection | None:
        return self._connections.get(device_id)

    def status(self, device_id: uuid.UUID) -> dict[str, Any]:
        conn = self._connections.get(device_id)
        if conn is None:
            return {"online": False}
        fresh = conn.level_dbfs is not None and time.time() - conn.level_at <= LEVEL_FRESH_S
        return {
            "online": True,
            "connected_at": conn.connected_at,
            "monitor": conn.monitor,
            "recording": conn.recording is not None,
            "level_dbfs": conn.level_dbfs if fresh else None,
            "info": conn.info,
        }

    async def serve(self, device_id: uuid.UUID, websocket: Any) -> None:
        """Atiende la conexión de una placa hasta que se cierra.

        Una conexión nueva de la misma placa sustituye a la anterior (la placa
        se reconecta sola tras un corte y la vieja puede tardar en caer).
        """
        old = self._connections.get(device_id)
        conn = DeviceConnection(device_id=device_id, websocket=websocket)
        self._connections[device_id] = conn
        if old is not None:
            self._fail_recording(old, "La placa se reconectó")
            with _suppress():
                await old.websocket.close(code=1000)
        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    self._on_audio(conn, message["bytes"])
                elif message.get("text") is not None:
                    self._on_text(conn, message["text"])
        finally:
            self._fail_recording(conn, "La placa se desconectó")
            if self._connections.get(device_id) is conn:
                self._connections.pop(device_id, None)

    def _on_text(self, conn: DeviceConnection, text: str) -> None:
        try:
            data = json.loads(text)
        except ValueError:
            return
        kind = data.get("type")
        if kind == "hello":
            conn.info = {
                k: data.get(k) for k in ("board", "fw", "mac", "sample_rate", "bits", "channels")
            }
        elif kind == "level":
            try:
                conn.level_dbfs = float(data.get("dbfs"))
                conn.level_at = time.time()
            except (TypeError, ValueError):
                pass
        elif kind == "recorded":
            rec = conn.recording
            if rec is not None and data.get("id") == rec.id:
                self._end_recording(rec, None)

    def _on_audio(self, conn: DeviceConnection, chunk: bytes) -> None:
        rec = conn.recording
        if rec is None or rec.done:
            return
        room = rec.expected - rec.received
        if room > 0:
            piece = chunk[:room]
            rec.received += len(piece)
            rec.queue.put_nowait(piece)

    @staticmethod
    def _end_recording(rec: _Recording, item: DeviceError | None) -> None:
        if not rec.done:
            rec.done = True
            rec.queue.put_nowait(item)

    def _fail_recording(self, conn: DeviceConnection, reason: str) -> None:
        if conn.recording is not None:
            self._end_recording(conn.recording, DeviceError(reason, 409))

    async def stream(self, device_id: uuid.UUID, ms: int) -> AsyncIterator[bytes]:
        """Pide ``ms`` de audio a la placa y lo devuelve en trozos según llega
        (PCM 16 bits, 16 kHz). Si quien lo consume para antes, la placa deja
        de grabar."""
        conn = self._connections.get(device_id)
        if conn is None:
            raise DeviceError("La placa no está conectada", 409)
        ms = max(200, min(int(ms), MAX_RECORD_MS))
        if conn.lock.locked():
            raise DeviceError("La placa ya está grabando", 409)
        async with conn.lock:
            rec = _Recording(id=uuid.uuid4().hex[:12], expected=ms * BYTES_PER_MS)
            conn.recording = rec
            loop = asyncio.get_running_loop()
            deadline = loop.time() + ms / 1000 + RECORD_SLACK_S
            try:
                await conn.send({"type": "record", "id": rec.id, "ms": ms})
                while True:
                    try:
                        item = await asyncio.wait_for(rec.queue.get(), deadline - loop.time())
                    except TimeoutError as exc:
                        raise DeviceError("La placa no envió el audio a tiempo", 504) from exc
                    if item is None:
                        return
                    if isinstance(item, DeviceError):
                        raise item
                    yield item
            finally:
                conn.recording = None
                if not rec.done:
                    rec.done = True
                    with _suppress():
                        await conn.send({"type": "stop"})

    async def record(self, device_id: uuid.UUID, ms: int) -> bytes:
        """Pide ``ms`` de audio a la placa y devuelve el PCM completo."""
        return b"".join([chunk async for chunk in self.stream(device_id, ms)])

    async def set_monitor(self, device_id: uuid.UUID, on: bool) -> None:
        conn = self._connections.get(device_id)
        if conn is None:
            raise DeviceError("La placa no está conectada", 409)
        conn.monitor = bool(on)
        if not on:
            conn.level_dbfs = None
        await conn.send({"type": "monitor", "on": bool(on)})


class _suppress:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> bool:
        return True
