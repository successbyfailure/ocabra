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
#: Cuenta atrás de la placa antes de grabar: destellos, uno cada 0,7 s.
MAX_COUNTDOWN = 5
COUNTDOWN_STEP_S = 0.7
#: Un nivel más viejo que esto ya no se muestra.
LEVEL_FRESH_S = 2.0

#: Placas con firmware. ``nvs`` es la partición que se genera (offset y tamaño
#: de la tabla de ESPHome); ``ready`` = hay firmware compilado y probado.
#: ``firmware: None`` = la placa lleva su propio firmware, que habla el mismo
#: protocolo: oCabra no lo instala, solo le da URL y token
#: (``POST /devices/{id}/token``).
BOARDS: dict[str, dict[str, Any]] = {
    "esp32-s3-box-3": {
        "label": "ESP32-S3-BOX-3",
        "chip": "ESP32-S3",
        "pins": False,
        "ready": True,
        "tested": True,
        "signals": "pantalla: logo, estado y vúmetro",
    },
    "waveshare-s3-audio": {
        "label": "Waveshare ESP32-S3-AUDIO-Board",
        "chip": "ESP32-S3",
        "pins": False,
        "ready": True,
        "tested": False,
        "signals": "anillo de 7 LEDs (estado y vúmetro); botón del centro: grabar una toma",
    },
    "atom-echo": {
        "label": "M5Stack Atom Echo",
        "chip": "ESP32",
        "pins": False,
        "ready": True,
        "tested": False,
        "signals": "LED RGB (estado y nivel); botón: grabar una toma",
    },
    "esp32-inmp441": {
        "label": "ESP32 con micrófono INMP441",
        "chip": "ESP32",
        "pins": True,
        "ready": True,
        "tested": False,
        "signals": "LED que elijas (el de la placa suele ser el GPIO2); BOOT: grabar una toma",
        "defaults": {
            "ws": 25,
            "sck": 26,
            "sd": 33,
            "channel": "left",
            "led_type": "gpio",
            "led_pin": 2,
        },
    },
    "esp32s3-inmp441": {
        "label": "ESP32-S3 con micrófono INMP441",
        "chip": "ESP32-S3",
        "pins": True,
        "ready": True,
        "tested": False,
        "signals": "LED RGB de la placa (GPIO48 en la DevKitC v1.0, 38 en la v1.1); BOOT: grabar una toma",
        "defaults": {
            "ws": 5,
            "sck": 6,
            "sd": 4,
            "channel": "left",
            "led_type": "rgb",
            "led_pin": 48,
        },
    },
    "glados-box3": {
        "label": "GLaDOS (ESP32-S3-BOX-3, firmware propio)",
        "chip": "ESP32-S3",
        "pins": False,
        "ready": False,
        "tested": False,
        "firmware": None,
        "signals": "las del firmware de GLaDOS",
    },
}


def has_recorder_firmware(board: str) -> bool:
    """La placa usa el firmware grabadora de oCabra (se instala desde aquí);
    ``False`` en las de firmware propio y en las desconocidas."""
    spec = BOARDS.get(board)
    return spec is not None and spec.get("firmware", "recorder") is not None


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
    #: Ganancia que dice la placa: ``{db, db_min, db_max, factor}`` (``db`` es
    #: None sin conversor con ganancia analógica).
    gain: dict[str, Any] = field(default_factory=dict)
    #: Última pulsación del botón de la placa (time.time()); la interfaz graba una toma.
    button_at: float | None = None
    gain_event: asyncio.Event = field(default_factory=asyncio.Event)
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
            "gain": conn.gain or None,
            "button_at": conn.button_at,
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
        elif kind == "button":
            conn.button_at = time.time()
        elif kind == "gain":
            conn.gain = {k: data.get(k) for k in ("db", "db_min", "db_max", "factor")}
            conn.gain_event.set()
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

    async def stream(
        self, device_id: uuid.UUID, ms: int, countdown: int = 0
    ) -> AsyncIterator[bytes]:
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
            countdown = max(0, min(int(countdown), MAX_COUNTDOWN))
            deadline = loop.time() + ms / 1000 + RECORD_SLACK_S + countdown * COUNTDOWN_STEP_S
            try:
                message: dict[str, Any] = {"type": "record", "id": rec.id, "ms": ms}
                if countdown:
                    message["countdown"] = countdown
                await conn.send(message)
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

    async def record(self, device_id: uuid.UUID, ms: int, countdown: int = 0) -> bytes:
        """Pide ``ms`` de audio a la placa y devuelve el PCM completo. Con
        ``countdown`` la placa da antes esos destellos (uno cada 0,7 s)."""
        return b"".join([chunk async for chunk in self.stream(device_id, ms, countdown)])

    async def signal(self, device_id: uuid.UUID, what: str) -> None:
        """Aviso visual en la placa (``detection``: destello azul); sin placa, nada."""
        conn = self._connections.get(device_id)
        if conn is not None:
            with _suppress():
                await conn.send({"type": "signal", "what": what})

    async def set_gain(
        self, device_id: uuid.UUID, db: float | None = None, factor: int | None = None
    ) -> dict[str, Any]:
        """Cambia la ganancia del micrófono (analógica en dB y/o digital ×) y
        devuelve la que confirma la placa (la guarda y sobrevive a reinicios)."""
        conn = self._connections.get(device_id)
        if conn is None:
            raise DeviceError("La placa no está conectada", 409)
        message: dict[str, Any] = {"type": "gain"}
        if db is not None:
            message["db"] = float(db)
        if factor is not None:
            message["factor"] = int(factor)
        conn.gain_event.clear()
        await conn.send(message)
        try:
            await asyncio.wait_for(conn.gain_event.wait(), 5)
        except TimeoutError as exc:
            raise DeviceError("La placa no confirmó la ganancia (¿firmware viejo?)", 504) from exc
        return dict(conn.gain)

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


# ── Niveles del micrófono y consejo de ganancia ──────────────────────────────

#: Ventana para medir la voz (como el control de calidad de las tomas).
LEVEL_WINDOW_S = 0.05
#: Objetivo: la voz a la distancia de uso, con picos de ventana en este rango.
TARGET_FAR_DBFS = (-30.0, -15.0)
#: De cerca, las muestras no deberían pasar de aquí (margen antes de saturar).
NEAR_MAX_PEAK_DBFS = -3.0
#: Voz por encima del ruido de fondo.
MIN_SNR_DB = 20.0


def _dbfs(value: float) -> float:
    import math

    return round(20 * math.log10(max(value, 1e-9)), 1)


def levels(pcm: bytes) -> dict[str, Any]:
    """Niveles de un audio de la placa (PCM 16 bits): ``loudest_dbfs`` (la
    ventana de 50 ms más fuerte: la voz), ``floor_dbfs`` (percentil 10: el
    ruido de fondo), ``peak_dbfs`` (la muestra más alta) y ``clipping`` (parte
    de muestras al límite)."""
    import numpy as np

    data = np.frombuffer(pcm, dtype=np.int16).astype(np.float64) / 32768.0
    if data.size == 0:
        return {
            "seconds": 0.0,
            "loudest_dbfs": None,
            "floor_dbfs": None,
            "peak_dbfs": None,
            "clipping": 0.0,
        }
    win = int(SAMPLE_RATE * LEVEL_WINDOW_S)
    count = max(1, data.size // win)
    frames = data[: count * win].reshape(count, win) if data.size >= win else data.reshape(1, -1)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    return {
        "seconds": round(data.size / SAMPLE_RATE, 2),
        "loudest_dbfs": _dbfs(float(rms.max())),
        "floor_dbfs": _dbfs(float(np.percentile(rms, 10))),
        "peak_dbfs": _dbfs(float(np.abs(data).max())),
        "clipping": round(float(np.mean(np.abs(data) >= 0.999)), 5),
    }


def gain_advice(
    gain: dict[str, Any] | None,
    noise: dict[str, Any] | None = None,
    near: dict[str, Any] | None = None,
    far: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Consejo de ganancia a partir de tres medidas de la placa: silencio de la
    sala (``noise``), la palabra de cerca (``near``, ~1 m) y de lejos (``far``,
    ~3 m). Devuelve ``{status, message, suggest_db, suggest_factor, snr_db}``;
    ``status`` es ``ok``, ``raise``, ``lower`` o ``incomplete``.

    Primero se mueve la ganancia analógica (mejora la voz frente al ruido del
    conversor); la digital solo si la analógica ya está al tope o no existe.
    """
    gain = gain or {}
    db, db_max = gain.get("db"), gain.get("db_max") or 37.5
    db_min = gain.get("db_min") or 0.0
    factor = int(gain.get("factor") or 1)
    out: dict[str, Any] = {"suggest_db": None, "suggest_factor": None, "snr_db": None}
    if not far or far.get("loudest_dbfs") is None:
        return {
            **out,
            "status": "incomplete",
            "message": "Graba la palabra de lejos para poder aconsejar.",
        }
    voice = float(far["loudest_dbfs"])
    if noise and noise.get("loudest_dbfs") is not None:
        out["snr_db"] = round(voice - float(noise["loudest_dbfs"]), 1)
    if (
        near
        and (near.get("clipping") or 0) > 0.0005
        or (near and (near.get("peak_dbfs") or -99) > NEAR_MAX_PEAK_DBFS)
    ):
        step = 6.0
        if db is not None and db - step >= db_min:
            return {
                **out,
                "status": "lower",
                "suggest_db": db - step,
                "message": f"De cerca satura: baja la ganancia analógica a {db - step:g} dB.",
            }
        if factor > 1:
            return {
                **out,
                "status": "lower",
                "suggest_factor": max(1, factor // 2),
                "message": f"De cerca satura: baja la ganancia digital a ×{max(1, factor // 2)}.",
            }
        return {
            **out,
            "status": "lower",
            "message": "De cerca satura aunque la ganancia está al mínimo: habla un poco más lejos.",
        }
    low, high = TARGET_FAR_DBFS
    if voice < low:
        missing = low - voice
        if db is not None and db < db_max:
            target = min(db_max, db + 1.5 * round(missing / 1.5 + 0.49))
            return {
                **out,
                "status": "raise",
                "suggest_db": target,
                "message": f"De lejos tu voz llega a {voice:g} dBFS, baja para la placa: sube la ganancia analógica a {target:g} dB.",
            }
        target_factor = factor
        while target_factor < 64 and voice + _dbfs_ratio(target_factor, factor) < low:
            target_factor *= 2
        if target_factor != factor:
            return {
                **out,
                "status": "raise",
                "suggest_factor": target_factor,
                "message": f"De lejos tu voz llega a {voice:g} dBFS: sube la ganancia digital a ×{target_factor} (la analógica ya está al máximo).",
            }
    if out["snr_db"] is not None and out["snr_db"] < MIN_SNR_DB:
        return {
            **out,
            "status": "ok",
            "message": f"El nivel es bueno, pero la voz solo supera al ruido de la sala en {out['snr_db']:g} dB: graba más ruido de la casa para que el modelo aprenda a ignorarlo.",
        }
    if voice > high:
        return {
            **out,
            "status": "ok",
            "message": f"De lejos tu voz llega a {voice:g} dBFS: bien, con margen. No hace falta tocar nada.",
        }
    return {
        **out,
        "status": "ok",
        "message": f"De lejos tu voz llega a {voice:g} dBFS: en el punto bueno. Deja la ganancia así.",
    }


def _dbfs_ratio(new: int, old: int) -> float:
    import math

    return 20 * math.log10(new / old)
