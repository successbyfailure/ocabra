"""Placas ESP que graban muestras de palabras de activación (``core/wakeword_devices.py``).

Flujo: el usuario da de alta la placa (``POST /devices``), la instala desde el
navegador con el firmware (``GET /devices/firmware/{board}``) más la partición
NVS que devuelve ``POST /devices/{id}/install`` (WiFi + URL + token nuevo), y
la placa se conecta sola a ``/devices/ws``. Las placas con firmware propio
(GLaDOS) no se instalan desde aquí: ``POST /devices/{id}/token`` les da la URL
y el token, que se configuran en su firmware. Desde ahí la interfaz la hace
grabar tomas (``POST /devices/{id}/capture``), que sube a un conjunto de
muestras como las del navegador.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from ocabra.api._deps_auth import UserContext, require_role
from ocabra.api.internal.wakeword import public_base
from ocabra.config import settings
from ocabra.core import wakeword_devices as wd
from ocabra.database import AsyncSessionLocal
from ocabra.db.wakeword import WakewordDevice

router = APIRouter(tags=["wakeword"])
# El WebSocket de las placas se autentica con su propio token, no con la sesión.
device_router = APIRouter(tags=["wakeword"])

_NAME = Annotated[str, Field(min_length=1, max_length=80)]
WS_PATH = "/ocabra/training/wakeword/devices/ws"


class DeviceCreate(BaseModel):
    name: _NAME
    board: str = Field(min_length=1, max_length=40)


class DeviceRename(BaseModel):
    name: _NAME


class DevicePins(BaseModel):
    """Montajes con INMP441: pines del micrófono y LED de estado."""

    ws: int = Field(ge=0, le=48)
    sck: int = Field(ge=0, le=48)
    sd: int = Field(ge=0, le=48)
    channel: str = Field(default="left", pattern="^(left|right)$")
    led_type: str = Field(default="none", pattern="^(none|rgb|gpio)$")
    led_pin: int | None = Field(default=None, ge=0, le=48)


class DeviceInstall(BaseModel):
    ssid: str = Field(min_length=1, max_length=32)
    password: str = Field(default="", max_length=64)
    pins: DevicePins | None = None


class MonitorBody(BaseModel):
    on: bool


class GainBody(BaseModel):
    db: float | None = Field(default=None, ge=0, le=37.5)
    factor: int | None = Field(default=None, ge=1, le=64)


class Levels(BaseModel):
    seconds: float | None = None
    loudest_dbfs: float | None = None
    floor_dbfs: float | None = None
    peak_dbfs: float | None = None
    clipping: float | None = None


class AdviceBody(BaseModel):
    noise: Levels | None = None
    near: Levels | None = None
    far: Levels | None = None


class CaptureBody(BaseModel):
    ms: int = Field(default=2500, ge=200, le=wd.MAX_RECORD_MS)
    #: Destellos de la placa antes de grabar (0–5, uno cada 0,7 s).
    countdown: int = Field(default=0, ge=0, le=wd.MAX_COUNTDOWN)


def _hub(request: Request) -> wd.DeviceHub:
    hub = getattr(request.app.state, "wakeword_devices", None)
    if hub is None:
        hub = wd.DeviceHub()
        request.app.state.wakeword_devices = hub
    return hub


def _firmware_dir(board: str) -> Path:
    return Path(settings.training_data_dir) / "wakeword" / "firmware" / board


def _firmware_meta(board: str) -> dict[str, Any] | None:
    if not wd.has_recorder_firmware(board):
        return None
    path = _firmware_dir(board) / "meta.json"
    if not path.is_file() or not (_firmware_dir(board) / "firmware.factory.bin").is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _ws_url(request: Request) -> str:
    """URL pública del WebSocket de las placas (``wss://`` detrás de HTTPS)."""
    base = public_base(request)
    if base.startswith("https://"):
        return "wss://" + base.removeprefix("https://") + WS_PATH
    return "ws://" + base.removeprefix("http://") + WS_PATH


async def _rotate_token(device_id: uuid.UUID) -> str:
    """Token nuevo para la placa; el anterior deja de valer."""
    token = wd.new_token()
    async with AsyncSessionLocal() as session:
        stored = await session.get(WakewordDevice, device_id)
        if stored is None:
            raise HTTPException(404, "No existe esa placa")
        stored.token_hash = wd.hash_token(token)
        await session.commit()
    return token


def _device_dict(row: WakewordDevice, hub: wd.DeviceHub) -> dict[str, Any]:
    board = wd.BOARDS.get(row.board, {})
    return {
        "id": str(row.id),
        "name": row.name,
        "board": row.board,
        "board_label": board.get("label", row.board),
        "custom_firmware": row.board in wd.BOARDS and not wd.has_recorder_firmware(row.board),
        "mac": row.mac,
        "firmware": row.firmware,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "last_seen_at": row.last_seen_at.isoformat() if row.last_seen_at else None,
        **hub.status(row.id),
    }


async def _own_device(device_id: uuid.UUID, user: UserContext) -> WakewordDevice:
    """La placa, si es de quien pregunta (o es administrador): hacer grabar a
    una placa ajena sería escuchar la casa de otro."""
    async with AsyncSessionLocal() as session:
        row = await session.get(WakewordDevice, device_id)
    if row is None or (not user.is_admin and str(row.created_by) != str(user.user_id)):
        raise HTTPException(404, "No existe esa placa")
    return row


def _err(exc: Exception) -> HTTPException:
    if isinstance(exc, wd.DeviceError):
        return HTTPException(exc.status, str(exc))
    raise exc


@router.get("/training/wakeword/devices/boards", summary="Boards with recorder firmware")
async def list_boards(
    _user: UserContext = Depends(require_role("model_manager")),
) -> list[dict[str, Any]]:
    """Boards the recorder firmware supports.

    Returns:
        ``[{id, label, chip, pins, available, version, custom_firmware}]``:
        ``available`` when the recorder firmware is built and published on this
        server; ``custom_firmware`` for boards that bring their own firmware
        (never installed from here: they get a URL and token from ``/token``).
    """
    out = []
    for board_id, board in wd.BOARDS.items():
        meta = _firmware_meta(board_id) if board.get("ready") else None
        out.append(
            {
                "id": board_id,
                "label": board["label"],
                "chip": board["chip"],
                "pins": board["pins"],
                "available": meta is not None,
                "version": (meta or {}).get("version"),
                "tested": board.get("tested", False),
                "signals": board.get("signals"),
                "defaults": board.get("defaults"),
                "custom_firmware": not wd.has_recorder_firmware(board_id),
            }
        )
    return out


@router.get("/training/wakeword/devices/firmware/{board}", summary="Recorder firmware image")
async def get_firmware(
    board: str,
    _user: UserContext = Depends(require_role("model_manager")),
) -> FileResponse:
    """The factory image (flashed at 0x0) of the recorder firmware for ``board``.

    Response headers ``X-Firmware-Version``, ``X-Nvs-Offset`` and ``X-Nvs-Size``
    tell the installer where the NVS partition from ``/install`` goes.
    """
    meta = _firmware_meta(board) if board in wd.BOARDS else None
    if meta is None:
        raise HTTPException(404, "No hay firmware para esa placa")
    return FileResponse(
        _firmware_dir(board) / "firmware.factory.bin",
        media_type="application/octet-stream",
        headers={
            "X-Firmware-Version": str(meta.get("version", "")),
            "X-Nvs-Offset": str(meta["nvs_offset"]),
            "X-Nvs-Size": str(meta["nvs_size"]),
            "Cache-Control": "no-store",
        },
    )


@router.get("/training/wakeword/devices", summary="List recorder boards")
async def list_devices(
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> list[dict[str, Any]]:
    """The caller's recorder boards (an administrator sees every one).

    Returns:
        ``[{id, name, board, board_label, mac, firmware, last_seen_at, online,
        level_dbfs, ...}]``.
    """
    hub = _hub(request)
    async with AsyncSessionLocal() as session:
        query = select(WakewordDevice).order_by(WakewordDevice.created_at)
        if not user.is_admin:
            query = query.where(WakewordDevice.created_by == uuid.UUID(str(user.user_id)))
        rows = (await session.execute(query)).scalars().all()
    return [_device_dict(row, hub) for row in rows]


@router.post("/training/wakeword/devices", status_code=201, summary="Register a recorder board")
async def create_device(
    body: DeviceCreate,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Register a board before installing the recorder firmware on it.

    Parameters:
        name: How the user calls it («BOX-3 del salón»).
        board: One of ``/devices/boards``.

    Returns:
        The board (no token yet: ``/install`` creates it).
    """
    if body.board not in wd.BOARDS:
        raise HTTPException(400, "Placa desconocida")
    row = WakewordDevice(
        name=body.name.strip(),
        board=body.board,
        token_hash=wd.hash_token(wd.new_token()),  # se sustituye al instalar
        created_by=uuid.UUID(str(user.user_id)) if user.user_id else None,
    )
    async with AsyncSessionLocal() as session:
        session.add(row)
        await session.commit()
        await session.refresh(row)
    return _device_dict(row, _hub(request))


@router.post("/training/wakeword/devices/{device_id}/install", summary="NVS image for a board")
async def install_device(
    device_id: uuid.UUID,
    body: DeviceInstall,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> Response:
    """NVS partition for installing the recorder on this board: WiFi, the
    WebSocket URL and a new token (the previous one stops working).

    The WiFi password is written into the image only; it is not stored.

    Parameters:
        ssid: WiFi network the board joins.
        password: Its password (empty for an open network).

    Returns:
        ``application/octet-stream`` with the image; ``X-Nvs-Offset`` says
        where to flash it.
    """
    row = await _own_device(device_id, user)
    if not wd.has_recorder_firmware(row.board):
        raise HTTPException(
            409, "Esta placa lleva su propio firmware: pide la URL y el token con /token"
        )
    meta = _firmware_meta(row.board)
    if meta is None:
        raise HTTPException(409, "No hay firmware para esa placa")
    token = wd.new_token()
    entries = {"url": _ws_url(request), "token": token, "ssid": body.ssid, "pass": body.password}
    if body.pins is not None:
        if not wd.BOARDS.get(row.board, {}).get("pins"):
            raise HTTPException(400, "Esta placa no lleva pines configurables")
        pins = body.pins
        if len({pins.ws, pins.sck, pins.sd}) != 3:
            raise HTTPException(400, "Los tres pines del micrófono tienen que ser distintos")
        entries |= {
            "pin_ws": str(pins.ws),
            "pin_sck": str(pins.sck),
            "pin_sd": str(pins.sd),
            "mic_ch": pins.channel,
            "led_type": pins.led_type,
        }
        if pins.led_pin is not None:
            entries["led_pin"] = str(pins.led_pin)
    try:
        image = wd.nvs_image(entries, int(meta["nvs_size"]))
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    async with AsyncSessionLocal() as session:
        stored = await session.get(WakewordDevice, device_id)
        stored.token_hash = wd.hash_token(token)
        await session.commit()
    return Response(
        image,
        media_type="application/octet-stream",
        headers={"X-Nvs-Offset": str(meta["nvs_offset"]), "Cache-Control": "no-store"},
    )


@router.post("/training/wakeword/devices/{device_id}/token", summary="New token for a board")
async def device_token(
    device_id: uuid.UUID,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, str]:
    """A new token for the board and the WebSocket URL it connects to, for
    firmwares that are not installed from oCabra (``custom_firmware`` boards
    such as GLaDOS on an ESP32-S3-BOX-3) or to rotate a leaked token.

    The previous token stops working and, if the board is connected with it,
    it is disconnected. Works whether or not a recorder firmware image is
    published for the board. The token is shown only once (only its hash is
    stored).

    Returns:
        ``{"url": "wss://<public host>/ocabra/training/wakeword/devices/ws",
        "token": "owd_..."}``: the board connects there with
        ``Authorization: Bearer <token>``.
    """
    await _own_device(device_id, user)
    token = await _rotate_token(device_id)
    conn = _hub(request).get(device_id)
    if conn is not None:
        try:
            await conn.websocket.close(code=1008)
        except Exception:  # noqa: BLE001
            pass
    return {"url": _ws_url(request), "token": token}


@router.get("/training/wakeword/devices/{device_id}", summary="Recorder board status")
async def get_device(
    device_id: uuid.UUID,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """One board: whether it is connected and, with the monitor on, its
    microphone level (``level_dbfs``, refreshed every 250 ms)."""
    return _device_dict(await _own_device(device_id, user), _hub(request))


@router.patch("/training/wakeword/devices/{device_id}", summary="Rename a recorder board")
async def rename_device(
    device_id: uuid.UUID,
    body: DeviceRename,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Rename a board."""
    await _own_device(device_id, user)
    async with AsyncSessionLocal() as session:
        row = await session.get(WakewordDevice, device_id)
        row.name = body.name.strip()
        await session.commit()
        await session.refresh(row)
    return _device_dict(row, _hub(request))


@router.delete(
    "/training/wakeword/devices/{device_id}", status_code=204, summary="Remove a recorder board"
)
async def delete_device(
    device_id: uuid.UUID,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> Response:
    """Forget a board; its token stops working and it is disconnected."""
    await _own_device(device_id, user)
    async with AsyncSessionLocal() as session:
        row = await session.get(WakewordDevice, device_id)
        await session.delete(row)
        await session.commit()
    conn = _hub(request).get(device_id)
    if conn is not None:
        try:
            await conn.websocket.close(code=1000)
        except Exception:  # noqa: BLE001
            pass
    return Response(status_code=204)


@router.post("/training/wakeword/devices/{device_id}/monitor", summary="Microphone level on/off")
async def monitor_device(
    device_id: uuid.UUID,
    body: MonitorBody,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Turn the microphone level meter on or off (read it with ``GET``)."""
    row = await _own_device(device_id, user)
    try:
        await _hub(request).set_monitor(device_id, body.on)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return _device_dict(row, _hub(request))


@router.post("/training/wakeword/devices/{device_id}/capture", summary="Record audio on a board")
async def capture_on_device(
    device_id: uuid.UUID,
    body: CaptureBody,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> Response:
    """Record ``ms`` milliseconds with the board's microphone.

    Nothing is stored: the interface checks the take and uploads it to a
    sample set like a browser recording (``POST /sample-sets/{id}/files``).

    Parameters:
        ms: Length (200 ms – 120 s; about 2.5 s for a take of the wake word).

    Returns:
        ``audio/wav`` (16 kHz, mono, 16 bits).
    """
    await _own_device(device_id, user)
    try:
        pcm = await _hub(request).record(device_id, body.ms, body.countdown)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    return Response(
        wd.wav_bytes(pcm), media_type="audio/wav", headers={"Cache-Control": "no-store"}
    )


@router.post("/training/wakeword/devices/{device_id}/gain", summary="Set a board's mic gain")
async def set_device_gain(
    device_id: uuid.UUID,
    body: GainBody,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Change the microphone gain of a board; it keeps it across reboots.

    Parameters:
        db: Analog gain of the ADC (ES7210: 0–37.5 dB), on boards that have one.
        factor: Digital gain (×1–×64), applied to the samples.

    Returns:
        The gain the board confirms: ``{db, db_min, db_max, factor}``.
    """
    await _own_device(device_id, user)
    if body.db is None and body.factor is None:
        raise HTTPException(400, "Indica db o factor")
    try:
        return await _hub(request).set_gain(device_id, body.db, body.factor)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc


@router.post(
    "/training/wakeword/devices/{device_id}/measure", summary="Measure mic levels on a board"
)
async def measure_on_device(
    device_id: uuid.UUID,
    body: CaptureBody,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Record ``ms`` with the board's microphone and return its levels (the
    audio is not kept): ``loudest_dbfs`` (the voice), ``floor_dbfs`` (the
    room's background), ``peak_dbfs`` and ``clipping``, plus the gain in use."""
    await _own_device(device_id, user)
    hub = _hub(request)
    try:
        pcm = await hub.record(device_id, body.ms)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    conn = hub.get(device_id)
    return {**wd.levels(pcm), "gain": conn.gain if conn else None}


@router.post("/training/wakeword/devices/{device_id}/advice", summary="Gain advice for a board")
async def device_gain_advice(
    device_id: uuid.UUID,
    body: AdviceBody,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Advice on the microphone gain from three measurements (``/measure``):
    the silent room, the wake word at ~1 m and at ~3 m.

    Returns:
        ``{status: ok|raise|lower|incomplete, message, suggest_db,
        suggest_factor, snr_db}``.
    """
    await _own_device(device_id, user)
    conn = _hub(request).get(device_id)

    def dump(lv: Levels | None) -> dict[str, Any] | None:
        return lv.model_dump() if lv else None

    return wd.gain_advice(
        conn.gain if conn else None, dump(body.noise), dump(body.near), dump(body.far)
    )


@router.get(
    "/training/wakeword/devices/{device_id}/listen", summary="Try a wake word live on a board"
)
async def listen_on_device(
    device_id: uuid.UUID,
    job_id: uuid.UUID,
    request: Request,
    seconds: Annotated[int, Query(ge=5, le=wd.MAX_RECORD_MS // 1000)] = 60,
    user: UserContext = Depends(require_role("model_manager")),
) -> StreamingResponse:
    """Listen through the board's microphone and run a trained wake word on
    the audio as it arrives, like ESPHome would.

    Parameters:
        job_id: A completed wake-word job (its served model and threshold).
        seconds: How long to listen (5–120 s); closing the stream stops it.

    Returns:
        ``text/event-stream``: ``score`` events ``{t, p}`` (moving average,
        throttled to about 10 per second), ``detection`` events ``{t, p}``, and
        a final ``end`` (or ``error`` with ``detail``).
    """
    from ocabra.api.internal.wakeword import _manager
    from ocabra.core import wakeword_inference

    await _own_device(device_id, user)
    if not wakeword_inference.available():
        raise HTTPException(503, "Falta ai-edge-litert o pymicro-features en esta imagen del api")
    manager = _manager(request)
    try:
        job = await manager.get_job(job_id)
        tflite = manager.artifact(job, "tflite")
        manifest = json.loads(manager.artifact(job, "json").read_text())
    except Exception as exc:  # noqa: BLE001
        from ocabra.api.internal.wakeword import _err as job_err

        raise job_err(exc) from exc
    micro = manifest.get("micro") or {}
    cutoff = float(micro.get("probability_cutoff") or 0.9)
    window = int(micro.get("sliding_window_size") or 5)
    hub = _hub(request)
    if hub.get(device_id) is None:
        raise HTTPException(409, "La placa no está conectada")

    def event(kind: str, data: dict[str, Any]) -> bytes:
        return f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode()

    async def events():
        detector = await asyncio.to_thread(wakeword_inference.LiveDetector, tflite, cutoff, window)
        yield event("start", {"cutoff": cutoff, "window": window, "seconds": seconds})
        last_sent = -1.0
        try:
            async for chunk in hub.stream(device_id, seconds * 1000):
                out = await asyncio.to_thread(detector.feed, chunk)
                for t, p in out["detections"]:
                    await hub.signal(device_id, "detection")
                    yield event("detection", {"t": t, "p": p})
                if out["scores"]:
                    t, p = max(out["scores"], key=lambda item: item[1])
                    if t - last_sent >= 0.1 or p >= cutoff:
                        last_sent = t
                        yield event("score", {"t": t, "p": p})
            yield event("end", {})
        except wd.DeviceError as exc:
            yield event("error", {"detail": str(exc)})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@device_router.websocket("/training/wakeword/devices/ws")
async def device_socket(websocket: WebSocket) -> None:
    """The recorder firmware's connection (``Authorization: Bearer <token>``).

    See ``core/wakeword_devices.py`` for the protocol.
    """
    from ocabra.core.privacy import zero_data

    auth = websocket.headers.get("authorization", "")
    token = auth.removeprefix("Bearer ").strip()
    if not token.startswith(wd.TOKEN_PREFIX) or zero_data():
        await websocket.close(code=1008)
        return
    async with AsyncSessionLocal() as session:
        row = (
            await session.execute(
                select(WakewordDevice).where(WakewordDevice.token_hash == wd.hash_token(token))
            )
        ).scalar_one_or_none()
    if row is None:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    hub: wd.DeviceHub = getattr(websocket.app.state, "wakeword_devices", None) or wd.DeviceHub()
    websocket.app.state.wakeword_devices = hub
    device_id = row.id

    async def remember(info: dict[str, Any] | None = None) -> None:
        async with AsyncSessionLocal() as session:
            stored = await session.get(WakewordDevice, device_id)
            if stored is None:
                return
            stored.last_seen_at = datetime.now(UTC)
            if info:
                stored.mac = info.get("mac") or stored.mac
                stored.firmware = info.get("fw") or stored.firmware
            await session.commit()

    await remember()
    serving = asyncio.create_task(hub.serve(device_id, websocket))
    # Guarda la MAC y el firmware en cuanto llega el saludo.
    for _ in range(50):
        conn = hub.get(device_id)
        if serving.done() or (conn is not None and conn.info):
            break
        await asyncio.sleep(0.1)
    conn = hub.get(device_id)
    if conn is not None and conn.info:
        await remember(conn.info)
    try:
        await serving
    finally:
        await remember()
