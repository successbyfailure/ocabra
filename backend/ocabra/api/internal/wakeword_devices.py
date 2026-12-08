"""Placas ESP que graban muestras de palabras de activación (``core/wakeword_devices.py``).

Flujo: el usuario da de alta la placa (``POST /devices``), la instala desde el
navegador con el firmware (``GET /devices/firmware/{board}``) más la partición
NVS que devuelve ``POST /devices/{id}/install`` (WiFi + URL + token nuevo), y
la placa se conecta sola a ``/devices/ws``. Desde ahí la interfaz la hace
grabar tomas a un conjunto de muestras (``POST /devices/{id}/record``).
"""

from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from ocabra.api._deps_auth import UserContext, require_role
from ocabra.api.internal.wakeword import _manager, public_base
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


class DeviceInstall(BaseModel):
    ssid: str = Field(min_length=1, max_length=32)
    password: str = Field(default="", max_length=64)


class MonitorBody(BaseModel):
    on: bool


class RecordBody(BaseModel):
    set_id: uuid.UUID
    ms: int = Field(default=2000, ge=200, le=wd.MAX_RECORD_MS)
    speaker: str | None = Field(default=None, max_length=80)


def _hub(request: Request) -> wd.DeviceHub:
    hub = getattr(request.app.state, "wakeword_devices", None)
    if hub is None:
        hub = wd.DeviceHub()
        request.app.state.wakeword_devices = hub
    return hub


def _firmware_dir(board: str) -> Path:
    return Path(settings.training_data_dir) / "wakeword" / "firmware" / board


def _firmware_meta(board: str) -> dict[str, Any] | None:
    path = _firmware_dir(board) / "meta.json"
    if not path.is_file() or not (_firmware_dir(board) / "firmware.factory.bin").is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _device_dict(row: WakewordDevice, hub: wd.DeviceHub) -> dict[str, Any]:
    board = wd.BOARDS.get(row.board, {})
    return {
        "id": str(row.id),
        "name": row.name,
        "board": row.board,
        "board_label": board.get("label", row.board),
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
        ``[{id, label, chip, pins, available, version}]``: ``available`` when the
        firmware is built and published on this server.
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
    meta = _firmware_meta(row.board)
    if meta is None:
        raise HTTPException(409, "No hay firmware para esa placa")
    token = wd.new_token()
    base = public_base(request)
    url = (
        ("wss://" + base.removeprefix("https://"))
        if base.startswith("https://")
        else ("ws://" + base.removeprefix("http://"))
    )
    try:
        image = wd.nvs_image(
            {"url": url + WS_PATH, "token": token, "ssid": body.ssid, "pass": body.password},
            int(meta["nvs_size"]),
        )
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


@router.post("/training/wakeword/devices/{device_id}/record", summary="Record a take on a board")
async def record_on_device(
    device_id: uuid.UUID,
    body: RecordBody,
    request: Request,
    user: UserContext = Depends(require_role("model_manager")),
) -> dict[str, Any]:
    """Record ``ms`` milliseconds with the board's microphone and add the take
    to a sample set, like an upload.

    Parameters:
        set_id: The sample set that receives the take.
        ms: Length (200 ms – 120 s; 2 s for a take of the wake word).
        speaker: Optional name of who speaks.

    Returns:
        ``{added, rejected, set}`` as in ``POST /sample-sets/{id}/files``.
    """
    await _own_device(device_id, user)
    manager = _manager(request)
    await manager.get_sample_set(body.set_id)
    try:
        pcm = await _hub(request).record(device_id, body.ms)
    except Exception as exc:  # noqa: BLE001
        raise _err(exc) from exc
    from ocabra.api.internal.wakeword import _set_dict
    from ocabra.core.wakeword_manager import _mkdtemp

    tmp = Path(await asyncio.to_thread(_mkdtemp, manager.root / "tmp"))
    try:
        name = f"placa-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}.wav"
        path = tmp / name
        await asyncio.to_thread(wd.pcm_to_wav, pcm, path)
        result = await manager.add_files(body.set_id, [(name, path)], body.speaker)
        result["set"] = _set_dict(await manager.get_sample_set(body.set_id))
        return result
    finally:
        await asyncio.to_thread(shutil.rmtree, tmp, True)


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
