"""Biblioteca de música de espera de Realtime (``core/realtime_music.py``).

Quien usa Realtime puede listar y escuchar las pistas (para elegirlas en
``thinking_sound``); solo un administrador sube, renombra o borra.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ocabra.api._deps_auth import UserContext, require_role
from ocabra.core import realtime_music as library

router = APIRouter(tags=["realtime-music"])


class TrackRename(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)


def _library_info() -> dict[str, Any]:
    return {
        "tracks": library.list_tracks(),
        "max_bytes": library.MAX_UPLOAD_BYTES,
        "extensions": list(library.ALLOWED_EXTENSIONS),
    }


@router.get("/realtime/music", summary="List the Realtime waiting music library")
async def list_music(_user: UserContext = Depends(require_role("user"))) -> dict[str, Any]:
    """Tracks of the waiting music library.

    Returns:
        ``tracks`` (``name``, ``seconds``, ``bytes``, ``modified``), the upload
        limit ``max_bytes`` and the accepted ``extensions``. A track is used
        with ``thinking_sound: "file:<name>"``; ``"shuffle"`` plays them all.
    """
    return _library_info()


@router.get("/realtime/music/{name}/audio", summary="Listen to a library track")
async def track_audio(name: str, _user: UserContext = Depends(require_role("user"))):
    """The stored track (mono WAV, 24 kHz, volume already matched).

    Raises:
        HTTPException 404: no such track.
    """
    try:
        path = library.track_path(name)
    except library.MusicLibraryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Track '{name}' not found")
    return FileResponse(path, media_type="audio/wav", filename=path.name)


@router.post("/realtime/music", summary="Upload a waiting music track")
async def upload_track(
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    _user: UserContext = Depends(require_role("system_admin")),
) -> dict[str, Any]:
    """Convert an audio file (mp3, ogg, wav, flac, m4a…; max 20 MB) to the
    library's format and store it. A track with the same name is replaced.

    Args:
        file: The audio file.
        name: Track name (default: the file name without extension).

    Returns:
        The new track and the whole library.

    Raises:
        HTTPException 400: invalid name, format, empty or unreadable file.
        HTTPException 413: larger than the limit.
    """
    data = await file.read(library.MAX_UPLOAD_BYTES + 1)
    if len(data) > library.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"El archivo pasa de {library.MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
        )
    filename = file.filename or ""
    track_name = name or filename.rsplit(".", 1)[0]
    try:
        track = await library.import_track(track_name, data, filename)
    except library.MusicLibraryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"track": track, **_library_info()}


@router.patch("/realtime/music/{name}", summary="Rename a waiting music track")
async def rename_track(
    name: str,
    body: TrackRename,
    _user: UserContext = Depends(require_role("system_admin")),
) -> dict[str, Any]:
    """Rename a track. Sessions or settings that used ``file:<old>`` fall
    back to the synthetic music (with a warning in the log).

    Raises:
        HTTPException 400: invalid name or the new name is taken.
        HTTPException 404: no such track.
    """
    try:
        track = library.rename_track(name, body.name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Track '{name}' not found") from exc
    except library.MusicLibraryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"track": track, **_library_info()}


@router.delete("/realtime/music/{name}", summary="Delete a waiting music track")
async def delete_track(
    name: str,
    _user: UserContext = Depends(require_role("system_admin")),
) -> dict[str, Any]:
    """Delete a track.

    Raises:
        HTTPException 404: no such track.
    """
    try:
        library.delete_track(name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Track '{name}' not found") from exc
    except library.MusicLibraryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _library_info()
