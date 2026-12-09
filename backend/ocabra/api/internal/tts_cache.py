"""Caché de audio TTS (``core/tts_cache.py``): estado y vaciado."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from ocabra.api._deps_auth import UserContext, require_role
from ocabra.core.tts_cache import get_tts_cache

router = APIRouter(tags=["tts-cache"])


@router.get("/tts-cache", summary="TTS cache status")
async def tts_cache_status(
    _user: UserContext = Depends(require_role("system_admin")),
) -> dict[str, Any]:
    """State of the synthesized-audio cache.

    Returns:
        ``memory_entries``/``memory_bytes``, ``disk_entries``/``disk_bytes``,
        ``disk_enabled`` (false in privacy mode ``zero_data``: memory only),
        ``ttl_hours`` (validity after the last use) and ``hits``/``misses``
        since the api started.
    """
    return get_tts_cache().stats()


@router.delete("/tts-cache", summary="Empty the TTS cache")
async def tts_cache_clear(
    _user: UserContext = Depends(require_role("system_admin")),
) -> dict[str, Any]:
    """Drop every cached synthesis, in memory and on disk.

    Returns:
        The cache status after emptying it.
    """
    cache = get_tts_cache()
    await cache.clear()
    return cache.stats()
