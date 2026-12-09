"""Espacio en disco de Entrenamiento: el disco y lo que ocupa cada cosa.

Mide ``settings.training_data_dir`` (trabajos y datasets de LoRA, trabajos,
grabaciones, modelos servidos y firmware de las palabras de activación). La
caché de recursos de las palabras de activación suele estar en otro sitio que
el api no monta: su tamaño lo cuenta el entrenador al preparar un trabajo
(``report.cache_bytes``) y aquí se usa la última medida. El recorrido de
carpetas va en un hilo y el resultado se guarda ``CACHE_S`` segundos.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import time
from pathlib import Path
from typing import Any

from sqlalchemy import select

from ocabra.config import settings
from ocabra.database import AsyncSessionLocal

CACHE_S = 60.0
#: Elementos sueltos que se listan dentro de un grupo (los mayores).
TOP_ITEMS = 8

_cached: tuple[float, dict[str, Any]] | None = None
_lock = asyncio.Lock()


def folder_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def _children(folder: Path) -> dict[str, int]:
    """``{nombre de subcarpeta: bytes}``."""
    if not folder.is_dir():
        return {}
    return {child.name: folder_bytes(child) for child in folder.iterdir() if child.is_dir()}


def measure(root: Path, labels: dict[str, str]) -> dict[str, Any]:
    """Lo que ocupa cada parte de ``root`` (síncrono: en un hilo).

    ``labels`` pone nombre legible a las subcarpetas por id (trabajos, conjuntos).
    """
    try:
        usage = shutil.disk_usage(root)
        disk = {"total": usage.total, "used": usage.used, "free": usage.free}
    except OSError:
        disk = None

    def group(
        gid: str, label: str, parts: list[tuple[str, str, dict[str, int] | int]]
    ) -> dict[str, Any]:
        items = []
        total = 0
        for pid, plabel, data in parts:
            if isinstance(data, dict):
                size = sum(data.values())
                top = sorted(data.items(), key=lambda kv: kv[1], reverse=True)[:TOP_ITEMS]
                children = [{"label": labels.get(k, k[:8]), "bytes": v} for k, v in top if v > 0]
            else:
                size, children = data, []
            total += size
            items.append({"id": pid, "label": plabel, "bytes": size, "children": children})
        return {"id": gid, "label": label, "bytes": total, "items": items}

    ww = root / "wakeword"
    groups = [
        group(
            "wakeword",
            "Palabras de activación",
            [
                (
                    "jobs",
                    "Trabajos (muestras, características, puntos de control)",
                    _children(ww / "jobs"),
                ),
                ("samples", "Vuestras grabaciones", _children(ww / "samples")),
                ("served", "Modelos servidos a ESPHome", folder_bytes(ww / "served")),
                ("firmware", "Firmware de los dispositivos remotos", folder_bytes(ww / "firmware")),
                ("tmp", "Temporales", folder_bytes(ww / "tmp")),
            ],
        ),
        group(
            "lora",
            "LoRA",
            [
                ("jobs", "Trabajos (adaptadores y puntos de control)", _children(root / "jobs")),
                ("datasets", "Datasets", _children(root / "datasets")),
                ("inputs", "Ficheros subidos", folder_bytes(root / "inputs")),
                ("cache", "Caché de descargas", folder_bytes(root / "cache")),
            ],
        ),
    ]
    return {"disk": disk, "groups": groups}


async def _labels_and_cache() -> tuple[dict[str, str], dict[str, Any] | None]:
    """Nombres de trabajos y conjuntos, y la última medida de la caché de recursos."""
    from ocabra.db.training import TrainingDataset, TrainingJob
    from ocabra.db.wakeword import WakewordJob, WakewordSampleSet

    labels: dict[str, str] = {}
    resources = None
    async with AsyncSessionLocal() as session:
        for row in (await session.execute(select(WakewordJob))).scalars():
            labels[str(row.id)] = f"«{row.wake_word}»" + (
                f" · {row.name}" if row.name and row.name != row.wake_word else ""
            )
            measured = (row.report or {}).get("cache_bytes")
            if (
                isinstance(measured, int)
                and row.started_at
                and (resources is None or row.started_at.isoformat() > resources["measured_at"])
            ):
                resources = {"bytes": measured, "measured_at": row.started_at.isoformat()}
        for row in (await session.execute(select(WakewordSampleSet))).scalars():
            labels[str(row.id)] = row.name
        for row in (await session.execute(select(TrainingJob))).scalars():
            labels[str(row.id)] = row.name
        for row in (await session.execute(select(TrainingDataset))).scalars():
            labels[str(row.id)] = row.name
    return labels, resources


async def storage_summary(force: bool = False) -> dict[str, Any]:
    """``{disk: {total, used, free}, groups: [{id, label, bytes, items: [{id,
    label, bytes, children: [{label, bytes}]}]}], measured_at}``."""
    global _cached
    async with _lock:
        now = time.time()
        if not force and _cached and now - _cached[0] < CACHE_S:
            return _cached[1]
        labels, resources = await _labels_and_cache()
        out = await asyncio.to_thread(measure, Path(settings.training_data_dir), labels)
        if resources:
            ww = next(g for g in out["groups"] if g["id"] == "wakeword")
            ww["items"].append(
                {
                    "id": "resources",
                    "label": "Recursos (voces, negativos, ruido; medido al preparar el último trabajo)",
                    "bytes": resources["bytes"],
                    "children": [],
                    "measured_at": resources["measured_at"],
                }
            )
            ww["bytes"] += resources["bytes"]
        out["measured_at"] = now
        _cached = (now, out)
        return out
