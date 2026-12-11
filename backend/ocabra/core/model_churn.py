"""Datos de cada carga y descarga de modelos para las estadísticas de
«Cargas y expulsiones» (``model_load_stats``, ``model_unload_stats``).

* :func:`weights_bytes`: tamaño de los pesos que carga un modelo (GGUF con sus
  trozos, o la carpeta de Hugging Face), los «gigas leídos» de cada carga.
* :func:`disk_read_bytes`: lo que el proceso del worker leyó de verdad del
  disco hasta ahora (``/proc/<pid>/io``: las lecturas servidas por la caché de
  páginas o el ARC de ZFS no cuentan).
* :func:`record_unload`: una fila por descarga, con su motivo.

Todo es de mejor esfuerzo: si algo no se puede medir queda en ``None`` y
nunca rompe una carga ni una descarga.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_SHARD_RE = re.compile(r"^(?P<stem>.+)-\d{5}-of-(?P<total>\d{5})\.gguf$")
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".onnx", ".ckpt", ".npz")


def _gguf_bytes(path: Path) -> int | None:
    match = _SHARD_RE.match(path.name)
    if match:
        total = 0
        for shard in path.parent.glob(f"{match['stem']}-*-of-{match['total']}.gguf"):
            total += shard.stat().st_size
        return total or None
    return path.stat().st_size


def _dir_bytes(directory: Path) -> int | None:
    total = 0
    for item in directory.rglob("*"):
        if item.is_file() and item.suffix.lower() in _WEIGHT_SUFFIXES:
            total += item.stat().st_size
    return total or None


def weights_bytes(state: Any) -> int | None:
    """Size of the weights ``state`` loads, or None if it cannot be told."""
    from ocabra.config import settings

    try:
        extra = state.extra_config if isinstance(state.extra_config, dict) else {}
        for section_name in ("llama_cpp", "bitnet"):
            section = extra.get(section_name)
            if isinstance(section, dict):
                path = section.get("model_path") or section.get("model_file")
                if path and Path(str(path)).is_file():
                    return _gguf_bytes(Path(str(path)))
        repo = str(getattr(state, "backend_model_id", "") or "")
        if not repo or repo.startswith("/"):
            candidate = Path(repo) if repo else None
            if candidate is not None and candidate.is_dir():
                return _dir_bytes(candidate)
            return None
        directory = Path(settings.models_dir) / "huggingface" / repo.replace("/", "--")
        if directory.is_dir():
            return _dir_bytes(directory)
    except OSError:
        return None
    return None


def disk_read_bytes(pid: int | None) -> int | None:
    """Bytes the process read from storage (``read_bytes`` of /proc/<pid>/io)."""
    if not pid:
        return None
    try:
        for line in Path(f"/proc/{int(pid)}/io").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "read_bytes":
                return int(value.strip())
    except (OSError, ValueError):
        return None
    return None


async def record_unload(
    *,
    model_id: str,
    backend_type: str | None,
    reason: str,
    loaded_at: datetime | None,
    requests_served: int | None,
    evicted_for: str | None,
    gpu_indices: list[int] | None,
    vram_mb: int | None,
) -> None:
    from ocabra import database
    from ocabra.db.stats import ModelUnloadStat

    now = datetime.now(UTC)
    residency = (now - loaded_at).total_seconds() if loaded_at is not None else None
    try:
        async with database.AsyncSessionLocal() as session:
            session.add(
                ModelUnloadStat(
                    model_id=model_id,
                    backend_type=backend_type,
                    unloaded_at=now,
                    loaded_at=loaded_at,
                    residency_s=residency,
                    requests_served=requests_served,
                    reason=reason[:64],
                    evicted_for=evicted_for,
                    gpu_indices=",".join(str(g) for g in gpu_indices) if gpu_indices else None,
                    vram_mb=vram_mb,
                )
            )
            await session.commit()
    except Exception as exc:  # noqa: BLE001 - stats never break an unload
        logger.warning("model_unload_stat_write_failed", model_id=model_id, error=str(exc))
