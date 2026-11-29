"""Lo que se guarda de cada prueba para estudiar fallos y preparar fine-tuning.

Dos cosas, comprimidas y hasta que se borren a mano:

* **Intercambios del runner**: cada petición que hace el runner de benchmarks
  (solo con su clave de servicio, nunca la de un usuario) con su respuesta
  completa: mensajes, herramientas, parámetros, contenido, razonamiento,
  llamadas a herramientas, ``finish_reason`` y tokens. Es uniforme para todas
  las suites, también las futuras, porque no depende del formato de cada una.
* **Ficheros de cada intento**: lo que la suite escribió durante el intento
  (respuestas por caso, puntuaciones, ``runs.jsonl``, informes). Antes solo
  vivían en el directorio de trabajo y se perdían con él.
"""

from __future__ import annotations

import io
import json
import os
import tarfile
import zlib
from pathlib import Path
from typing import Any

# Un intercambio mayor se guarda truncado (y se marca): nada de una suite
# normal se acerca, pero un bucle desbocado no debe llenar la base de datos.
MAX_EXCHANGE_BYTES = 64 * 1024 * 1024
# Ficheros de un intento: los de la suite, no los entornos ni los datasets.
MAX_ARTIFACT_FILE_BYTES = 64 * 1024 * 1024
MAX_ARTIFACT_TOTAL_BYTES = 512 * 1024 * 1024
_SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".cache", "site-packages",
}  # fmt: skip
_SKIP_SUFFIXES = {".gguf", ".safetensors", ".bin", ".pt", ".pth", ".onnx", ".pyc", ".so", ".whl"}


def _as_json(raw: bytes) -> Any:
    """JSON if it parses, else the text (a streamed SSE response, an error page)."""
    if not raw:
        return None
    text = raw.decode("utf-8", errors="replace")
    try:
        return json.loads(text)
    except ValueError:
        return text


def pack_exchange(request: bytes, response: bytes, *, truncated: bool = False) -> tuple[bytes, int]:
    """``(zlib(json), raw_bytes)`` of one request and its response."""
    document = {"request": _as_json(request), "response": _as_json(response)}
    if truncated:
        document["truncated"] = True
    raw = json.dumps(document, ensure_ascii=False).encode()
    return zlib.compress(raw, 6), len(request) + len(response)


def unpack_exchange(data: bytes) -> dict[str, Any]:
    return json.loads(zlib.decompress(data))


def response_summary(response: bytes, streamed: bool) -> dict[str, Any]:
    """Tokens and ``finish_reason`` of an OpenAI-style response (best effort)."""
    if streamed or not response:
        return {}
    try:
        body = json.loads(response)
    except ValueError:
        return {}
    if not isinstance(body, dict):
        return {}
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    choices = body.get("choices") if isinstance(body.get("choices"), list) else []
    finish = choices[0].get("finish_reason") if choices and isinstance(choices[0], dict) else None
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": finish,
    }


def _wanted(path: Path) -> bool:
    if any(part in _SKIP_DIRS for part in path.parts):
        return False
    return path.suffix.lower() not in _SKIP_SUFFIXES


def archive_attempt(workspace: Path, since: float) -> tuple[bytes, list[dict[str, Any]], int] | None:
    """tar.gz of what the attempt wrote: files under *workspace* changed after *since*.

    Leaves out environments, caches, model files and anything huge. ``None`` if
    nothing qualifies.
    """
    if not workspace.is_dir():
        return None
    chosen: list[tuple[Path, int]] = []
    total = 0
    for root, dirs, files in os.walk(workspace):
        dirs[:] = [name for name in dirs if name not in _SKIP_DIRS]
        for name in files:
            path = Path(root) / name
            try:
                stat = path.stat()
            except OSError:
                continue
            if stat.st_mtime < since or stat.st_size > MAX_ARTIFACT_FILE_BYTES:
                continue
            relative = path.relative_to(workspace)
            if not _wanted(relative):
                continue
            if total + stat.st_size > MAX_ARTIFACT_TOTAL_BYTES:
                continue
            chosen.append((path, stat.st_size))
            total += stat.st_size
    if not chosen:
        return None
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=6) as tar:
        for path, _size in sorted(chosen):
            tar.add(path, arcname=str(path.relative_to(workspace)), recursive=False)
    files = [{"path": str(path.relative_to(workspace)), "size": size} for path, size in sorted(chosen)]
    return buffer.getvalue(), files, total
