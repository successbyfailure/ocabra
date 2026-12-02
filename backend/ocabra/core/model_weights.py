"""Qué pesos sirve un modelo: formato, cuantización y tamaño del fichero.

Para comparar dos medidas del mismo modelo hace falta saber si eran la misma
cuantización. El nombre del fichero no sirve (un blob de Ollama se llama como
su sha256 y el mismo Q4_K_M bajado de Hugging Face tiene otro hash), así que se
lee la cabecera GGUF: ``general.file_type`` es la cuantización con la que se
produjo el fichero (la mayoritaria: algunas capas pueden ir en otro tipo).
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from ocabra.core.model_ref import is_llama_cpp_family

# ``llama_ftype`` de llama.h. Los huecos son tipos retirados.
GGUF_FILE_TYPES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
    38: "MXFP4_MOE",
    # Solo en el fork de PrismML (Bonsai, backend bitnet).
    40: "Q1_0",
    41: "Q2_0",
}


def quantization_name(file_type: Any) -> str | None:
    """Nombre de un ``general.file_type`` (``ftype 45`` si no lo conocemos)."""
    if not isinstance(file_type, (int, float)) or isinstance(file_type, bool):
        return None
    return GGUF_FILE_TYPES.get(int(file_type), f"ftype {int(file_type)}")


def describe_file(path: Path) -> dict[str, Any]:
    """Formato, cuantización, arquitectura y tamaño de un fichero de pesos."""
    out: dict[str, Any] = {"file": os.path.basename(str(path))}
    try:
        out["sizeBytes"] = path.stat().st_size
    except OSError:
        return out
    from ocabra.core.gguf_reader import read_gguf_header

    header = read_gguf_header(path)
    if header is None:
        return out
    meta = header.metadata
    out["format"] = "gguf"
    out["fileType"] = meta.get("general.file_type")
    out["quantization"] = quantization_name(meta.get("general.file_type"))
    for key, name in (
        ("general.architecture", "architecture"),
        ("general.size_label", "sizeLabel"),
        ("general.name", "name"),
    ):
        if isinstance(meta.get(key), str):
            out[name] = meta[key]
    return out


async def describe(worker_pool: Any, backend_type: str, backend_model_id: str, extra: dict) -> dict:
    """Pesos del modelo y, si los lleva, del borrador MTP y del proyector de visión.

    Solo los backends de la familia llama.cpp (y bitnet) saben resolver su
    fichero; para el resto devuelve ``{"format": None}``.
    """
    if worker_pool is None:
        return {"format": None}
    try:
        backend = await worker_pool.get_backend(backend_type)
    except Exception:  # noqa: BLE001 — backend sin instalar: sin datos
        return {"format": None}
    resolve = getattr(backend, "_resolve_model_file", None)
    if not callable(resolve):
        return {"format": None}
    try:
        path = await asyncio.to_thread(resolve, backend_model_id, extra or {})
    except Exception:  # noqa: BLE001 — fichero que falta: sin datos
        return {"format": None}
    out = await asyncio.to_thread(describe_file, Path(path))

    section = (extra or {}).get("llama_cpp") if is_llama_cpp_family(backend_type) else None
    section = section if isinstance(section, dict) else {}
    speculative = section.get("speculative")
    extras = {
        "draft": speculative.get("draft_model_id") if isinstance(speculative, dict) else None,
        "mmproj": section.get("mmproj_model_id"),
    }
    for name, ref in extras.items():
        if not ref:
            continue
        try:
            extra_path = await asyncio.to_thread(resolve, str(ref), {})
        except Exception:  # noqa: BLE001
            continue
        out[name] = await asyncio.to_thread(describe_file, Path(extra_path))
    return out
