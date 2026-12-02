"""Foto del modelo con el que se midió: configuración, presets, muestreo y fichero.

Para comparar dos medidas hace falta saber con qué se hicieron: el contexto y
los slots (en el hub, gemma4:26b va con 262 144 tokens × 4; en un pod, con su
preset de 64k), cómo se reparte entre GPUs, el tipo de KV, el MTP, la
cuantización y el muestreo por defecto del perfil. Se pide a la máquina donde
se midió (el hub o un nodo de la federación) por su API, al terminar el
intento, y se guarda en ``environment.model.snapshot``.

Además de la configuración pedida guarda lo que había de verdad al medir: la
cuantización leída del GGUF (``weights``), la VRAM medida por GPU y la RAM del
modelo (``placement``) y la máquina (``machine``: driver, CUDA, límite de
potencia, relojes, PCIe, CPU y RAM). Sin eso no se puede comparar la velocidad
de la 3090 del hub (305 W) con la de un pod (350 W) ni un Q4_K_M con un IQ4_XS.

No guarda rutas de este servidor: de una ruta queda solo el nombre del fichero.
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

GetJson = Callable[[str], Awaitable[Any]]

# Sección de ``extra_config`` que lee cada backend.
_SECTION = {"llamacpp_mks": "llama_cpp", "llama_cpp": "llama_cpp"}
# Lo que no es configuración de carga.
_NOT_CONFIG = frozenset({"registry_metadata"})
_PRESET_FIELDS = (
    ("preset_key", "key"),
    ("context_mode", "contextMode"),
    ("context_tokens", "contextTokens"),
    ("parallelism", "parallelism"),
    ("kv_cache_dtype", "kvCacheDtype"),
    ("placement_policy", "placementPolicy"),
    ("enabled", "enabled"),
    ("is_default", "default"),
)


def _field(obj: dict, snake: str) -> Any:
    if snake in obj:
        return obj[snake]
    head, *rest = snake.split("_")
    return obj.get(head + "".join(part.title() for part in rest))


def _strip_paths(value: Any) -> Any:
    """Las rutas absolutas pasan a ser solo el nombre del fichero."""
    if isinstance(value, dict):
        return {k: _strip_paths(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, list):
        return [_strip_paths(v) for v in value]
    if isinstance(value, str) and value.startswith("/"):
        return os.path.basename(value.rstrip("/")) or value
    return value


def build_snapshot(
    profile: dict,
    model: dict | None,
    resolved: list | None,
    *,
    source: str = "live",
    server: dict | None = None,
    engine: dict | None = None,
    workers: list | None = None,
    weights: dict | None = None,
    placement: dict | None = None,
    machine: dict | None = None,
) -> dict[str, Any]:
    """Compone la foto a partir de lo que devuelve la API (puro, sin red)."""
    model = model or {}
    backend = str(_field(model, "backend_type") or _field(profile, "backend") or "")
    extra = _field(model, "extra_config") or {}
    extra = extra if isinstance(extra, dict) else {}
    section_name = _SECTION.get(backend, backend)
    section = extra.get(section_name) if isinstance(extra.get(section_name), dict) else None
    if section is None:
        section_free = {k: v for k, v in extra.items() if k not in _NOT_CONFIG}
        config = _strip_paths(section_free)
    else:
        config = _strip_paths(section)

    by_key = {}
    for row in resolved or []:
        if isinstance(row, dict) and _field(row, "preset_key"):
            by_key[_field(row, "preset_key")] = row
    presets = []
    for preset in _field(profile, "runtime_presets") or []:
        if not isinstance(preset, dict):
            continue
        item = {out: _field(preset, key) for key, out in _PRESET_FIELDS}
        live = by_key.get(item["key"]) or {}
        if live:
            item["effectiveContext"] = _field(live, "effective_context")
            item["effectiveParallelism"] = _field(live, "effective_parallelism")
            item["fits"] = _field(live, "fits")
            item["estimatedVramMb"] = _field(live, "estimated_vram_mb")
        presets.append(item)

    artifact = _field(model, "artifact") or {}
    artifact = artifact if isinstance(artifact, dict) else {}
    model_path = (section or {}).get("model_path") if section else None
    return {
        "source": source,
        "capturedAt": datetime.now(UTC).isoformat(),
        "profileId": _field(profile, "profile_id"),
        "baseModelId": _field(profile, "base_model_id") or _field(model, "model_id"),
        "backendType": backend or None,
        "requestDefaults": _field(profile, "request_defaults"),
        "loadOverrides": _strip_paths(_field(profile, "load_overrides")),
        "presets": presets,
        "config": config,
        "artifact": {
            k: _strip_paths(artifact.get(k))
            for k in ("kind", "source", "ref", "file")
            if k in artifact
        }
        or None,
        "modelFile": os.path.basename(str(model_path)) if model_path else None,
        # El tag de Ollama o el id con el que el backend conoce el modelo.
        "backendModelId": _field(model, "backend_model_id"),
        # Ollama: un daemon con paralelismo y contexto globales (Ajustes).
        "server": server or None,
        # La compilación del motor: dos máquinas con la misma configuración
        # pueden correr builds distintos (el del hub y el que baja un pod).
        "engine": _engine(engine),
        # Lo que oCabra cree que sabe hacer el modelo decide lo que le manda:
        # sin ``reasoning`` no envía enable_thinking ni el nivel de
        # razonamiento (qwen3.8 en los pods, 2026-11-27).
        "capabilities": _capabilities(_field(model, "capabilities")),
        "workers": [
            {
                "status": _field(w, "status"),
                "gpu": _field(w, "gpu"),
                "capabilities": _capabilities(_field(w, "capabilities")),
            }
            for w in workers or []
            if isinstance(w, dict)
        ]
        or None,
        "weights": _strip_paths(weights) if weights else None,
        "placement": placement or None,
        "machine": machine or None,
    }


_HOST_KEYS = (("cpu_model", "cpuModel"), ("cpu_count", "cpuThreads"),
              ("cpu_count_physical", "cpuCores"), ("mem_total_mb", "ramTotalMb"),
              ("swap_total_mb", "swapTotalMb"))  # fmt: skip


def placement_from_activity(activity: Any, model_id: str) -> dict[str, Any] | None:
    """VRAM medida por GPU, RAM del host y preset activo de *model_id*.

    Sale de ``/ocabra/models/activity`` (NVML por PID del worker), así que es
    lo que ocupa de verdad, no lo que estimó el planificador: con
    ``n_cpu_moe`` o un ``tensor_split`` automático es la única forma de saber
    cómo quedó repartido.
    """
    if not isinstance(activity, dict) or not model_id:
        return None
    vram = (activity.get("vramByGpu") or {}).get(model_id)
    ram = (activity.get("ramByModel") or {}).get(model_id)
    context = (activity.get("contexts") or {}).get(model_id)
    context = context if isinstance(context, dict) else {}
    out = {
        "vramByGpuMb": vram if isinstance(vram, dict) and vram else None,
        "vramTotalMb": sum(v for v in vram.values() if isinstance(v, (int, float)))
        if isinstance(vram, dict) and vram
        else None,
        "hostRamMb": ram if isinstance(ram, (int, float)) else None,
        "activePreset": context.get("activePresetKey"),
        "activeGpus": context.get("activeGpus"),
        "contextTokens": context.get("activeMaxTokens"),
    }
    out = {k: v for k, v in out.items() if v is not None}
    return out or None


def machine_from(gpu_hardware: Any, host: Any) -> dict[str, Any] | None:
    """Driver, CUDA y tarjetas (``/ocabra/gpus/hardware``) más CPU y RAM (``/ocabra/host/stats``)."""
    out: dict[str, Any] = {}
    if isinstance(gpu_hardware, dict) and gpu_hardware.get("available"):
        out["driverVersion"] = gpu_hardware.get("driverVersion")
        out["cudaDriverVersion"] = gpu_hardware.get("cudaDriverVersion")
        out["gpus"] = [g for g in gpu_hardware.get("gpus") or [] if isinstance(g, dict)]
    if isinstance(host, dict) and not host.get("error"):
        host_out = {out_key: host.get(key) for key, out_key in _HOST_KEYS}
        host_out = {k: v for k, v in host_out.items() if v is not None}
        if host_out:
            out["host"] = host_out
    out = {k: v for k, v in out.items() if v is not None}
    return out or None


_CAPABILITY_KEYS = (
    "chat", "reasoning", "tools", "vision", "audio_input", "embeddings", "context_length",
)  # fmt: skip
_ENGINE_KEYS = (("git_ref", "gitRef"), ("oci_digest", "ociDigest"),
                ("installed_version", "version"), ("installed_at", "installedAt"),
                ("install_source", "installSource"))  # fmt: skip


def _capabilities(caps: Any) -> dict[str, Any] | None:
    if not isinstance(caps, dict):
        return None
    out = {}
    for key in _CAPABILITY_KEYS:
        value = _field(caps, key)
        if value is not None:
            out[key] = value
    return out or None


def _engine(info: Any) -> dict[str, Any] | None:
    if not isinstance(info, dict):
        return None
    out = {out_key: _field(info, key) for key, out_key in _ENGINE_KEYS}
    out = {k: v for k, v in out.items() if v is not None}
    return out or None


async def capture(get_json: GetJson, name: str, *, source: str = "live") -> dict[str, Any] | None:
    """La foto de *name* (un perfil o ``<backend>/<modelo>``) en una máquina.

    *get_json* hace un GET a la API de esa máquina y devuelve el JSON o ``None``.
    """
    profile = await get_json(f"/ocabra/profiles/{quote(name, safe=':')}")
    if not isinstance(profile, dict) and "/" in name:
        listed = await get_json(f"/ocabra/models/{quote(name, safe='/:')}/profiles")
        candidates = [p for p in listed or [] if isinstance(p, dict)]
        profile = next((p for p in candidates if _field(p, "is_default")), None) or (
            candidates[0] if candidates else None
        )
    if not isinstance(profile, dict):
        return None
    base = _field(profile, "base_model_id")
    model = await get_json(f"/ocabra/models/{quote(str(base), safe='/:')}") if base else None
    pid = quote(str(_field(profile, "profile_id")), safe=":")
    resolved = await get_json(f"/ocabra/profiles/{pid}/runtime-presets/resolved")
    server = None
    backend = str(_field(model, "backend_type") or "") if isinstance(model, dict) else ""
    if backend == "ollama":
        cfg = await get_json("/ocabra/config")
        if isinstance(cfg, dict):
            server = {
                "ollamaNumParallel": _field(cfg, "ollama_num_parallel"),
                "ollamaMaxContext": _field(cfg, "ollama_max_context"),
            }
    engine = await get_json(f"/ocabra/backends/{quote(backend, safe='')}") if backend else None
    # The worker serving it (a preset's ``base::<hash>``): /status describes it.
    status = (
        await get_json(f"/ocabra/models/{quote(str(base), safe='/:')}/status") if base else None
    )
    workers = [status] if isinstance(status, dict) else None
    # Lo que había de verdad al medir. Un nodo con una versión anterior no
    # tiene /weights ni /gpus/hardware: esas partes quedan en None.
    weights = (
        await get_json(f"/ocabra/models/{quote(str(base), safe='/:')}/weights") if base else None
    )
    activity = await get_json("/ocabra/models/activity")
    machine = machine_from(
        await get_json("/ocabra/gpus/hardware"), await get_json("/ocabra/host/stats")
    )
    return build_snapshot(
        profile,
        model if isinstance(model, dict) else None,
        resolved if isinstance(resolved, list) else None,
        source=source,
        server=server,
        engine=engine if isinstance(engine, dict) else None,
        workers=workers,
        weights=weights if isinstance(weights, dict) and weights.get("format") else None,
        placement=placement_from_activity(activity, str(base or "")),
        machine=machine,
    )
