"""Launch defaults for a model that has just been registered.

Registering a model leaves ``extra_config`` empty whenever the caller does not
send one, and installing from Explore never does. That was harmless while
Ollama served the weights — it decides GPU layers and context by itself — but
since 0.47.0 an Ollama pull *also* registers a ``llamacpp_mks`` deployment,
and llama.cpp takes only what it is told. With nothing set it falls back to
``settings.llama_cpp_gpu_layers`` (0, i.e. CPU only) and
``settings.llama_cpp_ctx_size`` (4096), so a 20 GiB model tries to run on the
CPU and never loads.

Reproduced 2026-11-09: ``ornith-1.5:35b``, ``flint:40b`` and
``nemotron-3.5-lightning:30b`` were installed from Explore and all three
landed with ``extra_config = NULL``.

Only missing keys are filled: anything the caller set wins, so this never
fights an explicit configuration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog

from ocabra.core import artifacts
from ocabra.core.model_ref import is_llama_cpp_family
from ocabra.registry.local_scanner import parse_gguf_context_length

logger = structlog.get_logger(__name__)

# Same shape every llama.cpp model in production runs with.
_DEFAULTS: dict[str, Any] = {
    "gpu_layers": 99,
    "flash_attn": True,
    "cache_type_k": "q8_0",
    "cache_type_v": "q8_0",
    "kv_unified": True,
    "parallel_slots": 4,
    "cont_batching": True,
    # 60 s (the global default) is not enough for a 20 GiB model on a cold
    # page cache.
    "startup_timeout_s": 300,
}

# Ceiling for the context taken from the GGUF. Models now declare windows of
# a million tokens (``nemotron-3.5-lightning:30b``) that no card here can
# hold; the runtime presets are where a deployment goes above this.
_MAX_CTX = 262144

# When the file cannot be read: still usable, unlike 4096.
_FALLBACK_CTX = 32768

# The ternary backend has the same hole with worse consequences: its defaults
# are ``BITNET_CTX_SIZE=4096`` with ``BITNET_PARALLEL=16``, and the window is
# split between slots, so a fresh model gets **256 tokens per request** — the
# exact fault ``bonsai-27b-ternario`` shipped with until 0.51.3. ``gpu_layers``
# is deliberately absent: the backend already picks 99 for PrismML builds and
# the plain bitnet build may be CPU-only, so forcing it here could break a
# load instead of fixing one.
_BITNET_DEFAULTS: dict[str, Any] = {
    "parallel": 4,
    "kv_unified": True,
    "cache_type_k": "q8_0",
    "cache_type_v": "q8_0",
    # 30 s (the global default) is enough for a 3 GiB ternary model and not
    # for an 8 GiB one: ``bonsai-2:27b`` died with "did not become healthy
    # within 30s", which reads like a broken model rather than a short timer.
    "startup_timeout_s": 300,
}

# Ternary models run on the smaller card in this park; this is the window the
# existing ternary deployment settled on. Going above it is a job for the
# runtime presets, which know what each GPU can hold.
_BITNET_MAX_CTX = 98304


def _rutas_del_artifact(
    artifact: dict[str, Any] | None, ollama_root: str | Path | None
) -> dict[str, str]:
    if artifact is None:
        return {}
    try:
        if ollama_root is None:
            return artifacts.resolve_paths(artifact)
        return artifacts.resolve_paths(artifact, ollama_root=ollama_root)
    except Exception as exc:  # la resolucion no puede tumbar un alta
        logger.warning("registration_defaults_artifact_unresolved", error=str(exc))
        return {}


def _contexto_nativo(
    artifact: dict[str, Any] | None,
    seccion: dict[str, Any],
    ollama_root: str | Path | None,
    rutas: dict[str, str] | None = None,
) -> int | None:
    """Context the model file declares, or ``None`` if it cannot be read."""

    if rutas is None:
        rutas = _rutas_del_artifact(artifact, ollama_root)
    ruta = rutas.get("model") or seccion.get("model_path")
    return parse_gguf_context_length(Path(str(ruta))) if ruta else None


def llama_cpp_launch_defaults(
    extra_config: dict[str, Any] | None,
    *,
    artifact: dict[str, Any] | None = None,
    ollama_root: str | Path | None = None,
) -> dict[str, Any]:
    """Complete the ``llama_cpp`` section of *extra_config* with usable values.

    Args:
        extra_config: What the caller asked for; returned enriched, never
            overridden.
        artifact: Used to find the weights (for the native context length)
            and to tell whether the tag ships a vision projector.
        ollama_root: Override for the Ollama store, for tests.

    Returns:
        A new dict. ``ctx_size`` comes from the GGUF, capped at
        ``_MAX_CTX``; ``vision_mode`` is set to ``on_demand`` when a
        projector is present, so it is loaded on the first image instead of
        sitting in VRAM for every text request.
    """

    base = dict(extra_config or {})
    seccion = base.get(artifacts.config_section_for("llamacpp_mks"))
    seccion = dict(seccion) if isinstance(seccion, dict) else {}

    rutas = _rutas_del_artifact(artifact, ollama_root)

    for clave, valor in _DEFAULTS.items():
        seccion.setdefault(clave, valor)

    if "ctx_size" not in seccion:
        nativo = _contexto_nativo(artifact, seccion, ollama_root, rutas=rutas)
        seccion["ctx_size"] = min(nativo, _MAX_CTX) if nativo else _FALLBACK_CTX

    if "vision_mode" not in seccion and rutas.get("mmproj"):
        seccion["vision_mode"] = "on_demand"

    base[artifacts.config_section_for("llamacpp_mks")] = seccion
    return base


def bitnet_launch_defaults(
    extra_config: dict[str, Any] | None,
    *,
    artifact: dict[str, Any] | None = None,
    ollama_root: str | Path | None = None,
) -> dict[str, Any]:
    """Same idea as :func:`llama_cpp_launch_defaults`, for the ternary backend."""

    base = dict(extra_config or {})
    seccion = base.get("bitnet")
    seccion = dict(seccion) if isinstance(seccion, dict) else {}

    for clave, valor in _BITNET_DEFAULTS.items():
        seccion.setdefault(clave, valor)

    if "ctx_size" not in seccion:
        nativo = _contexto_nativo(artifact, seccion, ollama_root)
        seccion["ctx_size"] = min(nativo, _BITNET_MAX_CTX) if nativo else _FALLBACK_CTX

    base["bitnet"] = seccion
    return base


def launch_defaults(
    backend_type: str,
    extra_config: dict[str, Any] | None,
    *,
    artifact: dict[str, Any] | None = None,
    ollama_root: str | Path | None = None,
) -> dict[str, Any] | None:
    """Dispatch to the defaults of *backend_type*, or pass through untouched."""

    if is_llama_cpp_family(backend_type):
        return llama_cpp_launch_defaults(extra_config, artifact=artifact, ollama_root=ollama_root)
    if backend_type == "bitnet":
        return bitnet_launch_defaults(extra_config, artifact=artifact, ollama_root=ollama_root)
    return extra_config


# Keys that say *where the weights are*, not how to run them: a section with
# only these is a model nobody configured yet.
_PATH_KEYS = frozenset({"modelpath", "modelfile", "mmprojpath", "mmproj", "draftmodelpath"})

# Launch options a legacy flat ``extra_config`` may carry at the root (the
# llama.cpp option lookup falls back to it).
_ROOT_LAUNCH_KEYS = frozenset(
    k.replace("_", "").lower()
    for k in (
        *_DEFAULTS,
        *_BITNET_DEFAULTS,
        "ctx_size",
        "n_cpu_moe",
        "tensor_split",
        "split_mode",
        "moe_cache_mib",
        "ubatch_size",
        "batch_size",
        "mmap",
        "mlock",
        "main_gpu",
        "disabled_gpus",
        "vram_estimate_mb",
    )
)


def _norm(key: Any) -> str:
    return str(key).replace("_", "").lower()


def has_manual_launch_config(backend_type: str, extra_config: dict[str, Any] | None) -> bool:
    """Whether the caller already said how to run this model.

    A registration that only points at the weights gets the launch defaults
    and the automatic setup (``core.auto_setup.auto_configure``); one that
    sets any launch option (context, slots, GPU layers, split, KV type...)
    is a configuration made by hand and is left exactly as given, presets
    included. Accepts snake_case and camelCase keys (``add_model`` stores the
    latter).
    """
    if not isinstance(extra_config, dict) or not extra_config:
        return False
    section = extra_config.get(artifacts.config_section_for(backend_type))
    if isinstance(section, dict) and any(_norm(k) not in _PATH_KEYS for k in section):
        return True
    return any(_norm(k) in _ROOT_LAUNCH_KEYS for k in extra_config)
