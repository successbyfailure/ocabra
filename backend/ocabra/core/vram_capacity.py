"""Resolve a model's architecture + weight footprint from whatever metadata its
backend exposes, so the capacity planner can size KV against the real model.

I/O lives here (HTTP to Ollama, reading GGUF/config.json/safetensors off disk);
the pure math is in :mod:`ocabra.core.vram_planner`.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import httpx

from ocabra.config import settings
from ocabra.core import vram_planner as vp
from ocabra.core.model_files import find_local_hf_dir, sum_hf_weight_files_mb
from ocabra.core.model_ref import is_llama_cpp_family
from ocabra.core.vram_planner import (
    ModelArch,
    arch_from_gguf,
    arch_from_hf_config,
    arch_from_ollama_model_info,
    kv_dtype_bytes_for_cache_type,
)

_MB = 1024 * 1024

# kv_dtype label -> (vLLM kv_cache_dtype | None, llama.cpp cache type). The
# bytes/KV element are not kept here: they come from the single source in
# vram_planner (KV_CACHE_TYPE_BYTES) keyed by the llama.cpp cache type (DUP-02).
_KV_DTYPE_TARGETS: dict[str, tuple[str | None, str]] = {
    "fp16": (None, "f16"),
    "bf16": (None, "f16"),
    "fp8": ("fp8", "q8_0"),
    "q8": (None, "q8_0"),
    "q4": (None, "q4_0"),
}
# kv_dtype label -> (bytes/KV element, vLLM kv_cache_dtype | None, llama.cpp cache type)
KV_DTYPES: dict[str, tuple[float, str | None, str]] = {
    label: (kv_dtype_bytes_for_cache_type(llama_ct), vllm_kv, llama_ct)
    for label, (vllm_kv, llama_ct) in _KV_DTYPE_TARGETS.items()
}



def kv_dtype_for(backend_type: str | None, label: str | None) -> tuple[float, str | None, str]:
    """``(bytes per KV element, vLLM --kv-cache-dtype, llama.cpp cache type)``
    for a preset/use-case KV label, as the backend will actually launch it.

    The planner must size the KV with what the worker really gets: vLLM has
    no integer KV, so ``q8``/``q4`` launch as ``fp8`` (1 byte); before, ``q8``
    launched no flag at all (fp16, 2 bytes) while the fit check assumed 1, and
    ``q4`` assumed 0.5. sglang's launch path has no KV dtype flag wired, so it
    always runs fp16.
    """
    key = str(label or "fp16").lower()
    entry = KV_DTYPES.get(key, KV_DTYPES["fp16"])
    backend = (backend_type or "").lower()
    if backend == "vllm":
        return entry if entry[0] >= 2.0 else (1.0, "fp8", entry[2])
    if backend == "sglang":
        return KV_DTYPES["fp16"]
    return entry


# Backends that don't have a context-scaling KV cache (encoders, diffusion, TTS).
_NON_KV_BACKENDS = {
    "whisper",
    "whisper_cpp",
    "vibeasr",
    "diffusers",
    "tts",
    "chatterbox",
    "piper",
    "comfyui",
    "comfyui_video",
    "a1111",
}


class ArchResolution:
    __slots__ = ("arch", "weights_mb", "note")

    def __init__(self, arch: ModelArch | None, weights_mb: float, note: str):
        self.arch = arch
        self.weights_mb = weights_mb
        self.note = note


def _find_hf_model_dir(repo: str) -> Path | None:
    """Locate a local HF model dir (config.json) for a repo id like ``Qwen/Qwen3-8B``.

    Single source in ``model_files`` (DUP-01), shared with the pre-load VRAM
    estimator and the vLLM backend, so the planner and the estimator can never
    disagree about where a model lives. The unified locator also checks the
    direct ``<models_dir>/<repo>`` layout and the canonical HF cache
    (``hf_cache_dir``), both of which this one missed before.
    """
    return find_local_hf_dir(repo, settings.models_dir, getattr(settings, "hf_cache_dir", None))


async def _resolve_ollama(name: str) -> ArchResolution:
    base = settings.ollama_base_url.rstrip("/")
    arch: ModelArch | None = None
    weights_mb = 0.0
    async with httpx.AsyncClient(timeout=15.0) as client:
        try:
            show = (await client.post(f"{base}/api/show", json={"model": name})).json()
            family = (show.get("details") or {}).get("family", "")
            arch = arch_from_ollama_model_info(show.get("model_info") or {}, family)
        except (httpx.HTTPError, ValueError, KeyError):
            pass
        try:
            tags = (await client.get(f"{base}/api/tags")).json()
            for m in tags.get("models", []):
                if m.get("name") == name or m.get("model") == name:
                    weights_mb = int(m.get("size", 0)) / _MB
                    break
        except (httpx.HTTPError, ValueError):
            pass
    note = "" if arch else "no se pudo leer la arquitectura de Ollama /api/show"
    return ArchResolution(arch, weights_mb, note)


def _resolve_llama_cpp(state) -> ArchResolution:
    cfg = (state.extra_config or {}).get("llama_cpp", {}) if isinstance(state.extra_config, dict) else {}
    model_path = cfg.get("model_path") or cfg.get("model_file")
    if not model_path:
        return ArchResolution(None, 0.0, "sin model_path del GGUF")
    p = Path(str(model_path))
    weights_mb = 0.0
    try:
        weights_mb = p.stat().st_size / _MB
    except OSError:
        pass
    arch = arch_from_gguf(str(p))
    note = "" if arch else "no se pudo leer el header del GGUF"
    return ArchResolution(arch, weights_mb, note)


def _resolve_hf(state) -> ArchResolution:
    repo = state.backend_model_id or state.model_id
    model_dir = _find_hf_model_dir(repo)
    if model_dir is None:
        return ArchResolution(None, 0.0, f"no se encontró config.json local para {repo}")
    try:
        cfg = json.loads((model_dir / "config.json").read_text())
    except (OSError, ValueError):
        return ArchResolution(None, 0.0, "config.json ilegible")
    weights_mb = sum_hf_weight_files_mb(model_dir)
    # Encoders (rerankers, embeddings, classifiers) process the whole sequence in
    # one pass — no per-step KV cache that scales with context — so the planner
    # doesn't apply to them even though they have transformer layers.
    archs = cfg.get("architectures") or []
    generative = any(
        any(m in a for m in ("CausalLM", "ConditionalGeneration", "LMHeadModel"))
        for a in archs
    )
    if archs and not generative:
        return ArchResolution(None, weights_mb, "modelo encoder/embedding/rerank: sin KV generativo que escale con el contexto")
    arch = arch_from_hf_config(cfg)
    note = "" if arch else "config.json sin campos de arquitectura reconocibles"
    return ArchResolution(arch, weights_mb, note)


def _use_case_config(state) -> dict | None:
    extra = state.extra_config if isinstance(state.extra_config, dict) else {}
    uc = extra.get("use_case")
    return uc if isinstance(uc, dict) else None


async def resolve_use_case(
    state, gpu_total_mb: float, gpu_indices: list[int] | None = None
) -> dict | None:
    """Resolve the ``use_case`` block (target context + slots + kv_dtype) against
    the model's capacity on ``gpu_total_mb``. Returns the plan (effective context,
    warnings, computed backend flags) or None when there's no use_case to apply.

    ``use_case.measured_context`` (set by the runtime coordinator only when the
    preset's probe or llama-fit projection was taken with its current GPUs,
    slots, KV type and placement, see ``core/measured_context.py``) is a floor
    the formula may not cut below, as long as the load lands on the same GPUs
    (``gpu_indices`` equal to ``use_case.measured_gpu_indices``).
    """
    uc = _use_case_config(state)
    if uc is None:
        return None
    res = await resolve_arch_and_weights(state)
    if res.arch is None:
        return {"applied": False, "note": res.note or "arquitectura no disponible"}

    backend = (state.backend_type or "").lower()
    kv_label = str(uc.get("kv_dtype", "fp16")).lower()
    kv_bytes, vllm_kv, llama_ct = kv_dtype_for(backend, kv_label)
    slots = max(1, int(uc.get("slots", 1) or 1))
    extra = state.extra_config if isinstance(state.extra_config, dict) else {}
    gpu_mem_util = float(
        (extra.get("vllm") or {}).get("gpu_memory_utilization")
        or settings.vllm_gpu_memory_utilization
    )

    context_is_pool = bool(uc.get("context_is_pool", False))
    requested_context = uc.get("context")
    unified_llama_pool = is_llama_cpp_family(backend) and context_is_pool
    planner_context = requested_context
    if unified_llama_pool and requested_context != "max":
        try:
            planner_context = math.ceil(int(requested_context) / slots)
        except (TypeError, ValueError):
            planner_context = requested_context

    plan = vp.plan_use_case(
        backend, res.arch, res.weights_mb,
        gpu_total_mb=gpu_total_mb,
        requested_context=planner_context,
        slots=slots,
        gpu_memory_utilization=gpu_mem_util,
        kv_dtype_bytes=kv_bytes,
    )
    if unified_llama_pool:
        plan["max_context"] = int(plan.get("max_context") or 0) * slots
        aggregate_effective = int(plan.get("effective_context") or 0) * slots
        if requested_context != "max":
            try:
                aggregate_effective = min(int(requested_context), aggregate_effective)
            except (TypeError, ValueError):
                pass
        plan["effective_context"] = aggregate_effective
    _keep_measured_context(plan, uc, requested_context, gpu_indices)
    plan["applied"] = True
    plan["kv_dtype"] = kv_label
    plan["vllm_kv_cache_dtype"] = vllm_kv
    plan["llama_cache_type"] = llama_ct
    plan["context_is_pool"] = context_is_pool
    return plan


def _keep_measured_context(
    plan: dict, uc: dict, requested_context: Any, gpu_indices: list[int] | None
) -> None:
    """Do not let the formula cut a context measured for this very load.

    gemma4 E4B, probed at 131072 on a 6 GB 3060, was planned at 15572 on every
    load and a 19k-token request got a 400 (backends#58, 2026-12-22).
    """
    try:
        measured = int(uc.get("measured_context") or 0)
        requested = int(requested_context)
    except (TypeError, ValueError):
        return
    measured_gpus = uc.get("measured_gpu_indices")
    if measured <= 0 or not gpu_indices or not isinstance(measured_gpus, list):
        return
    try:
        same_gpus = sorted({int(g) for g in gpu_indices}) == sorted({int(g) for g in measured_gpus})
    except (TypeError, ValueError):
        return
    target = min(requested, measured)
    if not same_gpus or int(plan.get("effective_context") or 0) >= target:
        return
    plan["effective_context"] = target
    plan["max_context"] = max(int(plan.get("max_context") or 0), measured)
    plan["warnings"] = [w for w in plan.get("warnings") or [] if "no cabe" not in w]
    plan["measured_context"] = measured


def apply_use_case_flags(extra_config: dict, backend_type: str, plan: dict) -> dict:
    """Return a copy of ``extra_config`` with the resolved use-case translated into
    the concrete backend load flags. Only touches keys the use case owns; runtime
    use (not persisted), so an explicit config in the DB is unchanged on disk.
    """
    backend = (backend_type or "").lower()
    ctx = plan.get("effective_context")
    slots = plan.get("slots", 1)
    if not ctx or not plan.get("applied"):
        return extra_config
    merged = copy.deepcopy(extra_config) if isinstance(extra_config, dict) else {}

    if backend == "bitnet":
        # bitnet reads its own section and calls the slot count ``parallel``;
        # writing ``llama_cpp`` here (the old path) never reached the worker.
        sect = merged.setdefault("bitnet", {})
        sect["ctx_size"] = ctx if plan.get("context_is_pool") else ctx * slots
        sect["parallel"] = slots
        ct = plan.get("llama_cache_type")
        if ct and ct != "f16":
            sect["cache_type_k"] = ct
            sect["cache_type_v"] = ct
            sect["flash_attn"] = True
    elif is_llama_cpp_family(backend):
        sect = merged.setdefault("llama_cpp", {})
        # Legacy presets express context per slot and therefore materialize
        # ``ctx * slots``. Unified-KV adaptive presets express the aggregate
        # physical pool: every slot can address it and oCabra's weighted gate
        # controls the sum of concurrent reservations.
        sect["ctx_size"] = ctx if plan.get("context_is_pool") else ctx * slots
        sect["parallel_slots"] = slots
        ct = plan.get("llama_cache_type")
        if ct and ct != "f16":
            # Quantized KV cache; a quantized V cache needs flash attention.
            sect["cache_type_k"] = ct
            sect["cache_type_v"] = ct
            sect["flash_attn"] = True
    elif backend == "vllm":
        sect = merged.setdefault("vllm", {})
        sect["max_model_len"] = ctx
        if plan.get("vllm_kv_cache_dtype"):
            sect["kv_cache_dtype"] = plan["vllm_kv_cache_dtype"]
    elif backend == "sglang":
        # sglang reads ``sglang.context_length``; the shared vLLM path wrote
        # ``vllm.max_model_len``, which sglang never looks at.
        sect = merged.setdefault("sglang", {})
        sect["context_length"] = ctx
    elif backend == "ollama":
        # Ollama takes num_ctx at load. Its parallelism is the shared server's
        # pool (``_runtime.parallelism``), so no per-model slot key is written.
        sect = merged.setdefault("ollama", {})
        sect["num_ctx"] = ctx
    return merged


async def resolve_arch_and_weights(state) -> ArchResolution:
    """Best-effort (arch, weights_mb) for a model state. arch is None when the
    backend has no context-scaling KV cache or metadata can't be read."""
    backend = (state.backend_type or "").lower()
    if backend in _NON_KV_BACKENDS:
        return ArchResolution(None, 0.0, f"backend '{backend}' sin KV que escale con el contexto")
    if backend == "ollama":
        return await _resolve_ollama(state.backend_model_id)
    if is_llama_cpp_family(backend) or backend == "bitnet":
        return _resolve_llama_cpp(state)
    if backend in ("vllm", "sglang"):
        return _resolve_hf(state)
    return ArchResolution(None, 0.0, f"backend '{backend}' no soportado por el planner")
