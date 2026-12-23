"""VRAM planning: model footprint as a function of context and parallelism.

The core insight is that for an autoregressive transformer the KV cache — not the
weights — is what makes VRAM scale with context length and concurrency, and it is
*exactly* computable from the model's architecture metadata:

    KV_bytes_per_token = L · H_kv · (key_length + value_length) · b_kv

where L = layers, H_kv = KV heads (GQA), key/value_length = per-head K/V dim, and
b_kv = bytes per KV element (2 fp16, 1 fp8, ~0.5 for 4-bit KV). Total KV VRAM is
that per-token cost times the number of KV tokens the backend reserves.

This module exposes one primitive (``ModelArch.kv_bytes_per_token``) plus arch
extractors for the three metadata sources (HF ``config.json``, GGUF header, Ollama
``/api/show``) and a thin per-backend translator layer, because each backend
reserves KV differently:

    * Ollama    — num_ctx is per-slot, reserved up front: KV tokens = num_ctx · NUM_PARALLEL
    * llama.cpp — --ctx-size is the TOTAL, split across --parallel: KV tokens = ctx_size
                  (and only offloaded layers hold KV on the GPU)
    * vLLM      — paged KV; the footprint is a FIXED fraction (gpu_memory_utilization)
                  grabbed up front, so the useful question is inverted: what max_model_len
                  / concurrency fits in that pool.

Validated to the MB against measured Ollama footprints (see tests).
"""

from __future__ import annotations

import functools
import os
import re
from dataclasses import dataclass
from pathlib import Path

from ocabra.core.gguf_reader import read_gguf_header

_MB = 1024 * 1024

# CUDA context + compute buffers that don't scale meaningfully with context.
DEFAULT_OVERHEAD_MB = 400


@dataclass(frozen=True)
class ModelArch:
    """Architecture parameters needed to size the KV cache."""

    layers: int  # L (block_count / num_hidden_layers)
    n_kv_heads: int  # H_kv (num_key_value_heads / attention.head_count_kv)
    key_length: int  # per-head K dim (attention.key_length / head_dim)
    value_length: int  # per-head V dim (usually == key_length)
    hidden_size: int = 0
    context_length: int = 0  # native max context the model was trained/config'd for
    weight_dtype_bytes: float = 2.0  # bytes/param, for weight estimates when no file size
    # Exact long-context KV elements for hybrid/sliding-window architectures
    # that cannot be represented by one homogeneous layer/head tuple.
    kv_elements_per_token_override: int = 0
    # Fixed per-sequence VRAM (MiB) for a hybrid SSM/attention model's
    # recurrent-state cache ("rs cache": llama.cpp's llama_memory_recurrent
    # tensors, cache_r_l*/cache_s_l*, one pair per Mamba-style layer). This is
    # completely independent of context length — it is a per-sequence state,
    # not a per-token one — but it DOES scale with the number of concurrent
    # sequences a backend reserves slots for (--parallel / NUM_PARALLEL).
    # 0 for architectures without recurrent layers.
    rs_cache_mb_per_slot: float = 0.0
    # Fixed, ONE-TIME VRAM (MiB) folding together everything a load needs
    # that doesn't scale with context AND isn't derivable from GGUF metadata
    # for this architecture — dominated by a multimodal projector's resident
    # weights (mmproj: loaded once regardless of --parallel, not modeled
    # anywhere else in this module) plus a small residual for local/
    # sliding-window-attention layers' bounded KV cache (saturates at
    # sliding_window tokens — see arch_from_gguf's gemma4 branch for the
    # full calibration). Unlike rs_cache_mb_per_slot this is NOT multiplied
    # by slots or by (1 + rollback_snapshots) — the dominant component
    # (mmproj) is a one-time load, not a per-sequence cost, and scaling the
    # whole constant by slots overcounted it badly (confirmed live: a
    # 4-slot preset's estimated budget collapsed to a few thousand tokens
    # before this fix). The minor per-sequence portion this approximates
    # away is small enough not to matter in practice.
    fixed_load_overhead_mb: float = 0.0
    # MiB of MoE expert tensors in each layer, read from the GGUF tensor table
    # (index = layer). What ``--n-cpu-moe N`` moves to RAM is exactly the
    # experts of the first N layers, so with this the split is measured, not
    # guessed. Empty when unknown (non-GGUF source, dense model, unreadable
    # table): callers fall back to ``MOE_EXPERT_WEIGHT_SHARE``.
    expert_mb_by_layer: tuple[float, ...] = ()
    # MiB of the file that llama.cpp never puts on the GPU whatever the
    # offload: the per-layer embedding table (``per_layer_token_embd``) of
    # gemma4 E2B/E4B lives with the input layer, on the CPU. Callers pass the
    # whole file as ``weights_mb``; the planner takes this off (see
    # :func:`gpu_weights_mb`). 1512 of E4B UD-Q4_K_XL's 4020 MiB.
    cpu_only_weights_mb: float = 0.0

    def kv_bytes_per_token(self, kv_dtype_bytes: float = 2.0) -> int:
        """KV cache bytes for one token across all layers (K and V)."""
        if self.kv_elements_per_token_override > 0:
            return int(self.kv_elements_per_token_override * kv_dtype_bytes)
        return int(
            self.layers * self.n_kv_heads * (self.key_length + self.value_length) * kv_dtype_bytes
        )


def gpu_weights_mb(arch: ModelArch, weights_mb: float) -> float:
    """The part of ``weights_mb`` (usually the file size) that lands on the GPU."""
    return max(0.0, float(weights_mb) - max(0.0, arch.cpu_only_weights_mb))


def kv_vram_mb(arch: ModelArch, context_tokens: int, kv_dtype_bytes: float = 2.0) -> float:
    """VRAM (MiB) the KV cache occupies for ``context_tokens`` total KV tokens."""
    return arch.kv_bytes_per_token(kv_dtype_bytes) * max(0, context_tokens) / _MB


#: llama.cpp --cache-type-k/--cache-type-v values (and the friendlier aliases
#: the UI/scheduler also accept) mapped to effective bytes/element. Quantized
#: average costs amortize the block header over the block size (q8_0 = 34B/32
#: elems ≈ 1.0, q5_* ≈ 0.65, q4_* ≈ 0.5) — the single source of truth for this
#: conversion; callers must not keep their own copy.
KV_CACHE_TYPE_BYTES: dict[str, float] = {
    "f16": 2.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0,
    "q8": 1.0,
    "q5_1": 0.65,
    "q5_0": 0.65,
    "q4_1": 0.5,
    "q4_0": 0.5,
    "q4": 0.5,
    "iq4_nl": 0.5,
}


def kv_dtype_bytes_for_cache_type(cache_type: str | None) -> float:
    """Bytes/element for a ``--cache-type-k``/``-v`` value. Unknown/``None``
    falls back to 2.0 (f16), llama.cpp's own built-in default."""
    if not cache_type:
        return 2.0
    return KV_CACHE_TYPE_BYTES.get(str(cache_type).lower(), 2.0)


#: Friendlier UI/preset aliases -> the canonical llama.cpp ``--cache-type`` spelling.
_CACHE_TYPE_ALIASES = {"q8": "q8_0", "q4": "q4_0", "fp16": "f16"}


def normalize_cache_type_alias(value: object) -> str:
    """Canonical llama.cpp cache-type spelling for a configured value.

    ``None``/empty becomes ``f16`` (the default); the friendlier aliases
    ``q8``/``q4``/``fp16`` map to ``q8_0``/``q4_0``/``f16``; anything else is
    passed through lowercased. Single source so the curve-key normalization and
    any other caller can't drift apart (DUP-02)."""
    text = str(value or "f16").lower()
    return _CACHE_TYPE_ALIASES.get(text, text)


def rs_cache_vram_mb(arch: ModelArch, slots: int = 1, rollback_snapshots: int = 0) -> float:
    """VRAM (MiB) for the hybrid SSM recurrent-state cache ("rs cache") across
    ``slots`` concurrent sequences. 0 for non-hybrid architectures.

    ``rollback_snapshots`` mirrors llama.cpp's ``n_rs_seq`` (partial-rollback
    snapshots the recurrent memory widens its tensors by, to support rewinding
    a rejected speculative draft — self-speculative MTP, EAGLE3, dflash,
    dspark). Each extra snapshot adds one more full copy of the per-slot state,
    so the real cost is ``(1 + rollback_snapshots)`` times larger than the
    plain base case. Defaults to 0 (no speculative rollback) — callers that
    know the model loads with one of those ``--spec-type`` values MUST pass
    the draft length here, or this under-counts the real reservation.
    """
    if arch.rs_cache_mb_per_slot <= 0:
        return 0.0
    return arch.rs_cache_mb_per_slot * max(1, slots) * (1 + max(0, rollback_snapshots))


def fixed_overhead_vram_mb(arch: ModelArch) -> float:
    """VRAM (MiB) for ``arch.fixed_load_overhead_mb``. 0 when the
    architecture has no calibrated value. A ONE-TIME cost — not multiplied
    by slots or by a rollback factor (see the field's docstring).
    """
    return max(0.0, arch.fixed_load_overhead_mb)


#: Empirically measured, NOT derived from source — self-speculative MTP's
#: draft-context sizing (its own small KV cache + compute buffer) and the
#: target context's compute/graph-reserve buffer growth beyond the flat
#: DEFAULT_OVERHEAD_MB weren't traced to their llama.cpp allocation formula.
#: Measured live against the real qwen3.8:27b worker (q8_0 KV, --spec-type
#: draft-mtp, ubatch=128, no --spec-draft-n-max override) by diffing
#: nvidia-smi before/after a clean load plus llama.cpp's own verbose
#: ("-v") per-buffer log lines ("KV buffer size"/"compute buffer size",
#: printed twice — once for the target context, once for the draft one):
#:   1 slot / 32768  ctx: target_compute 161.27 + draft_kv 128.00 + draft_compute 32.50 =  321.77 MiB
#:   2 slots/131072 ctx: target_compute 553.27 + draft_kv 512.00 + draft_compute 33.00 = 1098.27 MiB
#:   3 slots/ 98304 ctx: target_compute 417.53 + draft_kv 384.00 + draft_compute 32.76 =  834.29 MiB
#: NOT monotonic in slots (2 slots costs MORE than 3) — llama.cpp's internal
#: graph/batch sizing doesn't scale as a clean function of slot count, so a
#: curve fit (the original slots^2 guess, calibrated off only the first two
#: points) was overfitting noise and ended up MORE conservative than reality
#: warranted, clamping 3-slot presets below what actually fits. This is a
#: lookup table of real measurements instead of a formula. Verified against
#: all three real loads: using the exact measured value at each point yields
#: a consistent ~775-780 MiB safety margin over the real nvidia-smi total —
#: tight-but-safe, not padded. Add a new entry (same nvidia-smi diff + "-v"
#: log method) rather than trusting extrapolation if a slot count outside
#: this table is ever actually used.
_MTP_DRAFT_OVERHEAD_MEASURED_MB: dict[int, float] = {1: 321.77, 2: 1098.27, 3: 834.29}
#: For slot counts not in the table above: the highest per-slot rate seen
#: among the measured points (2-slot: 1098.27/2), used as a conservative
#: (not necessarily accurate) upper bound — safer than assuming the 3-slot
#: dip continues indefinitely, which is unverified.
_MTP_DRAFT_OVERHEAD_FALLBACK_MB_PER_SLOT = max(
    v / k for k, v in _MTP_DRAFT_OVERHEAD_MEASURED_MB.items()
)


def mtp_draft_overhead_mb(slots: int) -> float:
    """Extra VRAM (MiB) for self-speculative MTP/EAGLE3/dflash/dspark loads,
    beyond KV + rs_cache: the draft model's own KV cache + compute buffer,
    plus the target context's compute buffer (doesn't scale cleanly with
    ``slots`` — see the calibration note on
    ``_MTP_DRAFT_OVERHEAD_MEASURED_MB``). 0 for ``slots <= 0``; callers
    should only add this when the load actually uses one of those
    ``--spec-type`` values (same condition as ``rs_rollback_snapshots > 0``
    in ``rs_cache_vram_mb``) — it is meaningless for a plain/non-speculative
    load.
    """
    if slots <= 0:
        return 0.0
    measured = _MTP_DRAFT_OVERHEAD_MEASURED_MB.get(slots)
    if measured is not None:
        return measured
    return _MTP_DRAFT_OVERHEAD_FALLBACK_MB_PER_SLOT * slots


def estimate_total_vram_mb(
    weights_mb: float,
    arch: ModelArch,
    kv_tokens: int,
    *,
    kv_dtype_bytes: float = 2.0,
    overhead_mb: float = DEFAULT_OVERHEAD_MB,
    slots: int = 1,
    rs_rollback_snapshots: int = 0,
) -> int:
    """weights + KV(kv_tokens) + rs_cache(slots) + fixed_overhead (one-time) + overhead, in MiB."""
    rs_mb = rs_cache_vram_mb(arch, slots=slots, rollback_snapshots=rs_rollback_snapshots)
    fixed_mb = fixed_overhead_vram_mb(arch)
    return int(
        gpu_weights_mb(arch, weights_mb)
        + kv_vram_mb(arch, kv_tokens, kv_dtype_bytes)
        + rs_mb
        + fixed_mb
        + overhead_mb
    )


#: Fraction of (free - weights - overhead) actually usable for KV cache after
#: runtime buffers the model-level estimator doesn't track (CUDA graphs,
#: Flash-Attention workspace, Ollama runner scratch, chunked prefill tokens).
#: 0.90 means we assume 10% of the "logical" KV budget is burnt on buffers.
#: Set from measurements: without this margin, gemma4:26b was reporting fits
#: for 262k on a 24 GB 3090 and Ollama rejected the load with HTTP 500.
DEFAULT_KV_SAFETY_FACTOR = 0.90


def max_context_tokens(
    free_mb: float,
    weights_mb: float,
    arch: ModelArch,
    *,
    slots: int = 1,
    kv_dtype_bytes: float = 2.0,
    overhead_mb: float = DEFAULT_OVERHEAD_MB,
    safety_factor: float = DEFAULT_KV_SAFETY_FACTOR,
    rs_rollback_snapshots: int = 0,
) -> int:
    """Largest per-slot context that fits in ``free_mb`` given weights + overhead.

    ``slots`` divides the total KV pool into the context available to each
    concurrent request. For llama.cpp, callers multiply this per-slot context
    by ``--parallel`` when constructing the shared ``--ctx-size`` pool.
    ``safety_factor`` discounts the raw KV budget to leave headroom for runtime
    buffers the estimator doesn't model (CUDA graphs, Flash-Attention workspace,
    scratch allocations). Default 0.90. For hybrid SSM/attention architectures,
    the fixed rs_cache(slots) cost is deducted from the budget up front (it
    does not scale with context, so it must not eat into the KV-per-token math).
    """
    rs_mb = rs_cache_vram_mb(arch, slots=slots, rollback_snapshots=rs_rollback_snapshots)
    fixed_mb = fixed_overhead_vram_mb(arch)
    budget_mb = free_mb - gpu_weights_mb(arch, weights_mb) - overhead_mb - rs_mb - fixed_mb
    if budget_mb <= 0:
        return 0
    budget_mb *= max(0.0, min(1.0, safety_factor))
    per_token_mb = arch.kv_bytes_per_token(kv_dtype_bytes) / _MB
    if per_token_mb <= 0:
        return 0
    total_tokens = budget_mb / per_token_mb
    return int(total_tokens / max(1, slots))


# ---------------------------------------------------------------------------
# Architecture extraction — HF config.json
# ---------------------------------------------------------------------------


def arch_from_hf_config(cfg: dict) -> ModelArch | None:
    try:
        layers = int(cfg["num_hidden_layers"])
        n_heads = int(cfg.get("num_attention_heads", 0) or 0)
        n_kv = int(cfg.get("num_key_value_heads", n_heads) or n_heads)
        hidden = int(cfg.get("hidden_size", 0) or 0)
        head_dim = int(cfg.get("head_dim") or (hidden // n_heads if n_heads else 0))
        ctx = int(cfg.get("max_position_embeddings", 0) or 0)
        dtype = str(cfg.get("torch_dtype", "float16")).lower()
        if "float32" in dtype:
            wb = 4.0
        elif "float8" in dtype or "fp8" in dtype:
            wb = 1.0
        else:
            wb = 2.0
        if layers <= 0 or n_kv <= 0 or head_dim <= 0:
            return None
        return ModelArch(layers, n_kv, head_dim, head_dim, hidden, ctx, wb)
    except (KeyError, TypeError, ValueError):
        return None


def _hybrid_rs_cache_mb_per_slot(
    recurrent_layers: int,
    ssm_d_conv: int,
    ssm_d_inner: int,
    ssm_d_state: int,
    ssm_n_group: int,
) -> float:
    """VRAM (MiB) for ONE sequence's recurrent-state cache across all of a
    hybrid model's SSM/Mamba-style layers.

    Mirrors llama.cpp's ``llama_hparams::n_embd_r()``/``n_embd_s()``
    (src/llama-hparams.cpp) for the plain Mamba2-style case (the one qwen35 /
    qwen3next / nemotron-h use — not the RWKV/LFM2/KDA/linear-attention
    variants, which size their state differently):

        n_embd_r = (ssm_d_conv - 1) * (ssm_d_inner + 2 * ssm_n_group * ssm_d_state)  # conv history
        n_embd_s = ssm_d_state * ssm_d_inner                                         # SSM state

    llama_memory_recurrent allocates two tensors per recurrent layer sized
    ``n_embd_r`` / ``n_embd_s`` elements, always as F32 regardless of the
    configured KV cache dtype (``recurrent_type_r``/``recurrent_type_s`` are
    hardcoded ``GGML_TYPE_F32`` at every ``llama_memory_hybrid*`` construction
    site in llama-model.cpp) — hence the fixed 4 bytes/element below.

    This is the base case: one row per sequence (llama.cpp's ``mem_size`` ==
    ``n_seq_max`` when there is no speculative rollback, i.e. ``n_rs_seq=0``).
    Self-speculative decoding (``--spec-type draft-mtp``/``draft-eagle3``/
    ``draft-dflash``/``draft-dspark``) widens the tensors to
    ``mem_size * (1 + n_rs_seq)`` rows — see ``rs_cache_vram_mb``'s
    ``rollback_snapshots`` parameter, which the caller must supply separately.
    """
    if recurrent_layers <= 0 or ssm_d_inner <= 0 or ssm_d_state <= 0:
        return 0.0
    n_embd_r = max(0, ssm_d_conv - 1) * (ssm_d_inner + 2 * ssm_n_group * ssm_d_state)
    n_embd_s = ssm_d_state * ssm_d_inner
    bytes_per_slot = recurrent_layers * (n_embd_r + n_embd_s) * 4  # F32
    return bytes_per_slot / _MB


# ---------------------------------------------------------------------------
# Architecture extraction — Ollama /api/show model_info
# ---------------------------------------------------------------------------


def arch_from_ollama_model_info(model_info: dict, arch_family: str) -> ModelArch | None:
    """``model_info`` is the ``/api/show`` block; keys are namespaced by family
    (e.g. ``qwen3.block_count``). ``arch_family`` comes from ``details.family``.
    """
    prefix = arch_family
    if not prefix:
        return None

    def g(suffix: str):
        return model_info.get(f"{prefix}.{suffix}")

    try:
        layers = int(g("block_count"))
        raw_n_kv = g("attention.head_count_kv")
        n_kv_values = (
            [int(value) for value in raw_n_kv]
            if isinstance(raw_n_kv, list)
            else [int(raw_n_kv)] * layers
        )
        if len(n_kv_values) != layers:
            return None
        n_kv = max(n_kv_values)
        key_len = int(g("attention.key_length"))
        val_len = int(g("attention.value_length") or key_len)
        hidden = int(g("embedding_length") or 0)
        ctx = int(g("context_length") or 0)
        if layers <= 0 or n_kv <= 0 or key_len <= 0:
            return None
        kv_elements_override = 0
        rs_cache_mb_per_slot = 0.0
        sliding_pattern = g("attention.sliding_window_pattern")
        if isinstance(sliding_pattern, list) and len(sliding_pattern) == layers:
            # Local sliding-window layers retain a fixed-size cache. Only the
            # global-attention layers grow with long context.
            kv_elements_override = sum(
                heads * (key_len + val_len)
                for heads, sliding in zip(n_kv_values, sliding_pattern, strict=True)
                if not sliding
            )
        elif 0 in n_kv_values:
            # Capas recurrentes marcadas con cero cabezas KV (nemotron_h_moe).
            # Misma convencion y mismo razonamiento que en arch_from_gguf().
            kv_elements_override = sum(heads * (key_len + val_len) for heads in n_kv_values)
            rs_cache_mb_per_slot = _hybrid_rs_cache_mb_per_slot(
                sum(1 for heads in n_kv_values if heads == 0),
                int(g("ssm.conv_kernel") or 0),
                int(g("ssm.inner_size") or 0),
                int(g("ssm.state_size") or 0),
                int(g("ssm.group_count") or 0),
            )
        else:
            full_attention_interval = int(g("full_attention_interval") or 0)
            if full_attention_interval > 1:
                # Hybrid SSM/attention models allocate long KV only on their
                # periodic full-attention blocks. The remaining (recurrent)
                # layers hold a fixed-size state instead ("rs cache").
                attention_layers = (layers + full_attention_interval - 1) // full_attention_interval
                kv_elements_override = attention_layers * n_kv * (key_len + val_len)
                recurrent_layers = layers - attention_layers
                rs_cache_mb_per_slot = _hybrid_rs_cache_mb_per_slot(
                    recurrent_layers,
                    int(g("ssm.conv_kernel") or 0),
                    int(g("ssm.inner_size") or 0),
                    int(g("ssm.state_size") or 0),
                    int(g("ssm.group_count") or 0),
                )
        return ModelArch(
            layers,
            n_kv,
            key_len,
            val_len,
            hidden,
            ctx,
            2.0,
            kv_elements_override,
            rs_cache_mb_per_slot,
        )
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Architecture extraction — GGUF header (llama.cpp files)
# ---------------------------------------------------------------------------

def read_gguf_metadata(path: str | Path) -> dict:
    """Parse the GGUF metadata key/value section (DUP-03: the one parser now
    lives in :mod:`ocabra.core.gguf_reader`). Arrays are seek-skipped, so this
    reads only the small header regardless of file size. ``{}`` when the file is
    missing or not a GGUF."""
    header = read_gguf_header(path)
    return dict(header.metadata) if header is not None else {}


def arch_from_gguf(path: str | Path) -> ModelArch | None:
    """Architecture of a GGUF file, memoized while the file is unchanged.

    Reading the header costs ~100+ ms on a large model (the tokenizer arrays
    have to be walked) and runs on request paths, so a file with the same path,
    size and mtime is not parsed twice.
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    return _arch_from_gguf_cached(str(path), st.st_mtime_ns, st.st_size)


async def warm_arch_cache(paths) -> int:
    """Parse the headers of *paths* in a thread so later calls hit the cache.

    Several synchronous callers (planner, capacity, auto-setup, context probe)
    run :func:`arch_from_gguf` on the event loop; the first parse of each file
    costs ~100 ms there (ASY-01). Warming the cache at startup moves that cost
    off the loop for every model already configured. Returns how many GGUF
    headers were read.
    """
    import asyncio

    read = 0
    for path in dict.fromkeys(str(p) for p in paths if p):
        try:
            if await asyncio.to_thread(arch_from_gguf, path) is not None:
                read += 1
        except Exception:  # noqa: BLE001 -- a bad file must not stop the rest
            continue
    return read


@functools.lru_cache(maxsize=256)
def _arch_from_gguf_cached(path: str, _mtime_ns: int, _size: int) -> ModelArch | None:
    header = read_gguf_header(path)
    if header is None:
        return None
    md, experts = header.metadata, header.expert_mb_by_layer
    arch = md.get("general.architecture")
    if not arch:
        return None

    def g(suffix: str):
        return md.get(f"{arch}.{suffix}")

    try:
        layers = int(g("block_count"))
        # Per-layer array in some models (inkling2: 48 values, 2026-11-21);
        # int() of the list made the whole header unreadable and every preset
        # "did not fit" ("no se pudo leer el header del GGUF").
        raw_heads = g("attention.head_count")
        n_heads = (
            max((int(v) for v in raw_heads), default=0)
            if isinstance(raw_heads, list)
            else int(raw_heads or 0)
        )
        # head_count_kv is either a scalar, a per-layer array (e.g. gemma4:
        # global-attention layers use fewer KV heads than local/SWA ones —
        # see the sliding_pattern branch below, which uses the per-layer
        # values when both arrays line up), or absent entirely for
        # architectures without grouped-query attention (falls back to
        # head_count: full MHA, n_kv == n_heads).
        raw_n_kv = g("attention.head_count_kv")
        n_kv_values = [int(v) for v in raw_n_kv] if isinstance(raw_n_kv, list) else None
        n_kv = max(n_kv_values) if n_kv_values else int(raw_n_kv or n_heads or 0)
        hidden = int(g("embedding_length") or 0)
        key_len = g("attention.key_length")
        key_len = int(key_len) if key_len is not None else (hidden // n_heads if n_heads else 0)
        val_len = g("attention.value_length")
        val_len = int(val_len) if val_len is not None else key_len
        ctx = int(g("context_length") or 0)
        if layers <= 0 or n_kv <= 0 or key_len <= 0:
            return None

        kv_elements_override = 0
        rs_cache_mb_per_slot = 0.0
        sliding_pattern = g("attention.sliding_window_pattern")
        if isinstance(sliding_pattern, list) and len(sliding_pattern) == layers:
            # Local sliding-window-attention layers (e.g. gemma4: SWA layers
            # interleaved with periodic global-attention ones) retain only a
            # bounded (sliding_window-sized) KV cache that doesn't grow with
            # context — dropped from the linear-in-context term entirely
            # (same simplification as arch_from_ollama_model_info(), the
            # only place this was modeled before: direct GGUF parsing never
            # captured array-typed metadata at all until now). Only the
            # global-attention layers scale with context_tokens. Uses the
            # per-layer head_count_kv values when present (global and local
            # layers can use different KV head counts, e.g. gemma4) rather
            # than the single max()-derived n_kv.
            per_layer_n_kv = (
                n_kv_values if n_kv_values and len(n_kv_values) == layers else [n_kv] * layers
            )
            # KV shared across layers (gemma4 E2B/E4B, gemma3n:
            # ``attention.shared_kv_layers``): the last N layers reuse the KV
            # of earlier ones and llama.cpp allocates no cache for them
            # (``n_layer_kv_from_start``). E4B: 42 layers, 18 shared, so only
            # 4 of its 7 global layers hold context-sized KV. 0 elsewhere.
            kv_layers = layers - min(max(0, int(g("attention.shared_kv_layers") or 0)), layers)
            kv_elements_override = sum(
                heads * (key_len + val_len)
                for heads, sliding in zip(
                    per_layer_n_kv[:kv_layers], sliding_pattern[:kv_layers], strict=True
                )
                if not sliding
            )
        elif n_kv_values and len(n_kv_values) == layers and 0 in n_kv_values:
            # Tercera convencion para hibridos SSM/atencion: en vez de declarar
            # un intervalo (``full_attention_interval``, qwen35) o un patron de
            # ventana deslizante (gemma4), el GGUF marca cada capa recurrente
            # con **cero cabezas KV** dentro del array ``head_count_kv``. Es la
            # que usa nemotron_h_moe: 46 de sus 52 capas van a cero y solo 6
            # llevan atencion real, con 2 cabezas cada una.
            #
            # Sin esta rama se caia al camino generico, que toma
            # ``max(head_count_kv)`` y lo multiplica por TODAS las capas, con lo
            # que nemotron-3-nano:30b se estimaba 52/6 = 8,67 veces por encima
            # de lo real: 36.859 MB para 512K de contexto frente a los ~25.000
            # que dan sus metadatos. Con 33.656 MB disponibles en esta maquina
            # el planificador lo rechazaba con insufficient_vram y el modelo no
            # podia cargarse a ese contexto (comprobado 2026-11-07).
            kv_elements_override = sum(heads * (key_len + val_len) for heads in n_kv_values)
            rs_cache_mb_per_slot = _hybrid_rs_cache_mb_per_slot(
                sum(1 for heads in n_kv_values if heads == 0),
                int(g("ssm.conv_kernel") or 0),
                int(g("ssm.inner_size") or 0),
                int(g("ssm.state_size") or 0),
                int(g("ssm.group_count") or 0),
            )
        else:
            full_attention_interval = int(g("full_attention_interval") or 0)
            if full_attention_interval > 1:
                # Hybrid SSM/attention models (e.g. qwen35: Mamba-style layers
                # interleaved with periodic full-attention blocks) allocate long
                # KV only on their full-attention blocks; the rest are recurrent
                # layers with a fixed-size state ("rs cache", modeled below) —
                # mirrors the same branch in arch_from_ollama_model_info().
                attention_layers = (layers + full_attention_interval - 1) // full_attention_interval
                kv_elements_override = attention_layers * n_kv * (key_len + val_len)
                recurrent_layers = layers - attention_layers
                rs_cache_mb_per_slot = _hybrid_rs_cache_mb_per_slot(
                    recurrent_layers,
                    int(g("ssm.conv_kernel") or 0),
                    int(g("ssm.inner_size") or 0),
                    int(g("ssm.state_size") or 0),
                    int(g("ssm.group_count") or 0),
                )

        fixed_load_overhead_mb = 0.0
        cpu_only_weights_mb = 0.0
        if arch == "gemma4" and _is_gemma4_small(g):
            # E2B/E4B ("effective" sizes): per-layer embeddings and KV shared
            # across layers, neither of which the 26B calibration below has.
            # Its two constants made E4B UD-Q4_K_XL (4020 MiB file, q8_0 KV)
            # fit only 15572 tokens on a 6 GB RTX 3060 whose probe measured
            # 131072 at 4460 MiB (backends#58, 2026-12-22):
            #   (6144 - 4020 - 400 - 1266) * 0.9 / (27732 B/token) = 15572.
            # The 1266 MiB is mostly the 26B's projector, and the whole file
            # was counted as VRAM although its 1512 MiB per-layer table stays
            # on the CPU. Here:
            # * the context residual (compute buffers growing with the
            #   sequence) scales with the query heads, 8 vs the 26B's 16:
            #   8192 KV + 6698 = 14.5 MiB per 1k tokens at q8_0, measured 13.5;
            # * the fixed part is only the bounded sliding-window cache of the
            #   layers that own KV (~40 MiB for E4B), computed from metadata;
            # * the per-layer table is taken off the weights.
            # Total at 131072/q8_0: 2508 + 1861 + 40 + 400 = 4809 MiB
            # estimated, 4460 MiB measured.
            n_heads_q = max(1, n_heads or 0)
            kv_elements_override += round(
                _GEMMA4_26B_CTX_RESIDUAL_ELEMENTS * n_heads_q / _GEMMA4_26B_HEADS
            )
            fixed_load_overhead_mb = _gemma4_swa_cache_mb(g, layers, n_kv_values, n_kv)
            cpu_only_weights_mb = header.per_layer_embd_mb
        elif arch == "gemma4":
            # The sliding_pattern branch above now correctly derives the
            # pure-KV linear term from gemma4's real per-layer metadata (5
            # global-attention layers out of 30, n_kv=2, 512+512 dims ->
            # 10240 elements/token — confirmed present as actual arrays in
            # the raw GGUF once _gguf_consume_value started capturing small
            # arrays; previously invisible, not actually absent as first
            # assumed). But 2 real loads of llama_cpp/gemma4-26b (1 slot,
            # --spec-type draft-mtp, q8_0 KV, with mmproj — 2026-10-27)
            # measure notably more than that pure-KV math predicts:
            #   ctx=32768  -> 19009 MiB real (pure-KV predicts ~17325 MiB)
            #   ctx=131072 -> 21225 MiB real (pure-KV predicts ~18285 MiB)
            # i.e. a real residual that itself scales with context — almost
            # certainly compute/graph buffers growing with sequence length
            # beyond raw KV storage, not modeled anywhere in this module.
            # Solving residual = C + S*ctx for the two unknowns (both
            # measurements used 1 slot, so C is directly the one-time
            # constant — no slots scaling to back out): S ≈ 13396
            # elements/token extra, C ≈ 1266 MiB — the latter bundles
            # mmproj's resident weights (~1140 MiB, a ONE-TIME load
            # regardless of --parallel, not modeled anywhere else here)
            # plus the local/SWA layers' small bounded cache (~100 MiB,
            # saturates at the 1024-token sliding_window, and in principle
            # scales with slots, but is too small relative to mmproj to
            # bother splitting out) plus residual. Added on top of (not
            # replacing) the derived base so this stays correct if a future
            # Ollama re-export changes the per-layer arrays. Reproduces
            # both real measurements to within ~1 MiB. The two added
            # constants are NOT derived from source — re-measure if this
            # model's real VRAM footprint changes.
            kv_elements_override += _GEMMA4_26B_CTX_RESIDUAL_ELEMENTS
            fixed_load_overhead_mb = _GEMMA4_26B_FIXED_MB

        return ModelArch(
            layers,
            n_kv,
            key_len,
            val_len,
            hidden,
            ctx,
            2.0,
            kv_elements_override,
            rs_cache_mb_per_slot,
            fixed_load_overhead_mb,
            tuple(experts.get(i, 0.0) for i in range(layers)) if experts else (),
            cpu_only_weights_mb,
        )
    except (TypeError, ValueError):
        return None


#: gemma4:26b calibration (see the gemma4 branch of ``_arch_from_gguf_cached``).
_GEMMA4_26B_CTX_RESIDUAL_ELEMENTS = 13396
_GEMMA4_26B_FIXED_MB = 1266.0
_GEMMA4_26B_HEADS = 16
#: Tokens a sliding-window layer's cache holds beyond the window (one ubatch).
_SWA_UBATCH_TOKENS = 512


def _is_gemma4_small(g) -> bool:
    """gemma4 E2B/E4B: per-layer embeddings or KV shared across layers."""
    return (
        int(g("attention.shared_kv_layers") or 0) > 0
        or int(g("embedding_length_per_layer_input") or 0) > 0
    )


def _gemma4_swa_cache_mb(g, layers: int, n_kv_values: list[int] | None, n_kv: int) -> float:
    """MiB (f16, the worst case) of the sliding-window cache of the layers that
    own KV: it holds ``sliding_window`` + one ubatch tokens whatever the context."""
    pattern = g("attention.sliding_window_pattern")
    window = int(g("attention.sliding_window") or 0)
    if not isinstance(pattern, list) or len(pattern) != layers or window <= 0:
        return 0.0
    k_len = int(g("attention.key_length_swa") or g("attention.key_length") or 0)
    v_len = int(g("attention.value_length_swa") or g("attention.value_length") or k_len)
    heads = n_kv_values if n_kv_values and len(n_kv_values) == layers else [n_kv] * layers
    kv_layers = layers - min(max(0, int(g("attention.shared_kv_layers") or 0)), layers)
    elements = sum(
        h * (k_len + v_len)
        for h, sliding in zip(heads[:kv_layers], pattern[:kv_layers], strict=True)
        if sliding
    )
    return elements * (window + _SWA_UBATCH_TOKENS) * 2.0 / _MB


# ---------------------------------------------------------------------------
# Per-backend translators
# ---------------------------------------------------------------------------


# Share of a MoE layer's weights that are experts (``--n-cpu-moe`` moves only
# those to RAM; attention, norms and the shared expert stay on GPU). Only the
# fallback when the GGUF tensor table is not available
# (``ModelArch.expert_mb_by_layer``): measured 2026-11-16 it is right for
# gemma4:26b (0.849 of the file) but low for Qwen3-30B-A3B (0.946), which made
# a 6 GB card look ~1.7 GB fuller than it was with every expert in RAM.
MOE_EXPERT_WEIGHT_SHARE = 0.85


def moe_cpu_weights_mb(
    file_size_mb: float,
    total_layers: int,
    gpu_layers: int | None,
    n_cpu_moe: int | None,
    *,
    expert_mb_by_layer: tuple[float, ...] = (),
) -> float:
    """MB of expert weights that ``--n-cpu-moe N`` keeps in RAM.

    llama.cpp offloads the LAST ``gpu_layers`` layers and ``n_cpu_moe`` counts
    from the first layer, so only the expert layers that would otherwise be on
    GPU leave it. With ``expert_mb_by_layer`` (one entry per layer, from the
    GGUF) the result is the real size of those layers' experts.
    """
    if not n_cpu_moe or n_cpu_moe <= 0:
        return 0.0
    layers = max(1, int(total_layers))
    on_gpu = layers if gpu_layers is None else max(0, min(int(gpu_layers), layers))
    first_gpu_layer = layers - on_gpu
    last_cpu_moe_layer = min(int(n_cpu_moe), layers)
    if len(expert_mb_by_layer) == layers:
        return float(sum(expert_mb_by_layer[first_gpu_layer:last_cpu_moe_layer]))
    moe_on_gpu = max(0, last_cpu_moe_layer - first_gpu_layer)
    return file_size_mb * moe_on_gpu / layers * MOE_EXPERT_WEIGHT_SHARE


def n_cpu_moe_from_override_tensor(pattern: str | None, total_layers: int) -> int | None:
    """``--override-tensor`` rules that send experts to CPU, as ``--n-cpu-moe``.

    ``exps=CPU`` (or ``\\.ffn_.*_exps\\.=CPU``…) is the older spelling of
    ``--cpu-moe``. The rules are regexes llama.cpp searches in tensor names, so
    each is tried against every layer's expert tensor names: if the CPU rules
    cover exactly the first N layers, that is ``n_cpu_moe = N``. Anything else
    (a scattered set of layers, a non-expert tensor, a GPU target) returns
    ``None``: the estimate then ignores the rule and over-reserves; set
    ``vram_estimate_mb`` on the model for an exact figure.
    """
    if not pattern or total_layers <= 0:
        return None
    cpu_rules = []
    for rule in str(pattern).split(","):
        regex, sep, target = rule.strip().rpartition("=")
        if not sep or not regex:
            continue
        if not target.strip().upper().startswith("CPU"):
            return None  # a rule pinning tensors to some GPU: not modelled
        try:
            cpu_rules.append(re.compile(regex))
        except re.error:
            return None
    if not cpu_rules:
        return None
    covered = [
        any(
            rule.search(f"blk.{layer}.ffn_{kind}_exps.weight")
            for rule in cpu_rules
            for kind in ("up", "down", "gate")
        )
        for layer in range(total_layers)
    ]
    n = 0
    while n < total_layers and covered[n]:
        n += 1
    return n if n > 0 and not any(covered[n:]) else None


def plan_llama_cpp_vram_mb(
    arch: ModelArch,
    file_size_mb: float,
    ctx_size: int,
    *,
    gpu_layers: int | None = None,
    kv_dtype_bytes: float = 2.0,
    overhead_mb: float = DEFAULT_OVERHEAD_MB,
    parallel_slots: int = 1,
    rs_rollback_snapshots: int = 0,
    n_cpu_moe: int | None = None,
) -> int:
    """llama.cpp: --ctx-size is the TOTAL KV budget (shared across --parallel), and
    only the ``gpu_layers`` offloaded layers hold weights + KV on the GPU.

    ``parallel_slots`` is llama.cpp's ``--parallel`` (number of concurrent
    sequences); it does not change the KV token budget (``ctx_size`` is
    already the total), but it DOES scale the hybrid rs_cache term, which is
    per-sequence rather than per-token. ``rs_rollback_snapshots`` must be set
    by the caller when the load uses self-speculative decoding
    (``--spec-type draft-mtp``/``draft-eagle3``/``draft-dflash``/
    ``draft-dspark``), matching llama.cpp's ``n_rs_seq`` (defaults to the
    draft length, 3, when ``--spec-draft-n-max`` isn't overridden) — omitting
    it under-counts the real reservation for those loads.
    """
    total_layers = max(1, arch.layers)
    offloaded = total_layers if gpu_layers is None else max(0, min(gpu_layers, total_layers))
    if offloaded <= 0:
        return 0
    frac = offloaded / total_layers
    moe_cpu_mb = moe_cpu_weights_mb(
        file_size_mb,
        total_layers,
        offloaded,
        n_cpu_moe,
        expert_mb_by_layer=arch.expert_mb_by_layer,
    )
    weights_mb = max(0.0, file_size_mb * frac - moe_cpu_mb)
    kv_arch = (
        arch
        if offloaded == total_layers
        else ModelArch(
            offloaded,
            arch.n_kv_heads,
            arch.key_length,
            arch.value_length,
            arch.hidden_size,
            arch.context_length,
            arch.weight_dtype_bytes,
            int(arch.kv_elements_per_token_override * frac)
            if arch.kv_elements_per_token_override
            else 0,
            arch.rs_cache_mb_per_slot * frac,
            arch.fixed_load_overhead_mb * frac,
            cpu_only_weights_mb=arch.cpu_only_weights_mb * frac,
        )
    )
    # rs_rollback_snapshots > 0 is the same signal rs_cache_vram_mb() uses for
    # "this load self-speculates" — reuse it here instead of adding yet
    # another spec-type parameter.
    draft_overhead_mb = mtp_draft_overhead_mb(parallel_slots) if rs_rollback_snapshots > 0 else 0.0
    return estimate_total_vram_mb(
        weights_mb,
        kv_arch,
        max(1, ctx_size),
        kv_dtype_bytes=kv_dtype_bytes,
        overhead_mb=overhead_mb + draft_overhead_mb,
        slots=max(1, parallel_slots),
        rs_rollback_snapshots=rs_rollback_snapshots,
    )


def vllm_max_model_len(
    arch: ModelArch,
    weights_mb: float,
    total_vram_mb: float,
    *,
    gpu_memory_utilization: float = 0.85,
    concurrency: int = 1,
    kv_dtype_bytes: float = 2.0,
    overhead_mb: float = DEFAULT_OVERHEAD_MB,
) -> int:
    """Max per-sequence context vLLM can serve for ``concurrency`` simultaneous
    sequences without preemption, given its fixed KV pool."""
    pool_mb = total_vram_mb * gpu_memory_utilization - weights_mb - overhead_mb
    if pool_mb <= 0:
        return 0
    per_token_mb = arch.kv_bytes_per_token(kv_dtype_bytes) / _MB
    if per_token_mb <= 0:
        return 0
    pool_tokens = pool_mb / per_token_mb
    return int(pool_tokens / max(1, concurrency))


# ---------------------------------------------------------------------------
# Capacity report (used by the /capacity endpoint and use-case planning)
# ---------------------------------------------------------------------------

# Backends whose KV footprint is a fixed pool carved from the GPU up front.
_POOLED_BACKENDS = {"vllm", "sglang"}


def _cap(value: int, native: int) -> int:
    return min(value, native) if native else value


def capacity_rows(
    backend_type: str,
    arch: ModelArch,
    weights_mb: float,
    *,
    gpu_total_mb: float,
    slots: tuple[int, ...] = (1, 2, 4),
    gpu_memory_utilization: float = 0.85,
    kv_dtype_bytes: float = 2.0,
    overhead_mb: float = DEFAULT_OVERHEAD_MB,
) -> list[dict]:
    """Per-slot (or per-concurrency, for pooled backends) max context table.

    Computed against the GPU's *total* VRAM — the planning question is "the most
    context this model can serve if it owns this GPU" (oCabra evicts to make room
    on load), not what happens to be free this instant. vLLM/SGLang additionally
    apply gpu_memory_utilization to their fixed pool. Capped at native context.
    """
    native = arch.context_length or 0
    rows: list[dict] = []
    for s in slots:
        if backend_type in _POOLED_BACKENDS:
            ctx = vllm_max_model_len(
                arch,
                weights_mb,
                gpu_total_mb,
                gpu_memory_utilization=gpu_memory_utilization,
                concurrency=s,
                kv_dtype_bytes=kv_dtype_bytes,
                overhead_mb=overhead_mb,
            )
        else:
            ctx = max_context_tokens(
                gpu_total_mb,
                weights_mb,
                arch,
                slots=s,
                kv_dtype_bytes=kv_dtype_bytes,
                overhead_mb=overhead_mb,
            )
        rows.append({"slots": s, "max_context": ctx, "max_context_capped": _cap(ctx, native)})
    return rows


def plan_use_case(
    backend_type: str,
    arch: ModelArch,
    weights_mb: float,
    *,
    gpu_total_mb: float,
    requested_context: int | str | None,
    slots: int = 1,
    gpu_memory_utilization: float = 0.85,
    kv_dtype_bytes: float = 2.0,
    overhead_mb: float = DEFAULT_OVERHEAD_MB,
    rs_rollback_snapshots: int = 0,
) -> dict:
    """Resolve a use case (target context + parallelism) to an effective context.

    ``requested_context`` may be an int, or None/"max"/"auto"/0 to mean "the most
    that fits". Returns the effective context (clamped to what fits and to the
    model's native context), the fitting maximum, and any clamp warnings.

    ``rs_rollback_snapshots`` must be set (see ``rs_cache_vram_mb``) when the
    load self-speculates (``--spec-type draft-mtp``/``draft-eagle3``/
    ``draft-dflash``/``draft-dspark``) — it both widens the hybrid rs_cache
    deduction and adds the draft model's own KV+compute overhead
    (``mtp_draft_overhead_mb``). Omitting it for such a load makes this
    function report more context fits than the real process can hold.
    """
    native = arch.context_length or 0
    if backend_type in _POOLED_BACKENDS:
        max_ctx = vllm_max_model_len(
            arch,
            weights_mb,
            gpu_total_mb,
            gpu_memory_utilization=gpu_memory_utilization,
            concurrency=slots,
            kv_dtype_bytes=kv_dtype_bytes,
            overhead_mb=overhead_mb,
        )
    else:
        draft_overhead_mb = mtp_draft_overhead_mb(slots) if rs_rollback_snapshots > 0 else 0.0
        max_ctx = max_context_tokens(
            gpu_total_mb,
            weights_mb,
            arch,
            slots=slots,
            kv_dtype_bytes=kv_dtype_bytes,
            overhead_mb=overhead_mb + draft_overhead_mb,
            rs_rollback_snapshots=rs_rollback_snapshots,
        )
    max_ctx = _cap(max_ctx, native)

    warnings: list[str] = []
    auto = requested_context in (None, 0, "max", "auto")
    if auto:
        effective = max_ctx
    else:
        effective = int(requested_context)
        if native and effective > native:
            warnings.append(f"contexto {effective} > nativo {native}; capado a {native}")
            effective = native
        if effective > max_ctx:
            warnings.append(
                f"contexto {effective} no cabe con {slots} slots "
                f"(máx {max_ctx}); reducido a {max_ctx}"
            )
            effective = max_ctx

    return {
        "effective_context": effective,
        "max_context": max_ctx,
        "slots": slots,
        "auto": auto,
        "warnings": warnings,
    }


def vram_curve(
    arch: ModelArch,
    weights_mb: float,
    *,
    kv_dtype_bytes: float = 2.0,
    overhead_mb: float = DEFAULT_OVERHEAD_MB,
    points: tuple[int, ...] = (2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144),
) -> list[dict]:
    """Total VRAM (weights + KV + overhead) at a series of single-slot contexts,
    truncated at the model's native context."""
    native = arch.context_length or points[-1]
    out: list[dict] = []
    seen: set[int] = set()
    for ctx in points:
        c = min(ctx, native)
        if c in seen:
            continue
        seen.add(c)
        out.append(
            {
                "context": c,
                "vram_mb": estimate_total_vram_mb(
                    weights_mb, arch, c, kv_dtype_bytes=kv_dtype_bytes, overhead_mb=overhead_mb
                ),
            }
        )
    return out
