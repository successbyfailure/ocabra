"""Pydantic schemas for backend-specific load configuration.

These schemas describe the per-model overrides that the UI persists under
``ModelState.extra_config[<backend>]`` and that backends consume when launching
their worker process. They intentionally use ``None`` defaults so that callers
can serialise with ``model_dump(exclude_none=True)`` and let the runtime fall
back to the global defaults defined in ``ocabra.config.settings``.

Owner: Bloque 17 of the llama.cpp loader parity plan
(``docs/archive/llama-cpp-parity-plan.md``).

The schema is **strictly additive** across the four sprints:
    * 17.1 — Tier 1 (foundation + trivial flags).
    * 17.2 — KV-quant fields.
    * 17.3 — Multi-GPU + MoE offload.
    * 17.4 — Speculative decoding, alternate runtime, concurrent slots.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

KvCacheType = Literal["f16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0"]
SplitMode = Literal["layer", "row", "tensor", "none"]
SplitStrategy = Literal["evenly", "favor_main"]
RuntimeType = Literal["cuda", "rocm", "vulkan", "cpu"]
VisionMode = Literal["enabled", "disabled", "on_demand"]
ReasoningMode = Literal["on", "off", "auto"]
ReasoningFormat = Literal["none", "deepseek", "deepseek-legacy", "auto"]


# ---------------------------------------------------------------------------
# llama.cpp
# ---------------------------------------------------------------------------


class SpeculativeConfig(BaseModel):
    """Speculative decoding parameters (Sprint 17.4, self-speculative MTP added later).

    Either ``spec_type`` or ``draft_model_id`` (or both) must be set — they're
    independent, not a pair. Self-speculative modes (``draft-mtp`` and
    friends, e.g. Qwen3.5/3.8) draft from a ``nextn`` block baked into the
    main GGUF and need no separate draft model; other ``--spec-type`` values
    (``draft-simple``, ``draft-eagle3``, ...) may still pair with an external
    ``draft_model_id`` GGUF, which must share the target's tokenizer
    (``vocab_size``, ``bos_id``, ``eos_id``).
    """

    model_config = ConfigDict(extra="forbid")

    spec_type: str | None = Field(
        default=None,
        description=(
            "llama-server --spec-type value, e.g. 'draft-mtp' for self-"
            "speculative decoding from the target GGUF's own nextn block."
        ),
    )
    draft_model_id: str | None = Field(
        default=None,
        description="Canonical model_id of an external draft (smaller) model.",
    )
    draft_n: int | None = Field(
        default=None,
        description="Maximum draft tokens to predict per step (--draft-max).",
    )
    draft_min: int | None = Field(
        default=None,
        description="Minimum draft tokens before validating (--draft-min).",
    )
    draft_p_min: float | None = Field(
        default=None,
        description="Minimum acceptance probability for drafts (--draft-p-min).",
    )
    draft_cpu_moe: bool | None = Field(
        default=None,
        description="Keep the external draft's MoE experts in RAM (--cpu-moe-draft).",
    )
    draft_n_cpu_moe: int | None = Field(
        default=None,
        description="Keep the draft's experts of its first N layers in RAM (--n-cpu-moe-draft).",
    )
    draft_device: str | None = Field(
        default=None,
        description="Device(s) for the external draft, e.g. 'CUDA0' (--device-draft).",
    )

    @model_validator(mode="after")
    def _validate_has_a_draft_source(self) -> SpeculativeConfig:
        if not self.spec_type and not self.draft_model_id:
            raise ValueError(
                "speculative config needs spec_type (self-speculative, e.g. "
                "'draft-mtp') and/or draft_model_id (external draft GGUF)"
            )
        return self


class LlamaCppLoadConfig(BaseModel):
    """Per-model overrides for the llama.cpp backend.

    Field semantics:

    * Numeric ``None`` => use global default (``settings.llama_cpp_*``) or the
      llama-server built-in default.
    * Boolean ``None`` => use global default. ``False`` is a meaningful value
      (e.g. ``mmap=False`` emits ``--no-mmap``) so callers must distinguish
      "unset" from "explicitly false".
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    # --- Sprint 17.1 (Tier 1) ---
    gpu_layers: int | None = Field(default=None, ge=0)
    ctx_size: int | None = Field(default=None, ge=1)
    batch_size: int | None = Field(default=None, ge=1)
    ubatch_size: int | None = Field(default=None, ge=1)
    threads: int | None = Field(default=None, ge=1)
    flash_attn: bool | None = None
    mlock: bool | None = None
    embedding: bool | None = None
    # ``mmap`` is the inverted form of ``--no-mmap``: True (or None) means
    # "use mmap", False means "pass --no-mmap to llama-server".
    mmap: bool | None = None
    seed: int | None = None
    no_kv_offload: bool | None = None
    rope_freq_base: float | None = Field(default=None, gt=0.0)
    rope_freq_scale: float | None = Field(default=None, gt=0.0)

    # --- Sprint 17.2 (KV-quant) ---
    cache_type_k: KvCacheType | None = None
    cache_type_v: KvCacheType | None = None  # requires flash_attn=True if != f16
    kv_unified: bool | None = None
    kv_unified_per_slot: int | None = Field(default=None, ge=1)
    cache_ram_mib: int | None = Field(default=None, ge=-1)
    cache_idle_slots: bool | None = None

    # --- Sprint 17.3 (Multi-GPU + MoE CPU offload) ---
    main_gpu: int | None = Field(default=None, ge=0)
    tensor_split: list[float] | None = None
    split_mode: SplitMode | None = None
    disabled_gpus: list[int] | None = None
    split_strategy: SplitStrategy | None = None
    # Operator-calibrated total footprint. Useful for configurations already
    # measured on the target hardware when the generic planner is deliberately
    # more conservative than the observed llama.cpp allocation.
    vram_estimate_mb: int | None = Field(default=None, ge=1)
    n_cpu_moe: int | None = Field(default=None, ge=0)
    override_tensor: str | None = None
    # GPU cache for the MoE experts kept in RAM (--moe-cache-mib): the most
    # used ones stay on the GPU, split among the GPUs like the layers. Only
    # does something with experts on CPU (n_cpu_moe / override_tensor).
    moe_cache_mib: int | None = Field(default=None, ge=0)
    # Share of the cache misses the CPU computes instead of uploading.
    moe_cache_cpu_share: float | None = Field(default=None, ge=0, le=1)

    # --- Sprint 17.4 (Speculative decoding + runtime + concurrent slots) ---
    speculative: SpeculativeConfig | None = None
    runtime: RuntimeType | None = None
    parallel_slots: int | None = Field(default=None, ge=1)
    cont_batching: bool | None = None
    keep_alive_seconds: int | None = Field(default=None, ge=0)

    # Multimodal projector (--mmproj) for vision-capable GGUFs (e.g. gemma4's
    # clip/gemma4v projector). Same resolution rules as
    # ``speculative.draft_model_id``: a direct file path, or a canonical
    # model_id looked up under ``settings.models_dir``.
    mmproj_model_id: str | None = None
    vision_mode: VisionMode | None = Field(
        default=None,
        description=(
            "Vision projector lifecycle. Omitted preserves legacy behaviour: "
            "enabled when mmproj_model_id is configured, disabled otherwise."
        ),
    )
    jinja: bool | None = None
    reasoning: ReasoningMode | None = None
    reasoning_format: ReasoningFormat | None = None
    reasoning_budget: int | None = Field(default=None, ge=-1)

    @model_validator(mode="after")
    def _validate_cache_type_v_requires_flash_attn(self) -> LlamaCppLoadConfig:
        """When ``cache_type_v`` is quantized, ``flash_attn`` must be enabled."""
        if self.cache_type_v is not None and self.cache_type_v != "f16" and not self.flash_attn:
            raise ValueError(
                "cache_type_v != 'f16' requires flash_attn=True (llama.cpp only "
                "supports quantized V cache when flash attention is enabled)."
            )
        return self

    @model_validator(mode="after")
    def _validate_vision_mode_has_projector(self) -> LlamaCppLoadConfig:
        if self.vision_mode in {"enabled", "on_demand"} and not self.mmproj_model_id:
            raise ValueError(f"vision_mode='{self.vision_mode}' requires mmproj_model_id")
        return self

    @field_validator("tensor_split")
    @classmethod
    def _validate_tensor_split(cls, value: list[float] | None) -> list[float] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("tensor_split must contain at least one ratio")
        if any(ratio < 0 for ratio in value):
            raise ValueError("tensor_split ratios must be non-negative")
        if all(ratio == 0 for ratio in value):
            raise ValueError("tensor_split must contain at least one non-zero ratio")
        return value

    @field_validator("disabled_gpus")
    @classmethod
    def _validate_disabled_gpus(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if any(idx < 0 for idx in value):
            raise ValueError("disabled_gpus indices must be non-negative")
        seen: set[int] = set()
        unique: list[int] = []
        for idx in value:
            if idx not in seen:
                unique.append(idx)
                seen.add(idx)
        return unique
