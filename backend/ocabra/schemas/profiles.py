"""Pydantic schemas for model profile CRUD endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class RouterContextPolicy(BaseModel):
    """Which context a router advertises to clients.

    The router routes by fit: a request that only fits one target still goes
    there. What changes is the number clients see (``context_length``,
    ``recommended_input_tokens``) and therefore when an agent compacts.

    - ``max``: the largest context any target can serve (historical default).
    - ``common``: the largest context that most targets (more than half) can
      serve, so one outlier with a huge window does not set the number.
    - ``fixed``: ``tokens``, never above what some target can actually serve.
    """

    model_config = ConfigDict(extra="forbid")

    mode: Literal["max", "common", "fixed"] = "max"
    tokens: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _fixed_needs_tokens(self) -> RouterContextPolicy:
        if self.mode == "fixed" and self.tokens is None:
            raise ValueError("router_context mode 'fixed' requires 'tokens'")
        return self


class RuntimePolicy(BaseModel):
    """How a profile selects and retires context runtimes."""

    model_config = ConfigDict(extra="forbid")

    selection: Literal["prefer_loaded", "prefer_default"] = "prefer_loaded"
    restore_default_when_idle: bool = True
    downgrade_grace_seconds: int = Field(default=600, ge=0, le=86400)
    minimum_residency_seconds: int = Field(default=120, ge=0, le=86400)
    small_requests_extend_large_ttl: bool = False
    # Sin efecto: nunca tuvo consumidor (el reparto local/remoto lo decide la
    # estrategia del modelo, core/federation_policy.py). Se sigue aceptando
    # porque hay políticas guardadas con él y el modelo prohíbe claves extra;
    # el editor no lo ofrece.
    remote_warm_threshold_seconds: int = Field(default=10, ge=0, le=3600)
    max_context_tokens: int | None = Field(default=None, gt=0)
    # Optional enforceable generation ceiling. This is deliberately distinct
    # from both the total context window and the default admission reservation.
    max_output_tokens: int | None = Field(default=None, gt=0)
    # Exact pools proven stable on the profile's declared placement. This is
    # intentionally keyed by preset so an empirical benchmark may override a
    # conservative estimator without weakening any other placement.
    validated_context_tokens: dict[str, int] = Field(default_factory=dict)
    # Calibrated peak VRAM for an exact validated preset. This is separate
    # from the context proof because GGUF/graph estimators can exceed the
    # physical card even when that concrete runtime has loaded successfully.
    validated_vram_mb: dict[str, int] = Field(default_factory=dict)
    # Validated capacity of the backends this profile is NOT on right now,
    # parked by core/model_deployments.swap_validated_capacity when the model's
    # default deployment changes, so switching back restores it. Missing from
    # this schema, it made GET /ocabra/models answer 500 for every model as
    # soon as one profile had it (deleting qwen3:32b's llama.cpp deployment).
    validated_by_backend: dict[str, dict[str, dict[str, int]]] = Field(default_factory=dict)
    # Detail of the last applied context probe, by preset: VRAM per GPU at the
    # maximum, KV cost per 1k tokens per GPU, projector cost, when and how it
    # was measured. Informative, and the input to sizing a reserve (whisper)
    # without measuring again.
    context_probe: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # MB to leave free per GPU on a two-GPU preset, by preset; overrides the
    # global ``llama_cpp_multi_gpu_reserve_mb``. ``{}`` for a preset = no reserve.
    reserve_mb_by_preset: dict[str, dict[str, int]] = Field(default_factory=dict)
    # Overrides settings.runtime_preset_default_output_reservation_tokens for
    # this profile only — see estimate_request_token_budget() /
    # plan_profile_runtime(). Reasoning-heavy profiles (gemma4, qwen3.8) need
    # more than the global default reserves, since reasoning_content counts
    # against the same budget as the final answer.
    default_output_reservation_tokens: int | None = Field(default=None, gt=0)

    @field_validator("validated_context_tokens", "validated_vram_mb")
    @classmethod
    def validate_measured_capacity(cls, value: dict[str, int]) -> dict[str, int]:
        if any(not key or tokens <= 0 for key, tokens in value.items()):
            raise ValueError(
                "validated preset capacities must use non-empty keys and positive values"
            )
        return value


SplitPolicy = Literal["single", "when_needed", "always"]


class PresetPlacement(BaseModel):
    """GPU/CPU placement owned by one runtime preset (llama.cpp family).

    Every field is optional: a missing/``None`` field inherits the model's
    base configuration. Which GPUs stays in ``placement_policy`` /
    ``preferred_gpus``; this says how the model spreads over them.
    """

    model_config = ConfigDict(extra="forbid")

    # single: one GPU only. when_needed: one GPU if it fits, else spread over
    # all of them. always: spread over preferred_gpus (or every GPU).
    split_policy: SplitPolicy | None = None
    # llama.cpp --split-mode for multi-GPU loads.
    split_mode: Literal["layer", "row", "tensor"] | None = None
    # Ratios in the order of preferred_gpus; only applied to multi-GPU loads
    # whose GPU count matches.
    tensor_split: list[float] | None = None
    # Layers offloaded to GPU; None = all of them (999).
    gpu_layers: int | None = Field(default=None, ge=0)
    # MoE expert layers kept on CPU (--n-cpu-moe).
    n_cpu_moe: int | None = Field(default=None, ge=0)
    # GPU cache in MiB for those experts (--moe-cache-mib).
    moe_cache_mib: int | None = Field(default=None, ge=0)
    # False = read the weights into pinned RAM (--load-mode none) instead of
    # mapping the file: the experts in RAM reach the GPU ~55 % faster.
    mmap: bool | None = None
    # Micro-batch (--ubatch-size, and --batch-size at least as large): with
    # weights in RAM a large one reads prompts several times faster.
    ubatch_size: int | None = Field(default=None, ge=32, le=8192)
    # The layer distribution above was computed by oCabra for the preset's
    # devices, context, slots and KV (editor «Reparto: Automático», and the
    # rungs of «Configurar automáticamente»): the editor recomputes it when any
    # of those change instead of offering the manual controls.
    auto: bool | None = None

    @field_validator("tensor_split")
    @classmethod
    def validate_tensor_split(cls, value: list[float] | None) -> list[float] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("tensor_split must not be empty; use null to clear it")
        if any(ratio < 0 for ratio in value):
            raise ValueError("tensor_split ratios must be >= 0")
        if sum(value) <= 0:
            raise ValueError("tensor_split needs at least one positive ratio")
        return value


def normalize_placement(value: Any) -> dict[str, Any] | None:
    """Validated placement dict without null fields; ``None`` when empty."""
    if value is None:
        return None
    model = value if isinstance(value, PresetPlacement) else PresetPlacement.model_validate(value)
    cleaned = model.model_dump(exclude_none=True)
    return cleaned or None


class RuntimePresetCreate(BaseModel):
    """Create one load-affecting runtime preset for a profile."""

    model_config = ConfigDict(extra="forbid")

    preset_key: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9-]*$")
    label: str = Field(..., min_length=1, max_length=128)
    context_mode: Literal["fixed", "max"] = "fixed"
    context_tokens: int | None = Field(default=None, gt=0)
    parallelism: int = Field(default=2, ge=1, le=64)
    kv_cache_dtype: Literal["fp16", "bf16", "fp8", "q8", "q4"] = "q8"
    placement_policy: Literal["auto", "preferred", "forced"] = "auto"
    preferred_gpus: list[int] | None = None
    placement: PresetPlacement | None = None
    enabled: bool = True
    is_default: bool = False
    priority: int = Field(default=100, ge=0)

    @field_validator("preferred_gpus")
    @classmethod
    def validate_preferred_gpus(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if any(index < 0 for index in value):
            raise ValueError("preferred_gpus must contain non-negative GPU indices")
        if len(set(value)) != len(value):
            raise ValueError("preferred_gpus must not contain duplicates")
        return value

    @model_validator(mode="after")
    def validate_context_and_default(self) -> RuntimePresetCreate:
        if self.context_mode == "fixed" and self.context_tokens is None:
            raise ValueError("context_tokens is required when context_mode='fixed'")
        if self.context_mode == "max" and self.context_tokens is not None:
            raise ValueError("context_tokens must be null when context_mode='max'")
        if self.is_default and not self.enabled:
            raise ValueError("the default runtime preset must be enabled")
        if self.placement_policy in ("preferred", "forced") and not self.preferred_gpus:
            raise ValueError("preferred_gpus is required for preferred/forced placement")
        return self


class RuntimePresetUpdate(BaseModel):
    """Patch one runtime preset; cross-field validation happens after merge."""

    model_config = ConfigDict(extra="forbid")

    label: str | None = Field(default=None, min_length=1, max_length=128)
    context_mode: Literal["fixed", "max"] | None = None
    context_tokens: int | None = Field(default=None, gt=0)
    parallelism: int | None = Field(default=None, ge=1, le=64)
    kv_cache_dtype: Literal["fp16", "bf16", "fp8", "q8", "q4"] | None = None
    placement_policy: Literal["auto", "preferred", "forced"] | None = None
    preferred_gpus: list[int] | None = None
    # PATCH with ``placement: null`` clears it (back to the base config).
    placement: PresetPlacement | None = None
    enabled: bool | None = None
    is_default: bool | None = None
    priority: int | None = Field(default=None, ge=0)

    @field_validator("preferred_gpus")
    @classmethod
    def validate_preferred_gpus(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if any(index < 0 for index in value):
            raise ValueError("preferred_gpus must contain non-negative GPU indices")
        if len(set(value)) != len(value):
            raise ValueError("preferred_gpus must not contain duplicates")
        return value


class RuntimePresetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    profile_id: str
    preset_key: str
    label: str
    context_mode: Literal["fixed", "max"]
    context_tokens: int | None = None
    parallelism: int
    kv_cache_dtype: str
    placement_policy: str
    preferred_gpus: list[int] | None = None
    placement: PresetPlacement | None = None
    enabled: bool
    is_default: bool
    priority: int
    created_at: datetime | None = None
    updated_at: datetime | None = None


class RuntimePresetResolutionOut(BaseModel):
    preset_key: str
    resolved: bool
    requested_context: int | None = None
    effective_context: int | None = None
    model_max: int | None = None
    hardware_max: int | None = None
    policy_max: int | None = None
    requested_parallelism: int
    effective_parallelism: int
    target_gpus: list[int] = Field(default_factory=list)
    fits: bool
    runtime_key: str | None = None
    warnings: list[str] = Field(default_factory=list)
    # Estimated footprint of a load with this preset (model editor preview).
    estimated_vram_mb: int | None = None
    vram_by_gpu: dict[int, int] = Field(default_factory=dict)
    vram_breakdown_by_gpu: dict[int, dict[str, int]] = Field(default_factory=dict)
    # RAM estimate (MB) of what this preset keeps on CPU (gpu_layers below the
    # model's layers, MoE experts on CPU). Absent/None when everything is on GPU.
    cpu_mb: int | None = None


class ContextProbeRequest(BaseModel):
    """Start measuring the largest context a runtime preset fits."""

    model_config = ConfigDict(extra="forbid")

    full_validation: bool = Field(
        default=False,
        description="Fill the pool with one long prompt to see the peak in use (slow).",
    )
    measure_vision: bool = Field(
        default=True,
        description="Load the vision projector at the end to measure what it costs.",
    )
    target_context: int | None = Field(
        default=None,
        ge=4096,
        le=1048576,
        description=(
            "Instead of the largest context: the context wanted (the preset's "
            "own meaning, pool or per request) and find the fewest layers in RAM "
            "(MoE experts, or whole layers for dense models) that fit it — the "
            "fastest split for that context. Validated by loading each candidate."
        ),
    )


class RuntimePresetBenchmarkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cold_start: bool = False
    prompt: str = "Responde únicamente con una frase breve sobre computación."
    max_tokens: int = Field(default=64, ge=1, le=1024)


class RuntimePresetBenchmarkOut(BaseModel):
    preset_key: str
    effective_context: int
    worker_key: str
    was_cold: bool
    load_ms: int
    generation_ms: int
    output_tokens: int | None = None
    tokens_per_second: float | None = None


class ProfileCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile_id: str = Field(..., min_length=1, max_length=512)
    display_name: str | None = None
    description: str | None = None
    category: str = "llm"
    load_overrides: dict[str, Any] | None = None
    request_defaults: dict[str, Any] | None = None
    enabled: bool = True
    is_default: bool = False
    runtime_policy: RuntimePolicy | None = None
    # Bloque 20 — Router profiles. Ordered list of target profile_ids the
    # RouterResolver walks when this profile is requested. Non-null makes
    # the profile a router; null keeps it a plain profile.
    routing_targets: list[str] | None = None


class RouterCreate(BaseModel):
    """Create a model-independent routing profile."""

    model_config = ConfigDict(extra="forbid")

    profile_id: str = Field(..., min_length=1, max_length=512)
    display_name: str | None = None
    description: str | None = None
    category: str = "llm"
    request_defaults: dict[str, Any] | None = None
    enabled: bool = True
    routing_targets: list[str] = Field(..., min_length=1)
    router_context: RouterContextPolicy | None = None


class ProfileUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: str | None = None
    description: str | None = None
    category: str | None = None
    load_overrides: dict[str, Any] | None = None
    request_defaults: dict[str, Any] | None = None
    enabled: bool | None = None
    is_default: bool | None = None
    runtime_policy: RuntimePolicy | None = None
    routing_targets: list[str] | None = None
    # Routers only; ``null`` returns to the default (``max``).
    router_context: RouterContextPolicy | None = None


class ProfileRename(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_profile_id: str = Field(..., min_length=1, max_length=512)


class ProfileClone(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_profile_id: str = Field(..., min_length=1, max_length=512)
    display_name: str | None = None


class ProfileAliasCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alias_id: str = Field(..., min_length=1, max_length=512, pattern=r"^[a-z0-9][a-z0-9.\-:]*$")
    preset_key: str | None = Field(default=None, max_length=64)
    hidden: bool = True


class ProfileAliasOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    alias_id: str
    profile_id: str
    preset_key: str | None = None
    hidden: bool = True
    created_at: datetime | None = None


class ProfileOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    profile_id: str
    profile_kind: Literal["execution", "router"] = "execution"
    base_model_id: str | None = None
    display_name: str | None = None
    description: str | None = None
    category: str
    load_overrides: dict[str, Any] | None = None
    request_defaults: dict[str, Any] | None = None
    assets: dict[str, Any] | None = None
    enabled: bool
    is_default: bool
    routing_targets: list[str] | None = None
    router_context: RouterContextPolicy | None = None
    runtime_policy: RuntimePolicy | None = None
    runtime_presets: list[RuntimePresetOut] = Field(default_factory=list)
    aliases: list[ProfileAliasOut] = Field(default_factory=list)
    created_at: datetime | None = None
    updated_at: datetime | None = None
