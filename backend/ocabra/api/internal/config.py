"""
GET/PATCH /ocabra/config — Server configuration API.
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ocabra.api._deps_auth import UserContext, require_role
from ocabra.config import OPENAI_AUDIO_MAX_PART_SIZE_MB_LIMIT, settings
from ocabra.database import AsyncSessionLocal
from ocabra.db.model_config import (
    get_global_schedule_rows,
    global_schedule_rows_to_payload,
    replace_global_schedules,
)
from ocabra.db.server_config import save_override

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["config"])


class EvictionSchedulePayload(BaseModel):
    id: str
    days: list[int] = Field(default_factory=list)
    start: str = "00:00"
    end: str = "00:00"
    enabled: bool = True


class ServerConfigPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_gpu_index: int | None = Field(default=None, alias="defaultGpuIndex")
    idle_timeout_seconds: int | None = Field(default=None, alias="idleTimeoutSeconds")
    idle_eviction_check_interval_seconds: int | None = Field(
        default=None, alias="idleEvictionCheckIntervalSeconds"
    )
    model_load_wait_timeout_seconds: int | None = Field(
        default=None, alias="modelLoadWaitTimeoutSeconds"
    )
    pressure_eviction_drain_timeout_seconds: int | None = Field(
        default=None, alias="pressureEvictionDrainTimeoutSeconds"
    )
    eviction_followup_grace_seconds: float | None = Field(
        default=None, ge=0, le=60, alias="evictionFollowupGraceSeconds"
    )
    eviction_followup_max_chain_seconds: float | None = Field(
        default=None, ge=0, le=3600, alias="evictionFollowupMaxChainSeconds"
    )
    pin_reload_poll_interval_seconds: int | None = Field(
        default=None, alias="pinReloadPollIntervalSeconds"
    )
    vram_buffer_mb: int | None = Field(default=None, alias="vramBufferMb")
    vram_pressure_threshold_pct: float | None = Field(
        default=None, alias="vramPressureThresholdPct"
    )
    max_inflight_per_model: int | None = Field(default=None, alias="maxInflightPerModel")
    inference_request_timeout_seconds: int | None = Field(
        default=None,
        ge=30,
        alias="inferenceRequestTimeoutSeconds",
    )
    openai_audio_max_part_size_mb: int | None = Field(
        default=None,
        ge=1,
        le=OPENAI_AUDIO_MAX_PART_SIZE_MB_LIMIT,
        alias="openaiAudioMaxPartSizeMb",
    )
    whisper_startup_timeout_seconds: int | None = Field(
        default=None, alias="whisperStartupTimeoutSeconds"
    )
    log_level: str | None = Field(default=None, alias="logLevel")
    # Retired with the LiteLLM integration. Still accepted, and ignored, so an
    # old tab or script that sends them doesn't get a 422 from extra="forbid".
    litellm_base_url: str | None = Field(
        default=None,
        alias="litellmBaseUrl",
        description="Deprecated and ignored: LiteLLM support was removed.",
        deprecated=True,
    )
    litellm_admin_key: str | None = Field(
        default=None,
        alias="litellmAdminKey",
        description="Deprecated and ignored: LiteLLM support was removed.",
        deprecated=True,
    )
    litellm_auto_sync: bool | None = Field(
        default=None,
        alias="litellmAutoSync",
        description="Deprecated and ignored: LiteLLM support was removed.",
        deprecated=True,
    )
    energy_cost_eur_kwh: float | None = Field(default=None, alias="energyCostEurKwh")
    models_dir: str | None = Field(default=None, alias="modelsDir")
    download_dir: str | None = Field(default=None, alias="downloadDir")
    max_temperature_c: int | None = Field(default=None, alias="maxTemperatureC")
    # Multi-GPU loading (llama.cpp): MB each GPU keeps free for what lives
    # there when a model is split across cards, and when it goes back to its
    # starting context after growing.
    llama_cpp_multi_gpu_reserve_mb: dict[str, int] | None = Field(
        default=None, alias="llamaCppMultiGpuReserveMb"
    )
    llama_cpp_return_to_initial_seconds: int | None = Field(
        default=None, ge=0, le=86400, alias="llamaCppReturnToInitialSeconds"
    )
    gpu_throttle_enabled: bool | None = Field(default=None, alias="gpuThrottleEnabled")
    gpu_throttle_power_reduction_pct: int | None = Field(
        default=None, alias="gpuThrottlePowerReductionPct"
    )
    gpu_throttle_cooldown_s: int | None = Field(default=None, alias="gpuThrottleCooldownS")
    gpu_throttle_recovery_margin_c: int | None = Field(
        default=None, alias="gpuThrottleRecoveryMarginC"
    )
    vllm_gpu_memory_utilization: float | None = Field(
        default=None, alias="vllmGpuMemoryUtilization"
    )
    vllm_max_num_seqs: int | None = Field(default=None, alias="vllmMaxNumSeqs")
    vllm_max_num_batched_tokens: int | None = Field(default=None, alias="vllmMaxNumBatchedTokens")
    vllm_enable_prefix_caching: bool | None = Field(default=None, alias="vllmEnablePrefixCaching")
    vllm_enforce_eager: bool | None = Field(default=None, alias="vllmEnforceEager")
    vllm_limit_mm_per_prompt_image: int | None = Field(
        default=None,
        alias="vllmLimitMmPerPromptImage",
        description=(
            "Default image count per prompt passed as --limit-mm-per-prompt to "
            "every vLLM worker (perfiles pueden sobreescribirlo). vLLM 0.29+ "
            "rejects images unless this is >0. Counts total images across all "
            "messages in a single /v1/chat/completions request."
        ),
        ge=0,
    )
    sglang_mem_fraction_static: float | None = Field(default=None, alias="sglangMemFractionStatic")
    sglang_context_length: int | None = Field(default=None, alias="sglangContextLength")
    sglang_disable_radix_cache: bool | None = Field(default=None, alias="sglangDisableRadixCache")
    llama_cpp_gpu_layers: int | None = Field(default=None, alias="llamaCppGpuLayers")
    llama_cpp_ctx_size: int | None = Field(default=None, alias="llamaCppCtxSize")
    llama_cpp_flash_attn: bool | None = Field(default=None, alias="llamaCppFlashAttn")
    bitnet_gpu_layers: int | None = Field(default=None, alias="bitnetGpuLayers")
    bitnet_ctx_size: int | None = Field(default=None, alias="bitnetCtxSize")
    bitnet_flash_attn: bool | None = Field(default=None, alias="bitnetFlashAttn")
    diffusers_torch_dtype: str | None = Field(default=None, alias="diffusersTorchDtype")
    diffusers_offload_mode: str | None = Field(default=None, alias="diffusersOffloadMode")
    diffusers_enable_torch_compile: bool | None = Field(
        default=None, alias="diffusersEnableTorchCompile"
    )
    diffusers_enable_xformers: bool | None = Field(default=None, alias="diffusersEnableXformers")
    diffusers_allow_tf32: bool | None = Field(default=None, alias="diffusersAllowTf32")
    tensorrt_llm_enabled: bool | None = Field(default=None, alias="tensorrtLlmEnabled")
    tensorrt_llm_max_batch_size: int | None = Field(default=None, alias="tensorrtLlmMaxBatchSize")
    tensorrt_llm_context_length: int | None = Field(default=None, alias="tensorrtLlmContextLength")
    global_schedules: list[EvictionSchedulePayload] | None = Field(
        default=None, alias="globalSchedules"
    )
    require_api_key_openai: bool | None = Field(default=None, alias="requireApiKeyOpenai")
    require_api_key_ollama: bool | None = Field(default=None, alias="requireApiKeyOllama")
    # Shared Ollama daemon: global parallelism and max context. Saving them
    # does not restart Ollama; POST /ocabra/ollama/server/apply-settings does.
    ollama_num_parallel: int | None = Field(default=None, ge=1, le=32, alias="ollamaNumParallel")
    ollama_max_context: int | None = Field(
        default=None, ge=2048, le=1_048_576, alias="ollamaMaxContext"
    )
    new_user_group_names: list[str] | None = Field(default=None, alias="newUserGroupNames")
    default_reasoning_effort: str | None = Field(
        default=None,
        alias="defaultReasoningEffort",
        description=(
            "Effort applied to a chat request that omits reasoning_effort entirely, "
            "for models advertising capabilities.reasoning. One of low/medium/high/off."
        ),
    )
    realtime_default_stt_model: str | None = Field(
        default=None,
        alias="realtimeDefaultSttModel",
        description=(
            "Default STT model for Realtime API sessions "
            "(profile_id, router profile_id, or literal model_id)"
        ),
    )
    realtime_default_tts_model: str | None = Field(
        default=None,
        alias="realtimeDefaultTtsModel",
        description=(
            "Default TTS model for Realtime API sessions "
            "(profile_id, router profile_id, or literal model_id)"
        ),
    )
    realtime_default_reasoning_effort: str | None = Field(
        default=None,
        alias="realtimeDefaultReasoningEffort",
        description="reasoning_effort of Realtime sessions that do not set one "
        "('' = the model's default).",
    )
    realtime_default_thinking_audio: str | None = Field(
        default=None,
        alias="realtimeThinkingAudio",
        description="Sound while the LLM thinks in Realtime: on/off.",
    )
    realtime_thinking_phrases: list[str] | None = Field(
        default=None,
        alias="realtimeThinkingPhrases",
        description="Phrases said in order while it thinks (empty = none).",
    )
    realtime_thinking_phrase_interval_s: float | None = Field(
        default=None,
        alias="realtimeThinkingPhraseIntervalS",
        description="Seconds between one thinking phrase and the next.",
    )
    realtime_default_tts_cache: bool | None = Field(
        default=None,
        alias="realtimeTtsCache",
        description="Realtime sessions cache and reuse the audio of short sentences.",
    )
    realtime_default_tts_speed: float | None = Field(
        default=None,
        alias="realtimeTtsSpeed",
        description="Realtime voice speed by default (0.25-4.0, 1.0 = normal).",
    )
    realtime_answer_cue: str | None = Field(
        default=None,
        alias="realtimeAnswerCue",
        description="Sound before the answer after waiting sounds: chime or none.",
    )
    realtime_thinking_min_wait_s: float | None = Field(
        default=None,
        alias="realtimeThinkingMinWaitS",
        ge=0,
        le=120,
        description="No waiting sounds when the answer is expected within this many seconds.",
    )
    realtime_thinking_duck_db: float | str | None = Field(
        default=None,
        alias="realtimeThinkingDuckDb",
        description="dB the waiting music drops under a phrase (<= 0) or 'pause'.",
    )
    realtime_thinking_phrase_gain_db: float | None = Field(
        default=None,
        alias="realtimeThinkingPhraseGainDb",
        ge=-30,
        le=6,
        description="Level of the waiting phrases against the answer, in dB.",
    )
    realtime_error_cue: str | None = Field(
        default=None,
        alias="realtimeErrorCue",
        description="Sound when a Realtime response fails: descend or none.",
    )
    realtime_status_phrases_enabled: bool | None = Field(
        default=None,
        alias="realtimeStatusPhrasesEnabled",
        description="Say a short phrase when the wait changes state.",
    )
    realtime_status_phrases: dict[str, str] | None = Field(
        default=None,
        alias="realtimeStatusPhrases",
        description="Phrase per waiting state (empty = none for that state).",
    )
    realtime_thinking_sound: str | None = Field(
        default=None,
        alias="realtimeThinkingSound",
        description="Loop after the phrase: music, tone or none.",
    )
    federation_enabled: bool | None = Field(
        default=None,
        alias="federationEnabled",
        description="Enable/disable federation mode for multi-node inference (hot toggle)",
    )
    federation_node_name: str | None = Field(
        default=None,
        alias="federationNodeName",
        description="Human-readable name for this node in the federation",
    )
    federation_accept_join_requests: bool | None = Field(
        default=None,
        alias="federationAcceptJoinRequests",
        description="Accept join requests from unknown nodes (still need manual approval)",
    )
    privacy_mode: str | None = Field(
        default=None,
        alias="privacyMode",
        pattern=r"^(functional|zero_data)$",
        description=(
            "functional: as private as possible without getting in the way — per-request "
            "metadata and temporary files that get cleaned up; "
            "zero_data: nothing about requests or who made them is kept (see core/privacy.py)"
        ),
    )
    openai_files_retention_hours: int | None = Field(
        default=None,
        alias="openaiFilesRetentionHours",
        ge=0,
        le=24 * 365,
        description="Delete batch/uploaded files this long after their batch ends (0 = keep)",
    )

    # ── Batch-vs-interactive priority (2026-10-30) ──────────────────────
    batch_priority_enabled: bool | None = Field(default=None, alias="batchPriorityEnabled")
    batch_preempt_mode: str | None = Field(
        default=None,
        alias="batchPreemptMode",
        description="'never' | 'instant' | 'conditional'",
    )
    batch_preempt_min_elapsed_s: float | None = Field(
        default=None, alias="batchPreemptMinElapsedS", ge=0
    )
    batch_preempt_grace_s: float | None = Field(default=None, alias="batchPreemptGraceS", ge=0)
    batch_free_slots_pct: float | None = Field(
        default=None, alias="batchFreeSlotsPct", ge=0.0, le=1.0
    )
    batch_resume_cooldown_slots_s: float | None = Field(
        default=None, alias="batchResumeCooldownSlotsS", ge=0
    )
    batch_resume_cooldown_eviction_s: float | None = Field(
        default=None, alias="batchResumeCooldownEvictionS", ge=0
    )
    batch_inter_job_cooldown_s: float | None = Field(
        default=None, alias="batchInterJobCooldownS", ge=0
    )
    # Priority tiers (Ajustes → Prioridades, core/request_priority.py)
    realtime_priority_enabled: bool | None = Field(
        default=None,
        alias="realtimePriorityEnabled",
        description="Voice requests take the next free slot ahead of normal ones.",
    )
    realtime_slot_reservation: str | None = Field(
        default=None,
        alias="realtimeSlotReservation",
        description="Slot kept for a voice session's next answer: off, turn or connected.",
    )
    realtime_turn_reservation_max_s: float | None = Field(
        default=None, alias="realtimeTurnReservationMaxS", gt=0, le=600
    )
    priority_interactive_max_wait_s: float | None = Field(
        default=None, alias="priorityInteractiveMaxWaitS", ge=0, le=3600
    )
    background_queue_max_wait_s: float | None = Field(
        default=None, alias="backgroundQueueMaxWaitS", ge=0, le=3600
    )

    # ── Generation services (TRELLIS.2, ComfyUI, A1111, ACE-Step, Unsloth) ───
    # Hot config: idle unload, generation grace, preferred GPU.
    # Hunyuan3D was retired: its keys are still accepted, and ignored, so an
    # old tab that sends them doesn't get a 422 from extra="forbid".
    hunyuan_idle_unload_seconds: int | None = Field(
        default=None,
        alias="hunyuanIdleUnloadSeconds",
        description="Deprecated and ignored: Hunyuan3D was removed.",
        deprecated=True,
    )
    hunyuan_generation_grace_period_s: int | None = Field(
        default=None,
        alias="hunyuanGenerationGracePeriodS",
        description="Deprecated and ignored: Hunyuan3D was removed.",
        deprecated=True,
    )
    hunyuan_preferred_gpu: int | None = Field(
        default=None,
        alias="hunyuanPreferredGpu",
        description="Deprecated and ignored: Hunyuan3D was removed.",
        deprecated=True,
    )
    comfyui_idle_unload_seconds: int | None = Field(default=None, alias="comfyuiIdleUnloadSeconds")
    comfyui_generation_grace_period_s: int | None = Field(
        default=None, alias="comfyuiGenerationGracePeriodS"
    )
    comfyui_preferred_gpu: int | None = Field(default=None, alias="comfyuiPreferredGpu")
    a1111_idle_unload_seconds: int | None = Field(default=None, alias="a1111IdleUnloadSeconds")
    a1111_generation_grace_period_s: int | None = Field(
        default=None, alias="a1111GenerationGracePeriodS"
    )
    a1111_preferred_gpu: int | None = Field(default=None, alias="a1111PreferredGpu")
    trellis2_idle_unload_seconds: int | None = Field(
        default=None, alias="trellis2IdleUnloadSeconds"
    )
    trellis2_generation_grace_period_s: int | None = Field(
        default=None, alias="trellis2GenerationGracePeriodS"
    )
    trellis2_preferred_gpu: int | None = Field(default=None, alias="trellis2PreferredGpu")
    acestep_idle_unload_seconds: int | None = Field(default=None, alias="acestepIdleUnloadSeconds")
    acestep_generation_grace_period_s: int | None = Field(
        default=None, alias="acestepGenerationGracePeriodS"
    )
    acestep_preferred_gpu: int | None = Field(default=None, alias="acestepPreferredGpu")
    unsloth_idle_unload_seconds: int | None = Field(default=None, alias="unslothIdleUnloadSeconds")
    unsloth_generation_grace_period_s: int | None = Field(
        default=None, alias="unslothGenerationGracePeriodS"
    )
    unsloth_preferred_gpu: int | None = Field(default=None, alias="unslothPreferredGpu")
    generation_gpu_util_threshold_pct: int | None = Field(
        default=None,
        alias="generationGpuUtilThresholdPct",
        description="GPU utilisation %% above which services without a dedicated generation-status endpoint are considered busy (ACE-Step, Unsloth).",
    )

    # Bloque 20 — routing + estimator + sessions
    routing_enabled: bool | None = Field(
        default=None,
        alias="routingEnabled",
        description="Kill switch for the Router-profile resolver. When false, routing_targets are ignored and profiles resolve to themselves.",
    )
    router_confidence_floor: float | None = Field(
        default=None,
        alias="routerConfidenceFloor",
        description="Minimum estimator confidence required to trust an in-flight remaining estimate when deciding to skip a busy target.",
        ge=0.0,
        le=1.0,
    )
    # Retired: nothing ever read it (the router picks a target in one pass).
    # Still accepted, and ignored, so a client or an old tab that sends it
    # doesn't get a 422 from extra="forbid".
    router_fallback_delay_ms: int | None = Field(
        default=None,
        alias="routerFallbackDelayMs",
        description="Deprecated and ignored: it never had any effect.",
        deprecated=True,
    )
    max_drain_timeout_s: int | None = Field(
        default=None,
        alias="maxDrainTimeoutS",
        description="Hard cap on the dynamic drain grace used by pressure_eviction. Protects against runaway estimator numbers.",
        ge=1,
    )
    session_pause_threshold_s: int | None = Field(
        default=None,
        alias="sessionPauseThresholdS",
        description="Idle seconds after which a Realtime session is marked as paused (workers can be reused).",
        ge=1,
    )
    session_max_idle_s: int | None = Field(
        default=None,
        alias="sessionMaxIdleS",
        description="Idle seconds after which the zombie sweeper drops a Realtime session and releases its workers.",
        ge=1,
    )


def _build_config_response(request: Request) -> dict[str, Any]:
    effective_download_dir = settings.download_dir or f"{settings.models_dir.rstrip('/')}/downloads"
    return {
        "defaultGpuIndex": settings.default_gpu_index,
        "idleTimeoutSeconds": settings.idle_timeout_seconds,
        "idleEvictionCheckIntervalSeconds": settings.idle_eviction_check_interval_seconds,
        "modelLoadWaitTimeoutSeconds": settings.model_load_wait_timeout_s,
        "pressureEvictionDrainTimeoutSeconds": settings.pressure_eviction_drain_timeout_s,
        "evictionFollowupGraceSeconds": settings.eviction_followup_grace_s,
        "evictionFollowupMaxChainSeconds": settings.eviction_followup_max_chain_s,
        "pinReloadPollIntervalSeconds": settings.pin_reload_poll_interval_s,
        "vramBufferMb": settings.vram_buffer_mb,
        "vramPressureThresholdPct": settings.vram_pressure_threshold_pct,
        "maxInflightPerModel": settings.max_inflight_per_model,
        "inferenceRequestTimeoutSeconds": settings.inference_request_timeout_seconds,
        "openaiAudioMaxPartSizeMb": settings.openai_audio_max_part_size_mb,
        "whisperStartupTimeoutSeconds": settings.whisper_startup_timeout_s,
        "logLevel": settings.log_level,
        "energyCostEurKwh": settings.energy_cost_eur_kwh,
        "modelsDir": settings.models_dir,
        "downloadDir": effective_download_dir,
        "maxTemperatureC": settings.max_temperature_c,
        "llamaCppMultiGpuReserveMb": dict(settings.llama_cpp_multi_gpu_reserve_mb or {}),
        "llamaCppReturnToInitialSeconds": settings.llama_cpp_return_to_initial_seconds,
        "gpuThrottleEnabled": settings.gpu_throttle_enabled,
        "gpuThrottlePowerReductionPct": settings.gpu_throttle_power_reduction_pct,
        "gpuThrottleCooldownS": settings.gpu_throttle_cooldown_s,
        "gpuThrottleRecoveryMarginC": settings.gpu_throttle_recovery_margin_c,
        "vllmGpuMemoryUtilization": settings.vllm_gpu_memory_utilization,
        "vllmMaxNumSeqs": settings.vllm_max_num_seqs,
        "vllmMaxNumBatchedTokens": settings.vllm_max_num_batched_tokens,
        "vllmEnablePrefixCaching": settings.vllm_enable_prefix_caching,
        "vllmEnforceEager": settings.vllm_enforce_eager,
        "vllmLimitMmPerPromptImage": settings.vllm_limit_mm_per_prompt_image,
        "sglangMemFractionStatic": settings.sglang_mem_fraction_static,
        "sglangContextLength": settings.sglang_context_length,
        "sglangDisableRadixCache": settings.sglang_disable_radix_cache,
        "llamaCppGpuLayers": settings.llama_cpp_gpu_layers,
        "llamaCppCtxSize": settings.llama_cpp_ctx_size,
        "llamaCppFlashAttn": settings.llama_cpp_flash_attn,
        "bitnetGpuLayers": settings.bitnet_gpu_layers,
        "bitnetCtxSize": settings.bitnet_ctx_size,
        "bitnetFlashAttn": settings.bitnet_flash_attn,
        "diffusersTorchDtype": settings.diffusers_torch_dtype,
        "diffusersOffloadMode": settings.diffusers_offload_mode,
        "diffusersEnableTorchCompile": settings.diffusers_enable_torch_compile,
        "diffusersEnableXformers": settings.diffusers_enable_xformers,
        "diffusersAllowTf32": settings.diffusers_allow_tf32,
        "tensorrtLlmEnabled": settings.tensorrt_llm_enabled,
        "tensorrtLlmMaxBatchSize": settings.tensorrt_llm_max_batch_size,
        "tensorrtLlmContextLength": settings.tensorrt_llm_context_length,
        "globalSchedules": [],
        "requireApiKeyOpenai": settings.require_api_key_openai,
        "requireApiKeyOllama": settings.require_api_key_ollama,
        "ollamaNumParallel": settings.ollama_num_parallel,
        "ollamaMaxContext": settings.ollama_max_context,
        "newUserGroupNames": list(settings.new_user_group_names),
        "defaultReasoningEffort": settings.default_reasoning_effort,
        "realtimeDefaultSttModel": settings.realtime_default_stt_model,
        "realtimeDefaultTtsModel": settings.realtime_default_tts_model,
        "realtimeDefaultReasoningEffort": settings.realtime_default_reasoning_effort,
        "realtimeThinkingAudio": settings.realtime_default_thinking_audio,
        "realtimeThinkingPhrases": list(settings.realtime_thinking_phrases),
        "realtimeThinkingPhraseIntervalS": settings.realtime_thinking_phrase_interval_s,
        "realtimeAnswerCue": settings.realtime_answer_cue,
        "realtimeTtsCache": settings.realtime_default_tts_cache,
        "realtimeTtsSpeed": settings.realtime_default_tts_speed,
        "realtimeThinkingSound": settings.realtime_thinking_sound,
        "realtimeErrorCue": settings.realtime_error_cue,
        "realtimeThinkingDuckDb": settings.realtime_thinking_duck_db,
        "realtimeThinkingPhraseGainDb": settings.realtime_thinking_phrase_gain_db,
        "realtimeThinkingMinWaitS": settings.realtime_thinking_min_wait_s,
        "realtimeStatusPhrasesEnabled": settings.realtime_status_phrases_enabled,
        "realtimeStatusPhrases": settings.realtime_status_phrases,
        "federationEnabled": settings.federation_enabled,
        "federationNodeName": settings.federation_node_name,
        "federationAcceptJoinRequests": settings.federation_accept_join_requests,
        "privacyMode": settings.privacy_mode,
        "privacyTempDir": _privacy_temp_status(),
        "openaiFilesRetentionHours": settings.openai_files_retention_hours,
        "batchPriorityEnabled": settings.batch_priority_enabled,
        "batchPreemptMode": settings.batch_preempt_mode,
        "batchPreemptMinElapsedS": settings.batch_preempt_min_elapsed_s,
        "batchPreemptGraceS": settings.batch_preempt_grace_s,
        "batchFreeSlotsPct": settings.batch_free_slots_pct,
        "batchResumeCooldownSlotsS": settings.batch_resume_cooldown_slots_s,
        "batchResumeCooldownEvictionS": settings.batch_resume_cooldown_eviction_s,
        "batchInterJobCooldownS": settings.batch_inter_job_cooldown_s,
        "realtimePriorityEnabled": settings.realtime_priority_enabled,
        "realtimeSlotReservation": settings.realtime_slot_reservation,
        "realtimeTurnReservationMaxS": settings.realtime_turn_reservation_max_s,
        "priorityInteractiveMaxWaitS": settings.priority_interactive_max_wait_s,
        "backgroundQueueMaxWaitS": settings.background_queue_max_wait_s,
        "comfyuiIdleUnloadSeconds": settings.comfyui_idle_unload_seconds,
        "comfyuiGenerationGracePeriodS": settings.comfyui_generation_grace_period_s,
        "comfyuiPreferredGpu": settings.comfyui_preferred_gpu,
        "a1111IdleUnloadSeconds": settings.a1111_idle_unload_seconds,
        "a1111GenerationGracePeriodS": settings.a1111_generation_grace_period_s,
        "a1111PreferredGpu": settings.a1111_preferred_gpu,
        "trellis2IdleUnloadSeconds": settings.trellis2_idle_unload_seconds,
        "trellis2GenerationGracePeriodS": settings.trellis2_generation_grace_period_s,
        "trellis2PreferredGpu": settings.trellis2_preferred_gpu,
        "acestepIdleUnloadSeconds": settings.acestep_idle_unload_seconds,
        "acestepGenerationGracePeriodS": settings.acestep_generation_grace_period_s,
        "acestepPreferredGpu": settings.acestep_preferred_gpu,
        "unslothIdleUnloadSeconds": settings.unsloth_idle_unload_seconds,
        "unslothGenerationGracePeriodS": settings.unsloth_generation_grace_period_s,
        "unslothPreferredGpu": settings.unsloth_preferred_gpu,
        "generationGpuUtilThresholdPct": settings.generation_gpu_util_threshold_pct,
        "routingEnabled": settings.routing_enabled,
        "routerConfidenceFloor": settings.router_confidence_floor,
        "maxDrainTimeoutS": settings.max_drain_timeout_s,
        "sessionPauseThresholdS": settings.session_pause_threshold_s,
        "sessionMaxIdleS": settings.session_max_idle_s,
    }


async def _load_global_schedules() -> list[dict[str, Any]]:
    async with AsyncSessionLocal() as session:
        rows = await get_global_schedule_rows(session)
    return global_schedule_rows_to_payload(rows)


class HfTokenIn(BaseModel):
    token: str = Field(min_length=1, max_length=400)


@router.put(
    "/config/hf-token",
    summary="Set the Hugging Face token in memory only",
    description=(
        "Sets this process's Hugging Face token without saving it anywhere "
        "(neither server_config nor disk): it is lost on restart. Used by the hub "
        "for cloud nodes in zero_data mode, which must not keep it in their pod "
        "configuration. The heartbeat reports only whether one is set."
    ),
)
async def set_hf_token_in_memory(
    body: HfTokenIn, _user: UserContext = Depends(require_role("system_admin"))
) -> dict[str, bool]:
    """Set ``HF_TOKEN`` for this process (settings and environment), in memory.

    Parameters:
        body: ``{"token": "hf_..."}``.

    Returns:
        ``{"hf_token": true}``.
    """
    import os

    settings.hf_token = body.token
    # Los workers que lanzamos (vLLM, diffusers…) heredan el entorno.
    os.environ["HF_TOKEN"] = body.token
    return {"hf_token": True}


@router.get(
    "/config",
    summary="Get server configuration",
    description=(
        "Return all server configuration values including GPU defaults, idle eviction, "
        "backend tuning, energy pricing, and global schedules."
    ),
)
async def get_config(
    request: Request,
    _user: UserContext = Depends(require_role("system_admin")),
) -> dict[str, Any]:
    """Return current server configuration (non-secret values)."""
    payload = _build_config_response(request)
    payload["globalSchedules"] = await _load_global_schedules()
    return payload


@router.patch(
    "/config",
    summary="Patch server configuration",
    description=(
        "Update one or more mutable server configuration values. Changes are applied "
        "to the running process and persisted to the database. "
        "modelsDir is read-only and cannot be changed at runtime."
    ),
    responses={400: {"description": "Invalid configuration value or read-only field"}},
)
async def patch_config(
    patch: ServerConfigPatch,
    request: Request,
    _user: UserContext = Depends(require_role("system_admin")),
) -> dict[str, Any]:
    """Patch mutable server configuration values for the running process."""
    payload = patch.model_dump(exclude_unset=True)

    async def _persist(key: str, value: object) -> None:
        async with AsyncSessionLocal() as _s:
            await save_override(_s, key, value)
            await _s.commit()

    if "models_dir" in payload:
        raise HTTPException(
            status_code=400,
            detail="modelsDir is managed by the container environment and cannot be changed at runtime",
        )

    if "global_schedules" in payload:
        try:
            async with AsyncSessionLocal() as session:
                await replace_global_schedules(
                    session,
                    list(payload["global_schedules"]),
                )
                await session.commit()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if "default_gpu_index" in payload:
        settings.default_gpu_index = int(payload["default_gpu_index"])
        await _persist("default_gpu_index", settings.default_gpu_index)
    if "idle_timeout_seconds" in payload:
        settings.idle_timeout_seconds = int(payload["idle_timeout_seconds"])
        await _persist("idle_timeout_seconds", settings.idle_timeout_seconds)
    if "idle_eviction_check_interval_seconds" in payload:
        settings.idle_eviction_check_interval_seconds = int(
            payload["idle_eviction_check_interval_seconds"]
        )
        await _persist(
            "idle_eviction_check_interval_seconds", settings.idle_eviction_check_interval_seconds
        )
    if "model_load_wait_timeout_seconds" in payload:
        settings.model_load_wait_timeout_s = int(payload["model_load_wait_timeout_seconds"])
        await _persist("model_load_wait_timeout_s", settings.model_load_wait_timeout_s)
    if "pressure_eviction_drain_timeout_seconds" in payload:
        settings.pressure_eviction_drain_timeout_s = int(
            payload["pressure_eviction_drain_timeout_seconds"]
        )
        await _persist(
            "pressure_eviction_drain_timeout_s", settings.pressure_eviction_drain_timeout_s
        )
    if "eviction_followup_grace_seconds" in payload:
        settings.eviction_followup_grace_s = float(payload["eviction_followup_grace_seconds"])
        await _persist("eviction_followup_grace_s", settings.eviction_followup_grace_s)
    if "eviction_followup_max_chain_seconds" in payload:
        settings.eviction_followup_max_chain_s = float(
            payload["eviction_followup_max_chain_seconds"]
        )
        await _persist("eviction_followup_max_chain_s", settings.eviction_followup_max_chain_s)
    if "pin_reload_poll_interval_seconds" in payload:
        settings.pin_reload_poll_interval_s = int(payload["pin_reload_poll_interval_seconds"])
        await _persist("pin_reload_poll_interval_s", settings.pin_reload_poll_interval_s)
    if "vram_buffer_mb" in payload:
        settings.vram_buffer_mb = int(payload["vram_buffer_mb"])
        await _persist("vram_buffer_mb", settings.vram_buffer_mb)
    if "vram_pressure_threshold_pct" in payload:
        settings.vram_pressure_threshold_pct = float(payload["vram_pressure_threshold_pct"])
        await _persist("vram_pressure_threshold_pct", settings.vram_pressure_threshold_pct)
    if "max_inflight_per_model" in payload:
        settings.max_inflight_per_model = max(0, int(payload["max_inflight_per_model"]))
        await _persist("max_inflight_per_model", settings.max_inflight_per_model)
    if "inference_request_timeout_seconds" in payload:
        settings.inference_request_timeout_seconds = max(
            30,
            int(payload["inference_request_timeout_seconds"]),
        )
        await _persist(
            "inference_request_timeout_seconds",
            settings.inference_request_timeout_seconds,
        )
    if "openai_audio_max_part_size_mb" in payload:
        settings.openai_audio_max_part_size_mb = int(payload["openai_audio_max_part_size_mb"])
        await _persist("openai_audio_max_part_size_mb", settings.openai_audio_max_part_size_mb)
    if "whisper_startup_timeout_seconds" in payload:
        settings.whisper_startup_timeout_s = int(payload["whisper_startup_timeout_seconds"])
        await _persist("whisper_startup_timeout_s", settings.whisper_startup_timeout_s)
    if "log_level" in payload:
        settings.log_level = str(payload["log_level"])
        await _persist("log_level", settings.log_level)
    if "energy_cost_eur_kwh" in payload:
        settings.energy_cost_eur_kwh = float(payload["energy_cost_eur_kwh"])
        await _persist("energy_cost_eur_kwh", settings.energy_cost_eur_kwh)
    if "vllm_gpu_memory_utilization" in payload:
        settings.vllm_gpu_memory_utilization = float(payload["vllm_gpu_memory_utilization"])
        await _persist("vllm_gpu_memory_utilization", settings.vllm_gpu_memory_utilization)
    if "vllm_max_num_seqs" in payload:
        settings.vllm_max_num_seqs = (
            int(payload["vllm_max_num_seqs"]) if payload["vllm_max_num_seqs"] is not None else None
        )
        await _persist("vllm_max_num_seqs", settings.vllm_max_num_seqs)
    if "vllm_max_num_batched_tokens" in payload:
        settings.vllm_max_num_batched_tokens = (
            int(payload["vllm_max_num_batched_tokens"])
            if payload["vllm_max_num_batched_tokens"] is not None
            else None
        )
        await _persist("vllm_max_num_batched_tokens", settings.vllm_max_num_batched_tokens)
    if "vllm_enable_prefix_caching" in payload:
        settings.vllm_enable_prefix_caching = bool(payload["vllm_enable_prefix_caching"])
        await _persist("vllm_enable_prefix_caching", settings.vllm_enable_prefix_caching)
    if "vllm_enforce_eager" in payload:
        settings.vllm_enforce_eager = bool(payload["vllm_enforce_eager"])
        await _persist("vllm_enforce_eager", settings.vllm_enforce_eager)
    if "vllm_limit_mm_per_prompt_image" in payload:
        settings.vllm_limit_mm_per_prompt_image = max(
            0, int(payload["vllm_limit_mm_per_prompt_image"])
        )
        await _persist("vllm_limit_mm_per_prompt_image", settings.vllm_limit_mm_per_prompt_image)
    if "sglang_mem_fraction_static" in payload:
        settings.sglang_mem_fraction_static = float(payload["sglang_mem_fraction_static"])
        await _persist("sglang_mem_fraction_static", settings.sglang_mem_fraction_static)
    if "sglang_context_length" in payload:
        settings.sglang_context_length = (
            int(payload["sglang_context_length"])
            if payload["sglang_context_length"] is not None
            else None
        )
        await _persist("sglang_context_length", settings.sglang_context_length)
    if "sglang_disable_radix_cache" in payload:
        settings.sglang_disable_radix_cache = bool(payload["sglang_disable_radix_cache"])
        await _persist("sglang_disable_radix_cache", settings.sglang_disable_radix_cache)
    if "llama_cpp_gpu_layers" in payload:
        settings.llama_cpp_gpu_layers = int(payload["llama_cpp_gpu_layers"])
        await _persist("llama_cpp_gpu_layers", settings.llama_cpp_gpu_layers)
    if "llama_cpp_ctx_size" in payload:
        settings.llama_cpp_ctx_size = int(payload["llama_cpp_ctx_size"])
        await _persist("llama_cpp_ctx_size", settings.llama_cpp_ctx_size)
    if "llama_cpp_flash_attn" in payload:
        settings.llama_cpp_flash_attn = bool(payload["llama_cpp_flash_attn"])
        await _persist("llama_cpp_flash_attn", settings.llama_cpp_flash_attn)
    if "bitnet_gpu_layers" in payload:
        settings.bitnet_gpu_layers = int(payload["bitnet_gpu_layers"])
        await _persist("bitnet_gpu_layers", settings.bitnet_gpu_layers)
    if "bitnet_ctx_size" in payload:
        settings.bitnet_ctx_size = int(payload["bitnet_ctx_size"])
        await _persist("bitnet_ctx_size", settings.bitnet_ctx_size)
    if "bitnet_flash_attn" in payload:
        settings.bitnet_flash_attn = bool(payload["bitnet_flash_attn"])
        await _persist("bitnet_flash_attn", settings.bitnet_flash_attn)
    if "diffusers_torch_dtype" in payload:
        settings.diffusers_torch_dtype = str(payload["diffusers_torch_dtype"])
        await _persist("diffusers_torch_dtype", settings.diffusers_torch_dtype)
    if "diffusers_offload_mode" in payload:
        settings.diffusers_offload_mode = str(payload["diffusers_offload_mode"])
        await _persist("diffusers_offload_mode", settings.diffusers_offload_mode)
    if "diffusers_enable_torch_compile" in payload:
        settings.diffusers_enable_torch_compile = bool(payload["diffusers_enable_torch_compile"])
        await _persist("diffusers_enable_torch_compile", settings.diffusers_enable_torch_compile)
    if "diffusers_enable_xformers" in payload:
        settings.diffusers_enable_xformers = bool(payload["diffusers_enable_xformers"])
        await _persist("diffusers_enable_xformers", settings.diffusers_enable_xformers)
    if "diffusers_allow_tf32" in payload:
        settings.diffusers_allow_tf32 = bool(payload["diffusers_allow_tf32"])
        await _persist("diffusers_allow_tf32", settings.diffusers_allow_tf32)
    if "tensorrt_llm_enabled" in payload:
        settings.tensorrt_llm_enabled = bool(payload["tensorrt_llm_enabled"])
        await _persist("tensorrt_llm_enabled", settings.tensorrt_llm_enabled)
    if "tensorrt_llm_max_batch_size" in payload:
        settings.tensorrt_llm_max_batch_size = (
            int(payload["tensorrt_llm_max_batch_size"])
            if payload["tensorrt_llm_max_batch_size"] is not None
            else None
        )
        await _persist("tensorrt_llm_max_batch_size", settings.tensorrt_llm_max_batch_size)
    if "tensorrt_llm_context_length" in payload:
        settings.tensorrt_llm_context_length = (
            int(payload["tensorrt_llm_context_length"])
            if payload["tensorrt_llm_context_length"] is not None
            else None
        )
        await _persist("tensorrt_llm_context_length", settings.tensorrt_llm_context_length)

    if "require_api_key_openai" in payload:
        settings.require_api_key_openai = bool(payload["require_api_key_openai"])
        await _persist("require_api_key_openai", settings.require_api_key_openai)
    if "require_api_key_ollama" in payload:
        settings.require_api_key_ollama = bool(payload["require_api_key_ollama"])
        await _persist("require_api_key_ollama", settings.require_api_key_ollama)
    for key in ("ollama_num_parallel", "ollama_max_context"):
        if payload.get(key) is not None:
            setattr(settings, key, int(payload[key]))
            await _persist(key, getattr(settings, key))
    if "new_user_group_names" in payload:
        names = list(dict.fromkeys(str(name).strip() for name in payload["new_user_group_names"]))
        names = [name for name in names if name]
        from sqlalchemy import select

        from ocabra.db.auth import Group

        async with AsyncSessionLocal() as session:
            existing = set(
                (await session.execute(select(Group.name).where(Group.name.in_(names))))
                .scalars()
                .all()
            )
        missing = [name for name in names if name not in existing]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown new-user groups: {', '.join(missing)}",
            )
        settings.new_user_group_names = names
        await _persist("new_user_group_names", names)
    if "default_reasoning_effort" in payload:
        from ocabra.api.openai._deps import (
            _REASONING_EFFORT_LEVELS,
            _REASONING_EFFORT_OFF,
        )

        value = str(payload["default_reasoning_effort"]).strip().lower()
        if value not in _REASONING_EFFORT_LEVELS and value not in _REASONING_EFFORT_OFF:
            raise HTTPException(
                status_code=400,
                detail=(
                    "defaultReasoningEffort must be one of "
                    f"{sorted(_REASONING_EFFORT_LEVELS | _REASONING_EFFORT_OFF)}"
                ),
            )
        settings.default_reasoning_effort = value
        await _persist("default_reasoning_effort", value)
    if "realtime_default_stt_model" in payload:
        settings.realtime_default_stt_model = str(payload["realtime_default_stt_model"] or "")
        await _persist("realtime_default_stt_model", settings.realtime_default_stt_model)
    if "realtime_default_tts_model" in payload:
        settings.realtime_default_tts_model = str(payload["realtime_default_tts_model"] or "")
        await _persist("realtime_default_tts_model", settings.realtime_default_tts_model)
    if "realtime_default_reasoning_effort" in payload:
        from ocabra.api.openai._deps import (
            _REASONING_EFFORT_LEVELS,
            _REASONING_EFFORT_OFF,
        )

        value = str(payload["realtime_default_reasoning_effort"] or "").strip().lower()
        if value and value not in (_REASONING_EFFORT_LEVELS | _REASONING_EFFORT_OFF):
            raise HTTPException(
                status_code=422,
                detail=(
                    "realtimeDefaultReasoningEffort must be empty or one of "
                    f"{sorted(_REASONING_EFFORT_LEVELS | _REASONING_EFFORT_OFF)}"
                ),
            )
        settings.realtime_default_reasoning_effort = value
        await _persist("realtime_default_reasoning_effort", value)
    if "realtime_default_thinking_audio" in payload:
        value = str(payload["realtime_default_thinking_audio"] or "off").strip().lower()
        if value not in ("on", "off"):
            raise HTTPException(status_code=422, detail="realtimeThinkingAudio must be on or off")
        settings.realtime_default_thinking_audio = value
        await _persist("realtime_default_thinking_audio", value)
    if "realtime_thinking_phrases" in payload:
        raw = payload["realtime_thinking_phrases"] or []
        if not isinstance(raw, list):
            raise HTTPException(status_code=422, detail="realtimeThinkingPhrases must be a list")
        phrases = [str(p).strip()[:200] for p in raw if str(p).strip()][:12]
        settings.realtime_thinking_phrases = phrases
        await _persist("realtime_thinking_phrases", phrases)
    if "realtime_thinking_phrase_interval_s" in payload:
        try:
            interval = float(payload["realtime_thinking_phrase_interval_s"])
        except (TypeError, ValueError):
            interval = -1.0
        if not 0.5 <= interval <= 120:
            raise HTTPException(
                status_code=422,
                detail="realtimeThinkingPhraseIntervalS must be between 0.5 and 120",
            )
        settings.realtime_thinking_phrase_interval_s = interval
        await _persist("realtime_thinking_phrase_interval_s", interval)
    if "realtime_default_tts_cache" in payload:
        settings.realtime_default_tts_cache = bool(payload["realtime_default_tts_cache"])
        await _persist("realtime_default_tts_cache", settings.realtime_default_tts_cache)
    if payload.get("realtime_default_tts_speed") is not None:
        speed = float(payload["realtime_default_tts_speed"])
        if not 0.25 <= speed <= 4.0:
            raise HTTPException(
                status_code=422, detail="realtimeTtsSpeed must be between 0.25 and 4.0"
            )
        settings.realtime_default_tts_speed = speed
        await _persist("realtime_default_tts_speed", speed)
    if "realtime_answer_cue" in payload:
        value = str(payload["realtime_answer_cue"] or "none").strip().lower()
        if value not in ("chime", "none"):
            raise HTTPException(status_code=422, detail="realtimeAnswerCue must be chime or none")
        settings.realtime_answer_cue = value
        await _persist("realtime_answer_cue", value)
    if "realtime_thinking_sound" in payload:
        value = str(payload["realtime_thinking_sound"] or "none").strip().lower()
        raw_sound = str(payload["realtime_thinking_sound"] or "none").strip()
        if raw_sound.lower().startswith("file:") and raw_sound[5:].strip():
            value = "file:" + raw_sound[5:].strip()
        elif value not in ("music", "tone", "adaptive", "shuffle", "none"):
            raise HTTPException(
                status_code=422,
                detail="realtimeThinkingSound must be music, tone, adaptive, shuffle, "
                "file:<track> or none",
            )
        settings.realtime_thinking_sound = value
        await _persist("realtime_thinking_sound", value)
    if payload.get("realtime_thinking_min_wait_s") is not None:
        settings.realtime_thinking_min_wait_s = float(payload["realtime_thinking_min_wait_s"])
        await _persist("realtime_thinking_min_wait_s", settings.realtime_thinking_min_wait_s)
    if payload.get("realtime_thinking_duck_db") is not None:
        raw = payload["realtime_thinking_duck_db"]
        if isinstance(raw, str) and raw.strip().lower() == "pause":
            duck: float | str = "pause"
        else:
            try:
                duck = float(raw)
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=422,
                    detail="realtimeThinkingDuckDb must be a number <= 0 or 'pause'",
                ) from exc
            if not -60 <= duck <= 0:
                raise HTTPException(
                    status_code=422, detail="realtimeThinkingDuckDb must be between -60 and 0"
                )
        settings.realtime_thinking_duck_db = duck
        await _persist("realtime_thinking_duck_db", duck)
    if payload.get("realtime_thinking_phrase_gain_db") is not None:
        settings.realtime_thinking_phrase_gain_db = float(
            payload["realtime_thinking_phrase_gain_db"]
        )
        await _persist(
            "realtime_thinking_phrase_gain_db", settings.realtime_thinking_phrase_gain_db
        )
    if "realtime_error_cue" in payload:
        value = str(payload["realtime_error_cue"] or "none").strip().lower()
        if value not in ("descend", "none"):
            raise HTTPException(status_code=422, detail="realtimeErrorCue must be descend or none")
        settings.realtime_error_cue = value
        await _persist("realtime_error_cue", value)
    if payload.get("realtime_status_phrases_enabled") is not None:
        settings.realtime_status_phrases_enabled = bool(payload["realtime_status_phrases_enabled"])
        await _persist("realtime_status_phrases_enabled", settings.realtime_status_phrases_enabled)
    if payload.get("realtime_status_phrases") is not None:
        from ocabra.core.realtime_thinking_sounds import STAGES

        allowed = (*STAGES, "error")
        raw = payload["realtime_status_phrases"]
        if not isinstance(raw, dict) or any(k not in allowed for k in raw):
            raise HTTPException(
                status_code=422,
                detail="realtimeStatusPhrases keys must be in: " + ", ".join(allowed),
            )
        phrases = {k: str(v or "").strip() for k, v in raw.items()}
        settings.realtime_status_phrases = phrases
        await _persist("realtime_status_phrases", phrases)

    if "federation_node_name" in payload:
        settings.federation_node_name = str(payload["federation_node_name"] or "")
        await _persist("federation_node_name", settings.federation_node_name)

    if "federation_accept_join_requests" in payload:
        settings.federation_accept_join_requests = bool(payload["federation_accept_join_requests"])
        await _persist("federation_accept_join_requests", settings.federation_accept_join_requests)

    if payload.get("privacy_mode"):
        settings.privacy_mode = str(payload["privacy_mode"])
        await _persist("privacy_mode", settings.privacy_mode)
        from ocabra.core.privacy import apply_temp_dir

        apply_temp_dir()  # temporary files to RAM (zero data) or back
        from ocabra.stats import recent_memory

        recent_memory.clear()  # the last 10 of zero data never outlive it

    if payload.get("openai_files_retention_hours") is not None:
        settings.openai_files_retention_hours = int(payload["openai_files_retention_hours"])
        await _persist("openai_files_retention_hours", settings.openai_files_retention_hours)

    if "federation_enabled" in payload:
        new_val = bool(payload["federation_enabled"])
        old_val = settings.federation_enabled
        settings.federation_enabled = new_val
        await _persist("federation_enabled", new_val)

        if new_val and not old_val:
            # Start federation manager on the fly
            fm = getattr(request.app.state, "federation_manager", None)
            if fm is None:
                from ocabra.core.federation import FederationManager
                from ocabra.database import AsyncSessionLocal as _ASL

                fm = FederationManager(settings, _ASL)
                fm.gpu_manager = getattr(request.app.state, "gpu_manager", None)
                await fm.start()
                request.app.state.federation_manager = fm
        elif not new_val and old_val:
            # Stop federation manager
            fm = getattr(request.app.state, "federation_manager", None)
            if fm is not None:
                await fm.stop()
                request.app.state.federation_manager = None

    if "batch_preempt_mode" in payload:
        mode = str(payload["batch_preempt_mode"])
        if mode not in ("never", "instant", "conditional"):
            raise HTTPException(
                status_code=400,
                detail="batchPreemptMode must be one of: never, instant, conditional",
            )
        settings.batch_preempt_mode = mode
        await _persist("batch_preempt_mode", mode)
    if payload.get("realtime_slot_reservation") is not None:
        from ocabra.core.request_priority import RESERVATION_MODES

        mode = str(payload["realtime_slot_reservation"]).strip().lower()
        if mode not in RESERVATION_MODES:
            raise HTTPException(
                status_code=400,
                detail="realtimeSlotReservation must be one of: " + ", ".join(RESERVATION_MODES),
            )
        settings.realtime_slot_reservation = mode
        await _persist("realtime_slot_reservation", mode)
    for field_name, caster in (
        ("realtime_priority_enabled", bool),
        ("realtime_turn_reservation_max_s", float),
        ("priority_interactive_max_wait_s", float),
        ("background_queue_max_wait_s", float),
        ("batch_priority_enabled", bool),
        ("batch_preempt_min_elapsed_s", float),
        ("batch_preempt_grace_s", float),
        ("batch_free_slots_pct", float),
        ("batch_resume_cooldown_slots_s", float),
        ("batch_resume_cooldown_eviction_s", float),
        ("batch_inter_job_cooldown_s", float),
    ):
        if field_name in payload:
            value = caster(payload[field_name])
            setattr(settings, field_name, value)
            await _persist(field_name, value)

    if "download_dir" in payload:
        settings.download_dir = str(payload["download_dir"])
        await _persist("download_dir", settings.download_dir)
    if "llama_cpp_multi_gpu_reserve_mb" in payload:
        raw = payload["llama_cpp_multi_gpu_reserve_mb"] or {}
        try:
            reserve = {str(int(g)): int(mb) for g, mb in raw.items() if int(mb) > 0}
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail="llamaCppMultiGpuReserveMb must map GPU indices to MB",
            ) from exc
        settings.llama_cpp_multi_gpu_reserve_mb = reserve
        await _persist("llama_cpp_multi_gpu_reserve_mb", reserve)
    if "llama_cpp_return_to_initial_seconds" in payload:
        settings.llama_cpp_return_to_initial_seconds = int(
            payload["llama_cpp_return_to_initial_seconds"]
        )
        await _persist(
            "llama_cpp_return_to_initial_seconds", settings.llama_cpp_return_to_initial_seconds
        )
    if "max_temperature_c" in payload:
        settings.max_temperature_c = int(payload["max_temperature_c"])
        await _persist("max_temperature_c", settings.max_temperature_c)
        if hasattr(request.app.state, "gpu_manager"):
            request.app.state.gpu_manager.max_temperature_c = settings.max_temperature_c
    for field_name, caster in (
        ("gpu_throttle_enabled", bool),
        ("gpu_throttle_power_reduction_pct", int),
        ("gpu_throttle_cooldown_s", int),
        ("gpu_throttle_recovery_margin_c", int),
    ):
        if field_name in payload:
            value = caster(payload[field_name])
            setattr(settings, field_name, value)
            await _persist(field_name, value)
            if hasattr(request.app.state, "gpu_manager"):
                setattr(request.app.state.gpu_manager, field_name, value)

    # ── Generation services: persist setting + propagate to live ServiceState ──
    # service_id (in ServiceManager) → settings prefix
    _SERVICE_PREFIXES = (
        ("comfyui", "comfyui"),
        ("a1111", "a1111"),
        ("trellis2", "trellis2"),
        ("acestep", "acestep"),
        ("unsloth", "unsloth"),
    )
    sm = getattr(request.app.state, "service_manager", None)
    for service_id, prefix in _SERVICE_PREFIXES:
        live: dict[str, int] = {}
        for _short, suffix, kw in (
            ("idle", "idle_unload_seconds", "idle_unload_after_seconds"),
            ("grace", "generation_grace_period_s", "generation_grace_period_s"),
            ("gpu", "preferred_gpu", "preferred_gpu"),
        ):
            key = f"{prefix}_{suffix}"
            if key in payload:
                value = int(payload[key])
                setattr(settings, key, value)
                await _persist(key, value)
                live[kw] = value
        if live and sm is not None:
            try:
                await sm.update_runtime_config(service_id, **live)
            except KeyError:
                # Service not registered (shouldn't happen) — settings still persisted.
                logger.warning("service_runtime_config_missing", service_id=service_id)

    if "generation_gpu_util_threshold_pct" in payload:
        settings.generation_gpu_util_threshold_pct = int(
            payload["generation_gpu_util_threshold_pct"]
        )
        await _persist(
            "generation_gpu_util_threshold_pct",
            settings.generation_gpu_util_threshold_pct,
        )

    # Bloque 20 — routing/estimator/sessions runtime knobs. All are hot-reloadable
    # (read at request time by resolver/manager) so no restart is needed.
    if "routing_enabled" in payload:
        settings.routing_enabled = bool(payload["routing_enabled"])
        await _persist("routing_enabled", settings.routing_enabled)
    if "router_confidence_floor" in payload:
        settings.router_confidence_floor = float(payload["router_confidence_floor"])
        await _persist("router_confidence_floor", settings.router_confidence_floor)
    if "max_drain_timeout_s" in payload:
        settings.max_drain_timeout_s = int(payload["max_drain_timeout_s"])
        await _persist("max_drain_timeout_s", settings.max_drain_timeout_s)
    if "session_pause_threshold_s" in payload:
        settings.session_pause_threshold_s = int(payload["session_pause_threshold_s"])
        await _persist("session_pause_threshold_s", settings.session_pause_threshold_s)
    if "session_max_idle_s" in payload:
        settings.session_max_idle_s = int(payload["session_max_idle_s"])
        await _persist("session_max_idle_s", settings.session_max_idle_s)

    response = _build_config_response(request)
    response["globalSchedules"] = await _load_global_schedules()
    return response


def _privacy_temp_status() -> dict:
    from ocabra.core.privacy import temp_dir_status

    return temp_dir_status()


# ── Values saved from the panel (server_config) ─────────────────────────────
# Once saved they win over .env at every start, silently: a value changed in
# .env afterwards does nothing. These two routes show them next to what .env
# (or the code) would give, and drop one so .env/the default applies again.

# Reset here would leave something outside the settings object stale (the
# Ollama daemon's env file, the federation manager): change those on their page.
_NOT_RESETTABLE = {
    "ollama_num_parallel",
    "ollama_max_context",
    "ollama_enabled",
    "federation_enabled",
}
_GPU_MANAGER_ATTRS = {
    "max_temperature_c",
    "gpu_throttle_enabled",
    "gpu_throttle_power_reduction_pct",
    "gpu_throttle_cooldown_s",
    "gpu_throttle_recovery_margin_c",
}
_SERVICE_SUFFIX_KW = {
    "idle_unload_seconds": "idle_unload_after_seconds",
    "generation_grace_period_s": "generation_grace_period_s",
    "preferred_gpu": "preferred_gpu",
}


def _fallback_value(key: str) -> tuple[Any, str]:
    """What applies without the saved value: ``.env`` (the process environment)
    or the code default. Returns ``(value, "env" | "default")``."""
    import os

    from ocabra.config import Settings

    fresh = getattr(Settings(), key)
    source = "env" if os.environ.get(key.upper(), "") != "" else "default"
    return fresh, source


@router.get(
    "/config/overrides",
    summary="Settings saved from the panel",
    description=(
        "Every value saved from the panel (table server_config). Those win over "
        ".env at each start; each row shows what .env or the code default would "
        "give instead, and where in the panel it is edited."
    ),
)
async def list_config_overrides(
    _user: UserContext = Depends(require_role("system_admin")),
) -> list[dict[str, Any]]:
    """List panel-saved settings with their fallback.

    Returns:
        ``[{key, location, value, fallback, fallbackSource, resettable}]``;
        ``fallbackSource`` is ``env`` (set in .env) or ``default``. Internal
        state kept in the same table (node id, federation rules…) is left out.
    """
    import json

    from ocabra.config_catalog import PANEL_LOCATIONS
    from ocabra.db.server_config import load_overrides

    async with AsyncSessionLocal() as session:
        saved = await load_overrides(session)
    out: list[dict[str, Any]] = []
    for key in sorted(saved):
        if key not in PANEL_LOCATIONS:
            continue
        try:
            value = json.loads(saved[key])
        except ValueError:
            value = saved[key]
        fallback, source = _fallback_value(key)
        out.append(
            {
                "key": key,
                "location": PANEL_LOCATIONS[key],
                "value": value,
                "fallback": fallback,
                "fallbackSource": source,
                "resettable": key not in _NOT_RESETTABLE,
            }
        )
    return out


@router.delete(
    "/config/overrides/{key}",
    summary="Forget a setting saved from the panel",
    description=(
        "Delete one panel-saved value so .env (or the code default) applies "
        "again, now and after restarts."
    ),
    responses={
        404: {"description": "Not a panel setting, or nothing saved for it"},
        409: {"description": "Has to be changed on its own page"},
    },
)
async def reset_config_override(
    key: str,
    request: Request,
    _user: UserContext = Depends(require_role("system_admin")),
) -> dict[str, Any]:
    """Drop the saved value of ``key`` and apply its fallback to the running process.

    Parameters:
        key: setting name (``config.py`` field, e.g. ``idle_timeout_seconds``).

    Returns:
        ``{key, value, source}`` — the value now in effect and where it came
        from (``env`` or ``default``).
    """
    import sqlalchemy as sa

    from ocabra.config_catalog import PANEL_LOCATIONS
    from ocabra.db.server_config import ServerConfigOverride

    if key not in PANEL_LOCATIONS:
        raise HTTPException(status_code=404, detail=f"{key} is not a panel setting")
    if key in _NOT_RESETTABLE:
        raise HTTPException(
            status_code=409,
            detail=f"{key}: change it in {PANEL_LOCATIONS[key]}",
        )
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            sa.delete(ServerConfigOverride).where(ServerConfigOverride.key == key)
        )
        await session.commit()
    if not result.rowcount:
        raise HTTPException(status_code=404, detail=f"nothing saved for {key}")

    value, source = _fallback_value(key)
    setattr(settings, key, value)
    gm = getattr(request.app.state, "gpu_manager", None)
    if key in _GPU_MANAGER_ATTRS and gm is not None:
        setattr(gm, key, value)
    sm = getattr(request.app.state, "service_manager", None)
    for suffix, kw in _SERVICE_SUFFIX_KW.items():
        if key.endswith(f"_{suffix}") and sm is not None:
            service_id = key[: -len(suffix) - 1]
            try:
                await sm.update_runtime_config(service_id, **{kw: int(value)})
            except (KeyError, TypeError, ValueError):
                pass
    logger.info("config_override_reset", key=key, source=source)
    return {"key": key, "value": value, "source": source}
