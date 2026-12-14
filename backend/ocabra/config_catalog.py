"""Where each setting is meant to be changed.

oCabra reads ~380 variables, and almost none of them should be in a ``.env``:

- ``ENV_REQUIRED``: secrets and host facts every install needs. ``setup.sh``
  writes them.
- ``ENV_INSTALL``: optional facts of one installation (proxy, port, tokens,
  published images). Commented out in ``.env.example``.
- ``PANEL_LOCATIONS``: settings the panel edits (``PATCH /ocabra/config`` and
  friends). They are saved in the ``server_config`` table and, once saved,
  **win over ``.env``** at every start. In ``.env`` they are only the value
  used until someone saves one from the panel.
- Everything else: internal tuning with a sensible default in ``config.py``.
  Documented in ``docs/CONFIG.md`` (generated from
  ``docs/config-reference.env`` by ``backend/scripts/gen_config_docs.py``).

``backend/tests/test_config_catalog.py`` keeps ``PANEL_LOCATIONS`` in step
with what the config API really persists.
"""

from __future__ import annotations

ENV_REQUIRED: tuple[str, ...] = (
    "JWT_SECRET",
    "OCABRA_SECRETS_KEY",
    "REDIS_PASSWORD",
    "POSTGRES_PASSWORD",
    "GATEWAY_SERVICE_TOKEN",
    "POSTGRES_USER",
    "POSTGRES_DB",
    "DATABASE_URL",
    "AI_MODELS_ROOT",
    "OCABRA_UID",
    "OCABRA_GID",
    "OCABRA_ADMIN_USER",
    "OCABRA_ADMIN_PASS",
)

ENV_INSTALL: tuple[str, ...] = (
    "HF_TOKEN",
    "OCABRA_HTTP_PORT",
    "PUBLIC_URL",
    "USE_HTTPS",
    "AUTH_COOKIE_DOMAIN",
    "CADDY_TRUSTED_PROXIES",
    "OLLAMA_BIND",
    "SERVICES_PORTAL_PORT",
    "ACESTEP_ROOT",
    "OCABRA_API_IMAGE",
    "OCABRA_FRONTEND_IMAGE",
    "OCABRA_HW_MONITOR_IMAGE",
    "BACKEND_OCI_TOKEN",
    "THERMAL_CAP_ENABLED",
    "COMPOSE_FILE",
    "COMPOSE_PROFILES",
    # OIDC (Keycloak…), optional: docs/API.md «Login con OIDC»
    "OIDC_ENABLED",
    "OIDC_ISSUER",
    "OIDC_CLIENT_ID",
    "OIDC_CLIENT_SECRET",
    "OIDC_REDIRECT_URI",
    "OIDC_BUTTON_LABEL",
    "OIDC_AUTO_CREATE",
    "OIDC_LINK_BY",
    "OIDC_GROUPS_CLAIM",
    "OIDC_REQUIRED_GROUPS",
    "OIDC_DENIED_GROUPS",
    "OIDC_SYNC_ROLE",
    "OIDC_ROLES_CLAIM",
    "OIDC_ADMIN_ROLES",
    "OIDC_MODEL_MANAGER_ROLES",
    "OIDC_EXCHANGE_AUDIENCE",
    "OIDC_EXCHANGE_ALLOWED_CLIENTS",
)

_GENERAL = "Ajustes → General"
_GPUS = "Ajustes → GPUs"
_STORAGE = "Ajustes → Almacenamiento"
_GENERATION = "Ajustes → Generación"
_ROUTING = "Ajustes → Routing"
_PRIORITY = "Ajustes → Prioridades"
_BACKENDS = "Backends (tarjeta del backend)"
_FEDERATION = "Federación"
_API_ONLY = "PATCH /ocabra/config (sin control en el panel)"

PANEL_LOCATIONS: dict[str, str] = {
    # General
    "idle_timeout_seconds": _GENERAL,
    "default_reasoning_effort": _GENERAL,
    "energy_cost_eur_kwh": _GENERAL,
    "log_level": _GENERAL,
    "realtime_default_stt_model": _GENERAL,
    "realtime_default_tts_model": _GENERAL,
    "realtime_default_reasoning_effort": _GENERAL,
    "realtime_default_thinking_audio": _GENERAL,
    "realtime_thinking_phrases": _GENERAL,
    "realtime_thinking_phrase_interval_s": _GENERAL,
    "realtime_answer_cue": _GENERAL,
    "realtime_default_tts_cache": _GENERAL,
    "realtime_default_tts_speed": _GENERAL,
    "realtime_thinking_sound": _GENERAL,
    "realtime_error_cue": _GENERAL,
    "realtime_thinking_min_wait_s": _GENERAL,
    "realtime_thinking_duck_db": _GENERAL,
    "realtime_thinking_phrase_gain_db": _GENERAL,
    "realtime_status_phrases_enabled": _GENERAL,
    "realtime_status_phrases": _GENERAL,
    "require_api_key_openai": _GENERAL,
    "require_api_key_ollama": _GENERAL,
    "new_user_group_names": _GENERAL,
    "privacy_mode": _GENERAL,
    "openai_files_retention_hours": _GENERAL,
    "self_update_policy": _GENERAL,
    "self_update_idle_minutes": _GENERAL,
    # GPUs, VRAM and model lifecycle
    "default_gpu_index": _GPUS,
    "idle_eviction_check_interval_seconds": _GPUS,
    "max_inflight_per_model": _GPUS,
    "max_temperature_c": _GPUS,
    "vram_buffer_mb": _GPUS,
    "vram_pressure_threshold_pct": _GPUS,
    "eviction_followup_grace_s": _GPUS,
    "eviction_followup_max_chain_s": _GPUS,
    "model_load_wait_timeout_s": _GPUS,
    "pin_reload_poll_interval_s": _GPUS,
    "pressure_eviction_drain_timeout_s": _GPUS,
    "gpu_throttle_enabled": _GPUS,
    "gpu_throttle_power_reduction_pct": _GPUS,
    "gpu_throttle_cooldown_s": _GPUS,
    "gpu_throttle_recovery_margin_c": _GPUS,
    "llama_cpp_multi_gpu_reserve_mb": _GPUS,
    "llama_cpp_return_to_initial_seconds": _GPUS,
    # Storage
    "download_dir": _STORAGE,
    # Generation services
    "generation_gpu_util_threshold_pct": _GENERATION,
    **{
        f"{service}_{suffix}": _GENERATION
        for service in ("comfyui", "a1111", "trellis2", "acestep", "unsloth")
        for suffix in ("idle_unload_seconds", "generation_grace_period_s", "preferred_gpu")
    },
    # Routing, sessions and Batches
    "routing_enabled": _ROUTING,
    "router_confidence_floor": _ROUTING,
    "max_drain_timeout_s": _ROUTING,
    # Priorities: who goes first (voice, normal, batches/background)
    "realtime_priority_enabled": _PRIORITY,
    "realtime_slot_reservation": _PRIORITY,
    "realtime_turn_reservation_max_s": _PRIORITY,
    "priority_interactive_max_wait_s": _PRIORITY,
    "background_queue_max_wait_s": _PRIORITY,
    "session_pause_threshold_s": _PRIORITY,
    "session_max_idle_s": _PRIORITY,
    "batch_priority_enabled": _PRIORITY,
    "batch_preempt_mode": _PRIORITY,
    "batch_preempt_min_elapsed_s": _PRIORITY,
    "batch_preempt_grace_s": _PRIORITY,
    "batch_free_slots_pct": _PRIORITY,
    "batch_resume_cooldown_slots_s": _PRIORITY,
    "batch_resume_cooldown_eviction_s": _PRIORITY,
    "batch_inter_job_cooldown_s": _PRIORITY,
    # Backend defaults (Backends page cards)
    "vllm_gpu_memory_utilization": _BACKENDS,
    "vllm_max_num_seqs": _BACKENDS,
    "vllm_max_num_batched_tokens": _BACKENDS,
    "vllm_enable_prefix_caching": _BACKENDS,
    "vllm_enforce_eager": _BACKENDS,
    "sglang_mem_fraction_static": _BACKENDS,
    "sglang_context_length": _BACKENDS,
    "sglang_disable_radix_cache": _BACKENDS,
    "llama_cpp_gpu_layers": _BACKENDS,
    "llama_cpp_ctx_size": _BACKENDS,
    "llama_cpp_flash_attn": _BACKENDS,
    "bitnet_gpu_layers": _BACKENDS,
    "bitnet_ctx_size": _BACKENDS,
    "bitnet_flash_attn": _BACKENDS,
    "diffusers_torch_dtype": _BACKENDS,
    "diffusers_offload_mode": _BACKENDS,
    "diffusers_enable_torch_compile": _BACKENDS,
    "diffusers_enable_xformers": _BACKENDS,
    "diffusers_allow_tf32": _BACKENDS,
    "tensorrt_llm_enabled": _BACKENDS,
    "tensorrt_llm_max_batch_size": _BACKENDS,
    "tensorrt_llm_context_length": _BACKENDS,
    "whisper_startup_timeout_s": _BACKENDS,
    "openai_audio_max_part_size_mb": _BACKENDS,
    "ollama_num_parallel": _BACKENDS,
    "ollama_max_context": _BACKENDS,
    "ollama_enabled": _BACKENDS,
    # Federation
    "federation_enabled": _FEDERATION,
    "federation_node_name": _FEDERATION,
    "federation_accept_join_requests": _FEDERATION,
    # Accepted by the API, no control in the panel yet
    "inference_request_timeout_seconds": _API_ONLY,
    "vllm_limit_mm_per_prompt_image": _API_ONLY,
}


def where(field: str) -> str:
    """Where a setting (``config.py`` field name or env key) is changed."""
    key = field.lower()
    upper = field.upper()
    if key in PANEL_LOCATIONS:
        return PANEL_LOCATIONS[key]
    if upper in ENV_REQUIRED:
        return ".env (lo escribe setup.sh)"
    if upper in ENV_INSTALL:
        return ".env (de la instalación)"
    return ".env (avanzado; casi nunca hace falta)"
