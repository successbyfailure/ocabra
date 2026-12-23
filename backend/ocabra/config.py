import secrets
from typing import Literal

from pydantic import AnyHttpUrl, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Single source of truth for the backend version (also in frontend/package.json).
APP_VERSION = "0.218.3"

# Upper bounds for the per-part multipart upload caps. Starlette spools each
# part to a temp file past 1 MB, so the cap is about disk and time, not RAM.
# 2048 MB of audio is ~18 h of 16 kHz mono WAV, or ~3 h of 48 kHz stereo: far
# beyond one transcription request (long jobs go through /v1/batches). 512 MB
# of image is more than an uncompressed 16-bit RGBA 8K frame (~265 MB), and
# 20x OpenAI's 25 MB limit. A value above them is a typo (an extra zero, KB
# for MB), not a real need.
OPENAI_AUDIO_MAX_PART_SIZE_MB_LIMIT = 2048
OPENAI_IMAGE_MAX_PART_SIZE_MB_LIMIT = 512


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        env_ignore_empty=True,
        extra="ignore",
    )

    # App
    # The version lives here only (plus frontend/package.json). It used to be
    # overridable with APP_VERSION in .env, and old .env files kept serving a
    # stale number (a node on 0.82 code reported 0.74.0). Any APP_VERSION in
    # the environment is now ignored — see _app_version_is_the_code_s.
    app_version: str = APP_VERSION
    log_level: str = "INFO"

    # Database
    database_url: str = "postgresql+asyncpg://ocabra:ocabra@postgres:5432/ocabra"

    # Redis
    redis_url: str = "redis://redis:6379/0"

    # Models storage
    models_dir: str = "/data/models"
    download_dir: str = ""  # default: {models_dir}/downloads
    # Preflight free-space threshold (GB). Before each download job starts,
    # the worker checks ``shutil.disk_usage(models_dir).free``. If it falls
    # below this, the job fails fast with a clear error instead of partially
    # writing files until the disk fills mid-stream — the cascade that took
    # the pool to 100% during the 2026-05-09 update-all incident.
    download_min_free_gb: int = 30
    download_workers: int = Field(default=1, ge=1, le=2)
    # Finished download/update job records (completed/failed/cancelled) are
    # never useful once their result has been seen — they just accumulate in
    # Redis forever otherwise (111 stale entries found on 2026-11-02, some
    # days old). completed jobs are swept soon after finishing; failed/
    # cancelled ones are kept longer since their error message is the only
    # record of what went wrong.
    download_job_retention_completed_s: int = 3600
    download_job_retention_failed_s: int = 86400
    download_job_cleanup_poll_interval_s: int = 900
    # Bloque 15 — Modular backends install root (one subdir per backend).
    backends_dir: str = "/data/backends"
    # Prebuilt backends (see core/oci_registry.py): one public repository, one
    # tag per backend. Empty disables OCI installs (source only).
    backend_oci_repository: str = "ghcr.io/successbyfailure/ocabra-backends"
    # Self-update (core/self_update.py): releases are ocabra-api /
    # ocabra-frontend images tagged X.Y.Z under this repository prefix.
    self_update_image_repo: str = "ghcr.io/successbyfailure"
    # off | notify (show it, apply on request) | auto (apply once idle).
    self_update_policy: str = "notify"
    self_update_idle_minutes: int = 10
    self_update_check_interval_s: int = 3600
    # True on the fat image (all backends pre-installed): unknown backends
    # without metadata.json are reported as "built-in" so they stay usable.
    # Set to False on the slim image so the same backends show as
    # "not_installed" and the UI surfaces the install button.
    backends_fat_image: bool = True
    max_temperature_c: int = 88
    # Thermal throttle: when a GPU hits max_temperature_c, cut its power limit
    # by gpu_throttle_power_reduction_pct for at least gpu_throttle_cooldown_s,
    # then restore once it has cooled gpu_throttle_recovery_margin_c below the
    # threshold (not just once the cooldown timer expires — avoids an
    # immediate re-trigger if it's still hot). Off by default: this changes
    # live GPU behaviour, so it's opt-in. The reduction is never persisted to
    # gpu_power_settings — it's a transient runtime override of whatever cap
    # is currently configured, restored automatically on recovery.
    gpu_throttle_enabled: bool = False
    gpu_throttle_power_reduction_pct: int = 20
    gpu_throttle_cooldown_s: int = 300
    gpu_throttle_recovery_margin_c: int = 5
    hf_cache_dir: str = "/data/hf_cache"
    hf_token: str = ""
    ollama_base_url: str = "http://ollama:11434"
    # False on hosts without an Ollama daemon (the ocabra-node image): skips the
    # inventory/spill loops and startup discovery, which otherwise warn every
    # 15 s. Pulling Ollama tags still works (straight from the registry).
    # Imagen ocabra-node: sin contenedor de Ollama, se baja y arranca uno
    # propio la primera vez que un modelo de Ollama lo necesita
    # (backends/ollama_daemon.py). La versión la fija el hub al lanzar el pod.
    ollama_node_autostart: bool = False
    ollama_node_version: str = ""
    ollama_enabled: bool = True
    # Backends installed in the background at the first start of a fresh
    # install (none installed yet); "[]" turns it off.
    initial_backends: list[str] = ["llamacpp_mks"]
    # One shared Ollama daemon (the per-GPU pools were retired 2026-11-12).
    # Its global parallelism and context live in ``ollama_env_file``, which the
    # ``ollama`` compose service reads; changing them from the UI rewrites the
    # file and recreates that container. These are the values oCabra plans
    # with (KV = num_ctx × parallel) and the cap it puts on client num_ctx.
    ollama_num_parallel: int = 2
    ollama_max_context: int = 65536
    # Path of that env file as seen from this container (compose dir mount).
    ollama_env_file: str = "/opt/ocabra/data/ollama/ollama.env"
    ollama_keep_alive: str = "30m"
    ollama_inventory_sync_interval_seconds: int = 15
    # Spill-reload monitor: when a WARM/PIN Ollama model has partially spilled to
    # CPU (size_vram < size) and enough GPU VRAM has since freed up to hold it
    # fully, stop + reload it so Ollama re-places it 100% on GPU. Only acts on
    # resident-policy (warm/pinned) models that are not currently serving a
    # request, with a per-model cooldown to avoid reload storms.
    ollama_reload_spilled: bool = True
    ollama_reload_spilled_margin_mb: int = 512
    ollama_reload_spilled_cooldown_seconds: int = 300

    # ── Bloque 20 — Router profiles, duration estimator, session registry ──

    # Feature flag: kill switch for the routing subsystem. When False, router
    # profiles behave as if they had no routing_targets (fall back to the
    # profile's own base_model_id — same as before Bloque 20).
    routing_enabled: bool = True

    # Duration estimator (see ocabra.core.duration_estimator).
    #
    # ``router_confidence_floor`` is the point below which the estimator's
    # answer is treated as "don't know" by the router / grace-drain — consumers
    # fall back to conservative defaults (p95, family_default, etc.). 0.3
    # corresponds roughly to sigmoid(sample_count=15), i.e. "seen ~15 similar
    # requests recently". Higher = pickier, lower = trust noisy data.
    router_confidence_floor: float = 0.3

    # ``router_fallback_delay_ms`` was removed (2026-11-18): the router picks
    # its target in a single pass and never retries targets, so there was no
    # "between attempts" for the delay to apply to and nothing read it. A value
    # still stored in server_config is skipped at startup (no such field).

    # Hard cap on any single drain wait (pressure_eviction). Even if the
    # estimator says "80 minutes remaining", we never wait more than this.
    # 2026-10-29: tried raising 900->1800 after observing real sessions up
    # to ~19min (1136s) — gemma4:26b (22GB) + qwen3.8:27b (18.7GB) together
    # exceed GPU1's 24GB, so one has to wait for the other whenever both
    # have real concurrent traffic. Walked back the same day: during the
    # wait the client's HTTP connection gets zero bytes — no SSE event,
    # nothing — so most client-side timeouts (commonly 60s-5min) fire long
    # before a 1800s server wait ever pays off, and a client that *does*
    # wait that long gets a worse experience than a fast, clear 409 with
    # Retry-After it could act on. Settled below the original 900 (not back
    # up at 1800) so genuinely-contended admission fails faster, while still
    # giving more margin than the bare original for the common case.
    max_drain_timeout_s: int = 600

    # Verbose per-sample VRAM/utilization logging during a model load (see
    # ModelManager._monitor_load_vram_progress). The stalled-load warning
    # itself is always on; this flag only controls the noisy per-sample
    # trace used to confirm/refute the host-memory-pressure mlock() theory
    # from 2026-10-27. Default True while that theory is unconfirmed — flip
    # to False once it's resolved, this is debug-only and safe to disable.
    debug_log_load_vram_samples: bool = True

    # Circuit breaker for a worker whose process has died but oCabra has no
    # way to detect or kill it directly (notably Ollama: it manages its own
    # llama-server subprocess and oCabra never even learns its PID). Without
    # this, every request keeps queueing behind a worker that just failed the
    # same way seconds ago, each paying the full upstream timeout before
    # failing too. After this many consecutive failures that look like a
    # dead runner (5xx whose body matches a known "backend process died"
    # marker), fail fast with 503 instead of hitting the network again.
    worker_circuit_breaker_threshold: int = 3
    # After the cooldown, allow one probe request through (half-open) to see
    # if the worker recovered — e.g. Ollama auto-restarted the runner.
    worker_circuit_breaker_cooldown_s: int = 30

    # How often the estimator refreshes its per-model calibration from
    # request_stats. Longer = less DB load, more staleness. 30 min is
    # comfortable for a few thousand requests/hour.
    estimator_refresh_interval_s: int = 1800

    # In-memory TTL for a single (model_id, work_size_bucket) estimate — keeps
    # /estimate hot without going back to the calibration cache on every hit.
    estimator_cache_ttl_s: int = 30

    # Sanity clamp: no matter what the model says, an estimate returned to a
    # consumer is capped at this many seconds. Protects against runaway
    # regression coefficients on cold-start data.
    estimator_max_estimate_s: int = 7200

    # SessionRegistry — Realtime session tracking.
    #
    # ``session_pause_threshold_s`` is the silence after which we consider a
    # Realtime session paused enough that its workers can be shared by
    # concurrent requests (but never evicted). 2 minutes = mid-turn user
    # thinking is fine; longer = user genuinely paused.
    session_pause_threshold_s: int = 120

    # After this much silence a session is considered abandoned and workers
    # are released automatically. 15 minutes covers "user closed laptop
    # without disconnecting" without punishing genuine long pauses.
    session_max_idle_s: int = 900

    # Redis TTL for session heartbeats so a fresh api container can rehydrate
    # active sessions from the last minutes if it restarts mid-flight.
    session_heartbeat_ttl_s: int = 300
    # Grace window (seconds) during which the Ollama inventory sync will NOT
    # demote a freshly LOADED model to UNLOADED just because it hasn't yet
    # appeared in ``/api/ps``. Ollama's runner readiness latency (accepting
    # a load POST vs the model actually being resident enough to be listed)
    # is several seconds for a large cold start; without this grace the
    # 15s inventory loop steamrolls the model right after ``_load_model``
    # marks it LOADED, and clients see ``Model 'ollama/…' is not available
    # (status: unloaded)`` mid-flight (regression: 2026-08-30).
    ollama_inventory_loaded_grace_s: int = 60
    # When set, the local scanner reads Ollama's manifest/blob store
    # (typically mounted at /data/ollama_models when ./data/ollama_models
    # maps to the host's Ollama models dir) and surfaces each pulled model
    # as an additional ``llama_cpp``-runnable ``LocalModel`` entry pointing
    # at the underlying GGUF blob. Empty disables the scan.
    ollama_shared_models_dir: str = ""

    # GPU scheduling
    default_gpu_index: int = 1
    worker_port_range_start: int = 18000
    worker_port_range_end: int = 19000
    # Persistent directory for backend worker logs (one file per worker). Lives
    # on the data volume so logs survive a container recreate; backends fall
    # back to /tmp with a warning when this path can't be created/written.
    worker_log_dir: str = "/data/logs/workers"
    # Raised from 0.85 → 0.90: gives ~1.2 GB extra headroom for KV cache on
    # a 24 GB card without risking OOM, and matches vLLM 0.28+ recommended
    # defaults for AWQ INT4 weights.
    vllm_gpu_memory_utilization: float = 0.90
    # Helps keep torch/vLLM GPU index mapping aligned with NVML/pynvml.
    cuda_device_order: str = "PCI_BUS_ID"
    # Runtime-stability knobs for vLLM on mixed consumer GPUs.
    # True, as the hub runs and as docker-compose.yml defaulted it (INF-10:
    # the code said False and compose said true, so only installs without
    # compose ran with CUDA graphs). False compiles them: ~10 s more of cold start
    # and 20-40 % less per-token latency on Ampere, at the cost of VRAM; set it
    # globally in Ajustes or per profile (load_overrides enforce_eager).
    vllm_enforce_eager: bool = True
    # FlashInfer's sampler is optional. Keep it disabled by default because
    # its runtime CUDA JIT is more fragile than vLLM's native sampler in the
    # modular, wheel-based CUDA environment.
    vllm_use_flashinfer_sampler: bool = False
    # Persist AOT graphs and startup plans across API container recreation.
    vllm_cache_root: str = "/data/backends/vllm/cache"
    # Leave unset by default; vLLM will auto-pick a backend supported by runtime.
    vllm_attention_backend: str | None = None
    # Reuse KV cache for repeated prompt prefixes and shared system prompts.
    vllm_enable_prefix_caching: bool = True
    # Concurrency limits. Leave unset to use vLLM defaults.
    vllm_max_num_seqs: int | None = 16
    vllm_max_num_batched_tokens: int | None = 8192
    vllm_tensor_parallel_size: int | None = None
    vllm_pipeline_parallel_size: int | None = None
    vllm_max_model_len: int | None = None
    vllm_model_impl: str | None = None
    vllm_runner: str | None = None
    vllm_hf_overrides: str | None = None
    vllm_chat_template: str | None = None
    vllm_chat_template_content_format: str | None = None
    vllm_generation_config: str | None = None
    vllm_override_generation_config: str | None = None
    vllm_tool_call_parser: str | None = None
    vllm_tool_parser_plugin: str | None = None
    vllm_reasoning_parser: str | None = None
    vllm_language_model_only: bool | None = None
    # Global default for --limit-mm-per-prompt. vLLM 0.29 refuses images
    # unless this is set (default is 0 for every modality), so provide a
    # sensible fallback for multimodal profiles. Individual profiles can
    # still override with load_overrides.vllm.limit_mm_per_prompt.
    vllm_limit_mm_per_prompt_image: int = 4
    vllm_enable_chunked_prefill: bool | None = None
    # Quantized KV cache can increase effective context capacity on Ampere/Ada/Hopper.
    # Leave unset to keep the runtime default.
    vllm_kv_cache_dtype: str | None = None
    # Needed for some custom-tokenizer/custom-model repos on Hugging Face.
    vllm_trust_remote_code: bool = False
    vllm_disable_log_requests: bool = True

    # llama.cpp / llama-server
    llama_cpp_server_bin: str = "/usr/local/bin/llama-server"
    llama_cpp_gpu_layers: int = 0
    llama_cpp_ctx_size: int = 4096
    llama_cpp_threads: int | None = None
    llama_cpp_batch_size: int = 512
    # 512, not 128 (2026-12-22, backends#25): on the 3060, qwen3:8b in VRAM
    # read a 30k prompt at 1322 t/s against 1153 for 46 MB more, and up to 512
    # llama-fit-params projects the compute buffer right, so plans stay exact.
    llama_cpp_ubatch_size: int = 512
    llama_cpp_flash_attn: bool = False
    # Off by default (2026-11-10). With every layer on the GPU, locking the
    # mmap'd file only pins a host copy of weights the GPU already holds:
    # flint:40b would pin ~22 GB of RAM on a 94 GB host that already swaps. It
    # never worked here anyway: the container's RLIMIT_MEMLOCK is 8 MB, so every
    # load logged "failed to mlock" and carried on unlocked.
    llama_cpp_mlock: bool = False
    llama_cpp_embeddings: bool = False
    # 2026-10-29: raised 30->60 — under host CPU/memory contention (several
    # heavy workers competing, observed swap usage up to ~41GB that session)
    # a cold load occasionally needed slightly more than 30s to become
    # healthy; a retry right after typically succeeded within the same
    # window, suggesting borderline timing rather than a genuinely stuck load.
    llama_cpp_startup_timeout_s: int = 60
    # Concurrency: with cont_batching, a llama.cpp worker serves parallel_slots
    # requests at once. How the context is divided depends on the build: stock
    # llama.cpp splits it, so each slot gets ctx_size/parallel_slots, while the
    # Makespace fork launched with ``kv_unified`` keeps ONE shared pool that a
    # single request can use whole (``kv_unified_per_slot`` caps it). The
    # capabilities payload publishes which one applies — see
    # BackendCapabilities.kv_cache_shared / context_per_request — because every
    # consumer used to guess, and the guess written for stock llama.cpp shows a
    # context the server does not serve.
    # Default 1 (full context, no extra VRAM); raise per-model
    # (extra_config.llama_cpp.parallel_slots) where there's headroom.
    llama_cpp_parallel_slots: int = 1
    # Use the VRAM a llama.cpp worker was measured to hold (core/observed_vram)
    # to raise the next admission of the same configuration. Each raise stops
    # at what the target GPU can offer when empty: without that cap (0.63.0) a
    # model that fills a card (qwen3-coder:30b, 24,024 of 24,576 MiB) became
    # unloadable on its second load. Set to false to only record readings.
    llama_cpp_observed_vram_apply: bool = True
    # Allow changing a loaded llama.cpp worker's context in place (fork only,
    # POST /props {"context"}), keeping its weights: ~0.15 s against a reload of
    # tens of seconds. Off until it has run in production for a while.
    llama_cpp_live_context_enabled: bool = False
    # How long resize_context waits for the worker's requests to finish.
    llama_cpp_live_context_drain_timeout_s: float = 30.0
    # Una imagen a un modelo cuyo proyector de visión no cabe sin recortar el
    # contexto espera hasta esto a que acaben las demás peticiones del modelo
    # (sin bloquear otras cargas) antes de rendirse con vision_no_room.
    vision_room_busy_wait_s: float = 120.0
    # Before evicting an idle llama.cpp fork worker to free VRAM, shrink its
    # context (halving it, measuring what each step frees on that GPU) and keep
    # it loaded when that is enough. Needs llama_cpp_live_context_enabled.
    llama_cpp_shrink_before_evict: bool = True
    # An automatic multi-GPU split (preset placement.auto) adapts at load
    # time when one card cannot free its share but the others have room
    # (core/split_rebalance.py). Splits set by hand are never changed.
    llama_cpp_auto_split_rebalance: bool = True
    # Never shrink a context below this many tokens (KV pool).
    llama_cpp_shrink_min_context: int = 32768
    # Grow shrunk workers back once they are idle and their GPUs have room.
    llama_cpp_regrow_when_idle: bool = True
    # Two-GPU presets with a context probe start at the context that leaves this
    # many MB free on each listed GPU (whisper on the 3060: 2 concurrent
    # transcriptions without diarization peaked at 2,682 MiB, 2026-11-11), and
    # grow to the probed maximum only when a request needs it. Per preset:
    # runtime_policy.reserve_mb_by_preset.
    # 2026-11-16: 2700 → 3300. Whisper already holds 2,838 MiB on the 3060 and
    # the VRAM watchdog evicts above 96 % of the card (~490 MiB of headroom),
    # so nemotron-3.5-lightning launched at its reserve-trimmed context still
    # hit 96.9 % and was evicted and reloaded every minute or two.
    # 2026-11-30: default {} — that reserve is the hub's whisper on its 3060
    # (now in the hub's .env); on any other two-GPU box it left 3.3 GB of GPU 0
    # unused by every multi-GPU preset for a model that is not there.
    llama_cpp_multi_gpu_reserve_mb: dict[str, int] = {}
    # After growing above that starting context, go back to it once the worker
    # has been idle this long, so the reserve is free again.
    llama_cpp_return_to_initial_seconds: int = 120
    # Seconds without a diarized request before a whisper worker drops its
    # on-demand diarizer and returns that VRAM (~2.6 GB) to the card. 0 = keep.
    whisper_diarizer_idle_unload_s: float = 300.0
    # What whisper grows by beyond its estimate, measured 2026-11-11 on
    # whisper-large-v3-turbo: diarizing (6,108 MiB peak with 4 at once against
    # 2,682 with 2 plain) and each concurrent transcription past the second.
    whisper_diarization_extra_mb: int = 3400
    whisper_extra_per_request_mb: int = 350
    llama_cpp_cont_batching: bool = True
    llama_cpp_adaptive_admission_enabled: bool = Field(
        default=True,
        description=(
            "Keep the configured llama.cpp slots physical, but reduce effective "
            "concurrency while medium or large prompt prefills are active."
        ),
    )
    llama_cpp_medium_prefill_tokens: int = Field(default=32768, ge=1)
    llama_cpp_medium_prefill_max_concurrency: int = Field(default=3, ge=1)
    llama_cpp_large_prefill_tokens: int = Field(default=65536, ge=1)
    llama_cpp_large_prefill_max_concurrency: int = Field(default=2, ge=1)
    # Admission control: max concurrent in-flight requests per model. When a model
    # is already serving this many requests, further requests get 429 instead of
    # piling onto one worker (flood protection so one client can't starve others).
    # 0 = unlimited. On this hardware a single model rarely needs >32 concurrent,
    # so 32 only rejects genuine floods (runaway loops) while leaving real bursts
    # (a couple of agentic users, batched embeddings) untouched.
    max_inflight_per_model: int = 32
    # The flat cap above ignores how many requests a worker can actually run
    # at once. A single-slot llama.cpp/Ollama worker can still accept requests
    # up to the flat 32 — each extra one just adds to a serial queue with no
    # rejection, so a burst against a 1-slot model promises everyone several
    # minutes of silent waiting instead of a prompt 429. Scale the effective
    # cap by the model's real concurrency (``_runtime.parallelism``, same
    # value /stats/recent uses for queue position): effective = min(flat cap,
    # slots * this). 1 slot -> 4 in flight before 429; an 8-slot vLLM worker
    # still gets up to the full 32.
    max_queued_per_slot: int = 4
    # Piper has no runtime-preset ladder (no context/KV-cache tradeoff like
    # llama.cpp/vLLM), so it never gets a ``_runtime.parallelism`` value —
    # effective_inflight_cap() would otherwise fall back to the generic
    # 1-slot assumption (cap=4) meant for KV-cache generative models. Piper
    # requests are cheap (sub-250ms TTFB, CPU-only ONNX inference via
    # asyncio.to_thread) and genuinely run several in parallel, so give it
    # its own declared slot count instead: cap = min(max_inflight_per_model,
    # piper_parallelism * max_queued_per_slot) = min(32, 4*4) = 16 by
    # default — the 5th+ concurrent request queues behind Piper's own
    # thread pool rather than getting an immediate 429 (2026-10-30).
    piper_parallelism: int = 4
    # How many output tokens to assume a request will need, for sizing
    # runtime-preset selection (estimate_request_token_budget), when the
    # client doesn't set max_tokens/max_completion_tokens/num_predict.
    # Purely a capacity-planning estimate — it does NOT cap actual
    # generation (that stays request.max_tokens or unbounded); it only
    # decides how big a context window to reserve/escalate to. Too low and
    # an unbounded response risks running out of the picked preset's
    # context mid-generation; too high and every uncapped request pushes
    # toward a larger (more expensive to load) preset than it may need.
    runtime_preset_default_output_reservation_tokens: int = 4096
    # SGLang
    sglang_python_bin: str = "/opt/sglang-venv/bin/python"
    sglang_server_module: str = "sglang.launch_server"
    sglang_tensor_parallel_size: int | None = None
    sglang_context_length: int | None = None
    sglang_mem_fraction_static: float = 0.9
    sglang_trust_remote_code: bool = False
    sglang_disable_radix_cache: bool = False
    sglang_startup_timeout_s: int = 120
    # Chatterbox TTS
    chatterbox_python_bin: str = "/opt/chatterbox-venv/bin/python"
    # Piper TTS (CPU-only VITS, fast-lane voice assistant path)
    piper_python_bin: str = "/opt/piper-venv/bin/python"
    # Voxtral TTS (vllm-omni)
    voxtral_python_bin: str = "/opt/voxtral-venv/bin/python"
    voxtral_startup_timeout_s: int = 300
    # VibeASR (microsoft/VibeVoice-ASR-BitNet) — STT via the native
    # asr_stream_server wrapped by workers/vibeasr_worker.py. CPU-first.
    vibeasr_python_bin: str = "/opt/vibeasr-venv/bin/python"
    vibeasr_stream_server_bin: str = "/usr/local/bin/asr_stream_server"
    vibeasr_threads: int = 8
    vibeasr_startup_timeout_s: int = 300

    # whisper.cpp — native CPU STT via whisper-server, used as a fallback
    # target in recomendado-stt (occupancy balancing via RouterResolver, not
    # new scheduling code). No venv: whisper-server is a standalone binary.
    whispercpp_server_bin: str = "/usr/local/bin/whisper-server"
    whispercpp_threads: int = 8
    whispercpp_startup_timeout_s: int = 120
    # diarize=true against a whisper_cpp model launches workers/diarization_worker.py
    # (a pyannote-only sidecar — see whispercpp_backend.py docstring). Reuses the
    # "whisper" backend's own venv (pyannote.audio already lives there), so that
    # backend must be installed for whisper_cpp diarization to work.
    whispercpp_diarization_startup_timeout_s: int = 180
    # TensorRT-LLM
    tensorrt_llm_enabled: bool = False
    tensorrt_llm_launch_mode: str = "binary"
    tensorrt_llm_python_bin: str = "/usr/bin/python3"
    tensorrt_llm_serve_bin: str = "/usr/local/bin/trtllm-serve"
    tensorrt_llm_serve_module: str = "tensorrt_llm.commands.serve"
    tensorrt_llm_docker_bin: str = "/usr/bin/docker"
    tensorrt_llm_docker_image: str = "nvcr.io/nvidia/tensorrt-llm/release:latest"
    tensorrt_llm_host_helper_image: str = "ocabra-api:slim"
    tensorrt_llm_docker_models_mount_host: str = ""
    tensorrt_llm_docker_models_mount_container: str = "/data/models"
    tensorrt_llm_docker_hf_cache_mount_host: str | None = None
    tensorrt_llm_docker_hf_cache_mount_container: str = "/data/hf_cache"
    tensorrt_llm_engines_dir: str | None = None
    tensorrt_llm_backend: str = "trt"
    tensorrt_llm_tokenizer_path: str | None = None
    tensorrt_llm_max_batch_size: int | None = None
    tensorrt_llm_context_length: int | None = None
    tensorrt_llm_trust_remote_code: bool = False
    tensorrt_llm_startup_timeout_s: int = 120
    # BitNet / bitnet.cpp (llama-server compatible)
    bitnet_server_bin: str = "/usr/local/bin/bitnet-server"
    # PrismML llama.cpp fork server for Bonsai 27B (Q1_0_g128 kernels). The
    # backend prefers the modular install path (prismml/bonsai-server) and only
    # falls back to this when set. GPU-first (CUDA/Metal).
    bitnet_prismml_server_bin: str = "/usr/local/bin/bonsai-server"
    bitnet_gpu_layers: int = 0
    bitnet_ctx_size: int = 4096
    bitnet_threads: int | None = None
    bitnet_batch_size: int = 512
    bitnet_ubatch_size: int = 128
    bitnet_parallel: int = 1
    bitnet_flash_attn: bool = False
    bitnet_mlock: bool = True
    # KV cache quantization (e.g. "q8_0", "q4_0"); None → f16. Quantising the KV
    # cache roughly halves (q8_0) or quarters (q4_0) KV VRAM, extending the
    # usable context — forces flash-attention on. Applies to the PrismML/Bonsai
    # and Microsoft builds alike (both are llama.cpp servers).
    bitnet_cache_type_k: str | None = None
    bitnet_cache_type_v: str | None = None
    bitnet_startup_timeout_s: int = 30
    # Diffusers worker tuning.
    # bfloat16 is the right default for modern image models: FLUX.2, SD3.5
    # and Z-Image are all trained in bf16, and fp16 underflows the T5 text
    # encoder (silent NaN that aborts generation). "auto" resolves to fp16
    # on CUDA in the worker, so spell out bf16 explicitly.
    diffusers_torch_dtype: str = "bfloat16"
    diffusers_enable_torch_compile: bool = False
    diffusers_enable_xformers: bool = False
    # "sequential" offloads at the layer level: peak VRAM stays ~2-3 GB so
    # even contested GPUs fit FLUX.2/SD3.5. The cost is ~30-50% slower
    # generation. "model" is faster but keeps each component fully on GPU
    # during its forward (T5-XXL alone is 9.5 GB and OOMs the 3060 when
    # any other process is on the card).
    diffusers_offload_mode: str = "sequential"
    diffusers_allow_tf32: bool = True
    vram_buffer_mb: int = 512
    # Umbral de VRAM LIBRE (%) por debajo del cual GPUScheduler.find_gpu_for_model
    # marca una GPU "bajo presión" y la deja fuera del primer pase de selección.
    # NO dispara evicción: solo altera el orden en que se prueban las GPUs — pero
    # si la GPU preferida cae fuera de ese primer grupo, su preferred_gpu ni
    # llega a evaluarse. Al ser porcentual penaliza a la tarjeta pequeña: un PIN
    # de ~3 GB pesa 27% en una 12 GB y solo 13% en una 24 GB, así que con 80-90
    # una GPU pequeña con un PIN dentro NUNCA cuenta como sana y su preferred_gpu
    # se ignora siempre (incidente real 2026-11-06: embeddings con preferred_gpu=0
    # cargando en la otra tarjeta — el 90 anterior exigía usar ≤707 MB de una 3060
    # que ya tenía 3.2 GB de whisper PIN). 20 deja el filtro activo solo ante
    # saturación real (~75% de uso).
    vram_pressure_threshold_pct: float = 20.0
    # hw-monitor (separate service, ``hw-monitor/hw_monitor.py``) only
    # persists one gpu_stats row every PERSIST_INTERVAL_POLLS * POLL_INTERVAL_S
    # seconds (defaults 30 * 2 = 60s) — it polls NVML more often but doesn't
    # write every poll. The aggregator's "covered hours" query caps each
    # inter-sample gap at this value so a monitor outage doesn't inflate
    # coverage; keep it a bit above the real persist interval (not equal to
    # it) so normal jitter between consecutive samples isn't itself treated
    # as a gap — 2026-10-26: this was hardcoded to 30s while the real
    # interval was 60s, silently halving every coverage/activity/kWh figure.
    gpu_stats_expected_interval_s: int = 90

    # Stats retention (stats/retention.py). No stats table had retention and
    # they only grow (gpu_stats ~708k rows, server_stats ~304k, request_stats
    # ~161k since 2026-03-12 when this was added). The periodic prune is OFF by
    # default on purpose: enabling it on first boot would silently delete
    # months of history before the operator has seen the knob. Turn it on from
    # Settings once the horizons below look right. Per-table max age in days
    # (0 = keep forever); request_stats is kept far longer than the
    # high-frequency gpu/server samples. Pruning is batched, async and
    # non-blocking; it never touches data the migration added, only old rows.
    stats_retention_enabled: bool = False
    stats_retention_request_stats_days: int = 365
    stats_retention_gpu_stats_days: int = 90
    stats_retention_server_stats_days: int = 90
    # How often the prune runs (seconds) and how many rows each batched DELETE
    # removes before committing and yielding.
    stats_retention_interval_s: int = 86400
    stats_retention_batch_size: int = 10000
    # 11.1: Proactive VRAM eviction threshold (fraction 0.0-1.0).
    # When used VRAM exceeds this fraction, the VRAM watchdog evicts LRU
    # models. Default 0.96 — vLLM is configured per-model with
    # ``gpu_memory_utilization`` (typ. 0.85-0.94), and a single model legitly
    # using ~93-94% of VRAM must NOT trigger an auto-eviction of itself.
    # 0.96 only activates the watchdog when memory is genuinely overcommitted
    # (e.g. multiple workers stacked).
    vram_eviction_threshold: float = Field(
        default=0.96,
        ge=0.0,
        le=1.0,
        description="Fraction of total VRAM above which LRU models are proactively evicted.",
    )

    # OpenAI audio uploads
    # Maximum allowed size per multipart part (in MB) for /v1/audio/transcriptions.
    openai_audio_max_part_size_mb: int = Field(
        default=256,
        ge=1,
        le=OPENAI_AUDIO_MAX_PART_SIZE_MB_LIMIT,
        description="Max size in MB of each multipart part uploaded to /v1/audio/transcriptions.",
    )
    # Whisper worker startup deadline (seconds). Diarization cold starts may need extra time.
    whisper_startup_timeout_s: int = 300

    # Realtime API defaults (STT/TTS models for /v1/realtime sessions)
    realtime_default_stt_model: str = ""
    realtime_default_tts_model: str = ""
    # Caché de audio TTS (core/tts_cache.py): frases que se repiten. En modo
    # normal, memoria y disco con caducidad por último uso; en zero_data, solo
    # memoria (el disco se vacía).
    tts_cache_dir: str = "/data/tts_cache"
    tts_cache_ttl_hours: float = Field(
        default=168.0,
        gt=0,
        description="Hours an unused cached synthesis stays valid (memory and disk).",
    )
    tts_cache_memory_mb: int = Field(default=64, ge=1)
    tts_cache_disk_mb: int = Field(default=1024, ge=1)
    realtime_default_tts_cache: bool = Field(
        default=False,
        description="Realtime sessions cache the audio of their short sentences "
        "(realtime_tts_cache_max_words) and reuse it. Per session: tts_cache.",
    )
    realtime_tts_cache_max_words: int = Field(default=6, ge=1)
    realtime_default_tts_speed: float = Field(
        default=1.0,
        ge=0.25,
        le=4.0,
        description="Realtime voice speed when neither the session (speed) nor "
        "the TTS profile (request_defaults.speed) sets one; 1.0 = normal.",
    )
    realtime_default_reasoning_effort: str = Field(
        default="low",
        description="reasoning_effort of every Realtime session unless the client "
        "sets one (session.update / response.create). In voice, thinking is "
        "waiting: low by default. Empty = the model's own default.",
    )
    realtime_default_thinking_audio: str = Field(
        default="off",
        description="Realtime sound while the LLM thinks before its first words: "
        "'on' plays realtime_thinking_phrase once and then "
        "realtime_thinking_sound in a loop until the answer starts; 'off' "
        "does not. Per session/response: thinking_audio.",
    )
    realtime_thinking_phrases: list[str] = Field(
        default_factory=lambda: ["Déjame pensar…", "Sigo pensando…", "Ya casi lo tengo…"],
        description="Phrases said in order, in the session's voice, while it "
        "thinks: the first when thinking starts, each next one "
        "realtime_thinking_phrase_interval_s after the previous ends; once "
        "used up, none more. Empty = no phrases. Per session/response: "
        "thinking_phrases.",
    )
    realtime_thinking_phrase_interval_s: float = Field(
        default=8.0,
        ge=0.5,
        description="Seconds between the end of one thinking phrase and the next. "
        "Per session/response: thinking_phrase_interval_s.",
    )
    realtime_thinking_sound: str = Field(
        default="music",
        description="Background between the thinking phrases: music (soft "
        "elevator music), tone (a soft chime every 2.5 s), adaptive (the same "
        "music in layers that change with the state of the request: "
        "transcribing, queued, loading, reading the prompt, thinking, using a "
        "tool; it also starts as soon as the person stops speaking) or none. "
        "Per session/response: thinking_sound.",
    )
    realtime_thinking_min_wait_s: float = Field(
        default=5.0,
        ge=0,
        le=120,
        description="No waiting sounds (music or phrases) when the answer is "
        "expected to start within this many seconds (duration estimator); they "
        "still start if the wait turns out longer or the model is loading or "
        "queued. 0 = always play. Per session/response: thinking_min_wait_s.",
    )
    realtime_music_dir: str = Field(
        default="/data/realtime/music",
        description="Waiting music library (thinking_sound file:<name> / shuffle), "
        "managed from the panel; stored converted (mono WAV, 24 kHz).",
    )
    realtime_thinking_duck_db: float | Literal["pause"] = Field(
        default=-14.0,
        description="dB the waiting music drops under a waiting phrase (<= 0; 0 = "
        "it does not drop) or 'pause' (it stops while the phrase plays). Per "
        "session/response: thinking_duck_db.",
    )
    realtime_thinking_phrase_gain_db: float = Field(
        default=-6.0,
        ge=-30,
        le=6,
        description="Level of the waiting and status phrases against the answer's "
        "voice, in dB. Per session/response: thinking_phrase_gain_db.",
    )
    realtime_error_cue: str = Field(
        default="descend",
        description="Sound when a response fails (two descending notes) instead "
        "of silence: descend or none. Per session/response: error_cue.",
    )
    realtime_status_phrases_enabled: bool = Field(
        default=False,
        description="Say a short phrase when the wait changes state (loading, "
        "queued, using a tool, error). Per session/response: status_phrases "
        "(false, true, or an object of texts per state).",
    )
    realtime_status_phrases: dict[str, str] = Field(
        default_factory=lambda: {
            "stt_loading": "Un momento, que me estoy despertando.",
            "queued": "Hay cola; enseguida estoy contigo.",
            "loading": "Dame un momento, estoy cargando.",
            "tool": "Voy a mirarlo.",
            "error": "Lo siento, algo ha fallado.",
        },
        description="Phrase per waiting state (stt_loading, queued, loading, "
        "prefill, reasoning, tool, error); an empty text skips that state.",
    )
    realtime_answer_cue: str = Field(
        default="chime",
        description="Short sound right before the answer when thinking sound was "
        "played, to tell the waiting sounds from the answer: chime or none. "
        "Per session/response: answer_cue.",
    )
    realtime_thinking_max_s: int = Field(
        default=120,
        ge=1,
        description="Most seconds of thinking sound per response.",
    )
    realtime_default_reasoning_budget: int = Field(
        default=300,
        ge=0,
        description="Default reasoning_budget (oCabra extension, llama.cpp-native "
        "models only) applied to every Realtime session unless a client "
        "overrides it via session.update. 0 disables the default (no cap) — "
        "a client can still set an explicit value per session. An uncapped "
        "thinking model is the single biggest latency lever in voice mode: "
        "200 tokens cut a qwen3.8:27b turn from several minutes to ~29s in "
        "the 2026-10-29 test that led to this default.",
    )

    # 11.4: Busy timeout for individual requests
    inference_request_timeout_seconds: int = Field(
        default=1500,
        ge=30,
        description=(
            "Max seconds to wait for an inference upstream before cancelling "
            "the connection and returning HTTP 504. 25 min covers long chat "
            "completions on 26B/27B Ollama models with ctx>=128k that stream "
            "slowly; empírico sobre gemma4:26b-ctx160k."
        ),
    )
    # Potencia máxima de la CPU (W) para escalar la barra de consumo del
    # dashboard. Si no se fija, se usa el límite de RAPL si el kernel lo
    # publica (en AMD no suele) o el TDP del modelo si es conocido.
    cpu_power_max_w: float | None = Field(default=None, gt=0)
    busy_timeout_seconds: int = Field(
        default=300,
        ge=30,
        description=(
            "Watchdog threshold for a busy request. The effective value is never "
            "shorter than inference_request_timeout_seconds plus a safety margin."
        ),
    )
    busy_timeout_action: str = Field(
        default="mark_error",
        description="Action on busy timeout: 'mark_error' or 'restart_worker'.",
    )

    # 11.2: Worker health monitoring and auto-restart
    worker_health_check_interval_seconds: int = Field(default=10, ge=1)
    auto_restart_workers: bool = Field(default=True)
    max_worker_restarts: int = Field(
        default=3, ge=0, description="Consecutive restarts before giving up."
    )
    worker_restart_backoff_seconds: float = Field(default=5.0, ge=1.0)

    # Model lifecycle
    idle_timeout_seconds: int = 300
    idle_eviction_check_interval_seconds: int = 15
    # Placement is decided from whatever is free at load time, so a model whose
    # preferred GPU was momentarily full lands elsewhere and stays there —
    # nothing used to bring it back. Seen 2026-11-06: whisper (preferred_gpu=0,
    # PIN) ran 17 minutes on GPU 1 while GPU 0 sat empty. This moves it back,
    # but only when the move costs nothing: the model is idle, no other load is
    # in flight, and the preferred GPU already has room WITHOUT evicting
    # anything. A move is an unload plus a cold start, so the bar is high on
    # purpose — the point is to recover from an unlucky placement, not to chase
    # the optimum. Set to False to disable entirely.
    preferred_gpu_replacement_enabled: bool = True
    # How long a model must have been settled before it may be moved, and how
    # long to wait after moving it before considering it again. Together they
    # stop a model from ping-ponging when the two GPUs keep swapping who is
    # free.
    preferred_gpu_replacement_min_residency_s: int = 180
    preferred_gpu_replacement_cooldown_s: int = 900
    # How long (seconds) ensure_loaded waits for a model that is currently loading.
    # Covers: eviction of a busy model (drain) + actual model startup time.
    # Large models (vLLM 70B, Whisper large-v3 + diarization) can take 10+ minutes.
    model_load_wait_timeout_s: int = 720
    # How often (seconds) a PIN model's auto-reload watcher (_watch_and_reload)
    # polls for free GPU room after being pressure-evicted. 2026-10-31: raised
    # from 30 — a competing load's VRAM only shows up (NVML + the internal
    # lock) once it finishes, so a short poll interval made the watcher more
    # likely to catch a neighbour mid-load, look "free", and race it (now
    # harmless since allow_pressure_eviction=False makes that attempt a
    # no-op, but still a wasted attempt worth avoiding).
    pin_reload_poll_interval_s: int = 120
    # Segundos que espera la autocarga de los PIN tras arrancar el api. Al
    # reiniciar con carga, la primera peticion y la autocarga peleaban por la
    # VRAM (las dos cargando a la vez, una desalojando a la otra). Con el
    # retraso la peticion carga lo que necesita y los PIN entran despues, solo
    # si siguen descargados y no hay otra carga en marcha. 0 = cargar al
    # arrancar, como antes.
    pin_autoload_delay_s: int = 60
    # Tope de espera adicional a que terminen las cargas en curso antes de
    # autocargar los PIN; pasado, se cargan igualmente.
    pin_autoload_max_wait_s: int = 300
    # Tope para el POST /tokenize con el que el planificador consigue un
    # conteo exacto antes de rechazar un prompt por tamano. Corto a
    # proposito: si el worker no contesta ya, se prefiere intentar la
    # peticion antes que rechazarla por una estimacion.
    tokenize_timeout_s: float = 5.0
    # Max seconds to wait for in-flight requests to drain before pressure-evicting a model.
    pressure_eviction_drain_timeout_s: int = 60
    # Before evicting a model another one is waiting for, keep it this long
    # after its last request ends in case its client sends the next one
    # (agents chain them 0.1-0.6 s apart). 0 disables it.
    # /rerank and /score on vLLM: cut each query+document pair to the model's
    # context instead of a 400 for one long document (truncate_prompt_tokens).
    rerank_auto_truncate: bool = True
    # A model that just loaded is not evicted until the requests that waited
    # for it reach it, or this many seconds pass (a load queued behind used to
    # evict it in that gap: «All connection attempts failed», 2026-12-11).
    eviction_fresh_load_grace_s: float = 15.0
    eviction_followup_grace_s: float = 4.0
    # ...but only for this long since the eviction started: a client that
    # never stops would otherwise keep the GPU from the waiting model.
    eviction_followup_max_chain_s: float = 60.0

    # Interactive generation services
    comfyui_base_url: str = "http://comfyui:8188"
    a1111_base_url: str = "http://a1111:7860"
    trellis2_base_url: str = "http://trellis2:8080"
    comfyui_ui_url: str = ""
    a1111_ui_url: str = ""
    trellis2_ui_url: str = ""
    comfyui_preferred_gpu: int = 1
    a1111_preferred_gpu: int = 1
    trellis2_preferred_gpu: int = 1
    comfyui_idle_unload_seconds: int = 600
    a1111_idle_unload_seconds: int = 600
    trellis2_idle_unload_seconds: int = 300
    comfyui_docker_container: str = "ocabra-comfyui-1"
    a1111_docker_container: str = "ocabra-a1111-1"
    trellis2_docker_container: str = "ocabra-trellis2-1"
    # Seconds to wait for an active generation to finish before forcing eviction.
    # 0 = evict immediately, -1 = wait indefinitely (not recommended for pressure eviction).
    comfyui_generation_grace_period_s: int = 120
    a1111_generation_grace_period_s: int = 120
    trellis2_generation_grace_period_s: int = 120

    # ACE-Step music generation — backend (subprocess) mode
    acestep_project_dir: str = "/opt/ace-step"
    acestep_startup_timeout_s: int = 300
    acestep_generation_timeout_s: int = 600
    acestep_poll_interval_s: float = 1.0
    # ACE-Step — service/dashboard mode (standalone Gradio or API instance)
    # In Gradio mode (default): base_url = http://acestep:7860, health_path = /
    # In API mode: base_url = http://acestep:8001, health_path = /health
    acestep_base_url: str = "http://acestep:7860"
    acestep_ui_url: str = ""
    acestep_preferred_gpu: int = 1
    acestep_idle_unload_seconds: int = 1800  # 0 = disabled; default 30 min
    acestep_docker_container: str = "ocabra-acestep-1"
    acestep_generation_grace_period_s: int = 180
    # GPU utilization threshold (%) used to infer active generation for services that
    # have no dedicated generation-status endpoint (ACE-Step).
    generation_gpu_util_threshold_pct: int = 50
    # Optional: if set, AceStepBackend will proxy to this external ACE-Step REST API
    # instead of spawning a local subprocess (use when running ACE-Step as a Docker service
    # with ACESTEP_MODE=api). Example: http://acestep:8001
    acestep_external_api_url: str = ""

    # Unsloth Studio — training/fine-tuning UI + chat + GGUF export
    # No-code WebUI servida por la imagen oficial `unsloth/unsloth`. Se trata
    # como un servicio más (mismo patrón que ACE-Step / ComfyUI): gestiona su
    # propio ciclo de vida y expone su UI vía iframe a través del gateway.
    unsloth_base_url: str = "http://unsloth-studio:8000"
    unsloth_ui_url: str = ""
    unsloth_preferred_gpu: int = 1
    # Training puede durar horas; 0 = nunca evictar por inactividad.
    unsloth_idle_unload_seconds: int = 0
    unsloth_docker_container: str = "ocabra-unsloth-studio-1"
    # -1 = esperar indefinidamente a que el training/generación activo termine
    # (capado a 30 s sólo para evicciones por presión de VRAM).
    unsloth_generation_grace_period_s: int = -1

    # Entrenamientos LoRA/QLoRA gestionados (docs/tasks/training-plan.md).
    # Datasets y trabajos viven en training_data_dir (./data/training en el
    # host). La imagen es la de Unsloth: local la lanza docker-agent en una GPU
    # del hub; en un pod, la misma imagen arranca pod_runner.py.
    training_data_dir: str = "/data/training"
    # «core»: sin la interfaz de Studio (2 GB menos que bajar en cada pod).
    # v0.1.924 no conocía gemma-4-12b-it (falló el primer entrenamiento real).
    training_image: str = "unsloth/unsloth:core-v0.1.926-beta"
    # Tope de horas de un pod de entrenamiento: pasado, el vigilante lo termina
    # aunque no haya avisado del final (que no se quede facturando).
    training_pod_max_hours: float = 12.0
    training_pod_disk_gb: int = 200

    # Palabras de activación (microWakeWord → ESPHome,
    # docs/tasks/wakeword-training-plan.md). Imagen propia (TensorFlow +
    # piper-sample-generator) que lanza docker-agent; caché de recursos (ruta
    # del host, montada en /cache/wakeword; vacía = <training>/cache/wakeword);
    # tope de memoria de TensorFlow, que es lo único que se reserva en la GPU
    # (4 GB no bastan: la validación sube a la GPU el audio ambiente entero);
    # URL pública para construir la del manifiesto de ESPHome (vacía = la de
    # la petición); modelo de chat que sugiere casi palabras (vacío = el
    # primer router de chat habilitado, recomendado-* primero).
    wakeword_training_image: str = "ocabra-wakeword-trainer:latest"
    wakeword_cache_host_dir: str = ""
    wakeword_tf_memory_mb: int = 7168
    wakeword_public_base_url: str = ""
    wakeword_suggest_model: str = ""

    # Docker Compose project directory (for `docker compose up -d <service>`)
    compose_project_dir: str = "/opt/ocabra"
    # Docker agent (SEG-03): the container that holds the Docker socket and
    # runs only oCabra's own operations (ocabra.docker_agent). Empty URL = no
    # agent, Docker operations run in this process (needs the socket).
    docker_agent_url: str = ""
    docker_agent_port: int = 8790
    # Written by the agent at startup (a fresh token each time), read by the api.
    docker_agent_token_file: str = "/run/ocabra-agent/token"

    # Energy
    energy_cost_eur_kwh: float = 0.15

    # OpenAI-equivalent pricing (USD per 1M tokens) for cost estimation
    openai_ref_small_input: float = 0.15
    openai_ref_small_output: float = 0.60
    openai_ref_medium_input: float = 2.50
    openai_ref_medium_output: float = 10.00
    openai_ref_large_input: float = 10.00
    openai_ref_large_output: float = 30.00
    openai_ref_embedding_input: float = 0.10
    openai_ref_audio_stt_input: float = 6.00
    openai_ref_tts_input: float = 15.00
    openai_ref_image_input: float = 40.00

    # Auth
    jwt_secret: str = Field(default_factory=lambda: secrets.token_hex(32))
    # Encrypts the stored secrets (federation keys, MCP auth/env); only in
    # .env, never in the database (SEG-17, core/secrets_box.py). Keep it once
    # set: losing it means losing what it encrypted.
    ocabra_secrets_key: str = ""
    # Media URLs in chat requests (SEG-11, api/openai/_media_urls.py): private
    # addresses are refused unless allowed here (hostnames or CIDRs).
    media_url_allow_private: bool = False
    media_url_allowed_hosts: str = ""
    jwt_ttl_hours: int = 24
    jwt_remember_days: int = 30
    ocabra_admin_user: str = "ocabra"
    ocabra_admin_pass: str = "ocabra"
    auth_cookie_domain: str = ""
    use_https: bool = False

    # OIDC (Keycloak…), optional: the panel login offers «sign in with …»
    # next to the password form, and POST /ocabra/auth/oidc/token-exchange
    # turns an access token for ``oidc_exchange_audience`` into an API key
    # (core/oidc.py, core/oidc_users.py). Both logins stay active.
    oidc_enabled: bool = False
    # Issuer URL, exactly as in the tokens' ``iss`` (Keycloak:
    # https://sso.example.org/realms/<realm>). Discovery is read from
    # <issuer>/.well-known/openid-configuration.
    oidc_issuer: str = ""
    oidc_client_id: str = "ocabra"
    # Empty = public client (PKCE only).
    oidc_client_secret: str = ""
    oidc_scopes: str = "openid profile email"
    # Callback URL registered in the provider. Empty = PUBLIC_URL (or the
    # request's host) + /ocabra/auth/oidc/callback.
    oidc_redirect_uri: str = ""
    oidc_button_label: str = "Entrar con Keycloak"
    # Create an oCabra user on the first login of someone without an account.
    oidc_auto_create: bool = True
    # How an existing account is linked automatically on the first OIDC
    # login: «email+username» (username = preferred_username AND same email,
    # verified or not; if the provider's username is the email, the verified
    # email alone), «username» or «none». A partial
    # match is linked by the person from the panel (core/oidc_users.py).
    oidc_link_by: str = "email+username"
    # Access: the groups claim must hold every required group and none of the
    # denied ones (Makespace: members-active / members-suspended). Empty = no check.
    oidc_groups_claim: str = "groups"
    oidc_required_groups: str = ""
    oidc_denied_groups: str = ""
    # The provider decides the role on every login (OIDC_*_ROLES below; none
    # of them = «user»). The last active system_admin is never demoted.
    oidc_sync_role: bool = True
    # Dotted paths of the claims holding role names, comma-separated. Empty =
    # resource_access.<client_id>.roles (this client's roles only: realm
    # roles and other clients' roles grant nothing).
    oidc_roles_claim: str = ""
    oidc_admin_roles: str = "system_admin"
    oidc_model_manager_roles: str = "model_manager"
    # Token exchange: the access token must carry this audience. Empty
    # disables the endpoint.
    oidc_exchange_audience: str = "ocabra"
    # Clients (``azp``) allowed to exchange tokens, comma-separated. Empty = any.
    oidc_exchange_allowed_clients: str = ""
    oidc_http_timeout_seconds: float = 10.0

    # API access control
    require_api_key_openai: bool = True
    require_api_key_ollama: bool = True
    new_user_group_names: list[str] = ["default", "Makers"]

    # Reasoning effort applied to a chat request that omits reasoning_effort
    # entirely, for any model advertising capabilities.reasoning (see
    # ocabra.api.openai._deps._apply_reasoning_effort). One of
    # "low"/"medium"/"high"/"off". A per-model extra_config.default_reasoning_effort
    # overrides this. Added 2026-11-05 after gemma4:26b reasoned unbounded
    # (14k+ tokens, no stop) until oCabra's 1500s dispatch timeout killed it.
    default_reasoning_effort: str = "medium"

    # Tope DURO de tokens de pensamiento por nivel de reasoning_effort, para la
    # familia llama.cpp (``reasoning_budget_tokens``, el unico mecanismo que
    # corta el razonamiento de verdad; cuando se agota, llama.cpp fuerza la
    # respuesta final). Hasta el 2026-11-07 el nivel no se traducia a ningun
    # tope: se enviaba como ``reasoning_effort`` y como
    # ``chat_template_kwargs.enable_thinking``, que son sugerencias que la
    # plantilla puede ignorar — y la de gemma4 ni menciona reasoning_effort, asi
    # que "low", "medium" y "high" daban exactamente el mismo resultado
    # (verificado: 1178 caracteres de razonamiento en los tres). El nivel era
    # decorativo y nada impedia pensar hasta agotar la salida.
    # 0 o negativo = sin tope para ese nivel. "high" no lleva tope a proposito:
    # quien pide esfuerzo alto esta pidiendo justamente que piense sin prisa.
    #
    # Los valores salen de medir 21 dias de trafico real (razonamiento p90 por
    # modelo): gemma4:26b 1.768, qwen3.8:27b 1.780, nemotron3:33b 2.306,
    # qwen3-vl:8b 4.274 y ravenx 13.455. "medium" es el nivel que se aplica
    # cuando el cliente no pide nada, asi que va por encima del p90 mas alto
    # observado para no degradar en silencio a quien razona mucho de verdad
    # (ravenx): cortarlo en 4096 habria truncado su operacion normal. Aun asi
    # atrapa la fuga que motivo esto, de 62.072 tokens de razonamiento.
    # "low" si corta de verdad, que es lo que significa pedir esfuerzo bajo.
    #
    # 2026-11-11 (decision del usuario): "low" 1.000 y "medium" 4.096 cuando el
    # cliente los PIDE. Muchas plantillas ignoran el nivel (flint, gemma4,
    # ravenx, nemotron) y el tope es lo unico que lo hace real: flint pensaba
    # ~750 tokens en triaje con cualquier nivel. Una peticion SIN nivel no usa
    # el de "medium" sino ``reasoning_budget_default_tokens`` (16.384, el valor
    # de antes), para no truncar a quien razona mucho en uso normal: ravenx
    # tiene un p90 de 13.455 tokens.
    reasoning_budget_low_tokens: int = 1000
    reasoning_budget_medium_tokens: int = 4096
    reasoning_budget_high_tokens: int = 0
    reasoning_budget_default_tokens: int = 16384

    # Traduccion del nivel de OpenAI (low/medium/high) al vocabulario que
    # esperan las plantillas de chat. Las de Qwen 3.5 (qwen3.8:27b, su
    # abliterated y RavenX-Chaos-Agent) validan
    # ``reasoning_effort not in ('xhigh','medium','low')`` y lanzan excepcion
    # con cualquier otra cosa, asi que "high" hay que mandarlo como "xhigh".
    # Las once plantillas restantes del parque no leen el campo, y Jinja ignora
    # las variables de contexto que no usa, asi que enviarlo es inocuo para
    # ellas. Mapa vacio = enviar el nivel tal cual.
    reasoning_effort_template_aliases: dict[str, str] = {"high": "xhigh"}

    # Tope de salida que se inyecta cuando el PERFIL no declara
    # ``max_output_tokens``. Nueve perfiles generativos no lo declaran
    # (qwen3:32b, qwen3:8b, mistral:7b, nemotron-3-nano:30b, bonsai y sus
    # gemelos de ollama), asi que sin esto seguian generando sin limite: es la
    # forma del incidente del 2026-11-07, 132.263 tokens en 26 minutos hasta el
    # timeout. 65536 es el mismo valor que ya tienen los trece perfiles que si
    # lo declaran, y se acota ademas por el contexto efectivo del preset.
    #
    # Solo afecta a la INYECCION, nunca al rechazo: una peticion que pida
    # explicitamente mas sigue aceptandose si el perfil no declara tope, para
    # no empezar a devolver 400 a clientes que hoy funcionan.
    #
    # Referencia de trafico real (44.342 peticiones generativas con exito):
    # p50 180 tokens, p95 2.530, p99 18.905. Por encima de 65536 solo hay un
    # punado de generaciones historicas, todas de los modelos que ya se
    # desbocaron. 0 = sin tope por defecto.
    #
    # 2026-11-28: bajado de 65536 a 32768 a petición del usuario. El p99 real
    # es ~19k, y un tope de 64k que nadie usa hace que cada petición reserve
    # 64k de KV en la admisión y deje sin sitio a las demás.
    default_max_output_tokens: int = 32768

    # OpenAI Files + Batches API
    openai_files_dir: str = "/data/openai_files"
    # Privacy (core/privacy.py): "functional" keeps per-request metadata and
    # temporary files that are cleaned up; "zero_data" keeps nothing.
    privacy_mode: str = "functional"
    # Batch input/output files and loose uploads are deleted this long after
    # their batch finishes (or after upload, if no batch uses them). 0 = keep.
    openai_files_retention_hours: int = 168
    # Registro de accesos (core/access_log.py): usuario + IP real de las
    # acciones del panel y del gateway de servicios (ComfyUI, A1111…). Se
    # borra a los tantos días; 0 = no registrar. Sin IP en zero_data.
    access_log_retention_days: int = 90

    # /v1/videos (core/video_jobs.py). Los MP4 van a <openai_files_dir>/videos
    # y se borran a las ``video_retention_hours`` de terminar, como en OpenAI.
    video_retention_hours: int = 24
    # Resultados de los trabajos del Playground (/ocabra/jobs: música, 3D,
    # escalado): se borran a las tantas horas de terminar.
    media_job_retention_hours: int = 24
    video_default_seconds: int = 5
    video_max_seconds: int = 10
    video_default_size: str = "1280x704"
    # Píxeles por fotograma: 1280x704 cabe en una 3090 con 23,7 GB de pico.
    video_max_pixels: int = 1_048_576
    # Tope de cada imagen de entrada (input_reference / last_frame).
    video_max_image_mb: int = 20

    # OpenAI Images API: URL response_format support
    # Generated PNGs are written here and served via GET /v1/images/files/{name}
    image_outputs_dir: str = "/data/image_outputs"
    # Per-part cap for multipart uploads to /v1/images/edits (one image + one
    # optional mask). OpenAI's hard limit is 25 MB per file; we mirror that.
    openai_image_max_part_size_mb: int = Field(
        default=25,
        ge=1,
        le=OPENAI_IMAGE_MAX_PART_SIZE_MB_LIMIT,
        description="Max size in MB for image uploads at /v1/images/edits and /v1/images/upscale.",
    )
    # Cap for the video segment uploaded to /ocabra/video/upscale. Segments are
    # short and video-only (the client splits and remuxes), so 512 MB leaves
    # plenty of room for a high-bitrate SD/HD chunk while stopping a runaway
    # upload from filling memory or the worker's temp dir.
    video_upscale_max_upload_mb: int = Field(
        default=512,
        ge=1,
        description="Max size in MB of the video segment uploaded to /ocabra/video/upscale.",
    )
    # Seconds before a generated image file is garbage-collected. OpenAI's URLs
    # are valid for 60 min; mirror that by default.
    image_url_ttl_seconds: int = 3600
    # Base URL prepended to image URLs (and any other public absolute link).
    # Empty → derive from the incoming request (works only when uvicorn trusts
    # X-Forwarded-* headers; behind our gateway that's not the case, so set this
    # explicitly to e.g. https://api.example.com when response_format=url is used.
    public_url: str = ""
    # Requests (non-empty lines) one batch may hold; above it POST /v1/batches
    # answers 400 code=batch_too_large. 50 000 is OpenAI's own limit. The input
    # file itself is capped at upload (512 MB, /v1/files → 413).
    batch_max_requests: int = Field(default=50_000, ge=1)
    batch_max_concurrency: int = Field(
        default=4, ge=1, description="Max concurrent requests dispatched per batch."
    )
    batch_request_timeout_seconds: int = Field(
        default=960,
        ge=10,
        description=(
            "Per-request timeout when dispatching batch lines. The effective "
            "value is kept above the upstream inference timeout."
        ),
    )
    batch_poll_interval_seconds: int = Field(
        default=5, ge=2, description="How often the batch processor polls for pending batches."
    )

    # Application benchmark queue. Workspaces survive API restarts so runners
    # that expose --skip-done can continue without repeating clean cases.
    benchmark_dir: str = "/data/benchmarks"
    benchmark_base_url: str = "http://127.0.0.1:8000"
    benchmark_external_chat_url: AnyHttpUrl | None = None
    benchmark_external_api_key: SecretStr | None = None
    benchmark_poll_interval_s: float = Field(default=1.0, ge=0.25)
    benchmark_provider_parallel_models: int = Field(default=2, ge=1, le=32)
    benchmark_quiet_period_s: float = Field(default=30.0, ge=0)
    # Días que se guardan los diagnósticos de fallos terminados (0 = siempre).
    benchmark_diagnosis_retention_days: int = Field(default=30, ge=0)
    # Optional read-only token for private benchmark repositories. It is
    # passed to git through environment-only config, never argv or logs.
    benchmark_git_token: str = Field(default="", repr=False)
    # Empty derives <DATABASE_URL database>_bench on the same PostgreSQL
    # server and creates it on first Corrala run. An explicit value must still
    # contain bench/test/scratch/tmp: Corrala drops its public schema.
    benchmark_corrala_database_url: str = ""

    # Priority tiers of the fair-share gate (core/request_priority.py):
    # Realtime > interactive > batch/background. Panel: Ajustes → Prioridades.
    realtime_priority_enabled: bool = Field(
        default=True,
        description="Realtime (voice) requests, and their agent's steps, take "
        "the next free slot ahead of normal requests.",
    )
    realtime_slot_reservation: str = Field(
        default="turn",
        description="Keep a slot ready for a voice session's next answer: "
        "'off', 'turn' (claimed when the person starts speaking, released if "
        "the turn is empty or after realtime_turn_reservation_max_s) or "
        "'connected' (held while the session is open; never on a 1-slot worker).",
    )
    realtime_turn_reservation_max_s: float = Field(
        default=20.0,
        gt=0,
        description="'turn' mode: give the reserved slot back if the turn has "
        "not asked the LLM after this long.",
    )
    priority_interactive_max_wait_s: float = Field(
        default=30.0,
        ge=0,
        description="A normal request waiting longer than this moves up to the "
        "Realtime tier, so voice traffic never starves it. 0 = never.",
    )
    # Background keys (core/background_requests.py): how long one may wait in
    # the admission for its turn when normal traffic competes for its model or
    # GPU. If the expected wait is longer it gets 503 background_waiting with
    # Retry-After straight away instead of holding the connection.
    background_queue_max_wait_s: float = Field(
        default=60.0,
        ge=0,
        description="A background request waits in the queue when its turn is "
        "expected within this many seconds; otherwise 503 background_waiting "
        "with Retry-After. 0 = never wait.",
    )

    # Batch vs. interactive priority (2026-10-30 design). Batches never get
    # the next free slot ahead of a waiting interactive caller (see
    # FairSlotGate's is_batch tiering) regardless of these knobs — they only
    # govern the more drastic case: slots already saturated by batch work.
    batch_priority_enabled: bool = Field(
        default=True,
        description="Master switch for batch-vs-interactive prioritization. "
        "Flip to False to fall back to plain FIFO fairness with no preemption.",
    )
    batch_preempt_mode: str = Field(
        default="conditional",
        description="How to handle an in-flight batch request when an "
        "interactive caller needs its slot/model and nothing is free: "
        "'never' (let it run, interactive just queues), 'instant' (always "
        "cancel it immediately), 'conditional' (cancel unless it has already "
        "run past batch_preempt_min_elapsed_s AND has less than "
        "batch_preempt_grace_s left, per DurationEstimator.in_flight_remaining).",
    )
    batch_preempt_min_elapsed_s: float = Field(
        default=300.0,
        ge=0,
        description="Conditional mode: only grant the 'let it finish' grace to "
        "batch requests that have ALREADY run at least this long — avoids "
        "special-casing short tasks where killing+retrying is nearly free.",
    )
    batch_preempt_grace_s: float = Field(
        default=10.0,
        ge=0,
        description="Conditional mode: if the batch request's estimated "
        "remaining time is under this, let it finish instead of killing it.",
    )
    batch_free_slots_pct: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="When all of a worker's slots are held by batch requests "
        "and an interactive caller needs one, fraction of the saturated slots "
        "to target for preemption (per batch_preempt_mode). 1.0 = free "
        "everything running; 0.5 = free half.",
    )
    batch_resume_cooldown_slots_s: float = Field(
        default=120.0,
        ge=0,
        description="After a slot-only preemption (model stays loaded, just "
        "cancelled a generation) fires on a worker, suppress new batch "
        "dispatch to that worker for this long.",
    )
    batch_resume_cooldown_eviction_s: float = Field(
        default=300.0,
        ge=0,
        description="After a full model eviction triggered by interactive "
        "priority fires on a worker, suppress new batch dispatch to that "
        "worker for this long — longer than the slot cooldown because a "
        "reload is far more expensive than losing one generation.",
    )
    batch_inter_job_cooldown_s: float = Field(
        default=0.0,
        ge=0,
        description="Pause this long between one batch job finishing and the "
        "next pending one starting — unrelated to interactive priority, just "
        "lets the server/GPUs breathe between back-to-back long-running "
        "batch jobs instead of pegging them continuously. 0 = disabled "
        "(batches start back-to-back, pre-2026-10-30 behavior).",
    )

    # Profile resolution
    # When True, canonical model_id (containing '/') is resolved to its default
    # profile with a deprecation warning.  Set to False to enforce profile_id-only
    # access (returns 404 for raw model IDs).
    legacy_model_id_fallback: bool = True

    # Gateway service-to-service token (empty = disabled)
    gateway_service_token: str = ""

    # Federation (multi-node peer-to-peer inference)
    federation_enabled: bool = Field(
        default=False, description="Enable federation mode for multi-node inference"
    )
    federation_node_id: str = Field(
        default="", description="Unique identifier for this node (auto-generated if empty)"
    )
    federation_node_name: str = Field(default="", description="Human-readable name for this node")
    federation_heartbeat_interval: int = Field(
        default=30, ge=5, description="Seconds between heartbeat polls to peers"
    )
    federation_proxy_timeout_s: int = Field(
        default=300, ge=10, description="Timeout for proxied requests to peers"
    )
    federation_verify_ssl: bool = Field(
        default=True, description="Verify TLS certificates for peer connections"
    )
    # Join requests / reverse tunnel (core/federation_join.py, federation_tunnel.py)
    federation_accept_join_requests: bool = Field(
        default=False,
        description=(
            "Accept join requests from unknown nodes (they still need manual approval). "
            "Invites work regardless."
        ),
    )
    federation_local_url: str = Field(
        default="http://127.0.0.1:8000",
        description="This node's own API as seen from itself (serves peers' tunnelled requests)",
    )
    federation_join_poll_interval_s: int = Field(
        default=10, ge=2, description="How often a pending outgoing join request is checked"
    )
    # Bootstrap for unattended nodes (cloud pods): join this hub with this invite
    # on startup if not already joined. Implies federation_enabled.
    federation_join_url: str = Field(default="", description="Hub to join on startup (https://...)")
    federation_join_invite: str = Field(
        default="", description="Invite code for federation_join_url"
    )
    # Cloud node (set on the pod by the hub when it launches it): terminate this
    # pod if no hub tunnel has been up for this many minutes. 0 = off.
    ocabra_cloud_self_destruct_minutes: int = Field(default=0, ge=0)

    # Agents + MCP (plan: docs/archive/agents-mcp-plan.md)
    mcp_tools_cache_ttl_seconds: int = Field(
        default=300,
        ge=0,
        description="TTL for cached tools/list responses from MCP servers.",
    )
    mcp_default_tool_timeout_seconds: int = Field(
        default=60,
        ge=1,
        description="Default per-tool-call timeout when the agent does not override it.",
    )
    mcp_max_concurrent_tool_calls: int = Field(
        default=8,
        ge=1,
        description="Max concurrent tool_calls dispatched by the AgentExecutor per turn.",
    )
    mcp_result_max_bytes: int = Field(
        default=262144,
        ge=1024,
        description="Maximum size (bytes) of a tool_call result payload before truncation.",
    )
    mcp_result_store_max_bytes: int = Field(
        default=8388608,
        ge=0,
        description=(
            "Per agent run, total bytes of cut tool results kept in memory so the "
            "model can read the rest with read_tool_result; freed when the run "
            "ends, never written to disk. 0 keeps nothing (the rest is dropped)."
        ),
    )
    agent_subagent_timeout_seconds: int = Field(
        default=600,
        ge=1,
        description=(
            "Wall-clock limit for one subagent delegation (the child's whole tool "
            "loop). On expiry the parent receives a 'subagent_timeout' tool error."
        ),
    )
    agent_subagent_result_max_bytes: int = Field(
        default=32768,
        ge=1024,
        description=(
            "Maximum size (UTF-8 bytes) of a subagent's answer injected into the "
            "parent's context; longer answers are cut with a visible marker."
        ),
    )
    agent_async_max_tasks: int = Field(
        default=64,
        ge=1,
        description="Maximum number of non-blocking subagent tasks running in this process.",
    )
    agent_async_max_tasks_per_user: int = Field(
        default=8,
        ge=1,
        description="Maximum non-blocking subagent tasks running for one authenticated user.",
    )
    agent_async_result_ttl_seconds: int = Field(
        default=900,
        ge=1,
        description=(
            "Seconds a finished non-blocking subagent result remains in the in-memory mailbox."
        ),
    )
    agent_tree_max_hops: int = Field(
        default=32,
        ge=1,
        description="Maximum total LLM hops across one root agent and all descendants.",
    )
    agent_tree_max_tool_calls: int = Field(
        default=64,
        ge=1,
        description="Maximum total tool calls across one agent tree.",
    )
    agent_tree_max_subagents: int = Field(
        default=16,
        ge=1,
        description="Maximum child-agent invocations across one agent tree.",
    )
    agent_tree_max_tokens: int = Field(
        default=131072,
        ge=0,
        description="Maximum reported tokens across one agent tree; zero disables this cap.",
    )
    agent_tree_timeout_seconds: int = Field(
        default=900,
        ge=0,
        description="Maximum wall-clock lifetime of one agent tree; zero disables this cap.",
    )
    mcp_stdio_allowed: bool = Field(
        default=True,
        description=(
            "If false, MCP servers with transport=stdio cannot be created even by admins."
        ),
    )

    @field_validator(
        "vllm_attention_backend",
        "vllm_tensor_parallel_size",
        "vllm_max_model_len",
        "vllm_model_impl",
        "vllm_runner",
        "vllm_hf_overrides",
        "vllm_chat_template",
        "vllm_chat_template_content_format",
        "vllm_generation_config",
        "vllm_override_generation_config",
        "vllm_tool_call_parser",
        "vllm_tool_parser_plugin",
        "vllm_reasoning_parser",
        "vllm_language_model_only",
        "vllm_enable_chunked_prefill",
        "vllm_kv_cache_dtype",
        "llama_cpp_threads",
        "sglang_python_bin",
        "sglang_tensor_parallel_size",
        "sglang_context_length",
        "bitnet_threads",
        "tensorrt_llm_python_bin",
        "tensorrt_llm_serve_module",
        "tensorrt_llm_docker_hf_cache_mount_host",
        "tensorrt_llm_engines_dir",
        "tensorrt_llm_tokenizer_path",
        "tensorrt_llm_max_batch_size",
        "tensorrt_llm_context_length",
        mode="before",
    )
    @classmethod
    def _empty_string_to_none(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("app_version", mode="before")
    @classmethod
    def _app_version_is_the_code_s(cls, _value: object) -> str:
        """Ignore APP_VERSION from the environment: the version is the code's."""
        return APP_VERSION

    @field_validator("diffusers_offload_mode")
    @classmethod
    def _validate_diffusers_offload_mode(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"none", "model", "sequential"}:
            raise ValueError("diffusers_offload_mode must be one of: none, model, sequential")
        return normalized

    @field_validator("tensorrt_llm_launch_mode")
    @classmethod
    def _validate_tensorrt_launch_mode(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"binary", "module", "docker"}:
            raise ValueError("tensorrt_llm_launch_mode must be one of: binary, module, docker")
        return normalized


settings = Settings()
