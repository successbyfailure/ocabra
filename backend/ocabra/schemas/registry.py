from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class HFVLLMRuntimeProbe(BaseModel):
    status: Literal[
        "supported_native",
        "supported_transformers_backend",
        "supported_pooling",
        "needs_remote_code",
        "missing_chat_template",
        "missing_tool_parser",
        "missing_reasoning_parser",
        "needs_hf_overrides",
        "unsupported_tokenizer",
        "unsupported_architecture",
        "unavailable",
        "unknown",
    ] = "unknown"
    reason: str | None = None
    recommended_model_impl: Literal["auto", "vllm", "transformers"] | None = None
    recommended_runner: Literal["generate", "pooling"] | None = None
    tokenizer_load: bool | None = None
    config_load: bool | None = None
    observed_at: datetime | None = None


class HFVLLMSupport(BaseModel):
    classification: Literal[
        "native_vllm",
        "transformers_backend",
        "pooling",
        "unsupported",
        "unknown",
    ] = "unknown"
    label: str = "unknown"
    model_impl: Literal["auto", "vllm", "transformers"] | None = None
    runner: Literal["generate", "pooling"] | None = None
    task_mode: (
        Literal[
            "generate",
            "multimodal_generate",
            "pooling",
            "multimodal_pooling",
        ]
        | None
    ) = None
    required_overrides: list[str] = Field(default_factory=list)
    recipe_id: str | None = None
    recipe_notes: list[str] = Field(default_factory=list)
    recipe_model_impl: Literal["auto", "vllm", "transformers"] | None = None
    recipe_runner: Literal["generate", "pooling"] | None = None
    suggested_config: dict[str, Any] = Field(default_factory=dict)
    suggested_tuning: dict[str, Any] = Field(default_factory=dict)
    runtime_probe: HFVLLMRuntimeProbe | None = None


class HFModelCard(BaseModel):
    repo_id: str
    model_name: str
    task: str | None
    downloads: int
    likes: int
    size_gb: float | None
    tags: list[str]
    gated: bool
    suggested_backend: str
    # Backends compatible con este repo (incluyendo el ``suggested_backend``
    # como primer elemento). Permite a la UI ofrecer al usuario una elección
    # explícita cuando el repo expone múltiples formatos (p.ej. safetensors
    # + GGUF en el mismo upload). G3 — añadido junto al soporte llama.cpp.
    backend_options: list[str] = Field(default_factory=list)
    # Backends que pueden servir este fichero/repo, preferido primero:
    # ``[{backend, status, installed, reason}]`` (ocabra.core.compatibility).
    compatible_backends: list[dict[str, Any]] = Field(default_factory=list)
    compatibility: str = "unknown"
    compatibility_reason: str | None = None
    vllm_support: HFVLLMSupport | None = None
    created_at: datetime | None = None
    last_modified: datetime | None = None
    # Parameter count in billions (Hub metadata of the safetensors or GGUF
    # files), for size filters; ``None`` when the Hub does not know it.
    parameters_b: float | None = None
    # Weight formats in the repo: "gguf", "safetensors" (both can be present).
    formats: list[str] = Field(default_factory=list)
    # Native context length when the Hub reads it from the GGUF header.
    context_length: int | None = None


class HFModelDetail(HFModelCard):
    siblings: list[dict]
    readme_excerpt: str | None
    suggested_backend: str
    estimated_vram_gb: float | None


class HFModelVariant(BaseModel):
    variant_id: str
    label: str
    artifact: str | None
    size_gb: float | None
    format: str
    quantization: str | None
    backend_type: Literal[
        "vllm",
        "acestep",
        "llama_cpp",
        "llamacpp_mks",
        "sglang",
        "strata",
        "rustingstrata",
        "tensorrt_llm",
        "bitnet",
        "diffusers",
        "whisper",
        "whisper_cpp",
        "tts",
        "chatterbox",
        "piper",
        "voxtral",
        "vibeasr",
        "ollama",
    ]
    is_default: bool = False
    installable: bool = True
    compatibility: str = "unknown"
    compatibility_reason: str | None = None
    vllm_support: HFVLLMSupport | None = None
    # Backends que pueden servir este fichero/repo, preferido primero:
    # ``[{backend, status, installed, reason}]`` (ocabra.core.compatibility).
    compatible_backends: list[dict[str, Any]] = Field(default_factory=list)
    # Repo files the weights are made of (every part of a split GGUF, the
    # lookup table standing in for a missing part), shown so variants with the
    # same quantization label can be told apart.
    files: list[str] = Field(default_factory=list)
    # Extra repo files to send as ``companion_files`` when downloading this
    # variant (e.g. the n-gram table chosen as a split's second part).
    companion_files: list[str] = Field(default_factory=list)


class OllamaModelCard(BaseModel):
    name: str
    description: str
    tags: list[str]
    size_gb: float | None
    pulls: int
    # From ollama.com's search listing: what the model can do (``vision``,
    # ``tools``, ``thinking``, ``embedding``, ``audio``…) and its published
    # parameter sizes (``"8b"``, ``"30b"``, ``"e4b"``).
    capabilities: list[str] = Field(default_factory=list)
    sizes: list[str] = Field(default_factory=list)
    # Backends que pueden servir este fichero/repo, preferido primero:
    # ``[{backend, status, installed, reason}]`` (ocabra.core.compatibility).
    compatible_backends: list[dict[str, Any]] = Field(default_factory=list)


class OllamaModelVariant(BaseModel):
    name: str
    tag: str
    size_gb: float | None
    parameter_size: str | None
    quantization: str | None
    context_window: str | None
    modality: str | None
    updated_hint: str | None
    # Backends que pueden servir este fichero/repo, preferido primero:
    # ``[{backend, status, installed, reason}]`` (ocabra.core.compatibility).
    compatible_backends: list[dict[str, Any]] = Field(default_factory=list)
    # From the tag's manifest: the weights alone and the vision projector.
    # ``size_gb`` (ollama.com's figure) adds both, but llama.cpp (Makespace)
    # loads the projector only for an image, so fit is judged on the weights.
    model_size_gb: float | None = None
    projector_size_gb: float | None = None


class LocalModel(BaseModel):
    model_ref: str
    path: str
    source: Literal["huggingface", "gguf", "ollama", "ollama-shared"]
    backend_type: Literal[
        "vllm",
        "acestep",
        "llama_cpp",
        "llamacpp_mks",
        "sglang",
        "strata",
        "rustingstrata",
        "tensorrt_llm",
        "bitnet",
        "diffusers",
        "whisper",
        "whisper_cpp",
        "tts",
        "chatterbox",
        "piper",
        "voxtral",
        "vibeasr",
        "ollama",
    ]
    size_gb: float | None
    # GGUF tokenizer fingerprint (Sprint 17.4) — used to validate speculative
    # decoding draft compatibility. Only populated for ``source="gguf"`` entries
    # where the header could be parsed.
    vocab_size: int | None = None
    bos_id: int | None = None
    eos_id: int | None = None


class DownloadJob(BaseModel):
    job_id: str
    source: Literal["huggingface", "ollama", "bitnet"]
    model_ref: str
    artifact: str | None = None
    # Repo-relative files fetched together with ``artifact`` when they exist
    # upstream: the projector, MTP/draft head or LoRA a llama.cpp deployment
    # loads from the same folder (set by «Actualizar modelo»).
    companion_files: list[str] | None = None
    register_config: dict[str, Any] | None = None
    status: Literal["queued", "downloading", "completed", "failed", "cancelled"]
    progress_pct: float
    speed_mb_s: float | None
    eta_seconds: int | None
    error: str | None
    started_at: datetime
    completed_at: datetime | None
    # ``install`` for first-time downloads triggered from Explore; ``update``
    # for re-pulls of an already configured model. The download flow is
    # identical (the registry deduplicates blobs by digest); the field exists
    # so the UI can label progress correctly.
    kind: Literal["install", "update"] = "install"
    # Exact-files mode (replicating a model onto another node): fetch only
    # ``allow_patterns`` of ``model_ref`` at ``revision`` into
    # ``<models_dir>/<local_dir>``, and don't auto-register — the caller
    # registers the model itself once every piece is in place.
    allow_patterns: list[str] | None = None
    local_dir: str | None = None
    revision: str | None = None
    register: bool = True
    # What the user should know after registration: backend not installed,
    # presets that could not be planned, a plan that needs more RAM… (they
    # used to reach only the api log).
    setup_warnings: list[str] = Field(default_factory=list)
    # Times the job was put back in the queue after an api restart cut it
    # (Hugging Face downloads resume from their partial files); capped so a
    # download that keeps killing the process does not loop forever.
    auto_resumes: int = 0
