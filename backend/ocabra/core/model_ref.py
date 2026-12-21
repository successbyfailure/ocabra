from __future__ import annotations

KNOWN_BACKEND_TYPES = {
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
    "mage",
    "whisper",
    "whisper_cpp",
    "vibeasr",
    "tts",
    "chatterbox",
    "piper",
    "voxtral",
    "ollama",
    "upscaler",
    "flashvsr",
    "comfyui_video",
}


# Backends that run a llama.cpp ``llama-server``: upstream and the Makespace
# fork (``llamacpp_mks``, https://github.com/makespacemadrid/llama.cpp-mks).
# They are separate backend types so both can be installed at once and
# compared A/B, but every runtime behaviour keyed off "this is llama.cpp"
# must treat them alike — the fork is upstream plus extra endpoints, not a
# different engine. Use this instead of ``== "llama_cpp"`` for behaviour;
# a bare equality check silently excludes the fork.
LLAMA_CPP_FAMILY = frozenset({"llama_cpp", "llamacpp_mks"})

# Both backends share the SAME ``extra_config`` section name. Their options
# are the same llama-server flags, and sharing the key means a model can be
# moved between them (the A/B that motivates the split) without rewriting its
# config. Decided 2026-11-06; see docs/archive/backend-distribution-plan.md.
LLAMA_CPP_CONFIG_SECTION = "llama_cpp"


def is_llama_cpp_family(backend_type: object) -> bool:
    """True for upstream llama.cpp and the Makespace fork alike."""
    return str(backend_type or "").strip().lower() in LLAMA_CPP_FAMILY


def _split_canonical_model_ref(model_ref: str) -> tuple[str, str] | None:
    value = str(model_ref or "").strip()
    if not value or "/" not in value:
        return None

    backend, backend_model_id = value.split("/", 1)
    backend = backend.strip().lower()
    backend_model_id = backend_model_id.strip()
    if backend not in KNOWN_BACKEND_TYPES:
        return None
    if not backend_model_id:
        return None
    return backend, backend_model_id


def build_model_ref(backend_type: str, backend_model_id: str) -> str:
    backend = str(backend_type or "").strip().lower()
    model = str(backend_model_id or "").strip()
    if backend not in KNOWN_BACKEND_TYPES:
        raise ValueError(f"Unknown backend type '{backend_type}'")
    if not model:
        raise ValueError("backend model id must not be empty")
    return f"{backend}/{model}"


def parse_model_ref(model_ref: str) -> tuple[str, str]:
    value = str(model_ref or "").strip()
    if not value:
        raise ValueError("model id must not be empty")

    parsed = _split_canonical_model_ref(value)
    if parsed is None:
        raise ValueError(
            f"Invalid model id '{model_ref}'. Expected canonical format 'backend/model'."
        )
    return parsed


def normalize_model_ref(backend_type: str, model_ref: str) -> tuple[str, str]:
    """
    Normalize model identifiers into canonical form `backend/model`.

    Supports legacy persisted IDs:
    - plain names without prefix (e.g. `devstral-small-2:24b`)
    - repo-style names for non-canonical prefixes (e.g. `openai/whisper-medium`)

    Returns:
      (canonical_model_id, backend_model_id)
    """
    backend = str(backend_type or "").strip().lower()
    if backend not in KNOWN_BACKEND_TYPES:
        raise ValueError(f"Unknown backend type '{backend_type}'")

    raw = str(model_ref or "").strip()
    if not raw:
        raise ValueError("model id must not be empty")

    parsed = _split_canonical_model_ref(raw)
    if parsed is not None:
        parsed_backend, parsed_backend_model_id = parsed
        if parsed_backend == backend:
            backend_model_id = parsed_backend_model_id
        else:
            # Keep full identifier as backend-native payload to avoid data loss.
            backend_model_id = raw
    else:
        backend_model_id = raw

    canonical_model_id = build_model_ref(backend, backend_model_id)
    return canonical_model_id, backend_model_id
