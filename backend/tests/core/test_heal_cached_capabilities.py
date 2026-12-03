"""Caché de capacidades envenenada por el bug del hash «e5» (bonsai en Mapache, 03/12)."""

from __future__ import annotations

from types import SimpleNamespace

from ocabra.backends.base import BackendCapabilities
from ocabra.core.capabilities import heal_cached_capabilities

ENCODER = BackendCapabilities.from_dict(
    {"chat": False, "completion": True, "embeddings": True, "vision": True, "streaming": True}
)


def _state(model_id, backend="llamacpp_mks", section=None):
    return SimpleNamespace(
        model_id=f"{backend}/{model_id}",
        backend_model_id=model_id,
        backend_type=backend,
        extra_config={"llama_cpp": section or {"ctx_size": 262144}},
    )


def test_un_modelo_de_chat_con_cache_de_embeddings_vuelve_a_chat():
    healed = heal_cached_capabilities(_state("bonsai-2:9b"), ENCODER)
    assert healed.chat and healed.completion and not healed.embeddings
    assert healed.vision  # el resto de la caché se conserva


def test_un_encoder_de_verdad_se_queda_como_esta():
    by_config = _state("harrier-oss-v1-0.6b", section={"embedding": True})
    assert heal_cached_capabilities(by_config, ENCODER) is ENCODER
    by_name = _state("qwen3-embedding:4b")
    assert heal_cached_capabilities(by_name, ENCODER) is ENCODER
    reranker = BackendCapabilities.from_dict({"rerank": True, "score": True})
    assert heal_cached_capabilities(_state("bge-reranker-v2-m3"), reranker) is reranker


def test_el_hash_del_worker_no_cuenta_como_nombre():
    state = _state("bonsai-2:9b::84739778e57b")
    assert heal_cached_capabilities(state, ENCODER).chat


def test_otros_backends_no_se_tocan():
    state = _state("algo", backend="vllm")
    assert heal_cached_capabilities(state, ENCODER) is ENCODER
