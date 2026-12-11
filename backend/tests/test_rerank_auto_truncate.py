"""/rerank y /score en vLLM recortan cada par al contexto del modelo (0.203)."""

from types import SimpleNamespace

from ocabra.api.openai.pooling import auto_truncate_pairs
from ocabra.config import settings


def test_long_pairs_are_cut_to_the_model_context_on_vllm(monkeypatch):
    monkeypatch.setattr(settings, "rerank_auto_truncate", True)
    vllm = SimpleNamespace(backend_type="vllm")
    body = {"query": "q", "documents": ["d"]}
    assert auto_truncate_pairs(vllm, "/rerank", body)["truncate_prompt_tokens"] == -1
    assert auto_truncate_pairs(vllm, "/score", body)["truncate_prompt_tokens"] == -1
    assert "truncate_prompt_tokens" not in body  # the client's body is not mutated


def test_the_client_and_other_backends_keep_control(monkeypatch):
    monkeypatch.setattr(settings, "rerank_auto_truncate", True)
    vllm = SimpleNamespace(backend_type="vllm")
    explicit = {"query": "q", "truncate_prompt_tokens": 512}
    assert auto_truncate_pairs(vllm, "/rerank", explicit) == explicit
    other = SimpleNamespace(backend_type="llama_cpp")
    assert "truncate_prompt_tokens" not in auto_truncate_pairs(other, "/rerank", {"q": 1})
    assert "truncate_prompt_tokens" not in auto_truncate_pairs(vllm, "/pooling", {"q": 1})
    monkeypatch.setattr(settings, "rerank_auto_truncate", False)
    assert "truncate_prompt_tokens" not in auto_truncate_pairs(vllm, "/rerank", {"q": 1})
