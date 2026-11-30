"""Category of auto-created profiles (2026-11-30): embedding and rerank models
said «llm» because the category came from the backend alone."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ocabra.core.profile_registry import ProfileRegistry, infer_profile_category


@pytest.mark.parametrize(
    ("backend", "model_id", "display", "expected"),
    [
        ("llamacpp_mks", "llamacpp_mks/qwen3-embedding:0.6b", None, "embedding"),
        ("vllm", "vllm/bge-reranker-v2-m3", None, "rerank"),
        ("vllm", "vllm/Qwen/Qwen3-Reranker-4B", "Qwen3 Reranker 4B (vLLM)", "rerank"),
        ("vllm", "vllm/BAAI/bge-m3", None, "embedding"),
        ("llamacpp_mks", "llamacpp_mks/gemma4:26b", "Gemma 4 26B", "llm"),
        ("ollama", "ollama/nomic-embed-text", None, "embedding"),
        ("whisper", "whisper/whisper-large-v3-turbo", None, "stt"),
        ("llamacpp_mks", "llamacpp_mks/qwen3.8:27b", None, "llm"),
    ],
)
def test_infer_profile_category(backend, model_id, display, expected):
    assert infer_profile_category(backend, model_id, display) == expected


@pytest.mark.asyncio
async def test_fix_auto_categories_only_touches_llm_profiles_named_as_encoders():
    reg = ProfileRegistry()
    reg._profiles = {
        "qwen3-reranker:4b": SimpleNamespace(
            profile_id="qwen3-reranker:4b",
            category="llm",
            base_model_id="vllm/Qwen/Qwen3-Reranker-4B",
            display_name="Qwen3 Reranker 4B",
        ),
        "gemma4:26b": SimpleNamespace(
            profile_id="gemma4:26b",
            category="llm",
            base_model_id="llamacpp_mks/gemma4:26b",
            display_name="Gemma 4",
        ),
        "mi-embed": SimpleNamespace(
            profile_id="mi-embed",
            category="embedding",
            base_model_id="llamacpp_mks/x-embed",
            display_name="x",
        ),
        "recomendado-rerank": SimpleNamespace(
            profile_id="recomendado-rerank",
            category="llm",
            base_model_id=None,
            display_name="r",
        ),
    }
    reg.update = AsyncMock()
    fixed = await reg.fix_auto_categories(session=None)
    assert fixed == ["qwen3-reranker:4b"]
    reg.update.assert_awaited_once_with(None, "qwen3-reranker:4b", {"category": "rerank"})
