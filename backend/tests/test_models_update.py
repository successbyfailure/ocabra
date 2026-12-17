"""_build_update_request() — resolves an installed model to a re-pull
request for the generic DownloadManager (huggingface/ollama/bitnet).

2026-10-29: /ocabra/models/update-all surfaced real bugs for several
backends when run live — see each test's docstring for the reproduced
failure.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ocabra.api.internal.models_update import _build_update_request, update_all_models
from ocabra.schemas.registry import DownloadJob


def _state(
    model_id: str,
    backend_type: str,
    extra_config: dict | None = None,
    artifact: dict | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_id=model_id,
        backend_type=backend_type,
        extra_config=extra_config,
        artifact=artifact,
    )


def test_standard_piper_voice_is_skipped_not_misresolved_as_an_hf_repo() -> None:
    """Reproduced live: the voice name ('es_ES-davefx-medium') was passed as
    an HF repo_id, 404ing against https://huggingface.co/api/models/<voice>.
    Piper voices never go through DownloadManager — the worker caches them
    itself via hf_hub_download() on load, with its own change-check."""
    state = _state("piper/es_ES-davefx-medium", "piper", extra_config=None)

    req, reason = _build_update_request(state)

    assert req is None
    assert "not updatable via the download queue" in reason


def test_custom_piper_voice_is_skipped_as_local_only() -> None:
    """A fine-tuned voice (e.g. glados-es) has no remote source at all —
    extra_config.piper.onnx_path points at a local file."""
    state = _state(
        "piper/glados-es",
        "piper",
        extra_config={"piper": {"onnx_path": "/data/models/piper/glados-es/glados-es.onnx"}},
    )

    req, reason = _build_update_request(state)

    assert req is None
    assert "local-only Piper voice" in reason


def test_vibeasr_un_flattens_the_repo_id_before_using_it() -> None:
    """Reproduced live: model_id stores '/' flattened to '--' for local
    directory naming (vibeasr_backend.py:flat_id) — passing the flattened
    string straight to hf_hub_download fails with 'Cannot have -- or .. in
    repo_id'. Must be un-flattened back to the real HF repo_id."""
    state = _state("vibeasr/microsoft--VibeVoice-ASR-BitNet", "vibeasr", extra_config=None)

    req, reason = _build_update_request(state)

    assert reason is None
    assert req is not None
    assert req.model_ref == "microsoft/VibeVoice-ASR-BitNet"
    assert req.source == "huggingface"


def test_vibeasr_uses_artifact_ref_when_the_public_name_is_friendly() -> None:
    state = _state(
        "vibeasr/vibevoice-asr-bitnet",
        "vibeasr",
        artifact={
            "kind": "gguf_pair",
            "source": "local",
            "ref": "microsoft--VibeVoice-ASR-BitNet",
        },
    )

    req, reason = _build_update_request(state)

    assert reason is None
    assert req is not None
    assert req.model_ref == "microsoft/VibeVoice-ASR-BitNet"


def test_custom_assembled_diffusers_pipeline_is_skipped() -> None:
    """Reproduced live: qwen-image-2.1's model_id is a local alias, not a
    real HF repo — the actual weights come from gguf_transformer_path
    (a different repo entirely) plus a separate text encoder. No single
    coherent remote source to re-pull from."""
    state = _state(
        "diffusers/qwen-image-2.1",
        "diffusers",
        extra_config={
            "diffusers": {
                "gguf_transformer_path": (
                    "/data/hf_cache/hub/models--Abiray--Qwen-Image-2.1-GGUF/"
                    "snapshots/abc/qwen_image_2.1_Q5_K_M.gguf"
                ),
            }
        },
    )

    req, reason = _build_update_request(state)

    assert req is None
    assert "custom-assembled" in reason


def test_regular_diffusers_model_without_gguf_assembly_still_resolves() -> None:
    """A normal diffusers model (model_id IS a real HF repo) must still go
    through the generic huggingface branch unaffected by the new check."""
    state = _state(
        "diffusers/stabilityai/stable-diffusion-xl-base-1.0", "diffusers", extra_config=None
    )

    req, reason = _build_update_request(state)

    assert reason is None
    assert req is not None
    assert req.model_ref == "stabilityai/stable-diffusion-xl-base-1.0"


def test_bitnet_and_llama_cpp_are_unaffected_by_the_new_branches() -> None:
    state = _state(
        "llama_cpp/org/repo",
        "llama_cpp",
        extra_config={"model_path": "/data/models/huggingface/org--repo/model.Q4_K_M.gguf"},
    )

    req, reason = _build_update_request(state)

    assert reason is None
    assert req is not None
    assert req.source == "huggingface"
    assert req.artifact == "model.Q4_K_M.gguf"


def test_hf_repo_descriptor_preserves_the_original_namespace() -> None:
    state = _state(
        "vllm/bge-reranker-v2-m3",
        "vllm",
        artifact={"kind": "hf_repo", "source": "local", "ref": "BAAI/bge-reranker-v2-m3"},
    )

    req, reason = _build_update_request(state)

    assert reason is None
    assert req is not None
    assert req.source == "huggingface"
    assert req.model_ref == "BAAI/bge-reranker-v2-m3"


def test_llama_cpp_ollama_artifact_updates_the_tag_not_a_fake_hf_repo() -> None:
    state = _state(
        "llamacpp_mks/gemma4:26b",
        "llamacpp_mks",
        artifact={"kind": "gguf", "source": "ollama", "ref": "gemma4:26b"},
    )

    req, reason = _build_update_request(state)

    assert reason is None
    assert req is not None
    assert req.source == "ollama"
    assert req.model_ref == "gemma4:26b"


def test_structured_hf_gguf_descriptor_uses_repo_and_file() -> None:
    state = _state(
        "bitnet/bonsai-27b-ternario",
        "bitnet",
        artifact={
            "kind": "gguf",
            "source": "hf",
            "ref": "Bonsai-27B-Q1_0",
            "repo": "prism-ml/Bonsai-27B-gguf",
            "file": "Bonsai-27B-Q1_0.gguf",
        },
    )

    req, reason = _build_update_request(state)

    assert reason is None
    assert req is not None
    assert req.source == "bitnet"
    assert req.model_ref == "prism-ml/Bonsai-27B-gguf"
    assert req.artifact == "Bonsai-27B-Q1_0.gguf"


def test_explicit_update_source_handles_a_local_alias() -> None:
    state = _state(
        "ollama/friendly-name",
        "ollama",
        extra_config={
            "update_source": {
                "source": "ollama",
                "model_ref": "hf.co/org/repo:Q5_K_M",
            }
        },
        artifact={"kind": "ollama_tag", "source": "ollama", "ref": "friendly-name"},
    )

    req, reason = _build_update_request(state)

    assert reason is None
    assert req is not None
    assert req.model_ref == "hf.co/org/repo:Q5_K_M"


@pytest.mark.asyncio
async def test_update_all_deduplicates_deployments_that_share_weights(monkeypatch) -> None:
    states = [
        _state(
            "llamacpp_mks/gemma4:26b",
            "llamacpp_mks",
            artifact={"kind": "gguf", "source": "ollama", "ref": "gemma4:26b"},
        ),
        _state(
            "ollama/gemma4:26b",
            "ollama",
            artifact={"kind": "ollama_tag", "source": "ollama", "ref": "gemma4:26b"},
        ),
    ]
    model_manager = SimpleNamespace(list_states=AsyncMock(return_value=states))
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(model_manager=model_manager))
    )
    job = DownloadJob.model_construct()
    enqueue = AsyncMock(return_value=job)
    monkeypatch.setattr("ocabra.api.internal.models_update._enqueue_update", enqueue)

    response = await update_all_models(request, None)

    assert response.enqueued == [job]
    enqueue.assert_awaited_once()
    assert enqueue.await_args.args[0].model_ref == "gemma4:26b"
    assert enqueue.await_args.args[1].model_id == "ollama/gemma4:26b"
    assert response.skipped == [
        {
            "model_id": "llamacpp_mks/gemma4:26b",
            "reason": "shares update source with 'ollama/gemma4:26b'",
        }
    ]


@pytest.mark.asyncio
async def test_update_all_prefers_configured_alias_over_discovered_inventory(monkeypatch) -> None:
    ref = "hf.co/org/repo:Q5_K_M"
    inventory = _state(
        f"ollama/{ref}",
        "ollama",
        artifact={"kind": "ollama_tag", "source": "ollama", "ref": ref},
    )
    inventory.model_key = None
    alias = _state(
        "ollama/zzz-friendly-name",
        "ollama",
        artifact={"kind": "ollama_tag", "source": "ollama", "ref": ref},
    )
    alias.model_key = "zzz-friendly-name"
    model_manager = SimpleNamespace(list_states=AsyncMock(return_value=[inventory, alias]))
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(model_manager=model_manager))
    )
    job = DownloadJob.model_construct()
    enqueue = AsyncMock(return_value=job)
    monkeypatch.setattr("ocabra.api.internal.models_update._enqueue_update", enqueue)

    response = await update_all_models(request, None)

    assert enqueue.await_args.args[1].model_id == "ollama/zzz-friendly-name"
    assert response.skipped == [
        {
            "model_id": f"ollama/{ref}",
            "reason": "shares update source with 'ollama/zzz-friendly-name'",
        }
    ]


# ── Ficheros enlazados (mmproj, MTP/borrador, LoRA) ──────────────────────────
#
# 17/12: «Actualizar modelo» solo pedía los shards; upstream actualizó el
# mtp-*.gguf de Qwen4 el 07/12 y la actualización no lo habría bajado.

_QWEN4_DIR = (
    "/data/models/huggingface/ggml-org--Qwen4-35B-A3B-GGUF--Qwen4-35B-A3B-Q4_K_M-00001-of-00003"
)
_QWEN4_ID = "llamacpp_mks/ggml-org/Qwen4-35B-A3B-GGUF::Qwen4-35B-A3B-Q4_K_M-00001-of-00003"


def _qwen4_state(extra_config: dict | None = None, draft_path: str | None = None):
    # Forma real de la fila en producción: descriptor «local» con las tres
    # rutas, y extra_config materializado como lo ve el ModelState.
    draft = draft_path or f"{_QWEN4_DIR}/mtp-Qwen4-35B-A3B-Q8_0.gguf"
    return _state(
        _QWEN4_ID,
        "llamacpp_mks",
        artifact={
            "ref": "ggml-org/Qwen4-35B-A3B-GGUF::Qwen4-35B-A3B-Q4_K_M-00001-of-00003",
            "kind": "gguf",
            "path": f"{_QWEN4_DIR}/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
            "draft": {"path": draft, "source": "local"},
            "mmproj": {"path": f"{_QWEN4_DIR}/mmproj-Qwen4-35B-A3B-Q8_0.gguf", "source": "local"},
            "source": "local",
        },
        extra_config=extra_config
        or {
            "llama_cpp": {
                "model_path": f"{_QWEN4_DIR}/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
                "mmproj_model_id": f"{_QWEN4_DIR}/mmproj-Qwen4-35B-A3B-Q8_0.gguf",
                "speculative": {"spec_type": "draft-mtp", "draft_model_id": draft},
            }
        },
    )


def test_qwen4_update_brings_mmproj_and_mtp_from_the_same_folder() -> None:
    req, reason = _build_update_request(_qwen4_state())

    assert reason is None
    assert req is not None
    assert req.source == "huggingface"
    assert req.model_ref == "ggml-org/Qwen4-35B-A3B-GGUF"
    assert req.artifact == "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
    assert req.companion_files == [
        "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        "mtp-Qwen4-35B-A3B-Q8_0.gguf",
    ]


def test_draft_outside_the_model_folder_is_not_added() -> None:
    # Borrador de otro repo (caso real del coder IQ1_M con el MTP de ggml-org).
    other = "/data/models/huggingface/ggml-org--Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Q4_0.gguf"
    req, reason = _build_update_request(_qwen4_state(draft_path=other))

    assert reason is None
    assert req is not None
    assert req.companion_files == ["mmproj-Qwen4-35B-A3B-Q8_0.gguf"]


def test_canonical_ids_and_relative_paths_are_not_companions() -> None:
    state = _state(
        "llama_cpp/org/repo",
        "llama_cpp",
        artifact={
            "kind": "gguf",
            "source": "local",
            "path": "/data/models/huggingface/org--repo--m/m.gguf",
        },
        extra_config={
            "llama_cpp": {
                "mmproj_model_id": "llama_cpp/org/other-mmproj",
                "speculative": {"draft_model_id": "draft.gguf"},
            }
        },
    )

    req, _ = _build_update_request(state)

    assert req is not None
    assert req.artifact == "m.gguf"
    assert req.companion_files is None


def test_lora_in_the_same_folder_and_subfolder_artifact() -> None:
    root = "/data/models/huggingface/org--repo--m-00001-of-00002"
    state = _state(
        "llamacpp_mks/coder",
        "llamacpp_mks",
        artifact={
            "kind": "gguf",
            "source": "hf",
            "repo": "org/repo",
            "file": "IQ1_M/m-00001-of-00002.gguf",
            "path": f"{root}/IQ1_M/m-00001-of-00002.gguf",
        },
        extra_config={
            "llama_cpp": {
                "lora": [
                    {"path": f"{root}/adapters/pi.gguf", "scale": 0.8},
                    "/data/models/loras/otro.gguf",
                ],
                "mmproj_model_id": f"{root}/IQ1_M/mmproj.gguf",
            }
        },
    )

    req, reason = _build_update_request(state)

    assert reason is None
    assert req is not None
    assert req.model_ref == "org/repo"
    assert req.artifact == "IQ1_M/m-00001-of-00002.gguf"
    assert req.companion_files == ["IQ1_M/mmproj.gguf", "adapters/pi.gguf"]


def test_single_file_without_links_and_other_sources_carry_no_companions() -> None:
    single = _state(
        "llama_cpp/org/repo",
        "llama_cpp",
        extra_config={"model_path": "/data/models/huggingface/org--repo/model.Q4_K_M.gguf"},
    )
    ollama = _state(
        "llamacpp_mks/gemma4:26b",
        "llamacpp_mks",
        artifact={
            "kind": "gguf",
            "source": "ollama",
            "ref": "gemma4:26b",
            "mmproj": {"source": "ollama", "layer": "projector"},
        },
    )
    bitnet = _state(
        "bitnet/b",
        "bitnet",
        artifact={"kind": "gguf", "source": "hf", "repo": "p/b", "file": "b.gguf"},
        extra_config={"bitnet": {"model_path": "/data/models/x/b.gguf"}},
    )
    explicit = _state(
        _QWEN4_ID,
        "llamacpp_mks",
        extra_config={
            "update_source": {"source": "huggingface", "model_ref": "o/r", "artifact": "a.gguf"},
            "llama_cpp": {"mmproj_model_id": f"{_QWEN4_DIR}/mmproj.gguf"},
        },
    )

    for state in (single, ollama, bitnet, explicit):
        req, _ = _build_update_request(state)
        assert req is not None
        assert req.companion_files is None, state.model_id


@pytest.mark.asyncio
async def test_update_all_merges_companions_of_deployments_sharing_weights(monkeypatch) -> None:
    with_mtp = _qwen4_state()
    only_weights = _state(
        "llama_cpp/ggml-org/Qwen4-35B-A3B-GGUF::Qwen4-35B-A3B-Q4_K_M-00001-of-00003",
        "llama_cpp",
        extra_config={
            "llama_cpp": {
                "model_path": f"{_QWEN4_DIR}/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
            }
        },
    )
    model_manager = SimpleNamespace(list_states=AsyncMock(return_value=[only_weights, with_mtp]))
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(model_manager=model_manager))
    )
    enqueue = AsyncMock(return_value=DownloadJob.model_construct())
    monkeypatch.setattr("ocabra.api.internal.models_update._enqueue_update", enqueue)

    response = await update_all_models(request, None)

    enqueue.assert_awaited_once()
    assert enqueue.await_args.args[0].companion_files == [
        "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        "mtp-Qwen4-35B-A3B-Q8_0.gguf",
    ]
    assert len(response.skipped) == 1


def test_allow_patterns_include_companions_that_exist_upstream() -> None:
    from ocabra.registry.huggingface import HuggingFaceRegistry

    siblings = [
        "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
        "Qwen4-35B-A3B-Q8_0.gguf",
        "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        "mtp-Qwen4-35B-A3B-Q8_0.gguf",
        "weird[1].gguf",
    ]
    patterns = HuggingFaceRegistry()._download_allow_patterns(
        siblings,
        "llama_cpp",
        artifact="Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        companion_files=[
            "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
            "mtp-Qwen4-35B-A3B-Q8_0.gguf",
            "gone-upstream.gguf",
            "weird[1].gguf",
        ],
    )

    import fnmatch

    selected = {s for s in siblings if any(fnmatch.fnmatch(s, p) for p in patterns)}
    assert selected == {
        "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
        "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        "mtp-Qwen4-35B-A3B-Q8_0.gguf",
        "weird[1].gguf",
    }
    assert "gone-upstream.gguf" not in patterns
