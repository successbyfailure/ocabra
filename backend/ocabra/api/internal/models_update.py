"""Re-pull / update endpoints for already installed models.

Supports the same source families as the download manager: ``ollama``,
``huggingface`` (full repo) and ``bitnet`` / ``llama_cpp`` single-file
GGUFs.  The structured ``ModelState.artifact`` descriptor is the source of
truth; ``extra_config.model_path`` is kept only as a legacy fallback.
Updates re-use :class:`DownloadManager`, which only fetches deltas — Ollama
checks digests, HuggingFace checks ETags, so unchanged files are skipped.
"""

from __future__ import annotations

import posixpath
from pathlib import Path, PurePosixPath
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from ocabra.api._deps_auth import UserContext, require_role
from ocabra.api.internal.downloads import DownloadCreateRequest, download_manager
from ocabra.core.model_ref import is_llama_cpp_family, parse_model_ref
from ocabra.registry.metadata import fetch_registry_metadata
from ocabra.schemas.registry import DownloadJob

router = APIRouter(tags=["models-update"])


class UpdateAllResponse(BaseModel):
    enqueued: list[DownloadJob]
    skipped: list[dict]


class RefreshMetadataResponse(BaseModel):
    refreshed: list[str]
    skipped: list[dict]


def _llama_cpp_option(extra: dict, key: str) -> Any:
    """Option of the ``llama_cpp`` section, falling back to the top level
    (same precedence as ``LlamaCppBackend._get_option``)."""
    section = extra.get("llama_cpp")
    if isinstance(section, dict) and section.get(key) is not None:
        return section[key]
    return extra.get(key)


def _linked_file_paths(extra: dict, descriptor: dict) -> list[str]:
    """Paths of the files a llama.cpp deployment loads besides its weights:
    projector (mmproj), speculative draft (MTP head or external draft) and
    LoRA adapters. Read from the artifact descriptor and from extra_config
    (where the descriptor's paths are materialized, and where LoRA lives)."""
    out: list[str] = []
    for label in ("mmproj", "draft"):
        sub = descriptor.get(label)
        if isinstance(sub, dict) and sub.get("source") != "ollama" and sub.get("path"):
            out.append(str(sub["path"]))
    for key in ("mmproj_model_id", "mmproj_path"):
        value = _llama_cpp_option(extra, key)
        if isinstance(value, str):
            out.append(value)
    speculative = _llama_cpp_option(extra, "speculative")
    if isinstance(speculative, dict) and isinstance(speculative.get("draft_model_id"), str):
        out.append(speculative["draft_model_id"])
    lora = _llama_cpp_option(extra, "lora")
    for item in lora if isinstance(lora, list) else [lora]:
        if isinstance(item, dict):
            item = item.get("path")
        if isinstance(item, str):
            out.append(item)
    return [p.strip() for p in out if p and p.strip()]


def _companion_files(extra: dict, descriptor: dict, artifact: str | None) -> list[str] | None:
    """Repo-relative names of the linked files that live in the same
    download folder as the weights, so an update re-pulls them too.

    The folder is the model path minus the artifact's repo-relative parts
    (``.../<dir>/IQ1_M/x.gguf`` with artifact ``IQ1_M/x.gguf`` → ``.../<dir>``).
    Only absolute paths inside it count: a canonical model id or a path into
    another folder belongs to another repo or another registered model, whose
    own update (if any) refreshes it. Whether the name exists upstream is
    checked against the repo listing at download time.
    """
    if not artifact:
        return None
    model_path = str(descriptor.get("path") or "").strip() or _llama_cpp_option(extra, "model_path")
    if not isinstance(model_path, str) or not posixpath.isabs(model_path):
        return None
    artifact_parts = PurePosixPath(artifact).parts
    model = PurePosixPath(posixpath.normpath(model_path))
    if model.parts[-len(artifact_parts) :] != artifact_parts:
        return None
    root = PurePosixPath(*model.parts[: -len(artifact_parts)])
    if len(root.parts) < 2:
        # Weights straight under "/": "the same folder" would be everything.
        return None
    names: list[str] = []
    for raw in _linked_file_paths(extra, descriptor):
        if not posixpath.isabs(raw):
            continue
        path = PurePosixPath(posixpath.normpath(raw))
        if not path.is_relative_to(root) or path == model:
            continue
        name = path.relative_to(root).as_posix()
        if name not in names and name != artifact:
            names.append(name)
    return names or None


def _build_update_request(state) -> tuple[DownloadCreateRequest | None, str | None]:
    """Return (request, skip_reason). One of the two will be None."""
    backend_type = str(state.backend_type or "").strip().lower()
    try:
        _backend, raw = parse_model_ref(state.model_id)
    except ValueError:
        return None, "invalid model_id"

    repo_id = raw
    if "::" in raw:
        repo_id = raw.split("::", 1)[0]

    extra = state.extra_config or {}
    descriptor = state.artifact if isinstance(getattr(state, "artifact", None), dict) else {}

    # An explicit source is useful for local aliases whose public name is not
    # pullable.  Prefer it over all legacy inference.
    update_source = extra.get("update_source") if isinstance(extra, dict) else None
    if isinstance(update_source, dict):
        source = str(update_source.get("source") or "").strip().lower()
        model_ref = str(update_source.get("model_ref") or update_source.get("ref") or "").strip()
        if source in {"huggingface", "ollama", "bitnet"} and model_ref:
            return DownloadCreateRequest(
                source=source,
                model_ref=model_ref,
                artifact=update_source.get("artifact"),
            ), None

    artifact_ref = str(descriptor.get("ref") or "").strip()
    artifact_repo = str(descriptor.get("repo") or "").strip()
    artifact_file = str(descriptor.get("file") or "").strip() or None
    artifact_path = str(descriptor.get("path") or "").strip()
    artifact_source = str(descriptor.get("source") or "").strip().lower()
    artifact_kind = str(descriptor.get("kind") or "").strip().lower()

    if artifact_source == "ollama" and artifact_ref:
        return DownloadCreateRequest(source="ollama", model_ref=artifact_ref), None

    if artifact_source == "hf":
        resolved_repo = artifact_repo or artifact_ref.split("::", 1)[0]
        resolved_file = artifact_file or (Path(artifact_path).name if artifact_path else None)
        if resolved_repo and "/" in resolved_repo:
            return DownloadCreateRequest(
                source="bitnet" if backend_type == "bitnet" else "huggingface",
                model_ref=resolved_repo,
                artifact=resolved_file,
                companion_files=(
                    _companion_files(extra, descriptor, resolved_file)
                    if is_llama_cpp_family(backend_type)
                    else None
                ),
            ), None

    # Older repo/tree descriptors were recorded as source=local even though
    # their ref is the original HuggingFace repo.  Preserve that provenance.
    if artifact_kind in {"hf_repo", "ctranslate2"} and "/" in artifact_ref:
        return DownloadCreateRequest(source="huggingface", model_ref=artifact_ref), None

    if not isinstance(extra, dict):
        extra = {}
    model_path = extra.get("model_path")
    legacy_artifact = Path(model_path).name if model_path else None
    artifact_name = (
        artifact_file or (Path(artifact_path).name if artifact_path else None) or legacy_artifact
    )

    if backend_type == "ollama":
        return DownloadCreateRequest(source="ollama", model_ref=raw), None

    if backend_type == "bitnet":
        if artifact_repo and artifact_name:
            return DownloadCreateRequest(
                source="bitnet", model_ref=artifact_repo, artifact=artifact_name
            ), None
        if not artifact_name:
            return None, "missing extra_config.model_path; cannot infer artifact"
        return (
            DownloadCreateRequest(source="bitnet", model_ref=repo_id, artifact=artifact_name),
            None,
        )

    if is_llama_cpp_family(backend_type):
        if not artifact_name:
            return None, "local-only GGUF (no remote artifact recorded)"
        return DownloadCreateRequest(
            source="huggingface",
            model_ref=artifact_repo or repo_id,
            artifact=artifact_name,
            companion_files=_companion_files(extra, descriptor, artifact_name),
        ), None

    if backend_type == "piper":
        # Piper voices never go through DownloadManager at all — the worker
        # fetches/caches them itself via hf_hub_download() on first load
        # (workers/piper_worker.py:_download_voice_file), which already does
        # its own "only re-fetch if changed" check. Treating the voice name
        # as an HF repo_id (the generic branch below) 404s every time:
        # "es_ES-davefx-medium" is a filename pattern inside the shared
        # rhasspy/piper-voices repo, not a repo of its own. Reproduced live
        # 2026-10-29 via /ocabra/models/update-all.
        piper_cfg = extra.get("piper") if isinstance(extra, dict) else None
        if isinstance(piper_cfg, dict) and piper_cfg.get("onnx_path"):
            return None, "local-only Piper voice (custom onnx_path, no remote source)"
        return (
            None,
            "Piper voices refresh automatically from cache when the worker "
            "next loads; not updatable via the download queue",
        )

    if backend_type == "vibeasr":
        # model_id stores the repo with "/" flattened to "--" for local
        # directory naming (vibeasr_backend.py:flat_id) — un-flatten before
        # using it as an actual HF repo_id, or hf_hub_download 404s on the
        # literal flattened string. Reproduced live 2026-10-29.
        # Newer unified deployments have a friendly model_key while the
        # original flattened repo remains in artifact.ref.
        repo_id = (artifact_ref or repo_id).replace("--", "/")
        return (
            DownloadCreateRequest(source="huggingface", model_ref=repo_id, artifact=artifact_name),
            None,
        )

    if backend_type == "diffusers":
        diffusers_cfg = extra.get("diffusers") if isinstance(extra, dict) else None
        gguf_path = (
            diffusers_cfg.get("gguf_transformer_path") if isinstance(diffusers_cfg, dict) else None
        )
        if gguf_path:
            # Custom-assembled pipeline (GGUF transformer from one repo +
            # a separate text encoder from another) — the model_id is a
            # local alias, not a real HF repo_id, so the generic branch
            # below 404s. No single coherent remote source to re-pull from.
            # Reproduced live 2026-10-29 (qwen-image-2.1, qwen-image-edit-plus).
            return None, "custom-assembled diffusers pipeline (no single remote source)"

    if backend_type in {
        "vllm",
        "sglang",
        "diffusers",
        "whisper",
        "tts",
        "chatterbox",
        "voxtral",
        "transformers",
    }:
        return (
            DownloadCreateRequest(source="huggingface", model_ref=repo_id, artifact=artifact_name),
            None,
        )

    return None, f"backend '{backend_type}' is not updatable from a remote registry"


async def _enqueue_update(req: DownloadCreateRequest, state) -> DownloadJob:
    _backend, model_key = parse_model_ref(state.model_id)
    return await download_manager.enqueue(
        source=req.source,
        model_ref=req.model_ref,
        artifact=req.artifact,
        companion_files=req.companion_files,
        register_config={
            "backend_type": state.backend_type,
            "model_key": model_key,
        },
        kind="update",
    )


@router.post(
    "/models/{model_id:path}/update",
    response_model=DownloadJob,
    summary="Re-pull a single installed model",
    description=(
        "Enqueue a download job that re-fetches the model from its original "
        "registry (HuggingFace / Ollama / BitNet). Only deltas are transferred "
        "if the upstream content is unchanged."
    ),
    responses={
        404: {"description": "Model not found"},
        409: {"description": "Model cannot be updated from a remote registry"},
    },
)
async def update_single_model(
    model_id: str,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> DownloadJob:
    """Enqueue a re-pull of one installed model from its original registry.

    Requires the ``model_manager`` role. The job goes through the normal download
    queue (``kind="update"``) and is followed like any other download.

    Args:
        model_id: Canonical model id (``backend/model``).

    Returns:
        The enqueued ``DownloadJob``.

    Raises:
        HTTPException 404: unknown model.
        HTTPException 409: the model has no re-pullable remote source.
    """
    mm = request.app.state.model_manager
    state = await mm.get_state(model_id)
    if not state:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")

    update_req, skip_reason = _build_update_request(state)
    if update_req is None:
        raise HTTPException(status_code=409, detail=skip_reason or "model is not updatable")

    return await _enqueue_update(update_req, state)


@router.post(
    "/models/refresh-metadata",
    response_model=RefreshMetadataResponse,
    summary="Refresh registry metadata for installed models",
    description=(
        "Fetch ``release_date`` and ``last_updated`` from each model's upstream "
        "registry (HuggingFace / Ollama) and persist them under "
        "``extra_config.registry_metadata``. Local-only files are listed in "
        "``skipped``."
    ),
)
async def refresh_models_metadata(
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> RefreshMetadataResponse:
    """Refresh ``release_date``/``last_updated`` of every installed model.

    Requires the ``model_manager`` role. Queries each model's upstream registry
    (HuggingFace / Ollama) sequentially and stores the result under
    ``extra_config.registry_metadata``.

    Returns:
        ``RefreshMetadataResponse`` with ``refreshed`` model ids and ``skipped``
        entries (``model_id`` + ``reason``).
    """
    mm = request.app.state.model_manager
    states = await mm.list_states()

    refreshed: list[str] = []
    skipped: list[dict] = []
    for state in states:
        update_req, reason = _build_update_request(state)
        if update_req is None:
            skipped.append({"model_id": state.model_id, "reason": reason or "no upstream registry"})
            continue
        try:
            metadata = await fetch_registry_metadata(
                "ollama" if update_req.source == "ollama" else "vllm",
                update_req.model_ref,
            )
        except Exception as exc:
            skipped.append({"model_id": state.model_id, "reason": f"fetch failed: {exc}"})
            continue
        if metadata is None:
            skipped.append({"model_id": state.model_id, "reason": "no upstream registry"})
            continue
        ok = await mm.set_registry_metadata(state.model_id, metadata)
        if ok:
            refreshed.append(state.model_id)
        else:
            skipped.append({"model_id": state.model_id, "reason": "model disappeared"})

    return RefreshMetadataResponse(refreshed=refreshed, skipped=skipped)


@router.post(
    "/models/update-all",
    response_model=UpdateAllResponse,
    summary="Re-pull every updatable model",
    description=(
        "Enqueue an update job for every configured model that has a known "
        "remote source. Models without a re-pullable source are listed in "
        "``skipped`` with the reason."
    ),
)
async def update_all_models(
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> UpdateAllResponse:
    """Enqueue a re-pull for every installed model with a remote source.

    Requires the ``model_manager`` role. Deployments that share the same upstream
    artifact (e.g. an Ollama model and a llama.cpp profile reading its blob) get
    a single job, owned preferably by the Ollama one; the rest are skipped.

    Returns:
        ``UpdateAllResponse`` with the ``enqueued`` jobs and ``skipped`` entries
        (``model_id`` + ``reason``).
    """
    mm = request.app.state.model_manager
    states = await mm.list_states()

    enqueued: list[DownloadJob] = []
    skipped: list[dict] = []
    # Prefer a configured Ollama deployment as the owner of a shared pull;
    # llama.cpp deployments and discovered inventory entries often point at
    # the exact same Ollama artifact.
    states = sorted(
        states,
        key=lambda state: (
            state.backend_type != "ollama",
            getattr(state, "model_key", None) is None,
            state.model_id,
        ),
    )
    owners: dict[tuple[str, str, str | None], tuple[DownloadCreateRequest, object]] = {}
    for state in states:
        req, reason = _build_update_request(state)
        if req is None:
            skipped.append({"model_id": state.model_id, "reason": reason or "unknown"})
            continue
        key = (req.source, req.model_ref, req.artifact)
        owner = owners.get(key)
        if owner is not None:
            # One job per set of weights, but it has to bring every linked
            # file any of the deployments sharing them loads (one may use the
            # projector, another the MTP head).
            owner_req, owner_state = owner
            if req.companion_files:
                merged = list(owner_req.companion_files or [])
                merged += [f for f in req.companion_files if f not in merged]
                owner_req.companion_files = merged
            skipped.append(
                {
                    "model_id": state.model_id,
                    "reason": f"shares update source with '{owner_state.model_id}'",
                }
            )
            continue
        owners[key] = (req, state)

    for req, state in owners.values():
        try:
            job = await _enqueue_update(req, state)
            enqueued.append(job)
        except Exception as exc:
            skipped.append({"model_id": state.model_id, "reason": f"enqueue failed: {exc}"})

    return UpdateAllResponse(enqueued=enqueued, skipped=skipped)
