"""Replicate our models onto a cloud node: download there, then load.

A node launched from the cloud panel can carry a list of *our* model ids. Once
it has joined, the cloud watchdog walks each one through a short list of
*steps* run with the node's own API over the tunnel:

* llama.cpp — ``download`` (same Ollama tag or Hugging Face GGUF as ours, with
  our settings minus what only makes sense on this machine; the node registers
  it itself) → ``load``.
* comfyui_video (LTX-2.5) — ``backend`` (ComfyUI on the node) → ``download``
  of the weight files we have, from the Hugging Face repo in
  ``comfyui_video.hf_repo`` at the revision our download recorded →
  ``register`` → ``load``. Needs a CUDA 13 host (its torch is cu130).
* diffusers — ``backend`` (install diffusers on the node if it isn't) →
  ``download`` of exactly the files we have of each Hugging Face repo (the base
  pipeline without the transformer weights we don't use, the GGUF transformer)
  → ``register`` with the paths made relative to the node's models directory →
  ``load``.

An item's ``status`` is what the panel shows: ``pending``, ``installing``,
``downloading``, ``loading``, ``loaded`` or ``error``.

The node registers the model under the **same id** as ours, so the federation
routes requests for it there when we don't have it loaded.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
import structlog

from ocabra.core.cloud.manager import CloudError

logger = structlog.get_logger(__name__)

# Settings tied to *our* GPU layout: meaningless (or harmful) on another box.
_HOST_SPECIFIC = (
    "disabled_gpus",
    "main_gpu",
    "tensor_split",
    "split_mode",  # «tensor» reparte entre nuestras dos GPUs; el pod tiene las suyas
    "preferred_gpus",
    "gpu_indices",
)
# Left free on the node's GPU for the CUDA context and the projector/draft.
GPU_MARGIN_MB = 1500
MIN_CONTEXT = 32768
# First node version whose download API takes exact files into a folder.
EXACT_FILES_MIN_VERSION = (0, 87, 0)
# First node image that starts its own Ollama (backends/ollama_daemon.py).
OLLAMA_MIN_VERSION = (0, 144, 0)
_HF_CACHE_RE = re.compile(r"/models--([^/]+)/snapshots/([^/]+)(?:/(.*))?$")


_SPLIT_GGUF_RE = re.compile(r"-0*1-of-0*([2-9]|\d{2,})\.gguf$", re.IGNORECASE)


def _hf_file_from_path(ref: str, path: str) -> str | None:
    """The file inside the repo for a GGUF we downloaded from Hugging Face.

    Downloads land in ``huggingface/<org>--<repo>--<stem>/<file in repo>``;
    older ones only recorded that path (``source: local``), not ``file``.
    """
    repo, _, stem = ref.partition("::")
    folder = f"{repo.replace('/', '--')}--{stem}/"
    marker = f"/huggingface/{folder}"
    if marker not in path:
        return None
    return path.split(marker, 1)[1] or None


def download_source(artifact: dict[str, Any] | None) -> dict[str, Any]:
    """``{"source", "model_ref"[, "artifact"]}`` to fetch *artifact* elsewhere."""
    art = artifact or {}
    ref = str(art.get("ref") or "")
    # Where the file really comes from, when it reached us another way: a tag
    # we built by hand in our Ollama from a Hugging Face GGUF exists nowhere
    # else, so a node could never pull it. qwen3.8:27b-abliterated is
    # huihui-ai's UD-Q5_K_XL, byte-identical (same sha256), imported into Ollama.
    origin = art.get("origin")
    if isinstance(origin, dict) and origin.get("source") == "huggingface":
        repo, file = origin.get("repo"), origin.get("file")
        if repo and file:
            return {"source": "huggingface", "model_ref": str(repo), "artifact": str(file)}
    if art.get("source") == "ollama" and ref:
        return {"source": "ollama", "model_ref": ref}
    file = art.get("file")
    if "::" in ref and not file and art.get("path"):
        file = _hf_file_from_path(ref, str(art["path"]))
    if "::" in ref and file:
        if _SPLIT_GGUF_RE.search(str(file)):
            raise CloudError(
                "Este modelo no se puede replicar todavía: es un GGUF partido en varios "
                "ficheros y la descarga del nodo solo baja uno",
                400,
            )
        repo = ref.split("::", 1)[0]
        return {"source": "huggingface", "model_ref": repo, "artifact": str(file)}
    raise CloudError(
        "Este modelo no se puede replicar: sus ficheros solo existen en este servidor "
        "(no vienen de Ollama ni de Hugging Face)",
        400,
    )


def fit_llama_cpp_config(cfg: dict[str, Any], gpu_total_mb: int | None) -> dict[str, Any]:
    """Our llama.cpp settings, adapted to a node with *gpu_total_mb* of VRAM.

    Drops host-specific keys. If our explicit VRAM reservation doesn't fit the
    node's GPU (ours fills a 3090 to the last MB; a 4090 reports slightly less),
    it is capped and the context halved so the KV cache shrinks with it.
    """
    out = {k: v for k, v in copy.deepcopy(cfg or {}).items() if k not in _HOST_SPECIFIC}
    estimate = out.get("vram_estimate_mb")
    if gpu_total_mb and isinstance(estimate, (int, float)):
        budget = int(gpu_total_mb) - GPU_MARGIN_MB
        if estimate > budget:
            out["vram_estimate_mb"] = max(1024, budget)
            ctx = out.get("ctx_size")
            if isinstance(ctx, int) and ctx > MIN_CONTEXT:
                out["ctx_size"] = max(MIN_CONTEXT, ctx // 2)
    return out


def replication_request(
    model_row: Any,
    gpu_total_mb: int | None,
    backend: str | None = None,
    gpus: list[int] | None = None,
) -> tuple[str, dict[str, Any]]:
    """``(node_model_id, download_body)`` to replicate *model_row* on a node.

    *backend* serves the same file with another engine than *model_row*'s
    (``ollama/gemma4:12b`` from our llama.cpp deployment): our settings are
    only carried over when they are that engine's.
    """
    from ocabra.core.model_ref import LLAMA_CPP_FAMILY, build_model_ref

    source_backend = str(model_row.backend_type)
    target = backend or source_backend
    if target not in LLAMA_CPP_FAMILY and target != "ollama":
        raise CloudError(
            f"Por ahora solo se replican modelos de llama.cpp y Ollama (este es {target})", 400
        )
    body = download_source(model_row.artifact)
    if target == "ollama" and body["source"] != "ollama":
        raise CloudError(
            "Este modelo no se puede servir con Ollama en el pod: su fichero no viene de "
            "un tag de Ollama",
            400,
        )
    if target == "ollama":
        # The node registers the tag as is; Ollama reads the manifest itself.
        body.pop("artifact", None)
    model_key = str(model_row.model_key or str(model_row.model_id).split("/", 1)[-1])
    extra = model_row.extra_config if isinstance(model_row.extra_config, dict) else {}
    if target == "ollama":
        own = extra.get("ollama") if source_backend == "ollama" else None
        section = (
            {k: v for k, v in own.items() if k not in _HOST_SPECIFIC}
            if isinstance(own, dict)
            else {}
        )
        extra_config = {"ollama": section} if section else {}
    else:
        own = extra.get("llama_cpp") if source_backend in LLAMA_CPP_FAMILY else None
        llama_cfg = fit_llama_cpp_config(own or {}, gpu_total_mb)
        art = model_row.artifact if isinstance(model_row.artifact, dict) else {}
        mmproj = art.get("mmproj") if isinstance(art.get("mmproj"), dict) else None
        if body["source"] != "ollama" and (mmproj or llama_cfg.get("mmproj_model_id")):
            # El proyector de visión es otro fichero que solo tenemos aquí (un
            # tag de Ollama lo lleva dentro, uno de HF no): sin él, el pod no
            # cargaba el modelo. Se copia sin visión; para medir texto da igual.
            for key in ("mmproj_model_id", "mmproj_path", "mmproj_gpu"):
                llama_cfg.pop(key, None)
            llama_cfg["vision_mode"] = "disabled"
        extra_config = {"llama_cpp": llama_cfg} if llama_cfg else {}
    body["register_config"] = {
        "backend_type": target,
        "model_key": model_key,
        "extra_config": extra_config,
        # Solo el despliegue pedido: un tag de Ollama servido con llama.cpp
        # dejaba además su copia de Ollama, que en un pod sin daemon colgaba
        # el listado de modelos (y no la usa nadie).
        "backends": [],
    }
    # Sin ``placement``: el plan automático del nodo (el mayor contexto que
    # cabe según llama-fit) se pasaba (inkling, 270 336 tokens que no llegaba a
    # crear) o se quedaba corto (qwen3-coder para Corrala). El contexto del pod
    # lo fija el preset que se añade antes de cargar (``pod_preset``).
    del gpus
    return build_model_ref(target, model_key), body


def _hf_cache_origin(path: str | Path) -> tuple[str, str, str] | None:
    """``(repo_id, revision, path_in_repo)`` if *path* lives in a HF cache snapshot."""
    # Resolve the folder, not the file: a snapshot's files are symlinks into
    # ``blobs/<sha>``, which says nothing about where they sit in the repo.
    path = str(path).rstrip("/")
    if os.path.isdir(path):
        resolved = os.path.realpath(path)
    else:
        resolved = os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))
    m = _HF_CACHE_RE.search(resolved)
    if not m:
        return None
    repo = m.group(1).replace("--", "/", 1)
    return repo, m.group(2), m.group(3) or ""


def _tree_files(root: str) -> tuple[list[str], int]:
    """Relative file paths under *root* (following the cache's symlinks) and their size."""
    files: list[str] = []
    total = 0
    for dirpath, _dirs, names in os.walk(root, followlinks=True):
        for name in names:
            full = os.path.join(dirpath, name)
            files.append(os.path.relpath(full, root))
            try:
                total += os.stat(full).st_size
            except OSError:
                pass
    return sorted(files), total


def _absolute_paths(value: Any, prefix: str = "") -> list[str]:
    """Keys of *value* (nested) holding an absolute path."""
    out: list[str] = []
    if isinstance(value, dict):
        for k, v in value.items():
            out += _absolute_paths(v, f"{prefix}{k}.")
    elif isinstance(value, str) and value.startswith("/"):
        out.append(prefix.rstrip("."))
    return out


def _diffusers_plan(model_row: Any, models_dir: str) -> dict[str, Any]:
    """Steps to rebuild one of our diffusers models on a node (see module doc)."""
    art = model_row.artifact if isinstance(model_row.artifact, dict) else {}
    folder = str(art.get("ref") or str(model_row.model_id).split("/", 1)[-1])
    local_only = CloudError(
        "Este modelo no se puede replicar: sus ficheros no vienen de un repo de "
        "Hugging Face (están solo en este servidor)",
        400,
    )
    tree = os.path.join(models_dir, folder)
    origin = _hf_cache_origin(tree) if os.path.isdir(tree) else None
    if origin is None or origin[2]:
        raise local_only
    repo, revision, _ = origin
    files, size = _tree_files(tree)
    if not files:
        raise local_only

    extra = copy.deepcopy(
        model_row.extra_config if isinstance(model_row.extra_config, dict) else {}
    )
    for key in _HOST_SPECIFIC:
        extra.pop(key, None)
    section = extra.get("diffusers") if isinstance(extra.get("diffusers"), dict) else {}
    for key in _HOST_SPECIFIC:
        section.pop(key, None)
    steps: list[dict[str, Any]] = [{"kind": "backend", "backend": "diffusers"}]
    steps.append(
        {
            "kind": "download",
            "label": repo,
            "body": {
                "source": "huggingface",
                "model_ref": repo,
                "revision": revision,
                "allow_patterns": files,
                "local_dir": folder,
                "register": False,
            },
        }
    )
    gguf = section.get("gguf_transformer_path")
    if gguf:
        g_origin = _hf_cache_origin(gguf)
        if g_origin is None or not g_origin[2]:
            raise CloudError(
                "Este modelo no se puede replicar: su transformer GGUF está solo en este servidor",
                400,
            )
        g_repo, g_rev, g_file = g_origin
        g_dir = f"huggingface/{g_repo.replace('/', '--')}"
        try:
            size += os.stat(gguf).st_size
        except OSError:
            pass
        steps.append(
            {
                "kind": "download",
                "label": g_repo,
                "body": {
                    "source": "huggingface",
                    "model_ref": g_repo,
                    "revision": g_rev,
                    "allow_patterns": [g_file],
                    "local_dir": g_dir,
                    "register": False,
                },
            }
        )
        section["gguf_transformer_path"] = f"{g_dir}/{g_file}"
    if section:
        extra["diffusers"] = section
    leftovers = _absolute_paths(extra)
    if leftovers:
        raise CloudError(
            "Este modelo no se puede replicar: apunta a ficheros de este servidor "
            f"({', '.join(leftovers)})",
            400,
        )
    steps.append(
        {
            "kind": "register",
            "body": {
                "model_id": str(model_row.model_id),
                "backend_type": "diffusers",
                "display_name": model_row.display_name or None,
                "load_policy": "on_demand",
                "extra_config": extra or None,
            },
        }
    )
    steps.append({"kind": "load"})
    return {
        "node_model_id": str(model_row.model_id),
        "steps": steps,
        "size_bytes": size,
        "min_node_version": EXACT_FILES_MIN_VERSION,
    }


#: comfyui_video's torch is a cu130 build: only hosts whose driver gives CUDA 13.
COMFYUI_VIDEO_MIN_CUDA = "13.0"


def _local_dir_revision(folder: str) -> str | None:
    """Commit a ``huggingface_hub`` download into *folder* (``local_dir``)
    came from: the first line of its ``.cache/huggingface/download/*.metadata``
    (the most common one if files came from different commits)."""
    meta_root = os.path.join(folder, ".cache", "huggingface", "download")
    seen: dict[str, int] = {}
    for dirpath, _dirs, names in os.walk(meta_root):
        for name in names:
            if not name.endswith(".metadata"):
                continue
            try:
                with open(os.path.join(dirpath, name), encoding="utf-8") as fh:
                    commit = fh.readline().strip()
            except OSError:
                continue
            if re.fullmatch(r"[0-9a-f]{40}", commit):
                seen[commit] = seen.get(commit, 0) + 1
    return max(seen, key=seen.get) if seen else None


def _weight_files(folder: str) -> tuple[list[str], int]:
    """The files of a ``local_dir`` download (not its ``.cache`` bookkeeping)."""
    files: list[str] = []
    total = 0
    for dirpath, dirs, names in os.walk(folder, followlinks=True):
        dirs[:] = [d for d in dirs if d != ".cache"]
        for name in names:
            full = os.path.join(dirpath, name)
            files.append(os.path.relpath(full, folder))
            try:
                total += os.stat(full).st_size
            except OSError:
                pass
    return sorted(files), total


def _comfyui_video_plan(model_row: Any, models_dir: str) -> dict[str, Any]:
    """Steps to rebuild one of our ComfyUI video models (LTX-2.5) on a node."""
    extra = copy.deepcopy(
        model_row.extra_config if isinstance(model_row.extra_config, dict) else {}
    )
    section = extra.get("comfyui_video") if isinstance(extra.get("comfyui_video"), dict) else {}
    repo = str(section.get("hf_repo") or "").strip()
    if not repo:
        raise CloudError(
            "Este modelo de vídeo no se puede replicar: falta comfyui_video.hf_repo "
            "(el repo de Hugging Face de sus pesos)",
            400,
        )
    model_dir = str(section.get("model_dir") or "video").strip("/")
    folder = os.path.join(models_dir, model_dir)
    if not os.path.isdir(folder):
        raise CloudError(f"No encuentro los pesos de este modelo en {folder}", 400)
    revision = str(section.get("hf_revision") or "") or _local_dir_revision(folder)
    files, size = _weight_files(folder)
    if not files:
        raise CloudError(f"No hay ficheros de pesos en {folder}", 400)
    for key in (*_HOST_SPECIFIC, "vram_mb", "comfy_args"):
        section.pop(key, None)
    section["model_dir"] = model_dir
    extra["comfyui_video"] = section
    for key in _HOST_SPECIFIC:
        extra.pop(key, None)
    leftovers = _absolute_paths(extra)
    if leftovers:
        raise CloudError(
            "Este modelo no se puede replicar: apunta a ficheros de este servidor "
            f"({', '.join(leftovers)})",
            400,
        )
    body: dict[str, Any] = {
        "source": "huggingface",
        "model_ref": repo,
        "allow_patterns": files,
        "local_dir": model_dir,
        "register": False,
    }
    if revision:
        body["revision"] = revision
    return {
        "node_model_id": str(model_row.model_id),
        "steps": [
            {"kind": "backend", "backend": "comfyui_video"},
            {"kind": "download", "label": repo, "body": body},
            {
                "kind": "register",
                "body": {
                    "model_id": str(model_row.model_id),
                    "backend_type": "comfyui_video",
                    "display_name": model_row.display_name or None,
                    "load_policy": "on_demand",
                    "extra_config": extra,
                },
            },
            {"kind": "load"},
        ],
        "size_bytes": size,
        "min_node_version": EXACT_FILES_MIN_VERSION,
        "min_cuda": COMFYUI_VIDEO_MIN_CUDA,
    }


def plan_replication(
    model_row: Any,
    gpu_total_mb: int | None,
    models_dir: str | None = None,
    backend: str | None = None,
    gpus: list[int] | None = None,
) -> dict[str, Any]:
    """``{node_model_id, steps, size_bytes, min_node_version}`` for *model_row*.

    *backend*: serve it on the node with that engine instead of the row's.
    Touches the filesystem (diffusers trees): call it off the event loop.
    Raises :class:`CloudError` (400) with the reason when it can't be copied.
    """
    if str(model_row.backend_type) == "diffusers" and backend in (None, "diffusers"):
        from ocabra.config import settings

        return _diffusers_plan(model_row, models_dir or settings.models_dir)
    if str(model_row.backend_type) == "comfyui_video" and backend in (None, "comfyui_video"):
        from ocabra.config import settings

        return _comfyui_video_plan(model_row, models_dir or settings.models_dir)
    node_model_id, body = replication_request(model_row, gpu_total_mb, backend, gpus)
    return {
        "node_model_id": node_model_id,
        "steps": [{"kind": "download", "body": body}, {"kind": "load"}],
        "size_bytes": None,
        # Ollama on a pod needs a node that brings its own daemon.
        "min_node_version": OLLAMA_MIN_VERSION if node_model_id.startswith("ollama/") else None,
    }


REPLICABLE_BACKENDS = ("diffusers", "ollama", "comfyui_video")


async def load_model_rows(session_factory: Any, model_ids: list[str]) -> dict[str, Any]:
    import sqlalchemy as sa

    from ocabra.db.model_config import ModelConfig

    if not model_ids:
        return {}
    async with session_factory() as session:
        rows = (
            (
                await session.execute(
                    sa.select(ModelConfig).where(ModelConfig.model_id.in_(model_ids))
                )
            )
            .scalars()
            .all()
        )
    return {r.model_id: r for r in rows}


async def replication_rows(
    session_factory: Any, model_ids: list[str]
) -> dict[str, tuple[Any, str | None]]:
    """``{model_id: (row, backend)}``: what to copy each requested model from.

    An id we have is its own row. ``<backend>/<model>`` with no such
    deployment here (a benchmark asking for an engine we don't serve that
    model with) comes from the model's default deployment, served on the
    node with that *backend*.
    """
    import sqlalchemy as sa

    from ocabra.db.model_config import LogicalModel, ModelConfig

    rows = await load_model_rows(session_factory, model_ids)
    out: dict[str, tuple[Any, str | None]] = {mid: (row, None) for mid, row in rows.items()}
    missing = [mid for mid in model_ids if mid not in rows and "/" in mid]
    if not missing:
        return out
    async with session_factory() as session:
        for mid in missing:
            backend, _, key = mid.partition("/")
            logical = await session.get(LogicalModel, key)
            if logical is None:
                continue
            siblings = (
                (await session.execute(sa.select(ModelConfig).where(ModelConfig.model_key == key)))
                .scalars()
                .all()
            )
            source = next(
                (r for r in siblings if r.backend_type == logical.default_backend),
                siblings[0] if siblings else None,
            )
            if source is not None:
                out[mid] = (source, backend)
    return out


async def hub_default_backend(session_factory: Any, model_row: Any) -> str | None:
    """*model_row*'s backend if it is the one our public name serves, else ``None``.

    The pod makes the first deployment of a model it registers the default
    for its name. A battery measuring ``llama_cpp/ornith-1.5:35b`` before
    ``ornith-1.5:35b`` left the plain name on llama.cpp in the pod, so the
    "llamacpp_mks" measurement was llama.cpp's again (2026-11-27).
    """
    from ocabra.db.model_config import LogicalModel

    key = getattr(model_row, "model_key", None)
    if session_factory is None or not key:
        return None
    try:
        async with session_factory() as session:
            logical = await session.get(LogicalModel, key)
    except Exception:  # noqa: BLE001 — sin esto el pod sigue su propio orden
        return None
    backend = str(getattr(model_row, "backend_type", "") or "")
    if logical is None or not backend or logical.default_backend != backend:
        return None
    return backend


async def hub_request_defaults(session_factory: Any, model_id: str) -> dict[str, Any] | None:
    """The ``request_defaults`` our profile for *model_id* has, if any.

    The default one (or else the first with defaults) of that deployment:
    what a request for it gets here, so the pod measures with the same.
    """
    import sqlalchemy as sa

    from ocabra.db.model_config import ModelProfile

    if session_factory is None:
        return None
    try:
        async with session_factory() as session:
            profiles = (
                (
                    await session.execute(
                        sa.select(ModelProfile).where(ModelProfile.base_model_id == model_id)
                    )
                )
                .scalars()
                .all()
            )
    except Exception:  # noqa: BLE001 — copiar los valores es una mejora, no un requisito
        return None
    # Only the profile a plain request gets: another profile of the same
    # deployment is a variant with its own purpose. 2026-11-27: qwen3.8:27b's
    # default profile has no defaults, so the pod took those of the LoRA
    # profile qwen3.8:27b-pi (reasoning_effort "off") and every pod measured
    # qwen3.8 without reasoning (IFEval 0.84 vs 0.92 on the hub).
    default = next(
        iter(sorted((p for p in profiles if p.is_default), key=lambda p: p.backend is not None)),
        None,
    )
    if default is None or not isinstance(default.request_defaults, dict):
        return None
    return dict(default.request_defaults) or None


def pod_preset(model_row: Any) -> list[dict[str, Any]] | None:
    """Presets a probar, por orden, en un perfil del pod que no tiene ninguno.

    Nuestros perfiles fijan contextos medidos en nuestras GPUs (gemma4:26b,
    262 144 tokens × 4 en una 3090, validado con sondas). El pod no tiene esos
    presets ni esas medidas: con la configuración base, su planificador decía
    que no cabía y rechazaba todo («no enabled runtime preset that fits»).

    Primero un contexto fijo y moderado (``POD_CONTEXT``, o el nuestro si es
    menor), que sobra para las suites y que las estimaciones no inflan (con
    ``max``, inkling salía a 736 320 tokens y luego pedía 33 GB en una de 24).
    Si eso no cabe en su GPU, ``max``.
    """
    from ocabra.core.model_ref import LLAMA_CPP_FAMILY

    if str(getattr(model_row, "backend_type", "")) not in LLAMA_CPP_FAMILY:
        return None
    extra = model_row.extra_config if isinstance(model_row.extra_config, dict) else {}
    cfg = extra.get("llama_cpp") if isinstance(extra.get("llama_cpp"), dict) else {}
    slots = cfg.get("parallel_slots")
    kv = str(cfg.get("cache_type_k") or "q8_0")
    ours = cfg.get("ctx_size")
    context = min(POD_CONTEXT, int(ours)) if isinstance(ours, int) and ours > 0 else POD_CONTEXT
    base = {
        "preset_key": "pod",
        "parallelism": int(slots) if isinstance(slots, int) and slots > 0 else 4,
        "kv_cache_dtype": "q8" if kv.startswith("q8") else "q4" if kv.startswith("q4") else "fp16",
        "is_default": True,
    }
    return [
        {**base, "label": f"Pod ({context // 1024}k)", "context_mode": "fixed",
         "context_tokens": context},
        {**base, "label": "Pod (contexto máximo)", "context_mode": "max"},
    ]  # fmt: skip


def with_defaults_step(
    steps: list[dict[str, Any]],
    defaults: dict[str, Any] | None,
    preset: dict[str, Any] | None = None,
    default_backend: str | None = None,
) -> list:
    """*steps* plus setting the node's profiles up like ours, before loading."""
    if not defaults and not preset and not default_backend:
        return steps
    step = {
        "kind": "defaults",
        "request_defaults": defaults,
        "ensure_preset": preset,
        "label": "valores por defecto",
    }
    if default_backend:
        step["default_backend"] = default_backend
    load = next((i for i, s in enumerate(steps) if s.get("kind") == "load"), len(steps))
    return [*steps[:load], step, *steps[load:]]


async def validate_models(session_factory: Any, model_ids: list[str]) -> None:
    """Fail fast (before renting anything) on unknown or non-replicable models."""
    for reason in (await replication_problems(session_factory, model_ids)).values():
        raise CloudError(reason, 400)


async def replication_problems(session_factory: Any, model_ids: list[str]) -> dict[str, str]:
    """``{model_id: why}`` for the models that can't be copied to a node."""
    rows = await replication_rows(session_factory, model_ids)
    problems: dict[str, str] = {}
    for mid in model_ids:
        found = rows.get(mid)
        if found is None:
            problems[mid] = f"Modelo desconocido: {mid}"
            continue
        row, backend = found
        try:
            await asyncio.to_thread(plan_replication, row, None, None, backend)
        except CloudError as exc:
            problems[mid] = str(exc)
    return problems


async def required_cuda(session_factory: Any, model_ids: list[str]) -> str | None:
    """Newest CUDA the prebuilt backends these models need are built for.

    The node installs backends prebuilt when published, with production's
    exact versions — our torch is a CUDA 13 build, which a host whose driver
    stops at 12.8 can't run. Best effort: ``None`` if nothing needs it or the
    registry can't be asked.
    """
    from ocabra.config import settings
    from ocabra.core.oci_registry import cuda_tuple, inspect_backend

    if not model_ids:
        return None
    rows = await replication_rows(session_factory, model_ids)
    backends: set[str] = set()
    best: str | None = None
    for row, backend in rows.values():
        try:
            plan = await asyncio.to_thread(plan_replication, row, None, None, backend)
        except CloudError:
            continue
        backends |= {s["backend"] for s in plan["steps"] if s["kind"] == "backend"}
        # A backend installed from source on the node (no prebuilt image to
        # ask) can still need a minimum: comfyui_video's cu130 torch.
        need = plan.get("min_cuda")
        if need and (best is None or cuda_tuple(need) > cuda_tuple(best)):
            best = need
    if not settings.backend_oci_repository:
        return best
    for backend in sorted(backends):
        try:
            found = await inspect_backend(settings.backend_oci_repository, backend)
        except Exception:  # noqa: BLE001 — the node falls back to source anyway
            continue
        need = found.labels.get("org.ocabra.backend.cuda") if found else None
        if need and (best is None or cuda_tuple(need) > cuda_tuple(best)):
            best = need
    return best


def _node_gpu_total(peer: Any) -> int | None:
    gpus = getattr(peer, "gpus", None) or []
    totals = [int(g.get("total_vram_mb") or 0) for g in gpus if isinstance(g, dict)]
    return max(totals) if totals else None


def _node_gpu_indices(peer: Any) -> list[int]:
    gpus = getattr(peer, "gpus", None) or []
    out: list[int] = []
    for position, gpu in enumerate(gpus):
        if isinstance(gpu, dict):
            index = gpu.get("index")
            out.append(int(index) if isinstance(index, int) else position)
    return out


def _node_version(peer: Any) -> tuple[int, ...] | None:
    session = getattr(peer, "tunnel_session", None)
    raw = str(getattr(session, "remote_info", {}).get("version") or "") if session else ""
    nums = re.findall(r"\d+", raw)[:3]
    return tuple(int(n) for n in nums) if nums else None


ACTIVE = ("installing", "downloading", "registering", "loading")
# Lo que dice el nodo cuando no queda el mínimo libre para empezar una descarga
# (api/internal/downloads.py), o cuando el disco se llena a mitad.
DISK_FULL_MARKS = ("insufficient disk space", "No space left on device")
# Benchmark: modelos a la vez en el disco del pod (el que se mide y los siguientes).
PREFETCH_ON_DISK = 3
# Contexto (total) de los perfiles de un pod: sobra para las suites de
# benchmark y no depende de estimaciones de memoria que fallan con algunos modelos.
POD_CONTEXT = 65536
# Una descarga sin avanzar este tiempo se cancela y se vuelve a pedir (tantas veces).
DOWNLOAD_STALL_S = 20 * 60
DOWNLOAD_STALL_RETRIES = 2
# Cortes de transporte seguidos (túnel, conexión) antes de dar un elemento por fallido.
MAX_TRANSIENT_FAILURES = 5


LORA_CHUNK = 8 * 2**20


async def copy_profile(fm: Any, peer: Any, node_model_id: str, spec: dict[str, Any]) -> None:
    """Crea en el nodo un perfil nuestro (con su LoRA, si lo lleva).

    El fichero del LoRA solo existe aquí (lo entrenó oCabra): se sube por el
    túnel en trozos a ``models/loras/`` del nodo y el perfil apunta a esa ruta.
    Si el perfil ya existe en el nodo (un reintento), se deja.
    """
    pid = spec["profile_id"]
    existing = await fm.proxy_get(peer, f"/ocabra/profiles/{pid}")
    if existing.status_code == 200:
        return
    overrides = copy.deepcopy(spec.get("load_overrides") or {})
    lora = ((overrides.get("llama_cpp") or {}) if isinstance(overrides, dict) else {}).get("lora")
    if isinstance(lora, str) and lora:
        path = Path(lora)
        if not await asyncio.to_thread(path.is_file):
            raise CloudError(f"El LoRA de {pid} no está en el hub: {lora}", 400)
        size = (await asyncio.to_thread(path.stat)).st_size
        node_path = None
        with path.open("rb") as handle:  # noqa: ASYNC230 — trozos de 8 MiB
            offset = 0
            while True:
                data = await asyncio.to_thread(handle.read, LORA_CHUNK)
                final = offset + len(data) >= size
                query = f"?offset={offset}" + ("&final=true" if final else "")
                resp = await fm.proxy_raw(
                    peer, "PUT", f"/ocabra/models/loras/{path.name}{query}", data,
                    {"content-type": "application/octet-stream"},
                )  # fmt: skip
                try:
                    body = (await resp.aread()).decode(errors="replace")
                finally:
                    await resp.aclose()
                if resp.status_code >= 400:
                    raise CloudError(f"El nodo no aceptó el LoRA de {pid}: {body[:200]}", 502)
                offset += len(data)
                if final:
                    node_path = json.loads(body).get("path")
                    break
        overrides["llama_cpp"]["lora"] = node_path
    body = {
        "profile_id": pid,
        "display_name": spec.get("display_name"),
        "description": spec.get("description"),
        "category": spec.get("category") or "llm",
        "load_overrides": overrides or None,
        "request_defaults": spec.get("request_defaults"),
        "enabled": True,
        "is_default": False,
    }
    await _node_json(fm, peer, "POST", f"/ocabra/models/{node_model_id}/profiles", body)
    preset = spec.get("runtime_preset")
    if preset:
        try:
            await _node_json(fm, peer, "POST", f"/ocabra/profiles/{pid}/runtime-presets", preset)
        except CloudError as exc:
            # El preset de aquí puede no caber en esa GPU: el perfil usa
            # entonces la configuración del modelo, como los demás del pod.
            logger.warning("cloud_preload_profile_preset_failed", profile=pid, error=str(exc))


def _load_task(fm: Any, peer: Any, node_model_id: str) -> asyncio.Task:
    return asyncio.create_task(
        fm.proxy_request(peer, f"/ocabra/models/{node_model_id}/load", {}, {}, timeout=900),
        name=f"cloud-preload-load-{node_model_id}",
    )


async def _start_step(fm: Any, peer: Any, item: dict, tasks: dict, key: tuple) -> bool:
    """Begin the item's current step. ``True`` when it finished on the spot."""
    step = item["steps"][item["step"]]
    kind = step["kind"]
    item.pop("progress", None)
    item["phase"] = step.get("label")
    if kind == "backend":
        backend = step["backend"]
        resp = await fm.proxy_get(peer, f"/ocabra/backends/{backend}")
        if resp.status_code >= 400:
            raise CloudError(f"El nodo no conoce el backend {backend}: {resp.text[:200]}", 502)
        if resp.json().get("install_status") == "installed":
            return True
        item.update(status="installing", phase=f"instalando {backend}")
        # The install runs detached on the node: read the first event (so a
        # refusal shows up) and hang up; the next ticks poll its state.
        install = await fm.proxy_raw(
            peer,
            "POST",
            f"/ocabra/backends/{backend}/install",
            b'{"method": "auto"}',
            {"content-type": "application/json"},
        )
        try:
            if install.status_code >= 400 and install.status_code != 409:
                body = (await install.aread()).decode(errors="replace")
                raise CloudError(f"El nodo no pudo instalar {backend}: {body[:200]}", 502)
            async for _chunk in install.aiter_bytes():
                break
        finally:
            await install.aclose()
        return False
    if kind == "download":
        resp = await fm.proxy_request(peer, "/ocabra/downloads", step["body"], {})
        if resp.status_code >= 400:
            raise CloudError(f"El nodo rechazó la descarga: {resp.text[:200]}", 502)
        item.update(
            status="downloading",
            job_id=resp.json().get("job_id"),
            progress=0,
            progress_at=time.time(),
        )
        return False
    if kind == "register":
        model_id = step["body"]["model_id"]
        existing = await fm.proxy_get(peer, f"/ocabra/models/{model_id}")
        if existing.status_code == 200:
            return True
        resp = await fm.proxy_request(peer, "/ocabra/models", step["body"], {})
        if resp.status_code >= 400:
            raise CloudError(f"El nodo no pudo registrar el modelo: {resp.text[:200]}", 502)
        return True
    if kind == "load":
        item["status"] = "loading"
        tasks[key] = _load_task(fm, peer, item["node_model_id"])
        return False
    if kind == "profile":
        item.update(status="installing", phase=step.get("label"))
        tasks[key] = asyncio.create_task(
            copy_profile(fm, peer, item["node_model_id"], step["profile"]),
            name=f"cloud-preload-profile-{step['profile']['profile_id']}",
        )
        return False
    if kind == "defaults":
        # Los perfiles que el nodo creó al registrar el modelo, con nuestros
        # request_defaults: sin esto un pod mide con los del llama-server
        # (las suites que no fijan muestreo salían con otro distinto).
        model_id = item["node_model_id"]
        wanted = step.get("default_backend")
        if wanted and "/" in model_id:
            # Que el nombre público sirva en el pod el mismo backend que aquí,
            # aunque otro despliegue del modelo se registrara antes.
            key = model_id.split("/", 1)[1]
            current = await fm.proxy_get(peer, f"/ocabra/logical-models/{key}")
            if current.status_code == 200 and (current.json() or {}).get("defaultBackend") not in (
                None,
                wanted,
            ):
                await _node_json(
                    fm, peer, "PATCH", f"/ocabra/logical-models/{key}", {"defaultBackend": wanted}
                )
        resp = await fm.proxy_get(peer, f"/ocabra/models/{model_id}/profiles")
        if resp.status_code >= 400:
            raise CloudError(f"No se pudieron leer los perfiles: {resp.text[:200]}", 502)
        defaults = step.get("request_defaults")
        preset = step.get("ensure_preset")
        for profile in resp.json() or []:
            pid = profile.get("profile_id") or profile.get("profileId")
            if not pid:
                continue
            # Escribir el perfil hace que el nodo lo recargue: su caché no ve los
            # presets que el plan automático acaba de guardar, y crear otro por
            # defecto chocaba con ellos (IntegrityError).
            patched = await _node_json(
                fm,
                peer,
                "PATCH",
                f"/ocabra/profiles/{pid}",
                {"request_defaults": defaults} if defaults else {"enabled": True},
            )
            if not preset:
                continue
            presets = (patched or {}).get("runtime_presets")
            if presets is None:
                presets = profile.get("runtime_presets") or []
            if presets:
                continue
            candidates = preset if isinstance(preset, list) else [preset]
            for candidate in candidates:
                try:
                    await _node_json(
                        fm, peer, "POST", f"/ocabra/profiles/{pid}/runtime-presets", candidate
                    )
                    break
                except CloudError as exc:
                    # No cabe (400) o el nodo lo rechaza: se prueba el siguiente.
                    # Sin ninguno el modelo puede no caber, pero eso lo dirá al
                    # medirlo; no se pierde por esto el resto de su preparación.
                    logger.warning(
                        "cloud_preload_pod_preset_failed",
                        profile=pid,
                        preset=candidate.get("context_mode"),
                        error=str(exc),
                    )
        return True
    raise CloudError(f"Paso desconocido: {kind}", 500)


async def _node_json(fm: Any, peer: Any, method: str, path: str, body: dict) -> Any:
    resp = await fm.proxy_raw(
        peer, method, path, json.dumps(body).encode(), {"content-type": "application/json"}
    )
    try:
        text = (await resp.aread()).decode(errors="replace")
    finally:
        await resp.aclose()
    if resp.status_code >= 400:
        raise CloudError(f"El nodo rechazó {method} {path}: {text[:200]}", 502)
    try:
        return json.loads(text) if text else None
    except ValueError:
        return None


async def _restart_stalled_download(fm: Any, peer: Any, item: dict, job: dict) -> None:
    """Una descarga que no avanza: se cancela y se vuelve a pedir (o se da por fallida).

    En una batería, dos descargas se quedaron al 0 % más de 90 minutos en dos
    pods a la vez, sin fallar ni avanzar, y la ejecución acabó por tiempo.
    Lo que dice el nodo de ese trabajo se guarda para poder diagnosticarlo.
    """
    snapshot = {
        k: job.get(k) for k in ("status", "progress_pct", "error", "started_at", "created_at")
    }
    logger.warning(
        "cloud_preload_download_stalled",
        node=getattr(peer, "name", None),
        model=item.get("model_id"),
        job=snapshot,
    )
    cancel = await fm.proxy_raw(peer, "DELETE", f"/ocabra/downloads/{item['job_id']}", b"")
    try:
        await cancel.aread()
    finally:
        await cancel.aclose()
    retries = int(item.get("stall_retries") or 0)
    minutes = DOWNLOAD_STALL_S // 60
    if retries >= DOWNLOAD_STALL_RETRIES:
        raise CloudError(
            f"La descarga no avanzó en {minutes} min ({retries + 1} veces; el nodo la "
            f"tenía «{job.get('status')}» al {job.get('progress_pct') or 0} %)",
            502,
        )
    for key in ("steps", "step", "job_id", "progress", "progress_at"):
        item.pop(key, None)
    item.update(
        status="pending",
        phase=f"descarga parada {minutes} min: se vuelve a pedir",
        stall_retries=retries + 1,
        last_stall=snapshot,
    )


async def _poll_step(fm: Any, peer: Any, item: dict, tasks: dict, key: tuple) -> bool:
    """Check the item's running step. ``True`` once it is done."""
    step = item["steps"][item["step"]]
    kind = step["kind"]
    if kind == "backend":
        resp = await fm.proxy_get(peer, f"/ocabra/backends/{step['backend']}")
        if resp.status_code >= 400:
            raise CloudError(f"No se pudo consultar la instalación: {resp.text[:200]}", 502)
        state = resp.json()
        status = state.get("install_status")
        if status == "installed":
            return True
        if status == "error":
            raise CloudError(
                f"Falló la instalación de {step['backend']}: {state.get('error')}", 502
            )
        if status == "not_installed":
            # Lost (the node restarted mid-install): ask again.
            return await _start_step(fm, peer, item, tasks, key)
        if state.get("install_progress") is not None:
            item["progress"] = round(float(state["install_progress"]), 1)
        return False
    if kind == "download":
        resp = await fm.proxy_get(peer, f"/ocabra/downloads/{item['job_id']}")
        if resp.status_code >= 400:
            raise CloudError(f"No se pudo consultar la descarga: {resp.text[:200]}", 502)
        job = resp.json()
        progress = round(float(job.get("progress_pct") or 0), 1)
        now = time.time()
        if progress > float(item.get("progress") or 0) or not item.get("progress_at"):
            item["progress_at"] = now
        item["progress"] = progress
        if job.get("status") in ("failed", "error", "cancelled"):
            raise CloudError(f"La descarga falló: {job.get('error') or job.get('status')}", 502)
        if job.get("status") == "completed":
            return True
        if now - float(item["progress_at"]) > DOWNLOAD_STALL_S:
            await _restart_stalled_download(fm, peer, item, job)
        return False
    if kind == "profile":
        task = tasks.get(key)
        if task is None:
            return await _start_step(fm, peer, item, tasks, key)
        if not task.done():
            return False
        tasks.pop(key, None)
        task.result()  # un error del nodo sube como CloudError
        return True
    if kind == "load":
        task = tasks.get(key)
        if task is None:
            # Lost across a restart: ask again (loading an already loaded
            # model is a no-op on the node).
            tasks[key] = _load_task(fm, peer, item["node_model_id"])
            return False
        if not task.done():
            return False
        tasks.pop(key, None)
        resp = task.result()
        data = resp.json() if resp.content else {}
        if resp.status_code >= 400 or data.get("status") != "loaded":
            detail = data.get("detail") or data.get("error_message") or resp.text[:200]
            # Someone loaded it by hand meanwhile (the panel of the node):
            # that is what we wanted.
            if "already loaded" in str(detail).lower():
                return True
            raise CloudError(f"No se pudo cargar: {detail}", 502)
        return True
    return True


async def drive(
    fm: Any, peer: Any, items: list[dict[str, Any]], tasks: dict
) -> list[dict[str, Any]]:
    """Advance the preload one tick. Returns the updated list.

    Manual preloads are serial. Download-only benchmark items can occupy
    two slots; a finished download frees its slot in this same tick. Steps that
    finish immediately (backend already installed, model already registered)
    chain within the same tick; loads can take minutes, so they run as
    background tasks tracked in *tasks*.
    """
    items = [dict(i) for i in items]
    running = [i for i in items if i["status"] in ACTIVE]
    pending = [i for i in items if i["status"] == "pending"]
    # Benchmark: no more models on the pod's disk than the one being measured
    # and the next ones. Downloading the whole battery ahead filled a 100 GB
    # pod before the first model was measured (and freed).
    on_disk = sum(
        1 for i in items if i.get("benchmark_prefetch") and i["status"] in ("ready", "loaded")
    )
    in_flight = sum(1 for i in running if i.get("benchmark_prefetch"))
    occupied = 0
    for item in running + pending:
        parallel = item.get("benchmark_prefetch")
        if occupied and (not parallel or occupied >= 2):
            break
        if parallel and item["status"] == "pending":
            if on_disk + in_flight >= PREFETCH_ON_DISK:
                break
            in_flight += 1
        await _drive_item(fm, peer, item, tasks)
        if not parallel:
            break
        if item["status"] in (*ACTIVE, "pending"):
            occupied += 1
    return items


async def _drive_item(fm: Any, peer: Any, active: dict, tasks: dict) -> None:
    key = (peer.peer_id, active["model_id"])
    before = copy.deepcopy(active)
    try:
        if active["status"] == "pending" or "steps" not in active:
            if active.get("recipe_steps"):
                # A recipe captured from a pod (core/cloud/recipes.py): its
                # own steps, no model of ours behind it.
                plan = {
                    "steps": copy.deepcopy(active["recipe_steps"]),
                    "node_model_id": active["model_id"],
                }
            else:
                rows = await replication_rows(fm.session_factory, [active["model_id"]])
                found = rows.get(active["model_id"])
                if found is None:
                    raise CloudError("El modelo ya no existe aquí", 400)
                row, backend = found
                plan = await asyncio.to_thread(
                    plan_replication,
                    row,
                    _node_gpu_total(peer),
                    None,
                    backend,
                    gpus=_node_gpu_indices(peer),
                )
                need = plan.get("min_node_version")
                have = _node_version(peer)
                if need and have is not None and have < tuple(need):
                    raise CloudError(
                        "El nodo es de una versión anterior que no sabe copiar este modelo "
                        f"(tiene {'.'.join(map(str, have))}); lánzalo de nuevo con la imagen actual",
                        409,
                    )
            steps = plan["steps"]
            if not active.get("recipe_steps"):
                steps = with_defaults_step(
                    steps,
                    await hub_request_defaults(fm.session_factory, str(row.model_id))
                    if backend is None
                    else None,
                    pod_preset(row) if (backend or str(row.backend_type)) != "ollama" else None,
                    await hub_default_backend(fm.session_factory, row) if backend is None else None,
                )
            if active.get("extra_profiles"):
                # Perfiles de la batería que no son el de por defecto (un LoRA
                # entrenado aquí): se crean en el nodo, con su fichero, antes
                # de cargar.
                load = next((i for i, s in enumerate(steps) if s.get("kind") == "load"), len(steps))
                extra = [
                    {"kind": "profile", "profile": spec, "label": f"perfil {spec['profile_id']}"}
                    for spec in active["extra_profiles"]
                ]
                steps = [*steps[:load], *extra, *steps[load:]]
            if active.get("load") is False:
                # «Solo descargar»: on the node, ready, loaded when asked for.
                steps = [s for s in steps if s["kind"] != "load"]
            active.update(steps=steps, step=0, node_model_id=plan["node_model_id"])
            done = await _start_step(fm, peer, active, tasks, key)
        else:
            done = await _poll_step(fm, peer, active, tasks, key)
        while done:
            active["step"] += 1
            if active["step"] >= len(active["steps"]):
                if active.get("benchmark_prefetch"):
                    model = active["node_model_id"]
                    response = await fm.proxy_get(peer, f"/ocabra/models/{model}")
                    if response.status_code != 200:
                        raise CloudError(f"El modelo descargado no está registrado: {model}", 502)
                active.update(
                    status="loaded" if active.get("load") is not False else "ready", phase=None
                )
                active.pop("progress", None)
                break
            done = await _start_step(fm, peer, active, tasks, key)
    except (httpx.TransportError, httpx.TimeoutException) as exc:
        # El túnel se reconecta (p. ej. al rotar la conexión) y la petición en
        # vuelo cae con «federation tunnel closed». No es un fallo del modelo:
        # se deja el elemento como estaba y se reintenta en la próxima pasada.
        failures = int(before.get("transient_failures") or 0) + 1
        if failures >= MAX_TRANSIENT_FAILURES:
            tasks.pop(key, None)
            active.update(
                status="error",
                error=f"el nodo no respondió {failures} veces seguidas: {exc}"[:300],
            )
        else:
            active.clear()
            active.update(before, transient_failures=failures, last_transient_error=str(exc)[:200])
        return
    except Exception as exc:  # noqa: BLE001 — one model failing must not stop the rest
        tasks.pop(key, None)
        if active.get("benchmark_prefetch") and any(m in str(exc) for m in DISK_FULL_MARKS):
            # En una batería se borran los modelos ya medidos, así que se
            # vuelve a intentar cuando haya sitio (lo que quedó a medias lo
            # retoma o lo pisa la descarga siguiente).
            active.clear()
            active.update(
                {k: v for k, v in before.items() if k not in ("steps", "step", "job_id")},
                status="pending",
                phase="esperando espacio en disco",
                waiting_disk=True,
            )
            return
        active.update(status="error", error=str(exc)[:300])
        return
    active.pop("waiting_disk", None)
    active.pop("transient_failures", None)
    active.pop("last_transient_error", None)


async def replicable_models(
    session_factory: Any, model_manager: Any = None
) -> list[dict[str, Any]]:
    """Our models that a cloud node could carry, with why not when it can't.

    Loaded ones first (what is in use here is what you'd want more of), then
    by name. Uses the same rule as the preload itself, so the UI never offers
    something the launch would reject.
    """
    import sqlalchemy as sa

    from ocabra.core.model_ref import LLAMA_CPP_FAMILY
    from ocabra.db.model_config import ModelConfig

    async with session_factory() as session:
        rows = (
            (
                await session.execute(
                    sa.select(ModelConfig).where(
                        ModelConfig.backend_type.in_((*LLAMA_CPP_FAMILY, *REPLICABLE_BACKENDS))
                    )
                )
            )
            .scalars()
            .all()
        )
    states: dict[str, Any] = {}
    if model_manager is not None:
        try:
            for st in await model_manager.list_states():
                states[st.model_id] = st
        except Exception:  # noqa: BLE001 — sizes/status are a nicety
            states = {}

    def _plans() -> list[tuple[dict | None, str | None]]:
        out_: list[tuple[dict | None, str | None]] = []
        for row in rows:
            try:
                out_.append((plan_replication(row, None), None))
            except CloudError as exc:
                out_.append((None, str(exc)))
        return out_

    plans = await asyncio.to_thread(_plans)
    # ModelState carries no size: the Models API works it out per model.
    sizes: dict[str, int | None] = {}
    try:
        from ocabra.api.internal.models import _resolve_disk_size_bytes

        for mid, st in states.items():
            if str(getattr(st, "backend_type", "")) in LLAMA_CPP_FAMILY:
                sizes[mid] = await _resolve_disk_size_bytes(st, {})
    except Exception:  # noqa: BLE001 — sizes are a nicety
        pass
    out = []
    for row, (plan, reason) in zip(rows, plans, strict=True):
        st = states.get(row.model_id)
        replicable = plan is not None
        status = getattr(getattr(st, "status", None), "value", None)
        out.append(
            {
                "model_id": row.model_id,
                "display_name": getattr(st, "display_name", None)
                or row.display_name
                or row.model_id,
                "backend_type": str(row.backend_type),
                # What the node will download (diffusers: only the files we
                # use, not the whole repo), else what it takes on our disk.
                "size_bytes": (plan or {}).get("size_bytes") or sizes.get(row.model_id),
                "loaded": status == "loaded",
                "replicable": replicable,
                "reason": reason,
            }
        )
    out.sort(key=lambda m: (not m["replicable"], not m["loaded"], m["display_name"].lower()))
    return out
