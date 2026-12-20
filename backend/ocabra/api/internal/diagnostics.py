"""Node diagnostics readable from the federation's remote panel.

* ``GET /ocabra/diagnostics/gpu``                 GPU/host/llama.cpp report
* ``GET /ocabra/diagnostics/worker-logs``         llama.cpp worker logs on this node
* ``GET /ocabra/diagnostics/worker-logs/{name}``  tail of one of them

All GET, so the hub can read them through the proxy with any of the remote
panel permissions (``federation_rules.remote_view_allowed``); locally they
need ``system_admin`` (host details: uid, groups, paths).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from ocabra.api._deps_auth import UserContext, require_role
from ocabra.config import settings
from ocabra.core import gpu_diagnostics

router = APIRouter(tags=["diagnostics"])


@router.get(
    "/diagnostics/gpu",
    summary="Why this node does or does not use its GPUs",
    description=(
        "GPU vendor and state, what the api container can reach (/dev/dri and "
        "its permissions, /dev/kfd, uid/groups, compose files), each installed "
        "llama.cpp build with what it sees (`llama-server --list-devices`), and "
        "`problems`: conclusions in words with what to do."
    ),
)
async def gpu_diagnostics_report(
    request: Request,
    _user: UserContext = Depends(require_role("system_admin")),
) -> dict:
    """GPU diagnostics of this node.

    Response: ``vendor`` (``nvidia``/``amd``/null), ``gpus``, ``hardware``,
    ``amdCards``, ``host`` (``kernel``, ``uid``, ``gid``, ``groups``,
    ``renderNodes`` [{path, gid, accessible}], ``kfd``, ``nvidiaDevices``,
    ``composeFile``), ``llamaBuilds`` [{backend, installed, version,
    installSource, ociRef, gpuRuntime, mesa, cuda, listDevices}] and
    ``problems`` (list of strings). Takes a few seconds: it starts each
    llama.cpp build once to list its devices.
    """
    return await gpu_diagnostics.collect(request.app.state.gpu_manager, settings.backends_dir)


@router.get(
    "/diagnostics/worker-logs",
    summary="llama.cpp worker logs on this node",
    description="Name, size and modification time of each llama.cpp worker log, newest first.",
)
async def list_worker_logs(
    _user: UserContext = Depends(require_role("system_admin")),
) -> list[dict]:
    """List worker logs.

    Response: ``[{name, sizeBytes, modified}]`` (``modified`` in epoch
    seconds). One log per model, rewritten on each load.
    """
    import asyncio

    return await asyncio.to_thread(gpu_diagnostics.worker_logs)


@router.get(
    "/diagnostics/worker-logs/{name}",
    summary="Tail of a llama.cpp worker log",
    description=(
        "The last `max_bytes` of one worker log (llama-server's own output: "
        "device selection, memory, load errors). The model's error message "
        "only keeps a few KB of it."
    ),
    response_class=PlainTextResponse,
    responses={404: {"description": "No such worker log"}},
)
async def get_worker_log(
    name: str,
    max_bytes: int = Query(262_144, ge=1024, le=4_194_304),
    _user: UserContext = Depends(require_role("system_admin")),
) -> PlainTextResponse:
    """Return the tail of a worker log.

    Parameters: ``name`` as listed by ``/diagnostics/worker-logs``;
    ``max_bytes`` (1 KB–4 MB, default 256 KB). Response: plain text.
    """
    import asyncio

    text = await asyncio.to_thread(gpu_diagnostics.read_worker_log, name, max_bytes)
    if text is None:
        raise HTTPException(status_code=404, detail=f"No worker log named {name!r}")
    return PlainTextResponse(text)
