"""POST /ocabra/3d/generate — image → 3D model (GLB) with the TRELLIS.2 service.

TRELLIS.2 runs as an interactive service (Services page, its own Gradio UI).
This endpoint drives that same service through Gradio's HTTP API so the
Playground (or any client) can use it without opening the Gradio page:

1. start the service if it is stopped (it loads its pipeline lazily and asks
   oCabra for the VRAM itself, see ``TRELLIS.2/server_app.py``);
2. upload the image (``/gradio_api/upload``);
3. call ``/_generate`` and follow its event stream until ``complete``;
4. download the GLB and return it.

Nothing is stored by oCabra: the image and the mesh only pass through.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Annotated, Any

import httpx
import structlog
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response

from ocabra.api._deps_auth import UserContext, require_role

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["3d"])

SERVICE_ID = "trellis2"
MAX_IMAGE_BYTES = 20 * 1024 * 1024
#: Cold start of the container (the image is large) plus its health check.
START_TIMEOUT_S = 300.0
#: One generation: pipeline load on first use + sampling + texture baking.
GENERATE_TIMEOUT_S = 900.0
_SECONDS_RE = re.compile(r"en ([0-9]+(?:\.[0-9]+)?)s")


def _client(timeout: float) -> httpx.AsyncClient:
    """HTTP client to the service (a seam for the tests)."""
    return httpx.AsyncClient(timeout=timeout)


async def _wait_alive(request: Request, base: str) -> None:
    """Start the service if needed and wait until it answers ``/health``."""
    sm = getattr(request.app.state, "service_manager", None)
    state = await sm.get_state(SERVICE_ID) if sm is not None else None
    if state is None:
        raise HTTPException(status_code=404, detail="The TRELLIS.2 service is not configured on this server")
    if not state.enabled:
        raise HTTPException(status_code=409, detail="The TRELLIS.2 service is disabled (Settings → Generation)")
    loop = asyncio.get_running_loop()
    deadline = loop.time() + START_TIMEOUT_S
    started = False
    async with _client(10.0) as client:
        while True:
            try:
                if (await client.get(f"{base}/health")).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if not started:
                try:
                    await sm.start_service(SERVICE_ID)
                except RuntimeError as exc:
                    raise HTTPException(status_code=409, detail=str(exc)) from exc
                started = True
            if loop.time() > deadline:
                raise HTTPException(
                    status_code=503,
                    detail="The TRELLIS.2 service did not start in time",
                    headers={"Retry-After": "30"},
                )
            await asyncio.sleep(3.0)


async def _follow_events(client: httpx.AsyncClient, url: str, on_progress=None) -> list[Any]:
    """Read a Gradio ``/gradio_api/call/...`` event stream until it ends.

    ``on_progress(label)`` gets the phase TRELLIS.2 publishes on every
    ``generating`` event (its «Estado» box: sampling 3/12, exporting…).
    """
    event = ""
    async with client.stream("GET", url) as stream:
        stream.raise_for_status()
        async for line in stream.aiter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = line[5:].strip()
                if event == "complete":
                    return json.loads(data)
                if event == "generating" and on_progress is not None:
                    try:
                        outputs = json.loads(data)
                    except ValueError:
                        continue
                    if isinstance(outputs, list) and len(outputs) > 1 and isinstance(outputs[1], str):
                        await on_progress(outputs[1])
                if event == "error":
                    detail = json.loads(data) if data and data != "null" else None
                    raise HTTPException(status_code=502, detail=f"TRELLIS.2: {detail or 'generation failed'}")
    raise HTTPException(status_code=502, detail="TRELLIS.2 closed the stream without a result")


@router.post(
    "/3d/generate",
    summary="Generate a 3D model (GLB) from an image",
    responses={
        200: {"content": {"model/gltf-binary": {}}, "description": "The GLB"},
        404: {"description": "TRELLIS.2 is not configured"},
        409: {"description": "TRELLIS.2 is disabled"},
        413: {"description": "Image larger than 20 MB"},
        502: {"description": "The service failed the generation"},
        503: {"description": "The service did not start in time"},
    },
)
async def generate_3d(
    request: Request,
    image: Annotated[UploadFile, File(description="Object photo (PNG/JPEG/WebP); background is removed")],
    seed: Annotated[int, Form()] = 1234,
    decimation_target: Annotated[int, Form(ge=100_000, le=1_000_000)] = 150_000,
    texture_size: Annotated[int, Form(ge=1024, le=4096)] = 1024,
    remesh_band: Annotated[float, Form(ge=1.0, le=4.0)] = 1.0,
    _user: UserContext = Depends(require_role("user")),
) -> Response:
    """Turn one image of an object into a textured 3D model with TRELLIS.2.

    Starts the TRELLIS.2 service if it is stopped (the first call can take a
    few minutes: container start, then the pipeline loads on the GPU) and
    waits for the generation: a few minutes of GPU sampling, then the mesh
    export on CPU (several minutes, more with more faces).

    Args:
        image: The object, ideally centred on a plain background.
        seed: Random seed (same image + seed = same model).
        decimation_target: Faces of the final mesh (100k–1M, default 150k).
            The mesh export runs on CPU and grows with it: 500k took 25+ min,
            200k about 8.5 min (03/12).
        texture_size: Texture side in pixels (1024–4096, default 1024).
        remesh_band: Raise it (up to 4) if the mesh comes out with holes.

    Returns:
        The GLB (``model/gltf-binary``) with ``X-Ocabra-Seconds`` (generation
        time reported by the service).
    """
    payload = await image.read(MAX_IMAGE_BYTES + 1)
    if not payload:
        raise HTTPException(status_code=400, detail="Empty image")
    if len(payload) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image larger than 20 MB")

    from ocabra.config import settings

    base = settings.trellis2_base_url.rstrip("/")
    await _wait_alive(request, base)
    sm = request.app.state.service_manager
    await sm.touch(SERVICE_ID, detail="Preparando la generación 3D…")
    last = {"label": None}

    async def progress(label: str) -> None:
        # Each phase goes to the service state: the Services page and the
        # Playground show it, and the activity keeps the idle reaper away
        # (03/12: it tried to unload TRELLIS.2 mid-generation, CPU export).
        if label == last["label"]:
            return
        last["label"] = label
        await sm.touch(SERVICE_ID, runtime_loaded=True, detail=label)

    async with _client(GENERATE_TIMEOUT_S) as client:
        try:
            up = await client.post(
                f"{base}/gradio_api/upload",
                files={"files": (image.filename or "image.png", payload, image.content_type or "image/png")},
            )
            up.raise_for_status()
            path = up.json()[0]
            call = await client.post(
                f"{base}/gradio_api/call/_generate",
                json={
                    "data": [
                        {"path": path, "meta": {"_type": "gradio.FileData"}},
                        int(seed),
                        int(decimation_target),
                        int(texture_size),
                        float(remesh_band),
                    ]
                },
            )
            call.raise_for_status()
            event_id = call.json()["event_id"]
            result = await _follow_events(
                client, f"{base}/gradio_api/call/_generate/{event_id}", on_progress=progress
            )
            glb = result[0] if result else None
            glb_path = glb.get("path") if isinstance(glb, dict) else None
            if not glb_path:
                raise HTTPException(status_code=502, detail="TRELLIS.2 returned no model")
            mesh = await client.get(f"{base}/gradio_api/file={glb_path}")
            mesh.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("trellis2_generate_failed", error=str(exc))
            raise HTTPException(status_code=502, detail=f"TRELLIS.2 request failed: {exc}") from exc

    status = result[1] if len(result) > 1 and isinstance(result[1], str) else ""
    await sm.touch(SERVICE_ID, runtime_loaded=True, detail=status or "Modelo 3D generado")
    match = _SECONDS_RE.search(status)
    headers = {"Content-Disposition": 'inline; filename="model.glb"'}
    if match:
        headers["X-Ocabra-Seconds"] = match.group(1)
    return Response(content=mesh.content, media_type="model/gltf-binary", headers=headers)
