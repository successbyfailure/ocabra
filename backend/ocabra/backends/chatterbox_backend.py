"""Chatterbox TTS backend — launches chatterbox_worker.py as a subprocess."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import structlog

from ocabra.backends._health_http import health_client
from ocabra.backends.base import (
    BackendCapabilities,
    BackendInstallSpec,
    BackendInterface,
    ModalityType,
    WorkerInfo,
)
from ocabra.config import settings
from ocabra.core.backend_installer import venv_nvidia_ld_library_path

logger = structlog.get_logger(__name__)

WORKER_PATH = Path(__file__).resolve().parents[2] / "workers" / "chatterbox_worker.py"

# Chatterbox has no named speakers — voice cloning is done via voice_ref.
# Map all OpenAI voices to "default".
CHATTERBOX_VOICE_MAPPINGS: dict[str, str] = {
    "alloy": "default",
    "echo": "default",
    "fable": "default",
    "nova": "default",
    "onyx": "default",
    "shimmer": "default",
}

CHATTERBOX_LANGUAGES = [
    "en",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "nl",
    "pl",
    "ro",
    "hu",
    "cs",
    "el",
    "sv",
    "da",
    "fi",
    "bg",
    "hr",
    "sk",
    "sl",
    "lt",
    "lv",
    "et",
    "mt",
]

# Multilingüe: pico medido 3,5 GB en la 3060 (07/12); antes caía en los 8 GB
# genéricos y una petición «de fondo» no cabía en la VRAM libre.
KNOWN_VRAM_MB: dict[str, int] = {
    "chatterbox-turbo": 4096,
    "multilingual": 4608,
    "mtl": 4608,
}

FORMAT_CONTENT_TYPES: dict[str, str] = {
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
}


@dataclass
class _ChatterboxWorker:
    process: asyncio.subprocess.Process
    info: WorkerInfo
    log_file: Any | None = None


class ChatterboxBackend(BackendInterface):

    @classmethod
    def supported_modalities(cls) -> set[ModalityType]:
        return {ModalityType.AUDIO_SPEECH}

    @property
    def install_spec(self) -> BackendInstallSpec:
        """Declarative install spec for chatterbox (Bloque 15 Fase 2)."""

        return BackendInstallSpec(
            pip_packages=[
                "torch>=2.5",
                "torchaudio>=2.5",
                "chatterbox-tts>=0.1.7",
                "soundfile>=0.12",
                "numpy",
            ],
            pip_extra_index_urls=[
                "https://download.pytorch.org/whl/cu124",
            ],
            estimated_size_mb=4500,
            display_name="Chatterbox (Resemble AI)",
            description=(
                "Multilingual TTS with zero-shot voice cloning across 28 "
                "languages (Resemble AI Chatterbox)"
            ),
            tags=["TTS", "GPU", "CUDA"],
        )

    def __init__(self) -> None:
        self._workers: dict[str, _ChatterboxWorker] = {}

    def _resolve_python_bin(self) -> str:
        """Pick the python that should launch the chatterbox worker.

        Priority:
        1. ``<backends_dir>/chatterbox/metadata.json`` -> ``python_bin``
           (modular install via :class:`BackendInstaller`).
        2. ``settings.chatterbox_python_bin`` (legacy fat-image venv at
           ``/opt/chatterbox-venv``).
        3. :data:`sys.executable` as a final fallback.
        """

        try:
            meta_path = Path(settings.backends_dir) / "chatterbox" / "metadata.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                bin_path = meta.get("python_bin") if isinstance(meta, dict) else None
                if bin_path and Path(bin_path).is_file():
                    return str(bin_path)
        except (OSError, json.JSONDecodeError):
            pass

        legacy = settings.chatterbox_python_bin
        if legacy and Path(legacy).is_file():
            return str(legacy)
        return sys.executable

    async def load(self, model_id: str, gpu_indices: list[int], **kwargs: Any) -> WorkerInfo:
        existing = self._workers.get(model_id)
        if existing and existing.process.returncode is None:
            return existing.info

        if not WORKER_PATH.exists():
            raise FileNotFoundError(f"chatterbox_worker.py not found at '{WORKER_PATH}'")

        port = int(kwargs.get("port") or 0)
        if port == 0:
            raise ValueError("load() requires 'port' kwarg — assign via WorkerPool.assign_port()")

        python_bin = self._resolve_python_bin()
        if python_bin == sys.executable and not Path(settings.chatterbox_python_bin).is_file():  # noqa: ASYNC240 — solo metadatos (microsegundos); un to_thread costaria mas que la syscall
            logger.warning(
                "chatterbox_python_bin_missing",
                configured=settings.chatterbox_python_bin,
                fallback=python_bin,
            )

        env = os.environ.copy()
        env.update(kwargs.get("env", {}))
        env["PYTHONUNBUFFERED"] = "1"
        if gpu_indices:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_indices)
        if settings.hf_token:
            env.setdefault("HF_TOKEN", settings.hf_token)

        # Slim image needs the venv's CUDA libs on LD path (Deuda D14).
        nvidia_ld = venv_nvidia_ld_library_path(settings.backends_dir, "chatterbox")
        if nvidia_ld:
            existing = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{nvidia_ld}:{existing}" if existing else nvidia_ld

        log_path = _worker_log_path(model_id)
        log_file = open(log_path, "ab")  # noqa: SIM115, ASYNC230

        process = await asyncio.create_subprocess_exec(
            python_bin,
            str(WORKER_PATH),
            "--model-id",
            model_id,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--gpu-indices",
            ",".join(str(i) for i in gpu_indices),
            env=env,
            stdout=log_file,
            stderr=log_file,
        )

        info = WorkerInfo(
            backend_type="chatterbox",
            model_id=model_id,
            gpu_indices=gpu_indices,
            port=port,
            pid=process.pid,
            vram_used_mb=await self.get_vram_estimate_mb(model_id),
        )

        self._workers[model_id] = _ChatterboxWorker(process=process, info=info, log_file=log_file)

        if not await self._wait_until_healthy(model_id, timeout_s=300):
            await self.unload(model_id)
            raise RuntimeError(
                f"Chatterbox worker failed to start for model '{model_id}'. "
                f"Check logs at {log_path}"
            )

        logger.info(
            "chatterbox_worker_started",
            model_id=model_id,
            port=port,
            pid=process.pid,
        )
        return info

    async def unload(self, model_id: str) -> None:
        worker = self._workers.pop(model_id, None)
        if not worker:
            return
        process = worker.process
        try:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=15)
                except TimeoutError:
                    process.kill()
                    await process.wait()
        finally:
            if worker.log_file:
                try:
                    worker.log_file.close()
                except Exception:
                    pass

    async def health_check(self, model_id: str) -> bool:
        worker = self._workers.get(model_id)
        if not worker or worker.process.returncode is not None:
            return False
        try:
            client = health_client()
            r = await client.get(f"http://127.0.0.1:{worker.info.port}/health", timeout=3.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def get_capabilities(self, model_id: str) -> BackendCapabilities:
        return BackendCapabilities(tts=True, streaming=True)

    async def get_vram_estimate_mb(self, model_id: str, extra_config: dict | None = None) -> int:
        normalized = model_id.lower()
        for key, mb in KNOWN_VRAM_MB.items():
            if key in normalized:
                return mb
        # Full Chatterbox model
        if "chatterbox" in normalized:
            return 8192
        return 4096

    async def _wait_until_healthy(self, model_id: str, timeout_s: int = 300) -> bool:
        attempts = max(1, timeout_s * 2)
        for _ in range(attempts):
            if await self.health_check(model_id):
                return True
            worker = self._workers.get(model_id)
            if worker and worker.process.returncode is not None:
                return False
            await asyncio.sleep(0.5)
        return False


def _map_openai_voice(openai_voice: str) -> str:
    return CHATTERBOX_VOICE_MAPPINGS.get(openai_voice.lower(), "default")


def _content_type_for_format(response_format: str) -> str:
    return FORMAT_CONTENT_TYPES.get(response_format.lower(), "audio/mpeg")


def _worker_log_path(model_id: str) -> str:
    safe = model_id.replace("/", "__").replace(":", "_").replace(" ", "_")
    return f"/tmp/chatterbox-worker-{safe}.log"
