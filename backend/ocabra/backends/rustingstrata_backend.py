"""RustingStrata: pure-Rust GGUF engine for MoE models larger than the VRAM.

Uses RustingStrata by Vasyl Trefilov (https://github.com/RustingStudio/RustingStrata,
RustingStrata License 1.0, shipped next to the binary by the installer).

One ``rustingstrata serve`` process per model, on a private port, with its own
API key. The engine fills the free VRAM of its GPU with expert slots and runs
the rest on the CPU. With a VRAM budget, oCabra sizes the expert slots with
``STRATA_EXPERT_MB`` = budget − the fixed part (dense weights, state, K/V,
prefill buffers, CUDA context), so the worker takes what the scheduler admitted
and not the whole card. ``--vram-margin`` is not used for that: the engine
keeps it as a floor for every later allocation, so another model loading on
the same card made every request fail with "out of memory" (2026-12-21).
The fixed part is estimated from the GGUF the first time and learnt exactly
from the engine's own report ("GPU memory: N MB for weights and state").

Without a budget set by hand (``vram_budget_mb``), the model manager sizes one
at load time (``ModelManager._rustingstrata_auto_budget``): what is free now,
evicting oCabra's models only to reach the old 6144 MB (or the model's
minimum), never to fill the card, and no more than the model can use (buffer
and foreign processes such as a desktop always out). It passes it as
``_auto_vram_budget_mb``; admission asks for that figure. Before, the declared
need was a fixed 6144 MB, which a 6 GB card with a desktop (Mapache: 909 MB
in use, 4723 free) could never admit (backends#51).

GPU runtime: CUDA on NVIDIA (kernels built by NVRTC, which the installer
bundles), Vulkan on AMD with the Mesa RADV a llama.cpp Vulkan package already
carries, or the HIP path when asked for. No GPU: ``--fast-cpu``.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import signal
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog

from ocabra.backends._health_http import health_client
from ocabra.backends.base import (
    BackendCapabilities,
    BackendInstallSpec,
    BackendInterface,
    ModalityType,
    WorkerInfo,
)

logger = structlog.get_logger(__name__)

BACKEND_TYPE = "rustingstrata"
_STARTUP_TIMEOUT_S = 600
_SHUTDOWN_TIMEOUT_S = 30
_DEFAULT_CTX = 32768
#: Never ask for a smaller margin: the engine documents 128 MB as running out of memory.
_MIN_MARGIN_MB = 256
#: Driver context and allocator slack outside what the engine reports (measured 177 on a 3060).
_CONTEXT_MB = 256
#: First-load allowance for K/V and prefill buffers (Qwen4-35B-A3B at 32k q8: 340 + 1214).
_FIRST_LOAD_CACHE_MB = 1600
#: Smallest expert pool asked for: the engine treats an unset budget as "all free VRAM".
_MIN_EXPERT_MB = 64
# The two halves of the load report, read apart: they need not share a line.
_GPU_FIXED = re.compile(r"GPU memory: (?P<mb>\d+) MB for weights and state")
_GPU_EXPERTS = re.compile(r"experts on the GPU in (?P<mb>\d+) MB")
#: VRAM declared when the model sets no budget and none was sized for it yet
#: (no GPU manager; the load path always sizes one, see ``AUTO_BUDGET_KEY``).
#: Also how far a load without a budget evicts other models to grow: past
#: this it takes only what is already free (backends#51).
_FALLBACK_ESTIMATE_MB = 6144
FALLBACK_ESTIMATE_MB = _FALLBACK_ESTIMATE_MB
#: Budget the model manager sized from the free VRAM (not set by the user).
AUTO_BUDGET_KEY = "_auto_vram_budget_mb"
_KV_TYPES = {
    "f16",
    "q8",
    "q5",
    "q4",
    "q2",
    "turbo4",
    "turbo4-3",
    "turbo4-2",
    "turbo3",
    "turbo2",
    "turbo3-2",
}
_GPU_BACKENDS = {"auto", "cuda", "vulkan", "hip"}


@dataclass
class _Worker:
    process: asyncio.subprocess.Process
    port: int
    log_file: Any
    log_path: Path
    api_key: str
    alias: str
    options: dict[str, Any]
    command: list[str] = field(default_factory=list)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value) if value is not None and value != "" else None
    except (TypeError, ValueError):
        return None


def _llama_vulkan_driver_env() -> dict[str, str]:
    """Mesa RADV from an installed llama.cpp Vulkan package (see
    llama_fit.vulkan_driver_env): the api image carries no Vulkan driver for
    AMD cards of its own."""
    from ocabra.config import settings
    from ocabra.core import llama_fit
    from ocabra.core.backend_installer import read_backend_metadata

    for name in ("llamacpp_mks", "llama_cpp"):
        meta = read_backend_metadata(settings.backends_dir, name) or {}
        server = (meta.get("extra_bins") or {}).get("server")
        env = llama_fit.vulkan_driver_env(server) if server else {}
        if env:
            return env
    return {}


class RustingStrataBackend(BackendInterface):
    """Run ``rustingstrata serve`` for one GGUF under oCabra's lifecycle."""

    def __init__(self, gpu_manager: Any = None) -> None:
        self._processes: dict[str, _Worker] = {}
        self._gpu_manager = gpu_manager

    @classmethod
    def supported_modalities(cls) -> set[ModalityType]:
        return {ModalityType.TEXT_GENERATION}

    @property
    def install_spec(self) -> BackendInstallSpec:
        return BackendInstallSpec(
            post_install_script="backend/scripts/install_rustingstrata.sh",
            extra_bins={"server": "bin/rustingstrata"},
            include_core_runtime=False,
            estimated_size_mb=150,
            display_name="RustingStrata",
            description=(
                "Motor GGUF en Rust para MoE más grandes que la VRAM: expertos en la GPU "
                "y el resto en la CPU a la vez, MTP, servidor compatible con OpenAI. "
                "CUDA (NVRTC incluido) o Vulkan (AMD). Uses RustingStrata by Vasyl Trefilov."
            ),
            tags=["LLM", "GPU", "CUDA", "Vulkan", "MoE"],
        )

    # ── options ─────────────────────────────────────────────────

    @staticmethod
    def _options(extra: dict[str, Any] | None) -> dict[str, Any]:
        value = (extra or {}).get(BACKEND_TYPE)
        return dict(value) if isinstance(value, dict) else {}

    @staticmethod
    def _binary(options: dict[str, Any]) -> Path:
        from ocabra.config import settings
        from ocabra.core.backend_installer import read_backend_metadata

        if options.get("binary"):
            return Path(str(options["binary"]))
        meta = read_backend_metadata(settings.backends_dir, BACKEND_TYPE) or {}
        server = (meta.get("extra_bins") or {}).get("server")
        if server:
            return Path(server)
        return Path(settings.backends_dir) / BACKEND_TYPE / "bin" / "rustingstrata"

    def _gpu_runtime(self, options: dict[str, Any], gpu_indices: list[int]) -> str:
        """``cuda``, ``vulkan``, ``hip`` or ``cpu`` for this load."""
        if not gpu_indices:
            return "cpu"
        wanted = str(options.get("gpu_backend") or "auto").lower()
        if wanted in {"cuda", "vulkan", "hip"}:
            return wanted
        vendor = getattr(self._gpu_manager, "vendor", None)
        return "vulkan" if vendor == "amd" else "cuda"

    @staticmethod
    def _fixed_key(options: dict[str, Any]) -> str:
        """What the fixed VRAM part depends on, as the learnt-figures cache key."""
        parts = [
            str(options.get(k) or "")
            for k in (
                "model_path",
                "ctx_size",
                "kv_cache_type",
                "parallel_slots",
                "mtp",
                "mtp_model_path",
                "mmproj_path",
                "mmproj_model_id",
                "chunk",
            )
        ]
        return "|".join(parts)

    def _fixed_mb(self, options: dict[str, Any], state_dir: Path) -> tuple[int, bool]:
        """``(MB, learnt)``: the non-expert VRAM of this configuration, from an
        earlier load's report or estimated from the GGUF."""
        learnt = _read_json(state_dir / "fixed-mb.json").get(self._fixed_key(options))
        if isinstance(learnt, int) and learnt > 0:
            return learnt + _CONTEXT_MB, True
        from ocabra.core.host_memory import gguf_dense_and_expert_mb

        dense, _experts = gguf_dense_and_expert_mb(options.get("model_path"))
        return dense + _FIRST_LOAD_CACHE_MB + _CONTEXT_MB, False

    @staticmethod
    def user_budget_mb(extra_config: dict | None) -> int | None:
        """The VRAM budget set by hand for this model, if any."""
        return (
            _int_or_none(RustingStrataBackend._options(extra_config).get("vram_budget_mb")) or None
        )

    async def vram_bounds_mb(self, extra_config: dict | None) -> tuple[int, int | None]:
        """``(least, most)`` VRAM this configuration can use. Least: its fixed
        part (dense weights, state, K/V, buffers, driver context) plus the
        smallest expert pool. Most: the fixed part plus every expert, or None
        when the GGUF does not say how much the experts weigh."""
        options = self._options(extra_config)

        def _read() -> tuple[int, int]:
            from ocabra.core.host_memory import gguf_dense_and_expert_mb

            fixed, _ = self._fixed_mb(options, self._state_dir(options))
            _dense, experts = gguf_dense_and_expert_mb(options.get("model_path"))
            return fixed, experts

        fixed, experts = await asyncio.to_thread(_read)
        return fixed + _MIN_EXPERT_MB, (fixed + experts if experts > 0 else None)

    def _expert_budget_mb(self, options: dict[str, Any], state_dir: Path) -> int | None:
        """``STRATA_EXPERT_MB`` for the model's VRAM budget (the user's, else
        the one sized at load time), or None (no budget)."""
        budget = _int_or_none(options.get("vram_budget_mb")) or _int_or_none(
            options.get(AUTO_BUDGET_KEY)
        )
        if not budget:
            return None
        fixed, _ = self._fixed_mb(options, state_dir)
        return max(_MIN_EXPERT_MB, budget - fixed)

    def build_command(
        self,
        model_id: str,
        options: dict[str, Any],
        *,
        port: int,
        api_key: str,
        runtime: str,
        binary: Path,
    ) -> list[str]:
        """``rustingstrata serve`` arguments for one model (pure: tests use it)."""
        model_path = str(options.get("model_path") or "")
        ctx = _int_or_none(options.get("ctx_size")) or _DEFAULT_CTX
        parallel = max(1, _int_or_none(options.get("parallel_slots")) or 1)
        cmd = [
            str(binary),
            "serve",
            "--model",
            model_path,
            "--addr",
            f"127.0.0.1:{port}",
            "--api-key",
            api_key,
            "--alias",
            self._alias(model_id),
            "--no-webui",
            "--ctx",
            str(ctx),
            "--parallel",
            str(parallel),
        ]
        if runtime == "cpu":
            cmd.append("--fast-cpu")
        else:
            # The process sees one device: CUDA by CUDA_VISIBLE_DEVICES, HIP by
            # HIP_VISIBLE_DEVICES; Vulkan lists every card, so it is named.
            device = options.get("_vulkan_device", 0) if runtime == "vulkan" else 0
            cmd += ["--gpu", "--backend", runtime, "--device", str(device)]
            margin = _int_or_none(options.get("vram_margin_mb"))
            if margin is not None:  # a floor for every allocation: only by hand
                cmd += ["--vram-margin", str(max(_MIN_MARGIN_MB, margin))]
        kv = str(options.get("kv_cache_type") or "q8").lower()
        if kv in _KV_TYPES:
            cmd += ["--kv", kv]
        mmproj = options.get("mmproj_path") or options.get("mmproj_model_id")
        if mmproj:
            cmd += ["--mmproj", str(mmproj)]
        mtp = _int_or_none(options.get("mtp"))
        if mtp is not None and parallel == 1:  # the engine turns drafts off with --parallel
            cmd += ["--mtp", str(mtp)]
        for flag, key in (
            ("--ple", "ple_path"),
            ("--mtp-model", "mtp_model_path"),
            ("--chunk", "chunk"),
            ("--threads", "threads"),
            ("--cache-ram", "cache_ram_mb"),
            ("--max-tokens", "max_tokens"),
            ("--reasoning-effort", "reasoning_effort"),
        ):
            value = options.get(key)
            if value not in (None, ""):
                cmd += [flag, str(value)]
        if options.get("think") is False:
            cmd += ["--think", "false"]
        extra_args = options.get("extra_args")
        if isinstance(extra_args, list):
            cmd += [str(a) for a in extra_args]
        return cmd

    @staticmethod
    def _alias(model_id: str) -> str:
        return model_id.replace("/", "__").replace(":", "_")

    @staticmethod
    def _state_dir(options: dict[str, Any]) -> Path:
        from ocabra.config import settings

        default = Path(settings.backends_dir) / BACKEND_TYPE / "state"
        return Path(str(options.get("state_dir") or default))

    def _environment(
        self, options: dict[str, Any], runtime: str, gpu_indices: list[int]
    ) -> dict[str, str]:
        env = dict(os.environ)
        state = self._state_dir(options)
        # Calibration, compiled CUDA kernels and expert profiles survive restarts.
        env["XDG_CACHE_HOME"] = str(state / "cache")
        env["XDG_DATA_HOME"] = str(state / "data")
        binary_dir = self._binary(options).parent
        nvrtc = sorted(binary_dir.glob("libnvrtc.so*"))
        if nvrtc:
            env["STRATA_NVRTC"] = str(
                next((p for p in nvrtc if p.name.startswith("libnvrtc.so.")), nvrtc[0])
            )
            env["LD_LIBRARY_PATH"] = str(binary_dir) + (
                f":{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else ""
            )
        if runtime == "cuda" and gpu_indices:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_indices[0])
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        elif runtime == "hip" and gpu_indices:
            from ocabra.core import amd_gpu

            env.update(amd_gpu.rocm_env([gpu_indices[0]]))
        elif runtime == "vulkan":
            env.update(_llama_vulkan_driver_env())
        return env

    # ── lifecycle ───────────────────────────────────────────────

    async def load(self, model_id: str, gpu_indices: list[int], **kwargs: Any) -> WorkerInfo:
        port = int(kwargs.get("port") or 0)
        if not port:
            raise ValueError("load() requires a port")
        if model_id in self._processes:
            raise RuntimeError(f"RustingStrata worker for {model_id!r} is already loaded")
        extra = kwargs.get("extra_config") or {}
        options = self._options(extra)
        model_path = Path(str(options.get("model_path") or ""))
        if not model_path.is_absolute() or not model_path.is_file():  # noqa: ASYNC240
            raise FileNotFoundError(
                "RustingStrata requires extra_config.rustingstrata.model_path: an absolute GGUF path"
            )
        binary = self._binary(options)
        if not binary.is_file():  # noqa: ASYNC240
            raise FileNotFoundError(
                f"RustingStrata is not installed ({binary}): install it from Backends"
            )
        gpus = [int(g) for g in gpu_indices][:1]
        runtime = self._gpu_runtime(options, gpus)
        state_dir = self._state_dir(options)
        expert_mb = None if runtime == "cpu" else self._expert_budget_mb(options, state_dir)
        if runtime == "vulkan":
            options["_vulkan_device"] = gpus[0]
        # Hex: a urlsafe key can start with "-" and the CLI reads it as a flag
        # ("unexpected argument '-n'", Mapache 2026-12-21).
        key = secrets.token_hex(32)
        cmd = self.build_command(
            model_id,
            options,
            port=port,
            api_key=key,
            runtime=runtime,
            binary=binary,
        )
        env = self._environment(options, runtime, gpus)
        if expert_mb is not None:
            env["STRATA_EXPERT_MB"] = str(expert_mb)
        for sub in ("cache", "data"):
            Path(env[f"XDG_{sub.upper()}_HOME"]).mkdir(parents=True, exist_ok=True)  # noqa: ASYNC240
        log_path = Path(tempfile.gettempdir()) / f"rustingstrata-worker-{self._alias(model_id)}.log"
        log_file = open(log_path, "ab")  # noqa: ASYNC230, SIM115 - worker lifetime
        try:
            process = await asyncio.create_subprocess_exec(
                *cmd, env=env, stdout=log_file, stderr=log_file, start_new_session=True
            )
        except BaseException:
            log_file.close()
            raise
        worker = _Worker(
            process=process,
            port=port,
            log_file=log_file,
            log_path=log_path,
            api_key=key,
            alias=self._alias(model_id),
            options={**options, "_runtime": runtime, "_expert_mb": expert_mb},
            command=[c if c != key else "***" for c in cmd],
        )
        self._processes[model_id] = worker
        logger.info(
            "rustingstrata_starting",
            model_id=model_id,
            port=port,
            gpu_indices=gpus,
            runtime=runtime,
            vram_budget_mb=options.get("vram_budget_mb"),
            auto_vram_budget_mb=options.get(AUTO_BUDGET_KEY),
            expert_mb=expert_mb,
        )
        try:
            await self._wait_for_startup(
                model_id, int(options.get("startup_timeout_s") or _STARTUP_TIMEOUT_S)
            )
        except BaseException:
            await self._kill_process(model_id)
            raise
        used = None
        if runtime != "cpu":
            used = self._learn_from_report(worker, state_dir)
        worker.options["_used_mb"] = used
        return WorkerInfo(
            backend_type=BACKEND_TYPE,
            model_id=model_id,
            gpu_indices=gpus,
            port=port,
            pid=process.pid or 0,
            vram_used_mb=used if used else await self.get_vram_estimate_mb(model_id, extra),
        )

    def _learn_from_report(self, worker: _Worker, state_dir: Path) -> int | None:
        """VRAM the engine says it took (its load report plus the driver
        context), and the fixed part saved so the next load sizes the experts
        exactly. None when the log has no report (an engine that changed it)."""
        tail = self._log_tail(worker, 200_000)
        # The log is appended across loads: the last report is this one.
        fixed_hits = list(_GPU_FIXED.finditer(tail))
        if not fixed_hits:
            logger.warning("rustingstrata_no_gpu_report", model=worker.alias)
            return None
        fixed = int(fixed_hits[-1]["mb"])
        expert_hits = list(_GPU_EXPERTS.finditer(tail, fixed_hits[-1].end()))
        if expert_hits:
            experts = int(expert_hits[-1]["mb"])
        else:  # no expert line: the pool it was given, if any
            experts = _int_or_none(worker.options.get("_expert_mb")) or 0
        path = state_dir / "fixed-mb.json"
        learnt = _read_json(path)
        key = self._fixed_key(worker.options)
        if learnt.get(key) != fixed:
            learnt[key] = fixed
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(learnt, indent=1))
            except OSError as exc:
                logger.warning("rustingstrata_fixed_mb_not_saved", error=str(exc))
        logger.info(
            "rustingstrata_gpu_memory", model=worker.alias, fixed_mb=fixed, experts_mb=experts
        )
        return fixed + experts + _CONTEXT_MB

    async def unload(self, model_id: str, *, endpoint_url: str | None = None) -> None:
        await self._kill_process(model_id, graceful=True)

    async def health_check(self, model_id: str) -> bool:
        worker = self._processes.get(model_id)
        if not worker or worker.process.returncode is not None:
            return False
        try:
            response = await health_client().get(
                f"http://127.0.0.1:{worker.port}/health", timeout=3.0
            )
            return response.status_code == 200
        except Exception:  # noqa: BLE001
            return False

    async def get_capabilities(self, model_id: str) -> BackendCapabilities:
        worker = self._processes.get(model_id)
        options = worker.options if worker else {}
        ctx = _int_or_none(options.get("ctx_size")) or _DEFAULT_CTX
        parallel = max(1, _int_or_none(options.get("parallel_slots")) or 1)
        return BackendCapabilities(
            chat=True,
            completion=False,
            tools=True,
            vision=bool(options.get("mmproj_path") or options.get("mmproj_model_id")),
            reasoning=True,
            streaming=True,
            context_length=ctx,
            native_context_length=_int_or_none(options.get("native_context_length")) or ctx,
            parallel_slots=parallel,
            kv_cache_shared=False,
            context_per_request=ctx,
        )

    async def get_vram_estimate_mb(self, model_id: str, extra_config: dict | None = None) -> int:
        worker = self._processes.get(model_id)
        if worker and worker.options.get("_used_mb"):
            return int(worker.options["_used_mb"])
        options = self._options(extra_config)
        return (
            _int_or_none(options.get("vram_budget_mb"))
            or _int_or_none(options.get(AUTO_BUDGET_KEY))
            or _FALLBACK_ESTIMATE_MB
        )

    def transform_request(self, model_id: str, path: str, body: dict) -> dict:
        """The engine switches models on an unknown name: always ask for its alias."""
        worker = self._processes.get(model_id)
        if worker is None or "model" not in body:
            return body
        return {**body, "model": worker.alias}

    def request_headers(self, model_id: str) -> dict[str, str]:
        worker = self._processes.get(model_id)
        return {"Authorization": f"Bearer {worker.api_key}"} if worker else {}

    def describe(self, model_id: str) -> dict[str, Any] | None:
        """Command line (key masked), runtime and log of a running worker."""
        worker = self._processes.get(model_id)
        if worker is None:
            return None
        return {
            "command": worker.command,
            "runtime": worker.options.get("_runtime"),
            "log": str(worker.log_path),
        }

    async def _wait_for_startup(self, model_id: str, timeout_s: int) -> None:
        worker = self._processes[model_id]
        deadline = asyncio.get_running_loop().time() + timeout_s
        while asyncio.get_running_loop().time() < deadline:
            if worker.process.returncode is not None:
                raise RuntimeError(
                    f"RustingStrata exited with {worker.process.returncode}: {self._log_tail(worker)}"
                )
            if await self.health_check(model_id):
                return
            await asyncio.sleep(1.0)
        raise TimeoutError(f"RustingStrata did not start in {timeout_s}s: {self._log_tail(worker)}")

    async def _kill_process(self, model_id: str, graceful: bool = False) -> None:
        worker = self._processes.pop(model_id, None)
        if worker is None:
            return
        process = worker.process
        try:
            if process.returncode is None:
                pgid = os.getpgid(process.pid)
                os.killpg(pgid, signal.SIGTERM if graceful else signal.SIGKILL)
                try:
                    await asyncio.wait_for(
                        process.wait(), timeout=_SHUTDOWN_TIMEOUT_S if graceful else 5
                    )
                except TimeoutError:
                    os.killpg(pgid, signal.SIGKILL)
                    await process.wait()
        except ProcessLookupError:
            pass
        finally:
            try:
                worker.log_file.close()
            except Exception:  # noqa: BLE001
                pass
            logger.info("rustingstrata_stopped", model_id=model_id)

    @staticmethod
    def _log_tail(worker: _Worker, limit: int = 4000) -> str:
        try:
            return worker.log_path.read_text(errors="replace")[-limit:]
        except OSError:
            return ""
