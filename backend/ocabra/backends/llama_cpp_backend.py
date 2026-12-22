from __future__ import annotations

import asyncio
import os
import signal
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
from ocabra.core import llama_fit
from ocabra.core import vram_planner as vp
from ocabra.core.backend_installer import read_backend_metadata
from ocabra.core.cpu_topology import available_physical_cores
from ocabra.core.model_manager_helpers import snake_to_camel
from ocabra.registry.local_scanner import parse_gguf_speculative_type

logger = structlog.get_logger(__name__)


_DEFAULT_TOTAL_LAYERS = 32
_DEFAULT_STARTUP_TIMEOUT_S = 30
_SHUTDOWN_TIMEOUT_S = 20
#: What a llama.cpp worker prints at start when this container lost its GPU.
_NO_CUDA_MARKS = ("no CUDA-capable device is detected", "failed to initialize CUDA")
_VISION_ACTIVATION_TIMEOUT_S = 60.0
#: llama-server waits for requests in flight before replacing the context, so
#: the call can take as long as the longest of them, plus ~0.1-0.3 s of work.
_LIVE_CONTEXT_TIMEOUT_S = 120.0
_WORKER_PATH = Path(__file__).resolve().parents[1] / "workers" / "llama_cpp_worker.py"
#: "tensor" splits every layer across the GPUs so they compute together, where
#: "layer" gives each GPU a range of layers and they take turns. llama.cpp
#: supports it per architecture (not flint, nemotron_h); see
#: llm_arch_supports_sm_tensor.
_VALID_SPLIT_MODES = {"layer", "row", "tensor", "none"}
_VALID_SPLIT_STRATEGIES = {"evenly", "favor_main"}
_VALID_VISION_MODES = {"enabled", "disabled", "on_demand"}


def _worker_log_path(model_id: str) -> str:
    safe = model_id.replace("/", "__").replace(":", "_").replace(" ", "_")
    return f"/tmp/llama-cpp-worker-{safe}.log"


@dataclass
class _LlamaCppWorker:
    process: asyncio.subprocess.Process
    port: int
    log_file: Any  # open file handle, stdout/stderr target — see load()


#: Per-GPU CUDA context that llama-fit-params leaves out of its projection.
_CUDA_CONTEXT_MB = 150
#: Up to this micro-batch llama-fit-params' compute buffer matches what
#: llama-server allocates; above it, it grows far faster than the real one.
_UBATCH_EXACT = 512
#: Share of the projected compute growth above ``_UBATCH_EXACT`` that is real.
#: Measured on the 3060 (2026-12-22, real VRAM after a 30k prompt, 512 → 2048):
#: qwen3:8b in VRAM 332/739 MB, qwen3-coder:30b with its experts in RAM
#: 400/921, Ornith-35B with its experts in RAM 276/1433. Half keeps the worst
#: of them covered; counting it all made the planner drop to ub 1024 and lose
#: prefill (Ornith 1299 → 704 t/s, backends#12).
_UBATCH_GROWTH_SHARE = 0.5


def _compose_visible_devices(
    preferred_gpu: list[int],
    disabled_gpus: list[int] | None,
    gpu_manager: Any | None = None,
) -> list[int]:
    """Compose the final list of GPU indices visible to the worker.

    Args:
        preferred_gpu: GPU indices assigned by the scheduler / caller. Order
            is preserved because llama.cpp interprets index 0 as the first
            visible device, which interacts with ``--main-gpu``.
        disabled_gpus: indices the user explicitly asked to keep free. They
            are removed from the result regardless of source.
        gpu_manager: optional GPU manager used to validate that disabled
            indices exist. The manager is read-only here; the function never
            mutates state and tolerates ``None`` so unit tests can omit it.

    Returns:
        The filtered list of GPU indices, preserving the input order.
    """

    blocked = set(disabled_gpus or ())
    if gpu_manager is not None and blocked:
        # Best-effort sanity check: silently drop indices the manager does
        # not know about so we never produce an empty CUDA_VISIBLE_DEVICES
        # by accident.
        known = getattr(gpu_manager, "_states", None)
        if isinstance(known, dict):
            blocked = {idx for idx in blocked if idx in known}
    return [idx for idx in preferred_gpu if idx not in blocked]


def moe_cache_split_mb(options: dict[str, Any], visible: list[int]) -> dict[int, int]:
    """MiB of ``--moe-cache-mib`` on each visible GPU.

    llama.cpp splits the cache among the GPUs like the layers: by
    ``tensor_split`` when it has one ratio per GPU, evenly otherwise, and all
    on the one GPU of a single-GPU load. Nothing without experts in RAM.
    """
    mib = int(options.get("moe_cache_mib") or 0)
    has_cpu_experts = bool(options.get("n_cpu_moe")) or "exps" in str(
        options.get("override_tensor") or ""
    )
    if mib <= 0 or not visible or not has_cpu_experts:
        return {}
    if len(visible) == 1 or str(options.get("split_mode") or "") == "none":
        return {visible[0]: mib}
    ratios = [float(r) for r in (options.get("tensor_split") or [])]
    if len(ratios) != len(visible) or sum(ratios) <= 0:
        ratios = [1.0] * len(visible)
    total = sum(ratios)
    return {g: int(mib * r / total) for g, r in zip(visible, ratios, strict=True)}


class LiveContextError(RuntimeError):
    """Changing a loaded worker's context in place did not happen."""


class LiveContextUnsupported(LiveContextError):
    """The worker's llama-server has no live context endpoint (upstream build)."""


class LiveContextBusy(LiveContextError):
    """Slots were still processing when the change was attempted."""


class LiveContextFailed(LiveContextError):
    """The new context could not be created; the worker restored the previous one."""


class LlamaCppBackend(BackendInterface):
    #: llama-server can recreate its context without reloading the weights
    #: (POST /props {"context"}). Only the Makespace fork implements it.
    SUPPORTS_LIVE_CONTEXT = False

    # ── Identity, overridden by LlamaCppMksBackend ───────────────────────
    # Reported in WorkerInfo and used to resolve this backend's own install
    # directory. Kept as class attributes rather than literals so the fork
    # subclass inherits every behaviour and overrides only what differs.
    # Keep in sync with the registration in main.py and with
    # ``ocabra.core.model_ref.LLAMA_CPP_FAMILY``.
    BACKEND_TYPE = "llama_cpp"
    BACKEND_DIR_NAME = "llama_cpp"
    # Last-resort binary when there is no modular install: the legacy
    # fat-image path. ``None`` means "no fallback" — the fork must come from
    # its own install, because falling back here would hand it upstream's
    # binary and make the A/B comparison meaningless without any error.
    LEGACY_SERVER_BIN_SETTING: str | None = "llama_cpp_server_bin"

    @classmethod
    def supported_modalities(cls) -> set[ModalityType]:
        return {ModalityType.TEXT_GENERATION, ModalityType.EMBEDDINGS}

    @property
    def install_spec(self) -> BackendInstallSpec:
        """Modular install spec for llama.cpp (Bloque 15 Fase 2).

        Native build: clones ggml-org/llama.cpp and runs cmake (CUDA-enabled
        when the host has the toolkit, CPU otherwise). The produced
        ``llama-server`` binary lives under ``<backend_dir>/bin/`` and is
        resolved at load time via ``_resolve_server_bin()``.
        """

        return BackendInstallSpec(
            apt_packages=[
                "build-essential",
                "cmake",
                "git",
                "ninja-build",
                "ca-certificates",
            ],
            git_repo="https://github.com/ggml-org/llama.cpp",
            git_ref="master",
            post_install_script="backend/scripts/install_llama_cpp.sh",
            extra_bins={"server": "bin/llama-server"},
            include_core_runtime=False,
            estimated_size_mb=300,
            display_name="llama.cpp",
            description=(
                "Native llama.cpp server with CUDA acceleration. Supports GGUF "
                "models for text generation and embeddings."
            ),
            tags=["LLM", "GGUF", "CUDA"],
        )

    def __init__(self, *, gpu_manager: Any | None = None) -> None:
        # Keyword-only (REF-04): every caller (main.py, tests) already passes
        # ``gpu_manager=``; this keeps construction uniform with the other
        # backends, which take no positional args, and forbids a stray
        # positional from binding the wrong thing.
        self._processes: dict[str, _LlamaCppWorker] = {}
        self._model_configs: dict[str, dict[str, Any]] = {}
        # The extra_config each worker was started with, so the VRAM reported
        # after the load comes from the same estimator as the one before it.
        self._load_extra_configs: dict[str, dict[str, Any]] = {}
        self._vision_active: set[str] = set()
        self._vision_locks: dict[str, asyncio.Lock] = {}
        self._gpu_manager = gpu_manager

    def set_gpu_manager(self, gpu_manager: Any) -> None:
        """Inject the :class:`~ocabra.core.gpu_manager.GPUManager`.

        The backend only reads VRAM totals to compute ``tensor_split`` ratios
        when ``split_strategy='evenly'``. It never mutates the manager.
        """

        self._gpu_manager = gpu_manager

    def _resolve_server_bin(self) -> str:
        """Pick the ``llama-server`` binary path.

        Priority:
        1. ``<backends_dir>/<BACKEND_DIR_NAME>/metadata.json`` ->
           ``extra_bins.server`` (modular install via
           :class:`BackendInstaller`).
        2. ``LEGACY_SERVER_BIN_SETTING`` (fat-image path), or
           :class:`FileNotFoundError` when that is ``None``.

        There used to be a higher-priority ``llama_cpp_custom_server_bin``
        setting: a workaround from before the Makespace fork was a backend of
        its own, when the only way to run a custom build was to point this
        backend at a hand-built tree. ``llamacpp_mks`` installs its own binary
        now, so the setting was removed (2026-11-06) rather than left as a
        second, silent way to swap the binary under either backend.
        """
        meta = read_backend_metadata(settings.backends_dir, self.BACKEND_DIR_NAME)
        if meta is not None:
            extra = meta.get("extra_bins") if isinstance(meta, dict) else None
            if isinstance(extra, dict):
                bin_path = extra.get("server")
                if bin_path and Path(bin_path).is_file():
                    return str(bin_path)
        if self.LEGACY_SERVER_BIN_SETTING is None:
            raise FileNotFoundError(
                f"Backend '{self.BACKEND_TYPE}' has no installed llama-server: "
                f"'{Path(settings.backends_dir) / self.BACKEND_DIR_NAME / 'metadata.json'}' "
                "is missing or has no extra_bins.server. Install the backend "
                "first — there is deliberately no fallback, since using the "
                "upstream binary here would silently serve the wrong build."
            )
        return getattr(settings, self.LEGACY_SERVER_BIN_SETTING)

    async def load(self, model_id: str, gpu_indices: list[int], **kwargs) -> WorkerInfo:
        port = int(kwargs.get("port") or 0)
        if port == 0:
            raise ValueError("load() requires 'port' kwarg — assign via WorkerPool.assign_port()")
        if not _WORKER_PATH.exists():
            raise FileNotFoundError(f"llama_cpp_worker.py not found at '{_WORKER_PATH}'")

        # A replacement worker must never inherit the hot-projector state of
        # a prior process with the same model id.
        self._vision_active.discard(model_id)
        self._vision_locks.pop(model_id, None)

        extra_config = kwargs.get("extra_config") or {}
        cmd, env, options, visible_gpus, _model_file = await self._build_launch(
            model_id, gpu_indices, port, extra_config
        )
        self._model_configs[model_id] = options
        self._load_extra_configs[model_id] = extra_config

        # No LD_LIBRARY_PATH of our own: llama-server is compiled in this image,
        # against the CUDA toolkit whose runtime the image registers with the
        # linker. Until v0.67.5 the workers borrowed cuBLAS/cudart from vLLM's
        # venv, so updating or removing vLLM silently changed llama.cpp.

        logger.info(
            "llama_cpp_starting",
            model_id=model_id,
            port=port,
            gpu_layers=options["gpu_layers"],
        )
        # stdout/stderr go to a real file, NOT asyncio.subprocess.PIPE.
        # Nothing was ever draining those pipes after startup (only a
        # one-shot 0.3s stderr peek on a crashed *startup*, never during
        # normal serving) — llama-server logs per-request/per-slot info by
        # default, and once the kernel pipe buffer (~64KB) fills up, the
        # next write() blocks the server process, wedging the entire
        # continuous-batching loop while /health keeps answering (it's a
        # separate, cheap code path) — alive, healthy-looking, zero GPU
        # util, every in-flight generation stuck until the 1500s timeout.
        # Prime suspect for the long-unconfirmed "Luis gemma4 hang"
        # (2026-10-25 on, recurred 2026-10-30): reproduced today — a
        # worker hung mid-serving, SIGTERM timed out, only SIGKILL worked,
        # exactly the profile of a process blocked in a write() syscall it
        # can't be interrupted out of. Mirrors the pattern already used in
        # piper_backend.py.
        log_path = _worker_log_path(model_id)
        log_file = open(log_path, "ab")  # noqa: ASYNC230, SIM115 — worker-lifetime handle
        process = await asyncio.create_subprocess_exec(
            *cmd,
            env=env,
            stdout=log_file,
            stderr=log_file,
        )
        self._processes[model_id] = _LlamaCppWorker(process=process, port=port, log_file=log_file)

        try:
            await self._wait_for_startup(
                model_id,
                port,
                timeout_s=int(options.get("startup_timeout_s") or _DEFAULT_STARTUP_TIMEOUT_S),
            )
        except BaseException:
            # ``CancelledError`` inherits directly from BaseException on
            # modern Python. A request cancelled while the model is still
            # health-checking must terminate the subprocess too; otherwise it
            # finishes loading after its owner disappeared and leaks VRAM.
            await self._kill_process(model_id)
            raise

        if options["vision_mode"] == "enabled":
            self._vision_active.add(model_id)

        vram_used_mb = await self.get_vram_estimate_mb(model_id)
        return WorkerInfo(
            backend_type=self.BACKEND_TYPE,
            model_id=model_id,
            gpu_indices=visible_gpus or gpu_indices,
            port=port,
            pid=process.pid or 0,
            vram_used_mb=vram_used_mb,
        )

    @staticmethod
    def _preview_path(resolver: Any, ref: str) -> Path:
        try:
            return resolver(ref)
        except Exception:
            return Path(f"<no encontrado: {ref}>")

    async def _discount_big_ubatch_compute(
        self,
        server_bin: Any,
        model_file: Any,
        visible: list[int],
        options: dict[str, Any],
        fit_args: list[str],
        projection: llama_fit.FitProjection,
    ) -> llama_fit.FitProjection:
        """Count only part of the compute growth above ``_UBATCH_EXACT``.

        Projects the same launch at ``-ub 512`` and keeps that compute plus
        ``_UBATCH_GROWTH_SHARE`` of what the bigger micro-batch adds. Without
        the second projection (tool failure) the first one stands.
        """
        try:
            ubatch = int(options.get("ubatch_size") or 0)
        except (TypeError, ValueError):
            return projection
        if ubatch <= _UBATCH_EXACT or "-ub" not in fit_args:
            return projection
        small_args = list(fit_args)
        small_args[small_args.index("-ub") + 1] = str(_UBATCH_EXACT)
        small = await llama_fit.project(
            server_bin, str(model_file), visible, small_args, options.get("tensor_split")
        )
        if small is None:
            return projection
        gpus: dict[int, dict[str, int]] = {}
        for gpu, parts in projection.gpus.items():
            parts = dict(parts)
            big = int(parts.get("compute") or 0)
            base = int((small.gpus.get(gpu) or {}).get("compute") or 0)
            if base and big > base:
                parts["compute"] = base + int((big - base) * _UBATCH_GROWTH_SHARE)
            gpus[gpu] = parts
        return llama_fit.FitProjection(gpus=gpus, host=dict(projection.host))

    async def project_memory(
        self,
        model_id: str,
        gpu_indices: list[int],
        extra_config: dict[str, Any],
    ) -> dict[str, Any] | None:
        """What a load with ``extra_config`` on ``gpu_indices`` would take, per
        GPU and in RAM, projected by llama.cpp itself (``llama-fit-params``).

        Mirrors ``_build_launch`` (same options, starting context, visible
        devices and split) so the projection matches the real launch. Adds
        what the tool does not see: a speculative draft and a vision
        projector loaded at start. Returns ``None`` when the tool or the
        weights are missing; callers then use the formula estimate.
        """
        try:
            model_file = self._resolve_model_file(model_id, extra_config)
        except Exception:  # noqa: BLE001 - no weights, no projection
            return None
        options = self._build_options(extra_config)
        section = extra_config.get("llama_cpp") if isinstance(extra_config, dict) else None
        launch = (
            self._to_int_or_none(section.get("launch_ctx_size"))
            if isinstance(section, dict)
            else None
        )
        if launch and options.get("ctx_size") and launch < int(options["ctx_size"]):
            options["ctx_size"] = launch
        visible = _compose_visible_devices(
            list(gpu_indices), options.get("disabled_gpus"), self._gpu_manager
        )
        if len(visible) > 1 and options.get("split_mode") == "none":
            options["split_mode"] = "layer"
        if (
            options.get("tensor_split") is None
            and options.get("split_strategy") == "evenly"
            and len(visible) > 1
        ):
            options["tensor_split"] = await self._compute_evenly_tensor_split(visible)
        if not visible:
            options["gpu_layers"] = 0
        try:
            server_bin = self._get_binary_path(options.get("runtime"))
        except Exception:  # noqa: BLE001
            return None
        fit_args = llama_fit.args_from_options(str(model_file), options)
        speculative = options.get("speculative")
        # The draft goes in the projection itself when the tool knows the
        # flags; otherwise it is estimated on top, below.
        draft_projected = False
        if (
            isinstance(speculative, dict)
            and speculative.get("spec_type")
            and await llama_fit.projects_speculative(server_bin)
        ):
            spec_args = await self._speculative_args(model_id, options)
            if spec_args:
                fit_args = [*fit_args, *spec_args]
                draft_projected = True
        projection = await llama_fit.project(
            server_bin,
            str(model_file),
            visible,
            fit_args,
            options.get("tensor_split"),
        )
        if projection is None and draft_projected:
            # Some drafts cannot be measured apart from the main context
            # (gemma4's MTP «Assistant» needs it as ctx_other): the tool exits
            # with an error. Project the main model alone and estimate the
            # draft on top, as with builds that do not know the flags.
            draft_projected = False
            projection = await llama_fit.project(
                server_bin,
                str(model_file),
                visible,
                llama_fit.args_from_options(str(model_file), options),
                options.get("tensor_split"),
            )
        if projection is None:
            return None
        projection = await self._discount_big_ubatch_compute(
            server_bin, model_file, visible, options, fit_args, projection
        )

        breakdown = {g: dict(parts) for g, parts in projection.gpus.items()}
        host_extras: dict[str, int] = {}
        # The draft and LoRA adapters go where llama.cpp puts its main device:
        # --main-gpu is an index into the visible devices. Counting them on the
        # first visible GPU hid 1.1 GB of MTP draft on the 3090 of
        # qwen3.8-flash-next-coder (main_gpu 1): the preview showed it fitting
        # and every load died allocating the draft's KV (2026-11-24).
        main = visible[0] if visible else None
        main_index = self._to_int_or_none(options.get("main_gpu"))
        if main_index is not None and 0 <= main_index < len(visible):
            main = visible[main_index]
        extras: dict[str, int] = {}
        if (
            not draft_projected
            and isinstance(speculative, dict)
            and speculative.get("spec_type")
            and main is not None
        ):
            slots = int(options.get("parallel_slots") or 1)
            # The table only has 1-3 slots measured; its per-slot fallback fell
            # ~1.1 GB short for qwen3.8 with 4 slots (projection 22.2 GB at 115k
            # vs 23.4 GB measured by its probe, 2026-11-16). Calibrated from
            # that one point; a context probe refines it per model.
            draft = vp.mtp_draft_overhead_mb(slots)
            if slots > 3:
                draft *= 1.5
            extras["draft"] = int(draft)
            draft_id = speculative.get("draft_model_id")
            draft_path = self._resolve_draft_model_path(str(draft_id)) if draft_id else None
            if draft_path is not None and not speculative.get("draft_cpu_moe"):
                try:
                    extras["draft"] += int(Path(draft_path).stat().st_size / 1048576)  # noqa: ASYNC240 — stat, microsegundos
                except OSError:
                    pass
            elif draft_path is not None:
                # --cpu-moe-draft: the draft's experts stay in RAM, which
                # llama-fit-params (it only sees the main model) leaves out.
                from ocabra.core.gguf_reader import read_gguf_header

                header = read_gguf_header(draft_path)
                if header is not None and header.expert_mb_by_layer:
                    host_extras["draft"] = int(sum(header.expert_mb_by_layer.values()))
        # LoRA adapters: llama-fit-params ignores --lora (its projection is the
        # same with and without one), and llama.cpp keeps them in VRAM next to
        # the weights they modify.
        lora_mb = 0
        for path, _scale in options.get("lora") or []:
            try:
                lora_mb += int(Path(path).stat().st_size / 1048576)  # noqa: ASYNC240 — stat
            except OSError:
                pass
        if lora_mb and main is not None:
            extras["lora"] = lora_mb
        if str(options.get("vision_mode")) == "enabled" and main is not None:
            mmproj_id = options.get("mmproj_model_id")
            try:
                mmproj = self._resolve_mmproj_path(str(mmproj_id)) if mmproj_id else None
                if mmproj is not None:
                    extras["vision"] = (
                        int(Path(mmproj).stat().st_size / 1048576 * 1.1) + 256  # noqa: ASYNC240
                    )
            except Exception:  # noqa: BLE001
                pass
        if main is not None and extras:
            breakdown.setdefault(main, {}).update(extras)
        # --moe-cache-mib: llama-fit-params does not count it; llama.cpp splits
        # it among the GPUs like the layers.
        for gpu, mb in moe_cache_split_mb(options, visible).items():
            breakdown.setdefault(gpu, {})["moe_cache"] = mb
        # nvidia-smi counts each process's CUDA context, llama-fit-params does
        # not: ~150 MB per GPU, from gemma4:26b (projection 3755 vs 3752 measured
        # once the unified-pool saving is accounted) and qwen3.8 (23422 vs 23448).
        for gpu in breakdown:
            breakdown[gpu]["cuda"] = _CUDA_CONTEXT_MB
        raw_by_gpu = {g: sum(p.values()) for g, p in breakdown.items()}
        # What earlier loads of this file measured above or below the
        # projection (llama_fit.record_measurement), as its own part.
        for gpu in breakdown:
            offset = llama_fit.calibration_offset_mb(str(model_file), int(gpu))
            if offset:
                breakdown[gpu]["calibration"] = offset
        return {
            "source": "llama_fit",
            "model_file": str(model_file),
            "raw_vram_by_gpu": raw_by_gpu,
            "vram_by_gpu": {g: sum(p.values()) for g, p in breakdown.items()},
            "vram_breakdown_by_gpu": breakdown,
            "estimated_vram_mb": sum(sum(p.values()) for p in breakdown.values()),
            "host_mb": projection.host_mb + sum(host_extras.values()),
            "host_breakdown": {**dict(projection.host), **host_extras},
            "context_tokens": int(options.get("ctx_size") or 0),
            "gpu_indices": list(visible),
        }

    async def _build_launch(
        self,
        model_id: str,
        gpu_indices: list[int],
        port: int,
        extra_config: dict[str, Any],
        *,
        preview: bool = False,
    ) -> tuple[list[str], dict[str, str], dict[str, Any], list[int], Path]:
        """Command line, environment and resolved options of a worker launch.

        ``preview=True`` is the editor's dry run: missing files become
        placeholders instead of errors and nothing is started.
        """
        model_file = (
            self._preview_path(lambda _: self._resolve_model_file(model_id, extra_config), model_id)
            if preview
            else self._resolve_model_file(model_id, extra_config)
        )
        options = self._build_options(extra_config)
        options["model_file"] = str(model_file)
        # A two-GPU preset that keeps a reserve free starts below its maximum
        # (runtime_coordinator._apply_multi_gpu_reserve) and grows in place.
        section = extra_config.get("llama_cpp") if isinstance(extra_config, dict) else None
        launch = (
            self._to_int_or_none(section.get("launch_ctx_size"))
            if isinstance(section, dict)
            else None
        )
        if launch and options.get("ctx_size") and launch < int(options["ctx_size"]):
            options["nominal_ctx_size"] = int(options["ctx_size"])
            options["ctx_size"] = launch

        visible_gpus = _compose_visible_devices(
            gpu_indices,
            options.get("disabled_gpus"),
            self._gpu_manager,
        )
        # "none" keeps every layer on the main GPU and leaves the others idle.
        # When the load really got several GPUs (split_policy "always", or the
        # scheduler spreading a model no single GPU holds) spread by layers.
        if len(visible_gpus) > 1 and options.get("split_mode") == "none":
            options["split_mode"] = "layer"
        # Auto-compute tensor_split when the user picked "evenly" and did not
        # supply explicit ratios. We need at least two visible GPUs for it to
        # make sense.
        if (
            options.get("tensor_split") is None
            and options.get("split_strategy") == "evenly"
            and len(visible_gpus) > 1
        ):
            options["tensor_split"] = await self._compute_evenly_tensor_split(visible_gpus)

        server_bin = self._get_binary_path(options.get("runtime"))
        # Which GPU backend the binary carries decides how it is pointed at
        # the scheduler's GPUs: CUDA/ROCm by environment, Vulkan by --device.
        gpu_runtime = llama_fit.binary_gpu_runtime(server_bin)
        cmd = [
            sys.executable,
            str(_WORKER_PATH),
            "--server-bin",
            server_bin,
            "--model-id",
            model_id,
            "--model-path",
            str(model_file),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            str(options["ctx_size"]),
            "--batch-size",
            str(options["batch_size"]),
            "--ubatch-size",
            str(options["ubatch_size"]),
            "--gpu-layers",
            str(options["gpu_layers"]),
            "--alias",
            model_id,
        ]
        if options["threads"] is not None:
            cmd.extend(["--threads", str(options["threads"])])
        if options["flash_attn"]:
            cmd.append("--flash-attn")
        if options["mlock"]:
            cmd.append("--mlock")
        if options["embedding"]:
            cmd.append("--embedding")
        # Sprint 17.1 — Tier 1 flags.
        # ``mmap`` is opt-out: False explicitly disables it.
        if options["mmap"] is False:
            cmd.append("--no-mmap")
        if options["seed"] is not None:
            cmd.extend(["--seed", str(options["seed"])])
        if options["no_kv_offload"]:
            cmd.append("--no-kv-offload")
        if options["rope_freq_base"] is not None:
            cmd.extend(["--rope-freq-base", str(options["rope_freq_base"])])
        if options["rope_freq_scale"] is not None:
            cmd.extend(["--rope-freq-scale", str(options["rope_freq_scale"])])
        # Sprint 17.2 — KV cache quantization
        if options.get("cache_type_k"):
            cmd.extend(["--cache-type-k", str(options["cache_type_k"])])
        if options.get("cache_type_v"):
            cmd.extend(["--cache-type-v", str(options["cache_type_v"])])
        if options["kv_unified"] is not None:
            cmd.append("--kv-unified" if options["kv_unified"] else "--no-kv-unified")
        if options["kv_unified_per_slot"] is not None:
            cmd.extend(["--kv-unified-per-slot", str(options["kv_unified_per_slot"])])
        if options["cache_ram_mib"] is not None:
            cmd.extend(["--cache-ram", str(options["cache_ram_mib"])])
        if options["cache_idle_slots"] is not None:
            cmd.append(
                "--cache-idle-slots" if options["cache_idle_slots"] else "--no-cache-idle-slots"
            )

        # Multi-GPU + MoE flags (Sprint 17.3). All optional; only forwarded
        # when the user actually configured them.
        if options.get("main_gpu") is not None:
            cmd.extend(["--main-gpu", str(int(options["main_gpu"]))])
        if options.get("tensor_split"):
            cmd.extend(
                [
                    "--tensor-split",
                    ",".join(self._format_ratio(r) for r in options["tensor_split"]),
                ]
            )
        if options.get("split_mode") is not None:
            cmd.extend(["--split-mode", str(options["split_mode"])])
        if options.get("n_cpu_moe") is not None:
            cmd.extend(["--n-cpu-moe", str(int(options["n_cpu_moe"]))])
        if options.get("override_tensor"):
            cmd.extend(["--override-tensor", str(options["override_tensor"])])
        if options.get("moe_cache_mib"):
            cmd.extend(["--moe-cache-mib", str(int(options["moe_cache_mib"]))])
            if options.get("moe_cache_cpu_share") is not None:
                cmd.extend(["--moe-cache-cpu-share", str(float(options["moe_cache_cpu_share"]))])

        # --- Sprint 17.4 — speculative decoding + concurrency ---
        try:
            cmd.extend(await self._speculative_args(model_id, options))
        except Exception:
            if not preview:
                raise
            cmd.append("--model-draft <no encontrado>")

        if options["vision_mode"] in {"enabled", "on_demand"}:
            mmproj_path = (
                self._preview_path(self._resolve_mmproj_path, str(options["mmproj_model_id"]))
                if preview
                else self._resolve_mmproj_path(str(options["mmproj_model_id"]))
            )
            options["mmproj_path"] = str(mmproj_path)
            if options["vision_mode"] == "enabled":
                cmd.extend(["--mmproj", str(mmproj_path)])
            else:
                cmd.append("--props")
            mmproj_gpu = await self._pick_mmproj_gpu(visible_gpus, options)
            if mmproj_gpu is not None and options["gpu_layers"] > 0:
                options["mmproj_gpu"] = mmproj_gpu
                cmd.extend(
                    [
                        "--mmproj-device",
                        llama_fit.device_name(gpu_runtime, mmproj_gpu, visible_gpus),
                    ]
                )
        if (
            self.SUPPORTS_LIVE_CONTEXT
            and settings.llama_cpp_live_context_enabled
            and "--props" not in cmd
        ):
            # Live context (POST /props {"context"}) needs it too, not only the
            # on-demand projector. Models without vision were launched without
            # it: the context probe failed on flint:40b with 501 "Start it with
            # --props", and shrink-before-evict could never shrink them, so
            # pressure evicted them whole (2026-11-15).
            cmd.append("--props")

        if options.get("parallel_slots") is not None:
            cmd.extend(["--parallel", str(int(options["parallel_slots"]))])
        if options.get("cont_batching"):
            cmd.append("--cont-batching")
        if options.get("chat_template"):
            cmd.extend(["--chat-template", str(options["chat_template"])])
        cmd.extend(self.lora_args(options.get("lora")))
        if options.get("jinja") is not None:
            cmd.append("--jinja" if options["jinja"] else "--no-jinja")
        if options.get("reasoning") is not None:
            cmd.extend(["--reasoning", str(options["reasoning"])])
        if options.get("reasoning_format") is not None:
            cmd.extend(["--reasoning-format", str(options["reasoning_format"])])
        if options.get("reasoning_budget") is not None:
            cmd.extend(["--reasoning-budget", str(options["reasoning_budget"])])

        cmd.extend(llama_fit.device_args(gpu_runtime, visible_gpus, options["gpu_layers"]))
        if gpu_runtime != "cuda":
            # A draft device written for CUDA ("CUDA1" = 2nd visible GPU)
            # names the same GPU in this build's terms.
            for i, arg in enumerate(cmd[:-1]):
                if arg == "--device-draft" and cmd[i + 1].upper().startswith("CUDA"):
                    try:
                        gpu = visible_gpus[int(cmd[i + 1][4:])]
                    except (ValueError, IndexError):
                        continue
                    cmd[i + 1] = llama_fit.device_name(gpu_runtime, gpu, visible_gpus)

        env = {
            **os.environ,
            "CUDA_DEVICE_ORDER": settings.cuda_device_order,
            **llama_fit.visibility_env(gpu_runtime, visible_gpus, options["gpu_layers"]),
            **llama_fit.vulkan_driver_env(server_bin),
        }
        return cmd, env, options, visible_gpus, model_file

    async def preview_launch(
        self, model_id: str, gpu_indices: list[int], extra_config: dict[str, Any]
    ) -> dict[str, Any]:
        """Dry run of :meth:`load` for the model editor: the exact flags the
        worker would receive with ``extra_config``, without starting it."""
        cmd, env, options, visible_gpus, _ = await self._build_launch(
            model_id, gpu_indices, 0, extra_config, preview=True
        )
        return {
            "argv": cmd[2:],
            "env": {
                key: env[key]
                for key in (
                    "CUDA_VISIBLE_DEVICES",
                    "HIP_VISIBLE_DEVICES",
                    "ROCR_VISIBLE_DEVICES",
                    "HSA_OVERRIDE_GFX_VERSION",
                    "VK_ADD_DRIVER_FILES",
                )
                if key in env and (key == "CUDA_VISIBLE_DEVICES" or env[key])
            },
            "visibleGpus": visible_gpus,
        }

    async def unload(self, model_id: str) -> None:
        await self._kill_process(model_id, graceful=True)
        self._model_configs.pop(model_id, None)
        self._load_extra_configs.pop(model_id, None)
        self._vision_active.discard(model_id)
        self._vision_locks.pop(model_id, None)

    async def health_check(self, model_id: str) -> bool:
        entry = self._processes.get(model_id)
        if not entry:
            return False
        if entry.process.returncode is not None:
            return False
        try:
            client = health_client()
            response = await client.get(f"http://127.0.0.1:{entry.port}/health", timeout=3.0)
            return response.status_code == 200
        except Exception:
            return False

    async def _template_caps(self, model_id: str) -> dict | None:
        """Read tool + reasoning support from the loaded model's chat template.

        Authoritative source (a fine-tune's repo name is unreliable — e.g.
        ``RavenX-CyberAgent`` is a Qwen3 reasoning tool-caller): llama-server's
        ``/props`` exposes the Jinja chat template. Tool calling shows up as
        ``tool_calls`` branches; reasoning models emit ``<think>`` blocks.
        Returns None when the worker isn't queryable so the caller falls back to
        the name heuristic.
        """
        entry = self._processes.get(model_id)
        if not entry:
            return None
        port = entry.port
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"http://127.0.0.1:{port}/props")
            if resp.status_code != 200:
                return None
            props = resp.json()
            template = (props.get("chat_template") or "").lower()
        except Exception:
            return None
        if not template:
            return None
        # Niveles de reasoning_effort que admite la plantilla (llama-server ya
        # los deduce): sin ellos, un nivel fuera de su vocabulario da 400.
        caps = props.get("chat_template_caps")
        if isinstance(caps, dict) and caps.get("supports_reasoning_effort"):
            from ocabra.core.inference.reasoning import remember_effort_levels

            remember_effort_levels(model_id, caps.get("reasoning_effort_levels"))
        return {
            "tools": any(m in template for m in ("tool_call", "tool_calls", "tools")),
            "reasoning": any(m in template for m in ("<think>", "</think>", "reasoning_content")),
        }

    async def get_capabilities(self, model_id: str) -> BackendCapabilities:
        options = self._model_configs.get(model_id, {})
        # Las heurísticas por nombre miran el modelo, no el sufijo del worker:
        # desde la 0.166.1 un runtime derivado se carga como
        # ``<id>::<hash hex>`` y un hash con «e5» (``…84739778e57b``) lo daba
        # por modelo de embeddings, sin chat (bonsai-2:9b en Mapache, 01/12:
        # 400 «does not support chat completions» tras cargar).
        from ocabra.core.model_ids import strip_worker_suffix

        normalized = strip_worker_suffix(model_id).lower()
        embeddings = bool(options.get("embedding")) or any(
            token in normalized for token in ("embed", "embedding", "bge", "e5")
        )
        if options:
            vision = bool(options.get("mmproj_model_id")) and (
                options.get("vision_mode") != "disabled"
            )
        else:
            vision = any(token in normalized for token in ("llava", "vision", "minicpmv", "vl"))
        # ``not embeddings`` igual que en ``chat`` y ``tools``: razonar es una
        # propiedad de la generacion. Faltaba esta guarda y los GGUF de
        # qwen3-embedding, construidos sobre la misma base, traen la plantilla
        # de chat de qwen3 (con ``<think>``), asi que se anunciaban como
        # modelos de razonamiento en /v1/models.
        reasoning = not embeddings and any(
            token in normalized
            for token in (
                "deepseek-r1",
                "deepseek-v3",
                "qwen3",
                "qwq",
                "-r1",
                "reason",
                "cyberagent",
                "nemotron",
                "magistral",
                "cogito",
                "thinking",
                "gemma4",
            )
        )
        tools = not embeddings and any(
            token in normalized
            for token in ("llama", "mistral", "mixtral", "qwen", "tool", "gemma")
        )
        # Prefer the loaded model's actual chat template over the name heuristic.
        tcaps = await self._template_caps(model_id)
        if tcaps is not None:
            tools = tcaps["tools"] and not embeddings
            reasoning = tcaps["reasoning"] and not embeddings
        if options.get("reasoning") == "on" and not embeddings:
            reasoning = True
        # native_context_length is the architectural ceiling (e.g. 262144 for
        # gemma4) read straight from the GGUF header — independent of
        # context_length, which is just the currently-configured --ctx-size
        # launch value and changes every time a different runtime preset is
        # applied. Without this, the frontend falls back to treating
        # context_length as both (see BackendCapabilities.native_context_length
        # docstring), so the UI's "native" column ends up showing whatever
        # preset ctx_size happened to be active at last load.
        native_context_length = 0
        model_file = options.get("model_file")
        if not model_file:
            try:
                model_file = str(self._resolve_model_file(model_id, options))
            except FileNotFoundError:
                model_file = None
        if model_file:
            arch = await asyncio.to_thread(vp.arch_from_gguf, model_file)
            if arch is not None and arch.context_length > 0:
                native_context_length = arch.context_length
        contexto = int(options.get("ctx_size", settings.llama_cpp_ctx_size))
        slots = max(1, int(options.get("parallel_slots") or settings.llama_cpp_parallel_slots or 1))
        # Con ``--kv-unified`` la ventana es un pool y una sola peticion puede
        # usarla entera; sin el, llama.cpp la reparte y cada slot recibe su
        # parte. ``--kv-unified-per-slot`` pone un tope por peticion dentro del
        # pool. Publicarlo evita que cada cliente lo adivine, que es como se
        # acaba ensenando un contexto que no es el que se sirve.
        compartida = bool(options.get("kv_unified"))
        if compartida:
            tope_por_slot = options.get("kv_unified_per_slot")
            por_peticion = min(contexto, int(tope_por_slot)) if tope_por_slot else contexto
        else:
            por_peticion = contexto // slots
        return BackendCapabilities(
            chat=not embeddings,
            completion=True,
            tools=tools,
            vision=vision,
            embeddings=embeddings,
            reasoning=reasoning,
            streaming=True,
            context_length=contexto,
            native_context_length=native_context_length,
            parallel_slots=slots,
            kv_cache_shared=compartida,
            context_per_request=max(0, por_peticion),
        )

    async def get_vram_estimate_mb(self, model_id: str, extra_config: dict | None = None) -> int:
        """VRAM the worker needs: weights on the GPU + KV + overhead.

        Same estimator before and after the load
        (``estimate_llama_cpp_vram_from_config``: KV for the configured
        ``ctx_size``/``cache_type``/slots, ``n_cpu_moe`` and expert
        ``override_tensor`` rules, an explicit ``vram_estimate_mb``). After the
        load it uses the config the worker was started with; ``extra_config``,
        when given, wins (the config may have changed since).

        Until 2026-11-16 the after-load figure was the file size times
        ``gpu_layers / total_layers`` instead: a MoE with ``gpu_layers: 99`` and
        its experts in RAM (``n_cpu_moe``) reported the whole file (~18 GB on a
        6 GB card), and since the load keeps the larger of both figures, that
        is what the scheduler, the stats and the PIN autoload saw.
        """
        from types import SimpleNamespace

        from ocabra.core.model_manager_helpers import estimate_llama_cpp_vram_from_config

        options = self._model_configs.get(model_id) or {}
        config = dict(
            extra_config
            if extra_config is not None
            else self._load_extra_configs.get(model_id) or {}
        )
        shim_state = SimpleNamespace(
            model_id=model_id, backend_model_id=model_id, extra_config=config
        )
        # What the worker was actually launched with fills what the config
        # leaves to defaults or lookups: the file a model found by id resolved
        # to, and the gpu_layers that were applied.
        nested = config.get("llama_cpp") if isinstance(config.get("llama_cpp"), dict) else {}

        def _given(*keys: str) -> bool:
            return any(key in config or key in nested for key in keys)

        if options.get("model_file") and not _given(
            "model_path", "modelPath", "model_file", "modelFile"
        ):
            config["model_file"] = options["model_file"]
        if options.get("gpu_layers") is not None and not _given("gpu_layers", "gpuLayers"):
            config["gpu_layers"] = options["gpu_layers"]
        estimate = await asyncio.to_thread(
            estimate_llama_cpp_vram_from_config,
            shim_state,
            default_gpu_layers=settings.llama_cpp_gpu_layers,
            default_ctx_size=settings.llama_cpp_ctx_size,
            default_total_layers=_DEFAULT_TOTAL_LAYERS,
        )
        if estimate > 0 or not options:
            return estimate
        return await self._weights_share_estimate_mb(options)

    async def _weights_share_estimate_mb(self, options: dict[str, Any]) -> int:
        """Last resort when the GGUF cannot be planned: file size × offloaded share.

        Weights only, and blind to ``n_cpu_moe``: used only when the planner
        returns nothing (unreadable file).
        """
        gpu_layers = int(options.get("gpu_layers", settings.llama_cpp_gpu_layers))
        if gpu_layers <= 0:
            return 0
        total_layers = max(1, int(options.get("total_layers", _DEFAULT_TOTAL_LAYERS)))
        model_file = options.get("model_file")
        if model_file:
            size_bytes = await asyncio.to_thread(lambda: Path(model_file).stat().st_size)
            total_mb = max(1, int(size_bytes / (1024 * 1024)))
        else:
            total_mb = max(1, int(options.get("model_vram_mb", 4096)))
        return max(1, int(total_mb * min(gpu_layers, total_layers) / total_layers))

    def nominal_context_options(self, model_id: str) -> dict[str, int | None] | None:
        """The sizes a worker that started below its maximum may grow back to,
        or None when it runs the size it was configured with."""
        options = self._model_configs.get(model_id) or {}
        nominal = options.get("nominal_ctx_size")
        if not nominal:
            return None
        return {**self.context_options(model_id), "n_ctx": int(nominal)}

    def context_options(self, model_id: str) -> dict[str, int | None]:
        """The context sizes a loaded worker runs, as llama-server names them."""
        options = self._model_configs.get(model_id) or {}

        def as_int(value: Any) -> int | None:
            try:
                return int(value) if value is not None else None
            except (TypeError, ValueError):
                return None

        return {
            "n_ctx": as_int(options.get("ctx_size")),
            "n_parallel": as_int(options.get("parallel_slots")) or 1,
            "n_ubatch": as_int(options.get("ubatch_size")),
            "n_batch": as_int(options.get("batch_size")),
        }

    async def reconfigure_context(
        self,
        model_id: str,
        *,
        n_ctx: int | None = None,
        n_parallel: int | None = None,
        n_ubatch: int | None = None,
        n_batch: int | None = None,
    ) -> dict[str, Any]:
        """Recreate a loaded worker's context with new sizes, keeping its weights.

        Values left as ``None`` keep the current ones. Returns what llama-server
        reports afterwards (``n_ctx``, ``n_ctx_slot``, ``n_parallel``,
        ``n_ubatch``, ``n_batch``, ``t_ms``) and updates the cached options, so
        :meth:`get_capabilities` describes the new context.

        Raises:
            LiveContextUnsupported: the binary has no live context endpoint.
            LiveContextBusy: slots were processing; retry once drained.
            LiveContextFailed: the new context did not fit and llama-server
                restored the previous one.
        """
        entry = self._processes.get(model_id)
        if entry is None:
            raise LiveContextError(f"llama.cpp worker for '{model_id}' is not running")
        if not self.SUPPORTS_LIVE_CONTEXT:
            raise LiveContextUnsupported(
                f"backend '{self.BACKEND_TYPE}' cannot change context live"
            )

        wanted = {
            "n_ctx": n_ctx,
            "n_parallel": n_parallel,
            "n_ubatch": n_ubatch,
            "n_batch": n_batch,
        }
        payload = {key: int(value) for key, value in wanted.items() if value is not None}
        if not payload:
            raise ValueError("nothing to change")

        url = f"http://127.0.0.1:{entry.port}/props"
        try:
            async with httpx.AsyncClient(timeout=_LIVE_CONTEXT_TIMEOUT_S) as client:
                response = await client.post(url, json={"context": payload})
        except httpx.HTTPError as exc:
            raise LiveContextError(f"live context request failed: {exc}") from exc

        if response.status_code in {404, 405, 501}:
            raise LiveContextUnsupported(response.text[:300])
        if response.status_code == 503:
            raise LiveContextBusy(response.text[:300])
        if response.status_code >= 400:
            raise LiveContextFailed(response.text[:300])
        try:
            result = dict(response.json()["context"])
        except (ValueError, KeyError, TypeError) as exc:
            raise LiveContextError(
                f"unexpected live context response: {response.text[:300]}"
            ) from exc

        options = self._model_configs.get(model_id)
        if isinstance(options, dict):
            for option, field in (
                ("ctx_size", "n_ctx"),
                ("parallel_slots", "n_parallel"),
                ("ubatch_size", "n_ubatch"),
                ("batch_size", "n_batch"),
            ):
                if result.get(field):
                    options[option] = int(result[field])
        logger.info("llama_cpp_context_reconfigured", model_id=model_id, **result)
        return result

    async def prepare_request(self, model_id: str, path: str, body: dict) -> None:
        """Activate optional vision before forwarding an image request."""
        options = self._model_configs.get(model_id)
        if options is None:
            raise KeyError(f"No llama.cpp config for model '{model_id}'")
        mode = str(options.get("vision_mode") or "disabled")
        has_image = self._contains_image(body)
        lock = self._vision_locks.setdefault(model_id, asyncio.Lock())
        if not has_image:
            if mode == "on_demand" and lock.locked():
                async with lock:
                    pass
            return
        if mode == "disabled":
            raise ValueError(f"Vision is disabled for llama.cpp model '{model_id}'")
        if mode == "enabled" or model_id in self._vision_active:
            return
        await self.activate_vision(model_id)

    def vision_projector_path(self, model_id: str) -> str | None:
        """The mmproj an on-demand worker would load, or None without vision."""
        options = self._model_configs.get(model_id) or {}
        if str(options.get("vision_mode") or "disabled") == "disabled":
            return None
        path = options.get("mmproj_path")
        return str(path) if path else None

    def vision_projector_gpu(self, model_id: str) -> int | None:
        """The physical GPU the projector was pinned to, or None when
        llama-server picks (a single GPU)."""
        value = (self._model_configs.get(model_id) or {}).get("mmproj_gpu")
        return int(value) if value is not None else None

    def vision_is_active(self, model_id: str) -> bool:
        options = self._model_configs.get(model_id) or {}
        return str(options.get("vision_mode")) == "enabled" or model_id in self._vision_active

    async def activate_vision(self, model_id: str) -> None:
        """Load the vision projector into a running on-demand worker."""
        options = self._model_configs.get(model_id)
        if options is None:
            raise KeyError(f"No llama.cpp config for model '{model_id}'")
        lock = self._vision_locks.setdefault(model_id, asyncio.Lock())
        entry = self._processes.get(model_id)
        if entry is None:
            raise KeyError(f"No llama.cpp worker for model '{model_id}'")
        mmproj_path = options.get("mmproj_path")
        if not mmproj_path:
            raise RuntimeError(f"No vision projector resolved for model '{model_id}'")

        async with lock:
            if model_id in self._vision_active:
                return
            try:
                deadline = asyncio.get_running_loop().time() + _VISION_ACTIVATION_TIMEOUT_S
                async with httpx.AsyncClient(timeout=_VISION_ACTIVATION_TIMEOUT_S) as client:
                    while True:
                        response = await client.post(
                            f"http://127.0.0.1:{entry.port}/props",
                            json={
                                "vision": {
                                    "enabled": True,
                                    "mmproj": str(mmproj_path),
                                }
                            },
                        )
                        if response.status_code not in {409, 503}:
                            response.raise_for_status()
                            break
                        if asyncio.get_running_loop().time() >= deadline:
                            response.raise_for_status()
                        await asyncio.sleep(0.1)
                result = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                # Este `except` tapaba TODAS las causas con el mismo mensaje,
                # y solo una de ellas es cierta. El proyector se asigna en
                # VRAM al activarlo, asi que la causa habitual es que no
                # quepa: el worker muere con cudaMalloc/GGML_ASSERT y aqui
                # llega un error de conexion. Contarlo como "hace falta el
                # runtime custom" manda a quien lo lee al sitio equivocado.
                # Reproducido 2026-11-08 con qwen3.8:27b-abliterated a 40k en
                # la 3090 + una imagen: OOM de 888 MB.
                estado = getattr(getattr(exc, "response", None), "status_code", None)
                if estado in {404, 405, 501}:
                    # El runtime no implementa la activacion en caliente: la
                    # unica causa para la que el mensaje original es correcto.
                    raise RuntimeError(
                        "On-demand vision requires the oCabra custom llama.cpp runtime "
                        "with hot mmproj support"
                    ) from exc
                raise RuntimeError(
                    f"Could not activate vision for model '{model_id}': {exc}. "
                    "The vision projector is allocated in VRAM on activation, so "
                    "the usual cause is that it does not fit alongside the model's "
                    "KV cache — try a smaller context preset for this model."
                ) from exc
            vision_state = result.get("vision") if isinstance(result, dict) else None
            if not isinstance(vision_state, dict) or vision_state.get("active") is not True:
                raise RuntimeError(f"llama.cpp rejected vision activation for model '{model_id}'")
            self._vision_active.add(model_id)
            logger.info("llama_cpp_vision_activated", model_id=model_id)

    def _build_options(self, extra_config: dict[str, Any]) -> dict[str, Any]:
        options = {
            "gpu_layers": int(
                self._get_option(extra_config, "gpu_layers", settings.llama_cpp_gpu_layers)
            ),
            "ctx_size": int(
                self._get_option(extra_config, "ctx_size", settings.llama_cpp_ctx_size)
            ),
            # Unset: the physical cores this container may use (llama.cpp
            # would count the whole machine's; see core/cpu_topology).
            "threads": self._to_int_or_none(
                self._get_option(extra_config, "threads", settings.llama_cpp_threads)
            )
            or available_physical_cores(),
            "batch_size": int(
                self._get_option(extra_config, "batch_size", settings.llama_cpp_batch_size)
            ),
            "ubatch_size": int(
                self._get_option(extra_config, "ubatch_size", settings.llama_cpp_ubatch_size)
            ),
            "flash_attn": bool(
                self._get_option(extra_config, "flash_attn", settings.llama_cpp_flash_attn)
            ),
            "mlock": bool(self._get_option(extra_config, "mlock", settings.llama_cpp_mlock)),
            "embedding": bool(
                self._get_option(extra_config, "embedding", settings.llama_cpp_embeddings)
            ),
            "startup_timeout_s": int(
                self._get_option(
                    extra_config,
                    "startup_timeout_s",
                    settings.llama_cpp_startup_timeout_s,
                )
            ),
            "total_layers": int(
                self._get_option(extra_config, "total_layers", _DEFAULT_TOTAL_LAYERS)
            ),
            # --- Sprint 17.1 (Tier 1) flags ---
            # ``mmap`` is tri-state: None => use llama-server default (mmap on),
            # False => pass --no-mmap, True => explicit no-op (still on).
            "mmap": self._to_bool_or_none(self._get_option(extra_config, "mmap", None)),
            "seed": self._to_int_or_none(self._get_option(extra_config, "seed", None)),
            "no_kv_offload": bool(self._get_option(extra_config, "no_kv_offload", False)),
            "rope_freq_base": self._to_float_or_none(
                self._get_option(extra_config, "rope_freq_base", None)
            ),
            "rope_freq_scale": self._to_float_or_none(
                self._get_option(extra_config, "rope_freq_scale", None)
            ),
            # Sprint 17.2 — KV cache quantization (None = use llama-server default)
            "cache_type_k": self._get_option(extra_config, "cache_type_k", None),
            "cache_type_v": self._get_option(extra_config, "cache_type_v", None),
            "kv_unified": self._to_bool_or_none(self._get_option(extra_config, "kv_unified", None)),
            "kv_unified_per_slot": self._to_int_or_none(
                self._get_option(extra_config, "kv_unified_per_slot", None)
            ),
            "cache_ram_mib": self._to_int_or_none(
                self._get_option(extra_config, "cache_ram_mib", None)
            ),
            "cache_idle_slots": self._to_bool_or_none(
                self._get_option(extra_config, "cache_idle_slots", None)
            ),
            # Multi-GPU + MoE (Sprint 17.3). All optional.
            "main_gpu": self._to_int_or_none(self._get_option(extra_config, "main_gpu", None)),
            "tensor_split": self._normalize_tensor_split(
                self._get_option(extra_config, "tensor_split", None)
            ),
            "split_mode": self._normalize_split_mode(
                self._get_option(extra_config, "split_mode", None)
            ),
            "disabled_gpus": self._normalize_int_list(
                self._get_option(extra_config, "disabled_gpus", None)
            ),
            "split_strategy": self._normalize_split_strategy(
                self._get_option(extra_config, "split_strategy", None)
            ),
            "n_cpu_moe": self._to_int_or_none(self._get_option(extra_config, "n_cpu_moe", None)),
            "moe_cache_mib": self._to_int_or_none(
                self._get_option(extra_config, "moe_cache_mib", None)
            ),
            "moe_cache_cpu_share": self._to_float_or_none(
                self._get_option(extra_config, "moe_cache_cpu_share", None)
            ),
            "override_tensor": self._normalize_str(
                self._get_option(extra_config, "override_tensor", None)
            ),
            # --- Sprint 17.4 ---
            "speculative": self._get_option(extra_config, "speculative", None),
            "mmproj_model_id": self._normalize_str(
                self._get_option(extra_config, "mmproj_model_id", None)
            ),
            "vision_mode": self._normalize_vision_mode(
                self._get_option(extra_config, "vision_mode", None),
                self._normalize_str(self._get_option(extra_config, "mmproj_model_id", None)),
            ),
            "mmproj_gpu": self._to_int_or_none(self._get_option(extra_config, "mmproj_gpu", None)),
            "runtime": self._get_option(extra_config, "runtime", None),
            "parallel_slots": self._to_int_or_none(
                self._get_option(extra_config, "parallel_slots", settings.llama_cpp_parallel_slots)
            ),
            "cont_batching": self._to_bool_or_none(
                self._get_option(extra_config, "cont_batching", settings.llama_cpp_cont_batching)
            ),
            "keep_alive_seconds": self._to_int_or_none(
                self._get_option(extra_config, "keep_alive_seconds", None)
            ),
            # Chat template override. Some GGUFs (e.g. Llama 3.x community
            # finetunes) ship without ``tokenizer.chat_template`` metadata; the
            # llama-server heuristic then falls back to ChatML markers that the
            # tokenizer doesn't own, and the model emits ``<|im_start|>`` /
            # ``<|im_end|>`` as literal text with no stop condition. Accept the
            # llama.cpp built-in names ("llama3", "llama2", "chatml", …) or a
            # full Jinja string; passed as ``--chat-template <value>``.
            "chat_template": self._normalize_str(
                self._get_option(extra_config, "chat_template", None)
            ),
            # LoRA adapters (GGUF, converted with convert_lora_to_gguf.py) applied
            # on top of the base weights at load: a path, or a list of paths or
            # {"path", "scale"}. Lets a fine-tune published as an adapter (e.g.
            # harness-hub/Qwen3.8-27B-pi-adapted) run on the GGUF we already have.
            "lora": self._normalize_lora(self._get_option(extra_config, "lora", None)),
            "jinja": self._to_bool_or_none(self._get_option(extra_config, "jinja", None)),
            "reasoning": self._normalize_choice(
                self._get_option(extra_config, "reasoning", None),
                {"on", "off", "auto"},
                "reasoning",
            ),
            "reasoning_format": self._normalize_choice(
                self._get_option(extra_config, "reasoning_format", None),
                {"none", "deepseek", "deepseek-legacy", "auto"},
                "reasoning_format",
            ),
            "reasoning_budget": self._to_int_or_none(
                self._get_option(extra_config, "reasoning_budget", None)
            ),
        }
        # Sprint 17.2 — quantized V cache requires flash attention.
        cache_v = options["cache_type_v"]
        if cache_v is not None and cache_v != "f16" and not options["flash_attn"]:
            raise ValueError(
                "cache_type_v != 'f16' requires flash_attn=True (llama.cpp only "
                "supports quantized V cache when flash attention is enabled)."
            )
        if options["kv_unified_per_slot"] is not None and options["kv_unified_per_slot"] < 1:
            raise ValueError("kv_unified_per_slot must be at least 1")
        if options["cache_ram_mib"] is not None and options["cache_ram_mib"] < -1:
            raise ValueError("cache_ram_mib must be -1 or greater")
        if options["reasoning_budget"] is not None and options["reasoning_budget"] < -1:
            raise ValueError("reasoning_budget must be -1 or greater")
        return options

    def vision_state(self, model_id: str) -> str | None:
        """Whether the multimodal projector is resident *right now*.

        The fork loads and drops it at runtime, so unlike upstream — where
        vision is fixed at launch — "supports vision" and "has vision loaded"
        are different questions, and only this one answers the second. Returns
        ``"active"``/``"inactive"`` for a running worker, or ``None`` when the
        model is not loaded here (nothing to report).

        Kept read-only and side-effect free: it is polled by the models API.
        """
        if model_id not in self._processes:
            return None
        options = self._model_configs.get(model_id) or {}
        mode = options.get("vision_mode")
        if mode == "disabled":
            return "inactive"
        if mode == "enabled" or model_id in self._vision_active:
            return "active"
        return "inactive"

    @staticmethod
    def _normalize_vision_mode(value: Any, mmproj_model_id: str | None) -> str:
        if value is None:
            return "enabled" if mmproj_model_id else "disabled"
        normalized = str(value).strip().lower().replace("-", "_")
        if normalized not in _VALID_VISION_MODES:
            raise ValueError(
                f"vision_mode must be one of {sorted(_VALID_VISION_MODES)}, got '{value}'"
            )
        if normalized in {"enabled", "on_demand"} and not mmproj_model_id:
            raise ValueError(f"vision_mode='{normalized}' requires mmproj_model_id")
        return normalized

    @staticmethod
    def _normalize_choice(value: Any, allowed: set[str], field: str) -> str | None:
        if value is None:
            return None
        normalized = str(value).strip().lower()
        if normalized not in allowed:
            raise ValueError(f"{field} must be one of {sorted(allowed)}, got '{value}'")
        return normalized

    @staticmethod
    def _contains_image(value: Any) -> bool:
        if isinstance(value, list):
            return any(LlamaCppBackend._contains_image(item) for item in value)
        if not isinstance(value, dict):
            return False
        content_type = value.get("type")
        if isinstance(content_type, str) and content_type in {"image_url", "input_image"}:
            return True
        if isinstance(value.get("images"), list) and bool(value["images"]):
            return True
        return any(LlamaCppBackend._contains_image(item) for item in value.values())

    def _get_option(self, extra_config: dict[str, Any], key: str, default: Any) -> Any:
        # Accept both snake_case (canonical schema) and camelCase (frontend
        # write path) so persisted state from either side resolves correctly.
        # ``snake_to_camel`` is shared with ``resolve_llama_cpp_option`` in
        # model_manager_helpers.py — the admission/eviction path reads the
        # same extra_config and must never silently disagree with this one
        # again (see that function's docstring for the incident this caused).
        camel_key = snake_to_camel(key)
        nested = extra_config.get("llama_cpp")
        if isinstance(nested, dict):
            if key in nested:
                return nested[key]
            if camel_key in nested:
                return nested[camel_key]
        if key in extra_config:
            return extra_config[key]
        if camel_key in extra_config:
            return extra_config[camel_key]
        return default

    def _resolve_model_file(self, model_id: str, extra_config: dict[str, Any]) -> Path:
        """Exact GGUF of ``model_id``; never a guess (BUG-43).

        An explicit ``model_path`` (what the artifact materialises) is final:
        if that file is gone the load fails instead of falling back to a
        search that could pick another model's weights. The last-resort
        search by file stem only answers when there is exactly one match.
        """
        explicit = self._get_option(extra_config, "model_path", None)
        if explicit:
            path = Path(str(explicit))
            if path.is_file():
                return path
            raise FileNotFoundError(f"llama.cpp model_path for '{model_id}' does not exist: {path}")

        # Derived runtimes use ``<native-id>::<worker-hash>`` as their backend
        # lifecycle identity. The suffix distinguishes their process/port; it
        # is not part of the GGUF reference.
        from ocabra.core.model_ids import strip_worker_suffix

        model_id = strip_worker_suffix(model_id)
        direct = Path(model_id)
        if direct.is_file():
            return direct

        root = Path(settings.models_dir)
        candidates = [
            root / model_id,
            root / f"{model_id}.gguf",
            root / "huggingface" / model_id.replace("/", "--"),
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate

        # Path(...).stem would cut "qwen3.8:27b" down to "qwen3"; compare
        # against the full last component (without a trailing .gguf) instead.
        name = Path(model_id).name
        stem = name[: -len(".gguf")] if name.lower().endswith(".gguf") else name
        matches = sorted(path for path in root.rglob("*.gguf") if path.stem == stem)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            listed = ", ".join(str(path) for path in matches[:5])
            raise FileNotFoundError(
                f"llama.cpp GGUF for '{model_id}' is ambiguous: {len(matches)} files named "
                f"'{stem}.gguf' under {root} ({listed}). Set llama_cpp.model_path explicitly."
            )

        raise FileNotFoundError(f"llama.cpp GGUF model not found for '{model_id}' under {root}")

    async def _wait_for_startup(self, model_id: str, port: int, timeout_s: int) -> None:
        deadline = asyncio.get_running_loop().time() + timeout_s
        url = f"http://127.0.0.1:{port}/health"
        while asyncio.get_running_loop().time() < deadline:
            entry = self._processes.get(model_id)
            if entry and entry.process.returncode is not None:
                rc = entry.process.returncode
                log_tail = self._read_log_tail(model_id)
                suffix = f" log_tail={log_tail}" if log_tail else ""
                if rc in {-signal.SIGKILL, 137}:
                    raise MemoryError(
                        f"llama.cpp worker for '{model_id}' was OOM-killed (rc={rc}).{suffix}"
                    )
                cuda_hint = await asyncio.to_thread(self._cuda_hint, model_id)
                raise RuntimeError(
                    f"llama.cpp worker for '{model_id}' exited with rc={rc}.{cuda_hint}{suffix}"
                )
            try:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    response = await client.get(url)
                if response.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(1)
        raise TimeoutError(
            f"llama.cpp worker for '{model_id}' did not become healthy within {timeout_s}s"
        )

    async def _kill_process(self, model_id: str, graceful: bool = False) -> None:
        entry = self._processes.pop(model_id, None)
        if not entry:
            return
        process = entry.process
        if process.returncode is not None:
            entry.log_file.close()
            return

        if graceful:
            try:
                process.terminate()
                await asyncio.wait_for(process.wait(), timeout=float(_SHUTDOWN_TIMEOUT_S))
                entry.log_file.close()
                return
            except (TimeoutError, ProcessLookupError):
                # A worker that doesn't respond to SIGTERM within the
                # graceful window is the "alive, healthy-looking, but
                # wedged" state this log-to-file fix targets (see the
                # comment in load()) — capture whatever it last wrote
                # before force-killing it, since this is exactly the
                # moment that evidence matters most and used to be lost.
                logger.warning(
                    "llama_cpp_sigterm_timeout",
                    model_id=model_id,
                    log_tail=self._read_log_tail(model_id),
                )

        try:
            process.kill()
            await process.wait()
        except ProcessLookupError:
            pass
        finally:
            entry.log_file.close()

    def _cuda_hint(self, model_id: str) -> str:
        """`` <what to do>`` when the worker found no GPU and CUDA is broken.

        The worker says so at its start ("no CUDA-capable device is
        detected"), above thousands of lines a short tail does not reach; the
        node's CUDA answer is then checked again (it may have broken since
        the start-up) and its message, with the fix, goes in the error.
        """
        if not any(mark in self._read_log_tail(model_id, limit=262_144) for mark in _NO_CUDA_MARKS):
            return ""
        from ocabra.core import cuda_probe

        cuda_probe.invalidate()
        problem = cuda_probe.cuda_problem()
        return f" {problem}" if problem else ""

    def _read_log_tail(self, model_id: str, limit: int = 4000) -> str:
        """Best-effort tail of the worker's combined stdout+stderr log file
        (see ``_worker_log_path`` / ``load()``) — a separate read handle on
        the same path, since the write handle stays open append-only for
        the worker's whole lifetime.
        """
        try:
            path = _worker_log_path(model_id)
            size = os.path.getsize(path)
            with open(path, "rb") as f:
                if size > limit:
                    f.seek(size - limit)
                data = f.read()
        except OSError:
            return ""
        if not data:
            return ""
        text = data.decode("utf-8", errors="replace").strip()
        return text if len(text) <= limit else text[-limit:]

    def _to_int_or_none(self, value: Any) -> int | None:
        if value is None:
            return None
        return int(value)

    def _to_float_or_none(self, value: Any) -> float | None:
        if value is None:
            return None
        return float(value)

    def _to_bool_or_none(self, value: Any) -> bool | None:
        if value is None:
            return None
        return bool(value)

    def _normalize_tensor_split(self, value: Any) -> list[float] | None:
        if value is None:
            return None
        if isinstance(value, str):
            parts = [chunk.strip() for chunk in value.split(",") if chunk.strip()]
        elif isinstance(value, (list, tuple)):
            parts = list(value)
        else:
            return None
        ratios: list[float] = []
        for raw in parts:
            try:
                ratios.append(float(raw))
            except (TypeError, ValueError):
                return None
        if not ratios or all(r == 0 for r in ratios) or any(r < 0 for r in ratios):
            return None
        return ratios

    def _normalize_int_list(self, value: Any) -> list[int] | None:
        if value is None:
            return None
        if isinstance(value, str):
            parts = [chunk.strip() for chunk in value.split(",") if chunk.strip()]
        elif isinstance(value, (list, tuple)):
            parts = list(value)
        else:
            return None
        out: list[int] = []
        seen: set[int] = set()
        for raw in parts:
            try:
                idx = int(raw)
            except (TypeError, ValueError):
                continue
            if idx < 0 or idx in seen:
                continue
            out.append(idx)
            seen.add(idx)
        return out or None

    def _normalize_split_mode(self, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip().lower()
        return text if text in _VALID_SPLIT_MODES else None

    def _normalize_split_strategy(self, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip().lower()
        return text if text in _VALID_SPLIT_STRATEGIES else None

    @staticmethod
    def _normalize_lora(value: Any) -> list[tuple[str, float]] | None:
        """``[(path, scale), ...]`` from a path, a list of paths or of
        ``{"path", "scale"}``; ``None`` when there is none."""
        if value in (None, "", []):
            return None
        items = value if isinstance(value, list) else [value]
        out: list[tuple[str, float]] = []
        for item in items:
            if isinstance(item, str) and item.strip():
                out.append((item.strip(), 1.0))
            elif isinstance(item, dict) and str(item.get("path") or "").strip():
                try:
                    scale = float(item.get("scale", 1.0))
                except (TypeError, ValueError):
                    raise ValueError(f"invalid LoRA scale: {item.get('scale')!r}") from None
                out.append((str(item["path"]).strip(), scale))
            else:
                raise ValueError(f"invalid LoRA adapter: {item!r}")
        for path, _ in out:
            if "," in path or ":" in Path(path).name:
                raise ValueError(f"LoRA path cannot contain ',' or ':' in its name: {path}")
        return out or None

    @staticmethod
    def lora_args(adapters: list[tuple[str, float]] | None) -> list[str]:
        """llama-server / llama-fit-params arguments for the adapters."""
        if not adapters:
            return []
        if all(scale == 1.0 for _, scale in adapters):
            return ["--lora", ",".join(path for path, _ in adapters)]
        return ["--lora-scaled", ",".join(f"{path}:{scale:g}" for path, scale in adapters)]

    def _normalize_str(self, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @staticmethod
    def _format_ratio(value: float) -> str:
        """Format a tensor-split ratio for the CLI.

        Uses an integer literal when the value is a whole number to keep the
        flag tidy (``--tensor-split 3,1`` rather than ``3.0,1.0``).
        """

        if float(value).is_integer():
            return str(int(value))
        return f"{float(value):g}"

    async def _pick_mmproj_gpu(self, visible_gpus: list[int], options: dict) -> int | None:
        """The GPU the vision projector goes on when the model spans several.

        Left to itself llama-server puts it on the first visible device, which
        here is the 3060 that also hosts whisper: qwen3.8 extended spent 1.1 GB
        of whisper's reserve on it and a diarized transcription had no room
        left (2026-11-11). The largest card has the most context to give back,
        so it goes there unless the preset names one (``mmproj_gpu``).
        Returns None on a single GPU, where there is nothing to choose.
        """
        if len(visible_gpus) < 2:
            return None
        configured = self._to_int_or_none(options.get("mmproj_gpu"))
        if configured is not None and configured in visible_gpus:
            return configured
        best, best_total = None, 0
        for idx in visible_gpus:
            state = None
            getter = getattr(self._gpu_manager, "get_state", None)
            if callable(getter):
                try:
                    state = await getter(idx)
                except Exception:  # noqa: BLE001
                    state = None
            total = int(getattr(state, "total_vram_mb", 0) or 0) if state is not None else 0
            if total > best_total:
                best, best_total = idx, total
        return best

    async def _compute_evenly_tensor_split(self, gpu_indices: list[int]) -> list[float] | None:
        """Compute split ratios proportional to each GPU's total VRAM.

        Reads ``total_vram_mb`` from the injected GPU manager. Falls back to
        ``None`` (i.e. let llama-server decide) when the manager is missing
        or any GPU reports a non-positive total.
        """

        manager = self._gpu_manager
        if manager is None:
            return None
        ratios: list[float] = []
        for idx in gpu_indices:
            getter = getattr(manager, "get_state", None)
            state = None
            if callable(getter):
                try:
                    state = await getter(idx)
                except Exception:
                    state = None
            if state is None:
                state = (
                    manager.get_state_nowait(idx) if hasattr(manager, "get_state_nowait") else None
                )
            total = getattr(state, "total_vram_mb", 0) if state is not None else 0
            if total <= 0:
                return None
            ratios.append(float(total))
        # Normalize to the smallest GPU = 1 so the resulting CSV is compact
        # (``3,1`` instead of ``24576,8192``).
        smallest = min(ratios)
        if smallest <= 0:
            return None
        return [round(r / smallest, 4) for r in ratios]

    def _get_binary_path(self, runtime: str | None) -> str:
        """Resolve the ``llama-server`` binary path for a given runtime variant.

        Sprint 17.4 introduces optional ``runtime`` selection
        (``cuda``/``rocm``/``vulkan``/``cpu``). When ``runtime`` is ``None`` or
        ``"cuda"`` the existing default lookup is used. For alternate runtimes
        the installer is expected to have placed a binary under
        ``<backends_dir>/llama_cpp_<runtime>/bin/llama-server``; if missing we
        raise a clear error pointing to the ``/backends`` page.
        """
        if runtime is None or runtime == "cuda":
            return self._resolve_server_bin()

        backend_name = f"llama_cpp_{runtime}"
        meta = read_backend_metadata(settings.backends_dir, backend_name)
        if meta is not None and isinstance(meta, dict):
            extra = meta.get("extra_bins")
            if isinstance(extra, dict):
                bin_path = extra.get("server")
                if bin_path and Path(bin_path).is_file():
                    return str(bin_path)

        # Fallback: convention-based location.
        candidate = Path(settings.backends_dir) / backend_name / "bin" / "llama-server"
        if candidate.is_file():
            return str(candidate)

        raise FileNotFoundError(
            f"llama.cpp runtime '{runtime}' is not installed. "
            f"Install it from the /backends page (variant 'llama_cpp:{runtime}')."
        )

    async def _speculative_args(self, model_id: str, options: dict[str, Any]) -> list[str]:
        """Build the ``--spec-type`` / ``--model-draft`` flags.

        ``spec_type`` and ``draft_model_id`` are independent: "draft-mtp"
        self-speculates from a nextn block baked into the main GGUF (e.g.
        Qwen3.5/3.8) with no separate draft model, and other types pair with
        a draft file.

        What is *not* independent is handing llama-server a draft without
        telling it the type. That is not "no speculation": the server loads
        the draft anyway and aborts while probing its context. It happens on
        its own, with nothing configured, because a draft can arrive as a
        layer of an Ollama tag — the artifact knows the file but not the mode
        (see ``ocabra.core.artifacts``). ``gemma4:12b`` spent hours answering
        503 on 2026-11-08 for exactly that reason, after its tag's draft
        layer was picked up. So when the type is not configured we read it
        off the draft GGUF, and when the file does not say we drop the draft
        rather than launch a worker that dies.
        """

        speculative = options.get("speculative")
        if not isinstance(speculative, dict):
            return []

        spec_type = speculative.get("spec_type")
        draft_id = speculative.get("draft_model_id")
        draft_path = self._resolve_draft_model_path(str(draft_id)) if draft_id else None

        if draft_path is not None and not spec_type:
            spec_type = await asyncio.to_thread(parse_gguf_speculative_type, draft_path)
            if spec_type:
                logger.info(
                    "llama_cpp_draft_spec_type_inferred",
                    model_id=model_id,
                    spec_type=spec_type,
                    draft_path=str(draft_path),
                )
            else:
                logger.warning(
                    "llama_cpp_draft_ignored_unknown_spec_type",
                    model_id=model_id,
                    draft_path=str(draft_path),
                    hint="set extra_config.llama_cpp.speculative.spec_type to use it",
                )
                draft_path = None

        args: list[str] = []
        if spec_type:
            args.extend(["--spec-type", str(spec_type)])
        if draft_path is not None:
            args.extend(["--model-draft", str(draft_path)])
        if not args:
            return args
        draft_n = speculative.get("draft_n")
        if draft_n is not None:
            # --draft-max/--draft-min were removed upstream; the
            # draft_n/draft_min config keys are kept for backward
            # compatibility with existing extra_config entries.
            args.extend(["--spec-draft-n-max", str(int(draft_n))])
        draft_min = speculative.get("draft_min")
        if draft_min is not None:
            args.extend(["--spec-draft-n-min", str(int(draft_min))])
        draft_p_min = speculative.get("draft_p_min")
        if draft_p_min is not None:
            args.extend(["--spec-draft-p-min", str(float(draft_p_min))])
        # Placement of a separate draft model. Seen 2026-11-13: the 512-expert
        # MTP sidecar of Qwen3.8-Flash-Next (2.2 GB at Q4_0) did not fit on
        # the 3090 next to the main model and the worker died allocating the
        # draft's KV; with its experts in RAM it does.
        if draft_path is not None:
            if speculative.get("draft_cpu_moe"):
                args.append("--cpu-moe-draft")
            draft_n_cpu_moe = speculative.get("draft_n_cpu_moe")
            if draft_n_cpu_moe is not None:
                args.extend(["--n-cpu-moe-draft", str(int(draft_n_cpu_moe))])
            draft_device = speculative.get("draft_device")
            if draft_device:
                args.extend(["--device-draft", str(draft_device)])
        return args

    def _resolve_draft_model_path(self, draft_model_id: str) -> Path:
        """Resolve a draft model_id into a local GGUF path.

        Strategy:
            1. If the value is an existing file path, use it.
            2. Otherwise treat it as a canonical model_id and re-use the
               regular ``_resolve_model_file`` lookup over ``settings.models_dir``.
        """
        direct = Path(draft_model_id)
        if direct.is_file():
            return direct
        return self._resolve_model_file(draft_model_id, {})

    def _resolve_mmproj_path(self, mmproj_model_id: str) -> Path:
        """Resolve a multimodal projector model_id into a local GGUF path.

        Same two-step strategy as ``_resolve_draft_model_path``: a direct
        file path wins, otherwise fall back to the canonical model_id lookup.
        """
        direct = Path(mmproj_model_id)
        if direct.is_file():
            return direct
        return self._resolve_model_file(mmproj_model_id, {})
