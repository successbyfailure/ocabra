"""Automatic runtime presets for a llama.cpp model on the devices the user picks.

Chosen when the model is downloaded (or later from the editor): which GPUs
it may use and whether the CPU may hold part of it. From that, and from
llama.cpp's own memory projection (``llama-fit-params``, see ``llama_fit``),
this module plans the presets ("rungs") and writes them:

- It fits on one GPU: ``normal`` on the biggest selected GPU with the largest
  context that fits; with two or more GPUs selected, also ``extended`` over
  all of them with the largest context up to the model's native one.
- It only fits across GPUs: ``normal`` over all selected GPUs.
- It does not fit in the selected GPUs: with the CPU allowed, the fewest MoE
  experts (``--n-cpu-moe``) or, for dense models, the fewest layers move to
  RAM; without the CPU, the plan says so and nothing is written.

A multi-GPU rung also gets a projection-derived context probe in
``runtime_policy.context_probe`` (same shape as a real probe), so it starts
leaving whisper's reserve free and grows in place when a request needs it
(``runtime_coordinator._apply_multi_gpu_reserve``) without a probe run first.

Budgets per GPU subtract what no oCabra model can have: memory owned by no
process, processes that are not oCabra workers (a desktop on the card, as on
Mapache), the scheduler buffer and the VRAM watchdog's margin. oCabra models
currently loaded are not subtracted: they can be evicted.
"""

from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass, field
from typing import Any

import structlog

from ocabra.config import settings

logger = structlog.get_logger(__name__)

GRANULARITY = 4096
#: Smallest context worth a rung.
MIN_CONTEXT = 8192
#: Context a rung with weights in RAM aims for before trading speed for more.
TARGET_CONTEXT = 32768
#: A MoE that does not fit the GPU keeps ALL its experts in RAM and gives the
#: GPU a cache of the most used (--moe-cache-mib) aiming at this share of them.
#: Measured 2026-12-17, qwen3-coder:30b on one RTX 3090: 30 layers of experts
#: in RAM 22 t/s; all of them in RAM + 6 GB of cache (37 %) 50 t/s, same
#: prefill; pinned (no mmap) 73 t/s and prefill +55 %.
MOE_CACHE_SHARE = 0.35
#: Below this a cache is not worth the VRAM it takes from the context.
MOE_CACHE_MIN_MB = 512
#: Pin the weights in RAM only when they take at most this share of the RAM
#: free now: pinned memory cannot be reclaimed, and the host runs other things.
PIN_RAM_SHARE = 0.75
#: Ceiling of any rung: a model's native context can be 1M, but a 256k window
#: is what the clients use and what the cards here hold (user, 2026-12-02:
#: «llegar a 250k o el máximo del modelo»).
MAX_CONTEXT = 262144
DEFAULT_PARALLEL = 4
#: Left free on every GPU when planning. What other processes hold moves
#: between the plan and the load (asimov's desktop, gnome-shell + Xwayland,
#: varied ~640 MB on the 3060), and a plan sized to the last MB was then
#: refused at admission: Ornith-1.5-122B, 409 «GPU 1 shard» (2026-12-17).
PLAN_MARGIN_MB = 384
#: Micro-batch for rungs with weights in RAM. Prompt processing copies the
#: weights in RAM to the GPU once per micro-batch, so a large one pays that
#: copy over more tokens: Mistral Small 4 (15 expert layers in RAM) read a
#: 23k prompt at 150 t/s with the default and 884 t/s with 2048 (2026-12-17).
#: The cost is the compute buffer, i.e. context.
OFFLOAD_UBATCH = 2048
#: Tried largest first; the first that passes the rules below is kept. On a
#: 6 GB card 2048 costs the expert cache, while 512 (4x the default 128)
#: still fits (gpt-oss-20b on Mapache's GTX 1660, 2026-12-17).
OFFLOAD_UBATCHES = (OFFLOAD_UBATCH, 1024, 512)
#: The large micro-batch is kept while the context stays at least
#: ``OFFLOAD_UBATCH_KEEP_SHARE`` of this (or of what the rung had without it,
#: when that was already less): Mistral went from 152k to 100k for 5.9x.
OFFLOAD_UBATCH_KEEP_CONTEXT = 65536
OFFLOAD_UBATCH_KEEP_SHARE = 0.75
#: Nor at the cost of decoding: at most this many more layers in RAM, and at
#: least half the expert cache (the prompt is read once, tokens one by one).
OFFLOAD_UBATCH_EXTRA_RAM_LAYERS = 2


@dataclass
class GpuBudget:
    index: int
    name: str
    total_mb: int
    budget_mb: int


@dataclass
class Rung:
    key: str
    label: str
    gpus: list[int]
    context: int
    placement: dict[str, Any] = field(default_factory=dict)
    vram_by_gpu: dict[int, int] = field(default_factory=dict)
    host_mb: int = 0
    probe: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "gpus": self.gpus,
            "context": self.context,
            "placement": self.placement,
            "vram_by_gpu": self.vram_by_gpu,
            "host_mb": self.host_mb,
        }


@dataclass
class SetupPlan:
    rungs: list[Rung] = field(default_factory=list)
    needs_cpu: bool = False
    warnings: list[str] = field(default_factory=list)
    budgets: list[GpuBudget] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "rungs": [r.as_dict() for r in self.rungs],
            "needs_cpu": self.needs_cpu,
            "warnings": self.warnings,
            "budgets": [b.__dict__ for b in self.budgets],
        }


PROJECTION_ESTIMATED = (
    "Peldaños calculados con la estimación de oCabra porque falta llama-fit-params "
    "(menos exacta: deja margen). Reinstala llama.cpp desde Backends para la proyección "
    "real y pulsa «Configurar automáticamente» en el editor."
)

PROJECTION_UNAVAILABLE = (
    "No se pudo proyectar la memoria (falta llama-fit-params en el backend de llama.cpp): "
    "no se han creado peldaños. Reinstala llama.cpp desde Backends y pulsa «Configurar "
    "automáticamente» en el editor del modelo."
)

_GPU_NAME_NOISE = {"nvidia", "geforce", "rtx", "gtx", "laptop", "gpu", "graphics", "tesla"}


def _gpu_label(name: str) -> str:
    """Short card name for a rung label: «NVIDIA GeForce RTX 3090» → «3090»,
    «… RTX 4060 Laptop GPU» → «4060» (``split()[-1]`` gave «GPU»)."""
    words = [w for w in str(name or "").split() if w.lower() not in _GPU_NAME_NOISE]
    if not words:
        return "GPU"
    if len(words) > 1 and words[1].lower() in {"ti", "super"}:
        return f"{words[0]} {words[1]}"
    return words[0]


def _multi_label(gpus: list[int]) -> str:
    return "Dual" if len(gpus) == 2 else f"{len(gpus)} GPU"


def _gpu_value(gpu: Any, name: str, default: Any = 0) -> Any:
    return getattr(gpu, name, None) if not isinstance(gpu, dict) else gpu.get(name, default)


async def gpu_budgets(
    model_manager: Any,
    indices: list[int],
    *,
    margin_mb: int = PLAN_MARGIN_MB,
    release: bool = True,
    threshold: bool = True,
) -> list[GpuBudget]:
    """What each selected GPU can give one model, if every oCabra model left.

    Counted by the scheduler's own rule (``get_free_vram_if_released`` with
    every oCabra model on that GPU), so the buffer, service reservations and
    processes oCabra does not own (a desktop) stay out. Matching workers by
    the PIDs of the polled process list failed on Mapache, where those are the
    host's PIDs and ``WorkerInfo.pid`` the container's: two loaded encoders
    counted as foreign memory, the budget fell to 147 MB and the editor and
    the planner found no configuration at all. The eviction threshold also
    caps the budget when it is stricter than the buffer (large cards).

    ``margin_mb``: left free on top (``PLAN_MARGIN_MB`` for a plan applied
    later; 0 for a figure taken at load time, inside the load gate).
    ``release=False``: only what is free now, for a load that may not evict.
    ``threshold=False``: the buffer only, i.e. the figure admission compares.
    """
    gm = getattr(model_manager, "_gpu_manager", None)
    if gm is None:
        return []
    states = list(getattr(model_manager, "_states", {}).values())
    eviction_threshold = float(settings.vram_eviction_threshold or 0.96)
    buffer = int(settings.vram_buffer_mb or 0)
    out: list[GpuBudget] = []
    for gpu in await gm.get_all_states():
        index = int(_gpu_value(gpu, "index"))
        if index not in indices:
            continue
        total = int(_gpu_value(gpu, "total_vram_mb") or 0)
        released = {
            str(getattr(s, "model_id", id(s))): getattr(
                getattr(s, "worker_info", None), "pid", None
            )
            for s in states
            if index in (getattr(s, "current_gpu", None) or [])
        }
        # Ollama carga sus modelos en su propio proceso (``WorkerInfo.pid`` es
        # 0): sin esto, un modelo de Ollama aún residente contaba como memoria
        # ajena y el plan de un modelo nuevo salía con un contexto mínimo (en
        # un pod de benchmarks, todo lo de llama.cpp medido tras uno de Ollama
        # daba «context_length_exceeded»). oCabra lo descarga como los demás.
        for proc in _gpu_value(gpu, "processes") or []:
            name = str(_gpu_value(proc, "process_name") or "")
            pid = _gpu_value(proc, "pid")
            if "ollama" in name.lower() and isinstance(pid, int) and pid > 0:
                released[f"ollama-runner:{pid}"] = pid
        if not release:
            room = int(await gm.get_free_vram(index))
        else:
            try:
                room = int(await gm.get_free_vram_if_released(index, released, measured=True))
            except TypeError:  # a manager without the measured mode
                room = int(await gm.get_free_vram_if_released(index, released))
        # The buffer is already out of ``room``; the threshold only bites when
        # it reserves more than the buffer.
        if threshold:
            room -= max(0, (total - buffer) - int(total * eviction_threshold))
        room -= max(0, int(margin_mb))
        out.append(
            GpuBudget(
                index=index,
                name=str(_gpu_value(gpu, "name", "") or f"GPU {index}"),
                total_mb=total,
                budget_mb=max(0, room),
            )
        )
    out.sort(key=lambda b: b.budget_mb, reverse=True)
    return out


def materialized_extra(state: Any) -> dict[str, Any]:
    """``state.extra_config`` with the weight paths resolved, as at load time.

    A model registered from an Ollama tag stores no ``model_path``: oCabra
    resolves it from the artifact right before each load, so planning without
    this finds no weights (2026-11-16, gemma4:26b).
    """
    extra = copy.deepcopy(state.extra_config or {})
    artifact = getattr(state, "artifact", None)
    if not artifact:
        return extra
    try:
        from ocabra.core import artifacts as model_artifacts

        return model_artifacts.materialize(
            state.backend_type, artifact, extra, model_artifacts.ollama_root()
        )
    except Exception as exc:  # noqa: BLE001 - plan with what is there
        logger.info("auto_setup_materialize_failed", error=str(exc))
        return extra


class _Projector:
    """Projections for one model, with the base config plus overrides."""

    def __init__(self, backend: Any, state: Any) -> None:
        self._backend = backend
        self._state = state
        self._extra = materialized_extra(state)
        #: Set while planning rungs with weights in RAM (from
        #: ``offload_limit_mb``): a projection whose host side needs more than
        #: this (see ``ram_need``) does not fit.
        self.host_limit_mb: int | None = None
        self.offload_limit_mb: int | None = None
        #: The part of ``offload_limit_mb`` that is ZFS ARC: it makes room for
        #: weights pinned in RAM, not for weights mapped from the file (see
        #: host_memory.read_host_memory and ``_ram_fits``).
        self.arc_mb: int = 0
        #: ``host_mb`` → RAM a load must keep resident (mlock, lookup tables).
        self.ram_need: Any = lambda host_mb: host_mb
        #: MiB of the CPU side that stays mapped even pinned (host_memory.lazy_tables_mb).
        self.lazy_mb: int = 0
        #: Some projection came back but went over ``host_limit_mb``.
        self.hit_ram_limit = False
        #: The least RAM a split that fits the GPUs needed when even that one
        #: did not fit in RAM: ``{"needed_mb", "limit_mb"}`` (see
        #: ``note_ram_short``), so «does not fit» can say it is the RAM and
        #: by how much. None while nothing failed for RAM alone.
        self.ram_short: dict[str, int] | None = None
        #: The backend returned no projection at all (no llama-fit-params).
        self.unavailable = False
        #: MiB of MoE experts per layer (GGUF), to size the expert cache.
        self.expert_mb_by_layer: tuple[float, ...] = ()
        #: The model's config sets its micro-batch: the plan keeps it.
        section = self._extra.get("llama_cpp") if isinstance(self._extra, dict) else None
        self.fixed_ubatch = bool(isinstance(section, dict) and section.get("ubatch_size"))

    def note_ram_short(self, host_mb: int, limit_mb: int | None) -> None:
        """Remember that a split fitting the GPUs needed ``host_mb`` of host
        side and the RAM only had ``limit_mb`` (keeps the smallest need)."""
        if limit_mb is None:
            return
        need = int(self.ram_need(int(host_mb or 0)))
        if self.ram_short is None or need < self.ram_short["needed_mb"]:
            self.ram_short = {"needed_mb": need, "limit_mb": int(limit_mb)}

    async def __call__(self, gpus: list[int], overrides: dict[str, Any]) -> dict | None:
        extra = copy.deepcopy(self._extra)
        section = dict(extra.get("llama_cpp") or {})
        section.pop("launch_ctx_size", None)
        # The devices are the user's choice here: the base config's own GPU
        # exclusions would hide them (gemma4:26b keeps GPU 0 disabled, and its
        # plan on GPU 0 projected everything into RAM).
        section.pop("disabled_gpus", None)
        section.pop("main_gpu", None)
        section.update({k: v for k, v in overrides.items() if v is not None})
        # ``gpu_layers: None`` in a placement means every layer on the GPU, and
        # that is what the load applies (runtime_coordinator writes 999).
        # Dropping the key instead left the backend's global default
        # (``llama_cpp_gpu_layers``, 0 = CPU only): the editor's «Auto» with
        # experts in RAM projected a CPU-only load, 2.6 GB under the real one,
        # raised the micro-batch on that figure and proposed an expert cache
        # the load then refused (tester, RX 6650 XT, 2026-12-22, backends#56).
        if "gpu_layers" in overrides and overrides["gpu_layers"] is None:
            section["gpu_layers"] = 999
        for key in (
            "n_cpu_moe",
            "tensor_split",
            "split_mode",
            "moe_cache_mib",
            "mmap",
            "ubatch_size",
            "batch_size",
        ):
            if key in overrides and overrides[key] is None:
                section.pop(key, None)
        extra["llama_cpp"] = section
        extra.pop("_runtime", None)
        proj = await self._backend.project_memory(self._state.backend_model_id, gpus, extra)
        if proj is None:
            # No llama-fit-params (a source build where it did not compile):
            # plan with the formula estimate instead of planning nothing.
            self.unavailable = True
            proj = formula_projection(gpus, section)
            if proj is None:
                return None
        if self.host_limit_mb is not None:
            need = int(self.ram_need(int(proj.get("host_mb") or 0)))
            if need > self.host_limit_mb:
                self.hit_ram_limit = True
                return {**proj, "over_ram": True}
        return proj


def formula_projection(gpus: list[int], section: dict[str, Any]) -> dict | None:
    """``llama-fit-params``-shaped projection from oCabra's own estimate
    (``vram_planner``): GGUF header + file size + KV per token. Less exact
    (no compute buffers measured, MTP and vision approximated), so plans made
    with it carry a warning. ``None`` without a readable GGUF.
    """
    from ocabra.core import host_memory
    from ocabra.core import vram_planner as vp

    path = section.get("model_path")
    arch = vp.arch_from_gguf(path) if path else None
    file_mb = host_memory.file_mb(path) if path else 0
    if arch is None or not file_mb:
        return None
    layers = max(1, int(arch.layers or 1))
    raw_layers = section.get("gpu_layers")
    gpu_layers = None if raw_layers is None or int(raw_layers) >= layers else int(raw_layers)
    if not gpus or gpu_layers == 0:
        return {"vram_by_gpu": {}, "estimated_vram_mb": 0, "host_mb": int(file_mb)}
    n_cpu_moe = int(section["n_cpu_moe"]) if section.get("n_cpu_moe") else None
    kv_bytes = vp.kv_dtype_bytes_for_cache_type(section.get("cache_type_k") or "q8_0")
    total = vp.plan_llama_cpp_vram_mb(
        arch,
        file_mb,
        int(section.get("ctx_size") or 4096),
        gpu_layers=gpu_layers,
        kv_dtype_bytes=kv_bytes,
        parallel_slots=int(section.get("parallel_slots") or 1),
        n_cpu_moe=n_cpu_moe,
    )
    offloaded = layers if gpu_layers is None else gpu_layers
    host = file_mb * (1 - offloaded / layers) + vp.moe_cpu_weights_mb(
        file_mb, layers, offloaded, n_cpu_moe, expert_mb_by_layer=arch.expert_mb_by_layer
    )
    split = [float(x) for x in (section.get("tensor_split") or [])] or [1.0] * len(gpus)
    if len(split) != len(gpus) or sum(split) <= 0:
        split = [1.0] * len(gpus)
    per_gpu = {g: int(total * w / sum(split)) for g, w in zip(gpus, split, strict=True)}
    from ocabra.backends.llama_cpp_backend import moe_cache_split_mb

    cache = moe_cache_split_mb(section, list(gpus))
    for gpu, mb in cache.items():
        per_gpu[gpu] = per_gpu.get(gpu, 0) + mb
    total += sum(cache.values())
    return {
        "vram_by_gpu": per_gpu,
        "estimated_vram_mb": int(total),
        "host_mb": int(host),
        "source": "formula",
    }


def _fits(projection: dict | None, budgets: dict[int, int]) -> bool:
    if not projection or projection.get("over_ram"):
        return False
    per_gpu = projection.get("vram_by_gpu") or {}
    if not per_gpu and budgets:
        return False
    return all(int(mb) <= budgets.get(int(g), 0) for g, mb in per_gpu.items())


async def _max_context(
    project: _Projector,
    gpus: list[int],
    overrides: dict[str, Any],
    budgets: dict[int, int],
    native: int,
) -> tuple[int, dict | None]:
    """Largest context (multiple of GRANULARITY, ≤ native) that fits, or 0."""
    lo, hi = MIN_CONTEXT, max(MIN_CONTEXT, native)
    best, best_proj = 0, None
    proj = await project(gpus, {**overrides, "ctx_size": lo})
    if not _fits(proj, budgets):
        return 0, None
    best, best_proj = lo, proj
    proj = await project(gpus, {**overrides, "ctx_size": hi})
    if _fits(proj, budgets):
        return hi, proj
    lo_steps, hi_steps = lo // GRANULARITY, hi // GRANULARITY
    while hi_steps - lo_steps > 1:
        mid = (lo_steps + hi_steps) // 2
        proj = await project(gpus, {**overrides, "ctx_size": mid * GRANULARITY})
        if _fits(proj, budgets):
            lo_steps, best, best_proj = mid, mid * GRANULARITY, proj
        else:
            hi_steps = mid
    return best, best_proj


def _split(gpus: list[int], budgets: dict[int, int], mode: str = "layer") -> dict[str, Any]:
    """Multi-GPU split: ``mode`` comes from the model's base config (qwen3.8
    keeps ``tensor``, +9 % prefill with P2P/NCCL), else ``layer``."""
    if len(gpus) < 2:
        return {"split_mode": None, "tensor_split": None}
    return {
        "split_mode": mode,
        "tensor_split": [float(max(1, budgets.get(g, 1))) for g in gpus],
    }


def offload_overrides(n: int, *, layers: int, moe: bool) -> dict[str, Any]:
    """Placement with ``n`` expert layers (MoE) or ``n`` whole layers (dense) in RAM."""
    return (
        {"gpu_layers": 999, "n_cpu_moe": n or None}
        if moe
        else {"gpu_layers": max(0, layers - n), "n_cpu_moe": None}
    )


#: Rounds of ``_rebalance``: the per-GPU sizes are not linear in the split
#: (fixed buffers, whole layers), so it converges in a few steps.
REBALANCE_ROUNDS = 4


async def _rebalance(
    project: _Projector,
    gpus: list[int],
    overrides: dict[str, Any],
    proj: dict,
    budgets: dict[int, int],
) -> dict | None:
    """Re-split layers across GPUs by what each really takes, so one GPU is
    not full while another sits half empty. Returns the first projection that
    fits (with ``tensor_split`` set to the split used), or None.

    ``tensor_split`` shares out *layers*, and with experts in RAM
    (``n_cpu_moe``) the first layers are light: split by budget, the first
    GPU got them and stayed almost empty while the second, with every expert
    left on GPU, set the limit. Mistral Small 4 on 3090+3060: 3 GB used of
    the 3090's 23, 29 of 36 expert layers sent to RAM (2026-12-17).
    """
    split = overrides.get("tensor_split")
    if len(gpus) < 2 or not split or overrides.get("split_mode") not in (None, "layer"):
        return None
    ratios = [float(r) for r in split]
    for _ in range(REBALANCE_ROUNDS):
        per_gpu = {int(g): int(mb) for g, mb in (proj.get("vram_by_gpu") or {}).items()}
        if not per_gpu:
            return None
        ratios = [
            r * budgets.get(g, 0) / max(1, per_gpu.get(g, 1))
            for r, g in zip(ratios, gpus, strict=True)
        ]
        total = sum(ratios)
        if total <= 0:
            return None
        ratios = [round(r / total * 100, 2) for r in ratios]
        proj = await project(gpus, {**overrides, "tensor_split": ratios})
        if proj is None:
            return None
        if _fits({**proj, "over_ram": False}, budgets):
            return {**proj, "tensor_split": ratios}
    return None


async def min_offload(
    project: _Projector,
    gpus: list[int],
    budgets: dict[int, int],
    context: int,
    *,
    base: dict[str, Any],
    layers: int,
    moe: bool,
) -> tuple[int | None, dict | None]:
    """Fewest expert layers (MoE) or layers (dense) in RAM that fit ``context``.

    The fastest split for that context: every layer left in RAM costs speed.
    ``(None, None)`` when not even everything in RAM fits.
    """

    # Searched on the GPU side alone: each layer moved to RAM frees VRAM but
    # takes RAM, so with a RAM limit «everything in RAM» is no longer the
    # split that surely fits. Mistral Small 4 (48 GB) on 3060+3090 with 37 GB
    # of RAM free: all experts in RAM needed 48 GB of it, the search gave up
    # there and the plan said it did not fit, while ~15 GB in RAM did
    # (2026-12-17). The fewest layers in RAM that fit the GPUs is also the
    # split that needs the least RAM: if that one is over, none fits.
    async def _try(n: int) -> dict | None:
        over = {**base, **offload_overrides(n, layers=layers, moe=moe), "ctx_size": context}
        proj = await project(gpus, over)
        if proj is None:
            return None
        if _fits({**proj, "over_ram": False}, budgets):
            return proj
        balanced = await _rebalance(project, gpus, over, proj, budgets)
        return balanced

    def _result(n: int, proj: dict) -> tuple[int | None, dict | None]:
        if proj.get("over_ram"):
            # The fewest layers in RAM that fit the GPUs is also the split
            # that needs the least RAM (see above): that is what is missing.
            project.note_ram_short(int(proj.get("host_mb") or 0), project.host_limit_mb)
            return None, None
        return n, proj

    best = await _try(layers)
    if best is None:
        return None, None
    lo, hi = -1, layers  # lo: known not to fit (-1 = untried 0), hi: fits
    if (proj := await _try(0)) is not None:
        return _result(0, proj)
    lo = 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        proj = await _try(mid)
        if proj is not None:
            hi, best = mid, proj
        else:
            lo = mid
    return _result(hi, best)


async def moe_in_ram(
    project: _Projector,
    gpus: list[int],
    base: dict[str, Any],
    budgets: dict[int, int],
    native: int,
    target: int,
    layers: int,
) -> tuple[int, dict[str, Any], dict | None] | None:
    """Every expert in RAM and the largest GPU cache (up to
    ``MOE_CACHE_SHARE`` of them) that still leaves ``target`` context, pinned
    when the RAM has room. ``(context, placement, projection)``, or None when
    not even that fits (GPU or RAM): the caller falls back to whole layers."""
    over = {**base, "gpu_layers": 999, "n_cpu_moe": layers}
    cache = await _largest_cache(project, gpus, over, budgets, target)
    candidate = {**over, "moe_cache_mib": cache} if cache >= MOE_CACHE_MIN_MB else over
    ctx, proj = await _max_context(project, gpus, candidate, budgets, native)
    if ctx < target or proj is None:
        return None
    placement: dict[str, Any] = {"gpu_layers": None, "n_cpu_moe": layers}
    if "moe_cache_mib" in candidate:
        placement["moe_cache_mib"] = candidate["moe_cache_mib"]
    # Pinned, the CPU side is read into locked RAM, except the per-layer tables
    # llama.cpp keeps reading on demand from the file (lazy_mb).
    pinned_mb = _pinned_mb(project, int(proj.get("host_mb") or 0))
    if project.offload_limit_mb and pinned_mb <= project.offload_limit_mb * PIN_RAM_SHARE:
        placement["mmap"] = False
    elif not _mapped_fits(project, pinned_mb):
        return None
    return ctx, placement, proj


#: Steps of the expert cache search (MiB).
MOE_CACHE_STEP_MB = 256


async def _largest_cache(
    project: _Projector,
    gpus: list[int],
    over: dict[str, Any],
    budgets: dict[int, int],
    target: int,
) -> int:
    """The largest expert cache (up to ``MOE_CACHE_SHARE`` of the experts, in
    ``MOE_CACHE_STEP_MB`` steps) that still leaves ``target`` context; 0 when
    not even ``MOE_CACHE_MIN_MB`` does.

    The cache is what makes decode fast with every expert in RAM, and the
    context beyond the target is rarely used: Ornith-1.5-35B on a 3060 with
    the cache halved from 6.6 to 3.3 GB (6.6 missed by 120 MB with the 2048
    micro-batch) generated 55 t/s at 256k; with 6.6 GB and 64k, 71 t/s
    (2026-12-17). Halving threw away up to half the cache for a few MB.
    """
    step = MOE_CACHE_STEP_MB
    top = int(sum(project.expert_mb_by_layer) * MOE_CACHE_SHARE) // step
    lo = MOE_CACHE_MIN_MB // step

    async def _fits_with(units: int) -> bool:
        proj = await project(gpus, {**over, "moe_cache_mib": units * step, "ctx_size": target})
        return _fits(proj, budgets)

    if top < lo:
        return 0
    if await _fits_with(top):
        return top * step
    if not await _fits_with(lo):
        return 0
    while top - lo > 1:  # lo fits, top does not
        mid = (lo + top) // 2
        if await _fits_with(mid):
            lo = mid
        else:
            top = mid
    return lo * step


def _pinned_mb(project: _Projector, host_mb: int) -> int:
    """RAM a pinned load (``--load-mode none``) reads in: the CPU side minus
    the tables llama.cpp keeps mapped anyway (``project.lazy_mb``)."""
    return max(0, int(host_mb) - int(getattr(project, "lazy_mb", 0) or 0))


def _mapped_fits(project: _Projector, host_mb: int) -> bool:
    """Whether weights mapped from the file (mmap, not pinned) fit in RAM
    without counting the ZFS ARC, which does not give way to them.

    Measured as what stays resident (``project.ram_need``): row-lookup
    tables mapped from the file are paged in a few KB per token. Counting
    them raw, Qwen4-35B-A3B GSQ-RCO's 21.8 GB n-gram table
    (``per_layer_token_embd``) made a 24 GB node «not fit» every split with
    experts in RAM: the plan said «No cabe ni repartido entre GPU y RAM»
    and fell back to 38 of 40 expert layers in RAM (tester, 2026-12-21).
    """
    if not project.offload_limit_mb or not host_mb:
        return True
    return int(project.ram_need(host_mb)) <= project.offload_limit_mb - project.arc_mb


async def _fit_on(
    project: _Projector,
    gpus: list[int],
    budgets: dict[int, int],
    native: int,
    *,
    layers: int,
    moe: bool,
    allow_cpu: bool,
    mode: str = "layer",
) -> tuple[int, dict[str, Any], dict | None]:
    """``(context, placement, projection)`` for ``gpus``; context 0 = no fit."""
    base = {"parallel_slots": DEFAULT_PARALLEL, **_split(gpus, budgets, mode)}
    full = {**base, "gpu_layers": 999, "n_cpu_moe": None}
    ctx, proj = await _max_context(project, gpus, full, budgets, native)
    if ctx or not allow_cpu or layers <= 0:
        return ctx, ({"gpu_layers": None, "n_cpu_moe": None} if ctx else {}), proj
    return await _offload_on(
        project,
        gpus,
        budgets,
        native,
        min(native, TARGET_CONTEXT),
        layers=layers,
        moe=moe,
        base=base,
    )


async def _offload_on(
    project: _Projector,
    gpus: list[int],
    budgets: dict[int, int],
    native: int,
    target: int,
    *,
    layers: int,
    moe: bool,
    base: dict[str, Any],
) -> tuple[int, dict[str, Any], dict | None]:
    """``_split_to_ram``, also with ``OFFLOAD_UBATCHES`` (largest first) when the model does not
    fix its micro-batch: kept if the context stays above the target and
    ``OFFLOAD_UBATCH_KEEP_SHARE`` of ``OFFLOAD_UBATCH_KEEP_CONTEXT`` (or of
    what it was without it)."""
    plain = await _split_to_ram(
        project, gpus, budgets, native, target, layers=layers, moe=moe, base=base
    )
    if project.fixed_ubatch:
        return plain
    keep = min(plain[0], OFFLOAD_UBATCH_KEEP_CONTEXT) * OFFLOAD_UBATCH_KEEP_SHARE
    plain_place = plain[1]
    for ubatch in OFFLOAD_UBATCHES:
        big = {**base, "ubatch_size": ubatch, "batch_size": ubatch}
        ctx, place, proj = await _split_to_ram(
            project, gpus, budgets, native, target, layers=layers, moe=moe, base=big
        )
        decode_kept = _ram_layers(place, layers) <= (
            _ram_layers(plain_place, layers) + OFFLOAD_UBATCH_EXTRA_RAM_LAYERS
        ) and int(place.get("moe_cache_mib") or 0) * 2 >= int(plain_place.get("moe_cache_mib") or 0)
        if ctx and ctx >= target and ctx >= keep and decode_kept:
            return ctx, {**place, "ubatch_size": ubatch}, proj
    return plain


def _ram_layers(placement: dict[str, Any], layers: int) -> int:
    """Layers (dense) or expert layers (MoE) a placement leaves in RAM."""
    if placement.get("n_cpu_moe"):
        return int(placement["n_cpu_moe"])
    gpu_layers = placement.get("gpu_layers")
    return max(0, layers - int(gpu_layers)) if gpu_layers is not None else 0


async def _with_offload_ubatch(
    project: _Projector,
    gpus: list[int],
    over: dict[str, Any],
    placement: dict[str, Any],
    proj: dict | None,
    max_ctx: int,
    context: int,
    budgets: dict[int, int],
    native: int,
) -> tuple[dict[str, Any], dict | None, int]:
    """The editor's «Auto» split with ``OFFLOAD_UBATCH`` when it still holds
    ``context`` (same split): ``(placement, projection, max)``.

    The expert cache was sized with the default micro-batch, and a bigger one
    takes compute buffer out of it: the cache is searched again for each
    micro-batch, and that micro-batch is kept only while the cache stays at
    half or more, the rule the rungs follow (``_offload_on``).
    """
    if project.fixed_ubatch:
        return placement, proj, max_ctx
    cache = int(placement.get("moe_cache_mib") or 0)
    for ubatch in OFFLOAD_UBATCHES:
        big = {**over, "ubatch_size": ubatch, "batch_size": ubatch}
        big_place = {**placement, "ubatch_size": ubatch}
        if cache:
            fitted = min(cache, await _largest_cache(project, gpus, big, budgets, context))
            if fitted * 2 < cache:
                continue
            big = {**big, "moe_cache_mib": fitted}
            big_place["moe_cache_mib"] = fitted
        big_proj = await project(gpus, {**big, "ctx_size": context})
        if _fits(big_proj, budgets):
            big_max, _ = await _max_context(project, gpus, big, budgets, native)
            return big_place, big_proj, big_max
    return placement, proj, max_ctx


async def _split_to_ram(
    project: _Projector,
    gpus: list[int],
    budgets: dict[int, int],
    native: int,
    target: int,
    *,
    layers: int,
    moe: bool,
    base: dict[str, Any],
) -> tuple[int, dict[str, Any], dict | None]:
    """Fewest layers/experts in RAM for ``target``, then the largest context
    with that split. Only within the RAM the host has free (``offload_limit_mb``)."""
    project.host_limit_mb = project.offload_limit_mb
    try:
        if moe and project.expert_mb_by_layer:
            in_ram = await moe_in_ram(project, gpus, base, budgets, native, target, layers)
            if in_ram is not None:
                return in_ram
        found, found_proj = await min_offload(
            project, gpus, budgets, target, base=base, layers=layers, moe=moe
        )
        n_off = layers if found is None else found
        balanced = (found_proj or {}).get("tensor_split")
        if balanced:
            base = {**base, "tensor_split": balanced}
        over = (
            {**base, "gpu_layers": 999, "n_cpu_moe": n_off}
            if moe
            else {**base, "gpu_layers": max(0, layers - n_off), "n_cpu_moe": None}
        )
        ctx, proj = await _max_context(project, gpus, over, budgets, native)
    finally:
        project.host_limit_mb = None
    placement = (
        {"gpu_layers": None, "n_cpu_moe": n_off}
        if moe
        else {"gpu_layers": max(0, layers - n_off), "n_cpu_moe": None}
    )
    if balanced:
        placement["tensor_split"] = balanced
    # Same rule as moe_in_ram: weights in RAM read pinned when it has room.
    host_mb = int((proj or {}).get("host_mb") or 0)
    if (
        ctx
        and host_mb
        and project.offload_limit_mb
        and _pinned_mb(project, host_mb) <= project.offload_limit_mb * PIN_RAM_SHARE
    ):
        placement["mmap"] = False
    elif ctx and not _mapped_fits(project, host_mb):
        # Mapped, it would only fit by counting the ARC: the host would page.
        project.hit_ram_limit = True
        project.note_ram_short(host_mb, (project.offload_limit_mb or 0) - project.arc_mb)
        return 0, placement, proj
    return ctx, placement, proj


async def _probe_from_projection(
    project: _Projector,
    gpus: list[int],
    overrides: dict[str, Any],
    context: int,
    projection: dict,
    budgets: dict[int, int],
) -> dict[str, Any] | None:
    """A context probe built from two projections instead of a real run."""
    step = min(context // 2, 32768)
    if step < GRANULARITY:
        return None
    lower = await project(gpus, {**overrides, "ctx_size": context - step})
    if not lower:
        return None
    used = {str(g): int(mb) for g, mb in (projection.get("vram_by_gpu") or {}).items()}
    low = {str(g): int(mb) for g, mb in (lower.get("vram_by_gpu") or {}).items()}
    kv = {g: round(max(0.0, (used[g] - low.get(g, used[g])) / (step / 1024)), 2) for g in used}
    return {
        "pool_tokens": context,
        "context_tokens": context,
        "gpu_indices": gpus,
        "used_mb": used,
        "limit_mb": {str(g): int(budgets.get(g, 0)) for g in gpus},
        "kv_mb_per_1k": kv,
        "capped_by": "projection",
        "full_validated": False,
        "source": "llama_fit",
    }


async def plan_setup(
    model_manager: Any,
    backend: Any,
    state: Any,
    *,
    gpus: list[int],
    allow_cpu: bool,
) -> SetupPlan:
    """Plan the rungs for ``state`` on the selected devices (nothing written)."""
    from ocabra.core import host_memory

    section = materialized_extra(state).get("llama_cpp") or {}
    if not isinstance(section, dict):
        section = {}
    mlock_opt = section.get("mlock")
    mlock = bool(settings.llama_cpp_mlock if mlock_opt is None else mlock_opt)
    model_file_mb = host_memory.file_mb(section.get("model_path"))
    lookup_mb = host_memory.lookup_tables_mb(section.get("model_path"))
    lazy_mb = host_memory.lazy_tables_mb(section.get("model_path"))

    def ram_need(host_mb: int) -> int:
        return host_memory.llama_ram_need_mb(
            host_mb, model_file_mb=model_file_mb, mlock=mlock, lookup_mb=lookup_mb
        )

    mem = host_memory.read_host_memory() if allow_cpu else None
    ram_limit = max(0, int(mem["available_mb"]) - host_memory.RAM_MARGIN_MB) if mem else None
    project = _Projector(backend, state)
    project.arc_mb = int((mem or {}).get("arc_mb") or 0)
    project.lazy_mb = lazy_mb
    from ocabra.core.cuda_probe import cuda_problem

    cuda_broken = await asyncio.to_thread(cuda_problem) if gpus else None
    if cuda_broken:
        # Without CUDA llama-fit-params sees no GPU and every projection
        # "does not fit": plan for what will really run (the CPU), and say why.
        gpus = []
    plan = await _plan_setup(
        model_manager,
        backend,
        state,
        gpus=gpus,
        allow_cpu=allow_cpu,
        ram_limit_mb=ram_limit,
        ram_need=ram_need,
        project=project,
    )
    if project.unavailable and plan.rungs:
        plan.warnings.insert(0, PROJECTION_ESTIMATED)
    if cuda_broken:
        plan.warnings.insert(0, cuda_broken)
    warn_ram(plan, mlock=mlock, model_file_mb=model_file_mb, lookup_mb=lookup_mb)
    return plan


async def _plan_setup(
    model_manager: Any,
    backend: Any,
    state: Any,
    *,
    gpus: list[int],
    allow_cpu: bool,
    ram_limit_mb: int | None = None,
    ram_need: Any = None,
    project: _Projector | None = None,
) -> SetupPlan:
    from ocabra.core import vram_planner as vp

    plan = SetupPlan()
    budgets_list = await gpu_budgets(model_manager, list(gpus))
    plan.budgets = budgets_list
    budgets = {b.index: b.budget_mb for b in budgets_list}
    project = project or _Projector(backend, state)
    project.offload_limit_mb = ram_limit_mb
    if ram_need is not None:
        project.ram_need = ram_need

    section = materialized_extra(state).get("llama_cpp") or {}
    base_mode = str(section.get("split_mode") or "")
    mode = base_mode if base_mode in {"layer", "row", "tensor"} else "layer"
    model_file = section.get("model_path")
    arch = vp.arch_from_gguf(model_file) if model_file else None
    layers = int(getattr(arch, "layers", 0) or 0)
    moe = bool(getattr(arch, "expert_mb_by_layer", ()))
    project.expert_mb_by_layer = tuple(getattr(arch, "expert_mb_by_layer", ()) or ())
    native = int(getattr(arch, "context_length", 0) or section.get("ctx_size") or 32768)
    native = max(MIN_CONTEXT, min(native, MAX_CONTEXT) // GRANULARITY * GRANULARITY)

    if not budgets_list:
        if not allow_cpu:
            plan.warnings.append("No hay ninguna GPU seleccionada ni CPU.")
            return plan
        overrides = {"parallel_slots": DEFAULT_PARALLEL, "gpu_layers": 0}
        ctx = min(native, TARGET_CONTEXT)
        proj = await project([], {**overrides, "ctx_size": ctx})
        plan.rungs.append(
            Rung(
                key="normal",
                label=f"CPU · {ctx // 1024}k",
                gpus=[],
                context=ctx,
                placement={"gpu_layers": 0},
                host_mb=int((proj or {}).get("host_mb") or 0),
            )
        )
        return plan

    big = budgets_list[0].index
    all_gpus = [b.index for b in budgets_list]

    single_ctx, single_place, single_proj = await _fit_on(
        project, [big], budgets, native, layers=layers, moe=moe, allow_cpu=False, mode=mode
    )
    if project.unavailable and single_proj is None and not single_ctx:
        # Neither llama-fit-params nor a readable GGUF for the formula: the
        # plan would read as «does not fit anywhere» and the model kept its
        # native context with every layer on the GPU, failing at first load.
        probe = await project([big], {"ctx_size": MIN_CONTEXT, "gpu_layers": 999})
        if probe is None:
            plan.warnings.append(PROJECTION_UNAVAILABLE)
            return plan
    if single_ctx:
        plan.rungs.append(
            Rung(
                key="normal",
                label=f"{_gpu_label(budgets_list[0].name)} · {single_ctx // 1024}k",
                gpus=[big],
                context=single_ctx,
                placement=single_place,
                vram_by_gpu=dict((single_proj or {}).get("vram_by_gpu") or {}),
                host_mb=int((single_proj or {}).get("host_mb") or 0),
            )
        )
        if len(all_gpus) > 1 and single_ctx < native:
            ctx, place, proj = await _fit_on(
                project,
                all_gpus,
                budgets,
                native,
                layers=layers,
                moe=moe,
                allow_cpu=False,
                mode=mode,
            )
            if ctx > single_ctx:
                overrides = {"parallel_slots": DEFAULT_PARALLEL, **_split(all_gpus, budgets, mode)}
                plan.rungs.append(
                    Rung(
                        key="extended",
                        label=f"{_multi_label(all_gpus)} · {ctx // 1024}k",
                        gpus=all_gpus,
                        context=ctx,
                        placement={**place, **_split(all_gpus, budgets, mode)},
                        vram_by_gpu=dict((proj or {}).get("vram_by_gpu") or {}),
                        host_mb=int((proj or {}).get("host_mb") or 0),
                        probe=await _probe_from_projection(
                            project, all_gpus, overrides, ctx, proj or {}, budgets
                        ),
                    )
                )
        best = max(r.context for r in plan.rungs)
        target = min(native, TARGET_CONTEXT)
        if allow_cpu and layers > 0 and best < target:
            # Fits a GPU only with a short context: with the CPU allowed, also
            # a rung that moves the fewest layers/experts to RAM to reach
            # TARGET_CONTEXT (slower, but a usable context on a small card).
            base = {"parallel_slots": DEFAULT_PARALLEL, **_split([big], budgets, mode)}
            ctx, place, proj = await _offload_on(
                project, [big], budgets, native, target, layers=layers, moe=moe, base=base
            )
            if ctx > best:
                plan.rungs.append(
                    Rung(
                        key="ram",
                        label=f"{_gpu_label(budgets_list[0].name)} · {ctx // 1024}k · RAM",
                        gpus=[big],
                        context=ctx,
                        placement=place,
                        vram_by_gpu=dict((proj or {}).get("vram_by_gpu") or {}),
                        host_mb=int((proj or {}).get("host_mb") or 0),
                    )
                )
        return plan

    # It does not fit on one GPU by itself: all selected GPUs, then the CPU.
    ctx, place, proj = await _fit_on(
        project, all_gpus, budgets, native, layers=layers, moe=moe, allow_cpu=allow_cpu, mode=mode
    )
    if not ctx:
        plan.needs_cpu = not allow_cpu
        speculative = section.get("speculative") if isinstance(section, dict) else None
        if allow_cpu and isinstance(speculative, dict) and speculative.get("spec_type"):
            plan.warnings.append(
                "No cabe con la decodificación especulativa: su borrador ocupa GPU. "
                "Quítala en Aceleración y vuelve a calcular."
            )
        elif not allow_cpu:
            plan.warnings.append(
                "No cabe en las GPU elegidas: marca también la CPU para dejar parte en RAM."
            )
        elif project.hit_ram_limit and ram_limit_mb is not None:
            short = ram_shortfall(project)
            plan.warnings.append(
                f"No cabe ni repartido entre GPU y RAM. {short['message']} Prueba una "
                "cuantización más pequeña o libera RAM."
                if short
                else "No cabe ni repartido entre GPU y RAM: haría falta más RAM libre de la "
                f"que hay ({ram_limit_mb / 1024:.1f} GB disponibles). Prueba una "
                "cuantización más pequeña."
            )
        else:
            plan.warnings.append(
                "No cabe ni con la CPU: el modelo es demasiado grande para estos dispositivos."
            )
        return plan
    multi = len(all_gpus) > 1
    placement = {**(_split(all_gpus, budgets, mode) if multi else {}), **place}
    in_ram = place.get("n_cpu_moe") or (place.get("gpu_layers") is not None)
    label = (_multi_label(all_gpus) if multi else _gpu_label(budgets_list[0].name)) + (
        f" · {ctx // 1024}k"
    )
    if in_ram:
        label += " · RAM"
    overrides = {"parallel_slots": DEFAULT_PARALLEL, **_split(all_gpus, budgets, mode)}
    if place.get("tensor_split"):
        overrides["tensor_split"] = place["tensor_split"]
    if place.get("ubatch_size"):
        overrides["ubatch_size"] = overrides["batch_size"] = place["ubatch_size"]
    plan.rungs.append(
        Rung(
            key="normal",
            label=label,
            gpus=all_gpus,
            context=ctx,
            placement=placement,
            vram_by_gpu=dict((proj or {}).get("vram_by_gpu") or {}),
            host_mb=int((proj or {}).get("host_mb") or 0),
            probe=(
                await _probe_from_projection(project, all_gpus, overrides, ctx, proj or {}, budgets)
                if multi and proj
                else None
            ),
        )
    )
    await _add_long_context_rung(
        plan, project, all_gpus, budgets, native, ctx, place, placement, overrides, label, multi
    )
    return plan


async def _add_long_context_rung(
    plan: SetupPlan,
    project: _Projector,
    gpus: list[int],
    budgets: dict[int, int],
    native: int,
    ctx: int,
    place: dict[str, Any],
    placement: dict[str, Any],
    overrides: dict[str, Any],
    label: str,
    multi: bool,
) -> None:
    """With every expert in RAM, «normal» keeps the largest expert cache that
    leaves ``TARGET_CONTEXT`` (decode speed); this adds «extended» with the
    full context and the cache that still fits, for the long requests (the
    runtime moves to it only when a request needs it)."""
    cache = int(place.get("moe_cache_mib") or 0)
    if not cache or not place.get("n_cpu_moe") or ctx >= native:
        return
    base = {**overrides, "gpu_layers": 999, "n_cpu_moe": place["n_cpu_moe"]}
    long_cache = await _largest_cache(project, gpus, base, budgets, native)
    candidate = {**base, "moe_cache_mib": long_cache} if long_cache else base
    long_ctx, long_proj = await _max_context(project, gpus, candidate, budgets, native)
    if long_ctx <= ctx or long_proj is None:
        return
    long_placement = {**placement, "moe_cache_mib": long_cache or None}
    plan.rungs.append(
        Rung(
            key="extended",
            label=label.replace(f" · {ctx // 1024}k", f" · {long_ctx // 1024}k"),
            gpus=gpus,
            context=long_ctx,
            placement=long_placement,
            vram_by_gpu=dict(long_proj.get("vram_by_gpu") or {}),
            host_mb=int(long_proj.get("host_mb") or 0),
            probe=(
                await _probe_from_projection(
                    project,
                    gpus,
                    {**overrides, "moe_cache_mib": long_cache or None},
                    long_ctx,
                    long_proj,
                    budgets,
                )
                if multi
                else None
            ),
        )
    )


def warn_ram(
    plan: SetupPlan, *, mlock: bool = False, model_file_mb: int = 0, lookup_mb: int = 0
) -> None:
    """Flag rungs whose RAM share does not fit in what this host has free.

    Against MemAvailable (reclaimable cache counts as free), keeping
    ``RAM_MARGIN_MB``; with ``mlock`` the whole GGUF is pinned, not only the
    experts left in RAM (see core/host_memory.py). Before, it compared the
    experts with 85 % of the *total* RAM and missed both.
    """
    from ocabra.core import host_memory

    mem = host_memory.read_host_memory()
    if not mem:
        return
    free = int(mem["available_mb"])
    for rung in plan.rungs:
        if not rung.host_mb and not mlock:
            continue
        need = host_memory.llama_ram_need_mb(
            rung.host_mb, model_file_mb=model_file_mb, mlock=mlock, lookup_mb=lookup_mb
        )
        if need + host_memory.RAM_MARGIN_MB <= free:
            continue
        text = (
            f"«{rung.label}» necesita {need / 1024:.1f} GB de RAM y ahora hay "
            f"{free / 1024:.1f} GB libres (de {mem['total_mb'] // 1024} GB)"
        )
        if mlock and model_file_mb > rung.host_mb:
            text += (
                f": con mlock bloquea el fichero entero; sin él bastarían "
                f"{rung.host_mb / 1024:.1f} GB"
            )
        plan.warnings.append(text + ".")


async def apply_setup(registry: Any, profile: Any, plan: SetupPlan) -> list[str]:
    """Replace ``profile``'s presets with the plan's rungs. Returns the keys.

    The old presets are read and deleted straight from the database, in the
    same transaction as the new ones. Going through ``profile.runtime_presets``
    (the registry's cache) raced with the seeding of the default preset on a
    new download: the seeded default was not in the cached object, survived,
    and the new default broke ``uq_profile_runtime_preset_default``
    (Qwen4-35B-A3B, 05/12). If the seed still lands in between, retry once.
    """
    from sqlalchemy import delete
    from sqlalchemy.exc import IntegrityError

    from ocabra.database import AsyncSessionLocal
    from ocabra.db.model_config import ProfileRuntimePreset

    if not plan.rungs:
        return []
    for attempt in range(2):
        try:
            async with AsyncSessionLocal() as session:
                await session.execute(
                    delete(ProfileRuntimePreset).where(
                        ProfileRuntimePreset.profile_id == profile.profile_id
                    )
                )
                await session.commit()
            # A fresh session per step: the registry validates against its
            # cache (duplicate keys, «the first preset is the default») and a
            # reused session reloads the profile from its identity map, stale.
            async with AsyncSessionLocal() as session:
                await registry._reload_profile(session, profile.profile_id)  # noqa: SLF001
            for priority, rung in enumerate(plan.rungs, start=1):
                placement = {
                    k: v
                    for k, v in rung.placement.items()
                    if v is not None
                    and k
                    in {
                        "split_mode",
                        "tensor_split",
                        "gpu_layers",
                        "n_cpu_moe",
                        "moe_cache_mib",
                        "mmap",
                        "ubatch_size",
                    }
                }
                async with AsyncSessionLocal() as session:
                    await registry.create_runtime_preset(
                        session,
                        profile.profile_id,
                        {
                            "preset_key": rung.key,
                            "label": rung.label,
                            "context_mode": "fixed",
                            "context_tokens": rung.context,
                            "parallelism": DEFAULT_PARALLEL,
                            "kv_cache_dtype": "q8",
                            "placement_policy": "forced" if rung.gpus else "auto",
                            "preferred_gpus": rung.gpus or None,
                            "enabled": True,
                            "is_default": priority == 1,
                            "priority": priority * 10,
                            "placement": {**placement, "auto": True}
                            if rung.gpus
                            else (placement or None),
                        },
                    )
            break
        except IntegrityError:
            # The failed commit expired the cached profile; left like that,
            # every later read of it raised DetachedInstanceError and
            # GET /ocabra/models answered 500 for an hour (05/12).
            async with AsyncSessionLocal() as session:
                await registry._reload_profile(session, profile.profile_id)  # noqa: SLF001
            if attempt:
                raise
            logger.info("auto_setup_apply_retry", profile_id=profile.profile_id)
    probes = {r.key: dict(r.probe) for r in plan.rungs if r.probe}
    if probes:
        from ocabra.core.measured_context import preset_measurement_config

        fresh = await registry.get(profile.profile_id)
        # The projected context holds for the preset as just created: record
        # its configuration so a load trusts it only while that still holds.
        for preset in getattr(fresh, "runtime_presets", None) or []:
            probe = probes.get(preset.preset_key)
            if probe is not None:
                probe["config"] = preset_measurement_config(preset, probe.get("gpu_indices"))
        policy = dict(getattr(fresh, "runtime_policy", None) or {})
        existing = dict(policy.get("context_probe") or {})
        existing.update(probes)
        policy["context_probe"] = existing
        async with AsyncSessionLocal() as session:
            await registry.update(session, profile.profile_id, {"runtime_policy": policy})
    logger.info(
        "auto_setup_applied",
        profile_id=profile.profile_id,
        rungs=[r.as_dict() for r in plan.rungs],
    )
    return [r.key for r in plan.rungs]


def ram_shortfall(project: _Projector) -> dict[str, Any] | None:
    """What is missing when a plan failed for host RAM alone, or None.

    ``{"needed_mb", "available_mb", "margin_mb", "total_mb", "message"}``:
    ``needed_mb`` is what the least RAM-hungry split that fits the GPUs must
    keep resident, ``available_mb`` what the host had for it (MemAvailable,
    plus the reclaimable ZFS ARC when it gives way) and ``margin_mb`` what
    oCabra keeps free on top (``host_memory.RAM_MARGIN_MB``). Before, the
    editor's «Auto» answered ``vramByGpu {}``, ``maxContext 0`` and «No cabe
    así ni dejando en la RAM todo lo posible» on a VM with 9.7 GB of its 24
    available, without a word about RAM (tester, 2026-12-22, backends#57).
    """
    from ocabra.core import host_memory

    short = project.ram_short
    if not short:
        return None
    margin = host_memory.RAM_MARGIN_MB
    available = max(0, int(short["limit_mb"]) + margin)
    needed = int(short["needed_mb"])
    mem = host_memory.read_host_memory() or {}
    total = int(mem.get("total_mb") or 0)
    of_total = f" de {total / 1024:.0f} GB" if total else ""
    return {
        "needed_mb": needed,
        "available_mb": available,
        "margin_mb": margin,
        "total_mb": total,
        "message": (
            f"Falta RAM libre del sistema: este reparto necesita {needed / 1024:.1f} GB "
            f"(más {margin / 1024:.0f} GB de margen) y hay {available / 1024:.1f} GB "
            f"disponibles{of_total}."
        ),
    }


_KV_TYPES = {"q8": "q8_0", "q4": "q4_0", "fp16": "f16", "bf16": "bf16", "fp8": "q8_0"}


async def plan_placement(
    model_manager: Any,
    backend: Any,
    state: Any,
    *,
    gpus: list[int],
    allow_cpu: bool,
    context: int,
    slots: int,
    kv: str = "q8",
) -> dict[str, Any]:
    """Best layer distribution for one chosen configuration (the editor's «Auto»).

    Same rules as the rungs: everything on the selected GPUs (split in
    proportion to what each can give) when it fits; otherwise, with the CPU
    allowed, the fewest MoE experts or layers in RAM. Also the largest
    context that placement holds, for the editor's slider. Projections are
    llama.cpp's own (or the formula without ``llama-fit-params``), so the
    editor shows the same numbers the planner and the load use.

    Returns ``{fits, placement, vram_by_gpu, host_mb, max_context, estimated,
    reason, ram}``: when it does not fit only because of the host RAM,
    ``ram`` is :func:`ram_shortfall` and ``reason`` its message; both None
    otherwise.
    """
    from ocabra.core import host_memory
    from ocabra.core import vram_planner as vp
    from ocabra.core.cuda_probe import cuda_problem

    cuda_broken = await asyncio.to_thread(cuda_problem) if gpus else None
    if cuda_broken:
        gpus = []  # see plan_setup: plan for the CPU it will really run on
    budgets_list = await gpu_budgets(model_manager, list(gpus))
    budgets = {b.index: b.budget_mb for b in budgets_list}
    project = _Projector(backend, state)
    section = materialized_extra(state).get("llama_cpp") or {}
    if not isinstance(section, dict):
        section = {}
    mlock_opt = section.get("mlock")
    mlock = bool(settings.llama_cpp_mlock if mlock_opt is None else mlock_opt)
    model_file_mb = host_memory.file_mb(section.get("model_path"))
    lookup_mb = host_memory.lookup_tables_mb(section.get("model_path"))
    project.ram_need = lambda host_mb: host_memory.llama_ram_need_mb(
        host_mb, model_file_mb=model_file_mb, mlock=mlock, lookup_mb=lookup_mb
    )
    project.lazy_mb = host_memory.lazy_tables_mb(section.get("model_path"))
    mem = host_memory.read_host_memory() if allow_cpu else None
    project.offload_limit_mb = (
        max(0, int(mem["available_mb"]) - host_memory.RAM_MARGIN_MB) if mem else None
    )
    project.arc_mb = int((mem or {}).get("arc_mb") or 0)
    arch = vp.arch_from_gguf(section.get("model_path")) if section.get("model_path") else None
    layers = int(getattr(arch, "layers", 0) or 0)
    moe = bool(getattr(arch, "expert_mb_by_layer", ()))
    project.expert_mb_by_layer = tuple(getattr(arch, "expert_mb_by_layer", ()) or ())
    native = int(getattr(arch, "context_length", 0) or section.get("ctx_size") or 32768)
    native = max(MIN_CONTEXT, min(native, MAX_CONTEXT) // GRANULARITY * GRANULARITY)
    base_mode = str(section.get("split_mode") or "")
    mode = base_mode if base_mode in {"layer", "row", "tensor"} else "layer"
    # In the caller's order: the preset stores preferred_gpus in that order and
    # tensor_split pairs with it (the budgets come biggest first).
    order = [int(g) for g in gpus if int(g) in budgets]
    kv_type = _KV_TYPES.get(str(kv), "q8_0")
    base = {
        "parallel_slots": max(1, int(slots)),
        "cache_type_k": kv_type,
        "cache_type_v": kv_type,
        **_split(order, budgets, mode),
    }
    context = max(GRANULARITY, int(context) // GRANULARITY * GRANULARITY)

    def _out(fits: bool, placement: dict[str, Any], proj: dict | None, max_ctx: int) -> dict:
        short = None if fits else ram_shortfall(project)
        return {
            "reason": short["message"] if short else None,
            "ram": {k: v for k, v in short.items() if k != "message"} if short else None,
            "warning": cuda_broken,
            "fits": fits,
            "placement": placement,
            "vram_by_gpu": {
                int(g): int(mb) for g, mb in ((proj or {}).get("vram_by_gpu") or {}).items()
            },
            "host_mb": int((proj or {}).get("host_mb") or 0),
            "max_context": max_ctx,
            "estimated": project.unavailable,
        }

    if not order:
        if not allow_cpu:
            return _out(False, {}, None, 0)
        proj = await project([], {**base, "gpu_layers": 0, "ctx_size": context})
        return _out(proj is not None, {"gpu_layers": 0}, proj, native)

    split = {k: v for k, v in _split(order, budgets, mode).items() if v is not None}
    full = {**base, "gpu_layers": 999, "n_cpu_moe": None}
    proj = await project(order, {**full, "ctx_size": context})
    if _fits(proj, budgets):
        max_ctx, _ = await _max_context(project, order, full, budgets, native)
        return _out(True, {"gpu_layers": None, "n_cpu_moe": None, **split}, proj, max_ctx)
    if not allow_cpu or layers <= 0:
        max_ctx, _ = await _max_context(project, order, full, budgets, native)
        return _out(False, {"gpu_layers": None, "n_cpu_moe": None, **split}, proj, max_ctx)
    project.host_limit_mb = project.offload_limit_mb
    try:
        if moe and project.expert_mb_by_layer:
            in_ram = await moe_in_ram(project, order, base, budgets, native, context, layers)
            if in_ram is not None:
                max_ctx, place, _ = in_ram
                best = await project(order, {**base, **place, "ctx_size": context})
                place, best, max_ctx = await _with_offload_ubatch(
                    project,
                    order,
                    {**base, **place},
                    place,
                    best,
                    max_ctx,
                    context,
                    budgets,
                    native,
                )
                return _out(True, {**place, **split}, best, max_ctx)
        found, best = await min_offload(
            project, order, budgets, context, base=base, layers=layers, moe=moe
        )
        n_off = layers if found is None else found
        if (best or {}).get("tensor_split"):
            split = {**split, "tensor_split": best["tensor_split"]}
            base = {**base, "tensor_split": best["tensor_split"]}
        over = {**base, **offload_overrides(n_off, layers=layers, moe=moe)}
        max_ctx, _ = await _max_context(project, order, over, budgets, native)
        placement = (
            {"gpu_layers": None, "n_cpu_moe": n_off, **split}
            if moe
            else {"gpu_layers": max(0, layers - n_off), "n_cpu_moe": None, **split}
        )
        if found is not None:
            placement, best, max_ctx = await _with_offload_ubatch(
                project, order, over, placement, best, max_ctx, context, budgets, native
            )
    finally:
        project.host_limit_mb = None
    return _out(found is not None, placement, best, max_ctx)


async def auto_configure(
    app_state: Any,
    model_id: str,
    *,
    gpus: list[int] | None = None,
    allow_cpu: bool = True,
) -> list[str]:
    """Plan and write the rungs of a freshly registered llama.cpp model.

    The single entry every registration path goes through (downloads from any
    source, local files, pods, replicas), so a model is ready to serve well
    whatever brought it here. ``gpus=None`` = every GPU of this node, and the
    CPU (RAM) is allowed unless told otherwise: on one card that fits it gets
    the largest context (up to ``MAX_CONTEXT``); on two, also a rung on both
    to reach it; when it does not fit, the fewest layers/experts in RAM.

    Best effort: returns the plan's warnings (or why nothing was planned),
    never raises. Embedding and rerank models get no rungs (their requests
    never go through presets), nor non-llama.cpp backends.
    """
    from ocabra.core.model_ref import is_llama_cpp_family

    mm = getattr(app_state, "model_manager", None)
    pool = getattr(app_state, "worker_pool", None)
    registry = getattr(app_state, "profile_registry", None)
    if mm is None or pool is None or registry is None:
        return []
    try:
        state = await mm.get_state(model_id)
        if state is None or not is_llama_cpp_family(state.backend_type):
            return []
        backend = await pool.get_backend(state.backend_type)
        if not callable(getattr(backend, "project_memory", None)):
            return []
        profiles = await registry.list_by_model(model_id)
        default = next((p for p in profiles if getattr(p, "is_default", False)), None)
        if default is None or getattr(default, "category", None) in {"embedding", "rerank"}:
            return []
        if gpus is None:
            gm = getattr(mm, "_gpu_manager", None)
            gpus = (
                [int(getattr(g, "index", 0)) for g in await gm.get_all_states()]
                if gm is not None
                else []
            )
        plan = await plan_setup(mm, backend, state, gpus=list(gpus), allow_cpu=allow_cpu)
        if plan.rungs:
            await apply_setup(registry, default, plan)
        if plan.warnings:
            logger.warning("auto_configure_warnings", model_id=model_id, warnings=plan.warnings)
        logger.info(
            "auto_configured",
            model_id=model_id,
            rungs=[r.label for r in plan.rungs],
            gpus=list(gpus),
            cpu=allow_cpu,
        )
        return list(plan.warnings)
    except Exception:  # noqa: BLE001 — the model is registered and usable anyway
        logger.warning("auto_configure_failed", model_id=model_id, exc_info=True)
        return [
            "No se pudieron calcular los peldaños de contexto; usa «Configurar "
            "automáticamente» en el editor del modelo."
        ]
