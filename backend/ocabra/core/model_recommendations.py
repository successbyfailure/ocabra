"""«Get models» recommendations: which model + backend pairs suit this server.

The table is ``docs_content/recommendations.json``, kept by hand and reviewed
at each release (backends#54): rows of model file (repo, files and sizes
checked on Hugging Face), backend and flavor, the hardware class they need and
the figures measured for them, each with its machine and where in the repo it
is written down. ``load_table`` validates it (``schemas.recommendations``).

``read_hardware`` takes what this server has: the vendor and, per GPU, what
one model can get (``auto_setup.gpu_budgets``, the same budget the install
dialog and the automatic configuration use), RAM, CPU cores and free disk in
the models folder. ``recommend`` crosses both.

Whether a row fits is decided by its declared class (a GPU of that vendor that
can give ``min_vram_mb``, ``min_ram_mb`` of RAM, the disk its files take), not
by a VRAM formula: before the download there is no GGUF for
``llama-fit-params`` to read, and the exact split (experts in RAM, context,
cache) is planned by ``auto_setup.auto_configure`` once the file is here.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import structlog

from ocabra.config import settings
from ocabra.core.model_ref import build_model_ref
from ocabra.schemas.recommendations import (
    BackendNeedOut,
    ExpectedOut,
    HardwareGpuOut,
    HardwareOut,
    RangeOut,
    RecommendationOut,
    RecommendationTable,
    TableBackend,
    TableMachine,
    TableMeasurement,
    TableRow,
)

logger = structlog.get_logger(__name__)

TABLE_PATH = Path(__file__).resolve().parent.parent / "docs_content" / "recommendations.json"
#: Left free on the disk on top of the files.
DISK_MARGIN_MB = 2048
#: A figure counts as measured on «this kind of card» when the vendor matches
#: and the card's VRAM is within this share of the one measured.
SAME_CLASS_SHARE = 0.25

VENDOR_LABELS = {"nvidia": "NVIDIA", "amd": "AMD", "none": "sin GPU"}


@dataclass
class GpuInfo:
    index: int
    name: str
    total_mb: int
    budget_mb: int


@dataclass
class Hardware:
    """What this server has, as ``recommend`` reads it."""

    vendor: str  # "nvidia" | "amd" | "none"
    gpus: list[GpuInfo] = field(default_factory=list)
    ram_total_mb: int = 0
    ram_available_mb: int = 0
    cpu_cores: int | None = None
    disk_free_mb: int | None = None

    def out(self) -> HardwareOut:
        return HardwareOut(
            vendor=self.vendor,  # type: ignore[arg-type]
            gpus=[HardwareGpuOut(**g.__dict__) for g in self.gpus],
            ram_total_mb=self.ram_total_mb,
            ram_available_mb=self.ram_available_mb,
            cpu_cores=self.cpu_cores,
            disk_free_mb=self.disk_free_mb,
        )


@dataclass
class InstalledBackend:
    installed: bool
    #: ``gpu_runtime`` of the installed copy (``vulkan``/``rocm``), None for
    #: the plain build (CUDA, or CPU on a node without a driver).
    flavor: str | None = None


def parse_table(raw: dict[str, Any]) -> RecommendationTable:
    """Validate a table (raises ``pydantic.ValidationError``)."""
    return RecommendationTable.model_validate(raw)


@lru_cache(maxsize=1)
def load_table(path: str | None = None) -> RecommendationTable:
    """The table at ``path`` (default: the repo's), validated. Cached."""
    with open(path or TABLE_PATH, encoding="utf-8") as fh:
        return parse_table(json.load(fh))


def row_model_id(row: TableRow) -> str:
    return build_model_ref(row.backend.type, row.model.model_key)


def needed_backends(row: TableRow) -> list[TableBackend]:
    """Backends to install for ``row``, the ones it depends on first."""
    return [*row.also_needs, row.backend]


async def read_hardware(app_state: Any) -> Hardware:
    """This server's hardware, with the GPU budgets the planner uses."""
    from ocabra.core import host_memory
    from ocabra.core.auto_setup import gpu_budgets
    from ocabra.core.cpu_topology import available_physical_cores

    mm = getattr(app_state, "model_manager", None)
    gm = getattr(mm, "_gpu_manager", None)
    gpus: list[GpuInfo] = []
    vendor = "none"
    if gm is not None:
        indices = [int(getattr(g, "index", 0)) for g in await gm.get_all_states()]
        gpus = [
            GpuInfo(index=b.index, name=b.name, total_mb=b.total_mb, budget_mb=b.budget_mb)
            for b in await gpu_budgets(mm, indices)
        ]
        vendor = str(getattr(gm, "vendor", None) or "none") if gpus else "none"
    mem = await asyncio.to_thread(host_memory.read_host_memory) or {}
    disk_free_mb: int | None
    try:
        usage = await asyncio.to_thread(shutil.disk_usage, settings.models_dir)
        disk_free_mb = int(usage.free // (1024 * 1024))
    except OSError:
        disk_free_mb = None
    return Hardware(
        vendor=vendor,
        gpus=gpus,
        ram_total_mb=int(mem.get("total_mb") or 0),
        ram_available_mb=max(0, int(mem.get("available_mb") or 0) - host_memory.RAM_MARGIN_MB)
        if mem
        else 0,
        cpu_cores=await asyncio.to_thread(available_physical_cores),
        disk_free_mb=disk_free_mb,
    )


def _gb(mb: float) -> str:
    gb = mb / 1024
    return f"{gb:.1f}".replace(".", ",").replace(",0", "") + " GB"


def _short_gpu(name: str) -> str:
    return name.replace("NVIDIA ", "").replace("GeForce ", "").replace("AMD ", "")


def fits_entirely(row: TableRow, hw: Hardware) -> bool:
    """Whether the model's weights fit in what one GPU here can give a model.

    A plain size comparison (weights files against the planner's budget), not
    a VRAM formula: it only decides that a figure measured with part of the
    model in RAM says nothing about this card, where it would run on the GPU.
    """
    best = max((g.budget_mb for g in hw.gpus), default=0)
    return best > 0 and best >= row.model.weights_bytes / (1024 * 1024)


def _same_class(machine: TableMachine, hw: Hardware) -> bool:
    best_total = max((g.total_mb for g in hw.gpus), default=0)
    return (
        hw.vendor != "none"
        and machine.vendor == hw.vendor
        and abs(machine.vram_mb - best_total) <= SAME_CLASS_SHARE * max(machine.vram_mb, 1)
    )


def _pick_measurement(
    table: RecommendationTable, row: TableRow, hw: Hardware
) -> tuple[TableMeasurement | None, bool, TableMeasurement | None]:
    """``(figure, other_hardware, hidden)``: the figure closest to this
    server's card, whether it is of another class, and, when there is no
    figure only because the model fits entirely here and every measurement
    split it with the RAM, the one left out (to say so)."""
    candidates = list(row.measurements)
    hidden: TableMeasurement | None = None
    if fits_entirely(row, hw):
        split = [m for m in candidates if m.placement == "gpu+ram"]
        candidates = [m for m in candidates if m.placement == "gpu"]
        hidden = split[0] if split and not candidates else None
    if not candidates:
        return None, True, hidden
    best_total = max((g.total_mb for g in hw.gpus), default=0)

    def distance(m: TableMeasurement) -> tuple[int, float]:
        machine = table.machines[m.machine]
        return (0 if machine.vendor == hw.vendor else 1, abs(machine.vram_mb - best_total))

    chosen = min(candidates, key=distance)
    return chosen, not _same_class(table.machines[chosen.machine], hw), None


def _machine_gpu(machine: TableMachine) -> str:
    return f"{_short_gpu(machine.gpu)} {_gb(machine.vram_mb)}"


def _expected(
    table: RecommendationTable, row: TableRow, hw: Hardware
) -> tuple[ExpectedOut | None, str | None]:
    m, other, hidden = _pick_measurement(table, row, hw)
    if m is None:
        if hidden is None:
            return None, None
        machine = table.machines[hidden.machine]
        return None, (
            "Sin medir en una tarjeta como la tuya: aquí el modelo cabe entero en la GPU, y "
            f"la medida que hay ({_fmt_range(hidden.generation_tps.min, hidden.generation_tps.max)}"
            f" t/s en una {_machine_gpu(machine)}) era con parte del modelo en la RAM."
        )
    machine = table.machines[m.machine]
    return (
        ExpectedOut(
            generation_tps=RangeOut(min=m.generation_tps.min, max=m.generation_tps.max),
            prompt_tps=RangeOut(min=m.prompt_tps.min, max=m.prompt_tps.max)
            if m.prompt_tps
            else None,
            context=m.context,
            machine=machine.label,
            machine_gpu=_machine_gpu(machine),
            placement=m.placement,
            other_hardware=other,
            date=m.date,
            notes=m.notes,
            source=m.source,
        ),
        None,
    )


def _fmt_range(lo: float, hi: float) -> str:
    def one(v: float) -> str:
        return f"{v:g}".replace(".", ",")

    return one(lo) if lo == hi else f"{one(lo)}–{one(hi)}"


def _need(
    need: TableBackend, installed: dict[str, InstalledBackend]
) -> tuple[BackendNeedOut, str | None]:
    """A backend the row needs, and a warning when its installed flavor differs."""
    state = installed.get(need.type) or InstalledBackend(installed=False)
    out = BackendNeedOut(
        type=need.type,
        flavor=need.flavor,
        installed=state.installed,
        installed_flavor=state.flavor,
        why=need.why,
    )
    warning = None
    if state.installed and need.flavor in {"vulkan", "rocm", "cuda"}:
        have = state.flavor or "cuda"
        if have != need.flavor:
            warning = (
                f"{need.type} está instalado con {have} y esta pareja se midió con "
                f"{need.flavor}. No se reinstala solo (otros modelos lo usan): cámbialo "
                f"en Backends si quieres esa versión."
            )
    return out, warning


def _fit(row: TableRow, hw: Hardware) -> tuple[bool, str, list[str]]:
    req = row.requires
    size_mb = row.model.size_bytes / (1024 * 1024)
    warnings: list[str] = []
    if hw.vendor not in req.gpu_vendors:
        wanted = " o ".join(VENDOR_LABELS[v] for v in req.gpu_vendors if v != "none")
        here = VENDOR_LABELS.get(hw.vendor, hw.vendor)
        return False, f"Necesita una GPU {wanted}; este servidor: {here}.", warnings
    gpu = max(hw.gpus, key=lambda g: g.budget_mb, default=None)
    if req.min_vram_mb > 0:
        if gpu is None or gpu.budget_mb < req.min_vram_mb:
            have = _gb(gpu.budget_mb) if gpu else "nada"
            return (
                False,
                f"Necesita una GPU que pueda darle {_gb(req.min_vram_mb)} a un modelo; "
                f"la mejor de aquí da {have}.",
                warnings,
            )
    if hw.ram_total_mb and hw.ram_total_mb < req.min_ram_mb:
        return (
            False,
            f"Necesita {_gb(req.min_ram_mb)} de RAM; este servidor tiene {_gb(hw.ram_total_mb)}.",
            warnings,
        )
    if hw.disk_free_mb is not None and hw.disk_free_mb < size_mb + DISK_MARGIN_MB:
        return (
            False,
            f"Ocupa {_gb(size_mb)} y en el disco de modelos quedan {_gb(hw.disk_free_mb)}.",
            warnings,
        )
    if hw.ram_available_mb and hw.ram_available_mb < req.min_ram_mb:
        warnings.append(
            f"Ahora hay {_gb(hw.ram_available_mb)} de RAM libres y pide {_gb(req.min_ram_mb)}: "
            "puede que haya que descargar otros modelos antes de cargarlo."
        )
    if gpu is not None and req.min_vram_mb > 0:
        where = f"GPU {gpu.index} ({_short_gpu(gpu.name)}) puede darle {_gb(gpu.budget_mb)}"
        reason = (
            f"Cabe: {where} y pide {_gb(req.min_vram_mb)}; pide {_gb(req.min_ram_mb)} de RAM "
            f"y hay {_gb(hw.ram_total_mb)}."
        )
    elif hw.vendor == "none":
        reason = f"Sin GPU: corre en la CPU y cabe en {_gb(hw.ram_total_mb)} de RAM."
    else:
        reason = f"Cabe en cualquier GPU o en la CPU (pesa {_gb(size_mb)})."
    return True, reason, warnings


def recommend(
    table: RecommendationTable,
    hw: Hardware,
    installed: dict[str, InstalledBackend],
    registered: set[str],
) -> tuple[list[RecommendationOut], list[RecommendationOut]]:
    """``(fits, excluded)``: fits with a figure measured on a card of this
    class first, fastest first, then the rest in table order; excluded with
    the reason they do not fit here."""
    fits: list[tuple[tuple, RecommendationOut]] = []
    excluded: list[RecommendationOut] = []
    for order, row in enumerate(table.recommendations):
        ok, reason, warnings = _fit(row, hw)
        needs = []
        for need in needed_backends(row):
            out, warning = _need(need, installed)
            needs.append(out)
            if warning and ok:
                warnings.append(warning)
        expected, expected_note = _expected(table, row, hw)
        model_id = row_model_id(row)
        rec = RecommendationOut(
            id=row.id,
            title=row.title,
            summary=row.summary,
            source=row.model.source,
            repo=row.model.repo,
            artifact=row.model.artifact,
            files=[f.path for f in row.model.files],
            size_mb=int(row.model.size_bytes / (1024 * 1024)),
            model_key=row.model.model_key,
            model_id=model_id,
            backend=needs[-1],
            also_needs=needs[:-1],
            requirements=row.requires.why,
            fits=ok,
            reason=reason,
            warnings=warnings,
            expected=expected,
            expected_note=expected_note,
            registered=model_id in registered,
        )
        if not ok:
            excluded.append(rec)
            continue
        # Only figures taken on a card of this class are comparable: those go
        # first, fastest first. Figures from other cards and rows without one
        # follow in table order (the table lists them by preference).
        if expected is not None and not expected.other_hardware:
            key: tuple = (0, -expected.generation_tps.max, -expected.generation_tps.min, order)
        else:
            key = (1, 0.0, 0.0, order)
        fits.append((key, rec))
    fits.sort(key=lambda item: item[0])
    return [rec for _, rec in fits], excluded


def installed_backends_detail(installer: Any) -> dict[str, InstalledBackend]:
    """Install state and flavor of every backend the installer knows."""
    from ocabra.core.backend_installer import BackendInstallStatus, read_backend_metadata

    out: dict[str, InstalledBackend] = {}
    if installer is None:
        return out
    for state in installer.list_states():
        ok = state.install_status == BackendInstallStatus.INSTALLED
        flavor = None
        if ok:
            meta = read_backend_metadata(settings.backends_dir, state.backend_type) or {}
            runtime = meta.get("gpu_runtime")
            flavor = runtime if isinstance(runtime, str) else None
        out[state.backend_type] = InstalledBackend(installed=ok, flavor=flavor)
    return out
