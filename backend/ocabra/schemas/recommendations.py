"""Schemas of «Get models» recommendations (backends#48).

Two groups: the hand-kept table (``docs_content/recommendations.json``),
validated when it is loaded so a typo fails loudly instead of recommending
nonsense, and the API responses, camelCase for the panel.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.alias_generators import to_camel

GpuVendor = Literal["nvidia", "amd", "none"]
#: ``auto`` lets the installer choose for the host (CPU build without a GPU).
Flavor = Literal["cuda", "vulkan", "rocm", "auto"]
#: What a file is: the weights (what has to fit in VRAM to run «entero»), a
#: lookup table read from disk, the vision projector or the MTP/draft head.
FileRole = Literal["weights", "table", "projector", "draft", "other"]
#: Where the model ran when measured: all on the GPU, or split with the RAM.
Placement = Literal["gpu", "gpu+ram"]

# ── the table ────────────────────────────────────────────────────────────────


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TableMachine(_Strict):
    """A machine a figure was measured on."""

    label: str
    gpu: str
    vendor: GpuVendor
    vram_mb: int = Field(ge=0)
    ram_mb: int = Field(gt=0)
    source: str = Field(min_length=1)


class TableFile(_Strict):
    #: Repo path (Hugging Face) or blob digest ``sha256:…`` (Ollama library).
    path: str = Field(min_length=1)
    size_bytes: int = Field(gt=0)
    role: FileRole = "weights"


class TableModel(_Strict):
    #: ``huggingface`` (repo + file) or ``ollama``: a tag of the Ollama library,
    #: downloaded by oCabra itself and served by llama.cpp (v0.164), so the
    #: blobs are exactly the ones measured on the hub.
    source: Literal["huggingface", "ollama"] = "huggingface"
    #: ``owner/name`` on Hugging Face, ``name:tag`` in the Ollama library.
    repo: str
    #: The file the download starts from (the first part of a split GGUF);
    #: None for an Ollama tag (the manifest says which blobs).
    artifact: str | None = None
    #: Every file that ends up on disk, with its size checked on Hugging Face.
    files: list[TableFile] = Field(min_length=1)
    #: Repo files fetched with ``artifact`` (a lookup table, see gguf_files).
    companion_files: list[str] = Field(default_factory=list)
    model_key: str = Field(pattern=r"^[a-z0-9][a-z0-9._:-]*$")

    @model_validator(mode="after")
    def _artifact_is_listed(self) -> TableModel:
        import re

        paths = {f.path for f in self.files}
        if self.source == "ollama":
            if not re.fullmatch(r"[a-z0-9][\w.-]*:[\w.-]+", self.repo):
                raise ValueError(f"{self.repo}: an Ollama tag is name:tag")
            if self.artifact is not None or self.companion_files:
                raise ValueError("an Ollama tag has no artifact nor companion files")
            bad = [p for p in paths if not re.fullmatch(r"sha256:[0-9a-f]{64}", p)]
            if bad:
                raise ValueError(f"Ollama files are blob digests: {bad}")
        else:
            if not re.fullmatch(r"[\w.-]+/[\w.-]+", self.repo):
                raise ValueError(f"{self.repo}: a Hugging Face repo is owner/name")
            if not self.artifact or not self.artifact.lower().endswith(".gguf"):
                raise ValueError(f"{self.artifact}: only GGUF files are recommended")
            missing = [p for p in [self.artifact, *self.companion_files] if p not in paths]
            if missing:
                raise ValueError(f"not in files: {missing}")
        if not any(f.role == "weights" for f in self.files):
            raise ValueError("no file has role 'weights'")
        return self

    @property
    def size_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)

    @property
    def weights_bytes(self) -> int:
        """What has to be in VRAM for the model to run entirely on the GPU."""
        return sum(f.size_bytes for f in self.files if f.role == "weights")


class TableBackend(_Strict):
    type: Literal["llamacpp_mks", "llama_cpp", "rustingstrata"]
    flavor: Flavor | None = None
    why: str | None = None

    @model_validator(mode="after")
    def _flavor_only_for_llama(self) -> TableBackend:
        if self.flavor is not None and self.type == "rustingstrata":
            raise ValueError("rustingstrata has no build flavor (it picks CUDA/Vulkan per load)")
        return self


class TableRequires(_Strict):
    gpu_vendors: list[GpuVendor] = Field(min_length=1)
    min_vram_mb: int = Field(ge=0)
    min_ram_mb: int = Field(ge=0)
    why: str = Field(min_length=1)


class TableRange(_Strict):
    min: float = Field(gt=0)
    max: float = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> TableRange:
        if self.max < self.min:
            raise ValueError("max < min")
        return self


class TableMeasurement(_Strict):
    machine: str
    date: date
    placement: Placement
    generation_tps: TableRange
    prompt_tps: TableRange | None = None
    context: int | None = None
    vram_used_mb: int | None = None
    notes: str | None = None
    #: Where in the repo the figure is written down (``path#section``).
    source: str = Field(min_length=1)

    @field_validator("source")
    @classmethod
    def _source_is_a_repo_path(cls, value: str) -> str:
        first = value.split(";")[0].strip()
        if not (first.startswith(("docs/", "backend/")) and "#" in first):
            raise ValueError(f"source must be 'repo/path#section', got {value!r}")
        return value


class TableRow(_Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    title: str
    summary: str
    model: TableModel
    backend: TableBackend
    also_needs: list[TableBackend] = Field(default_factory=list)
    requires: TableRequires
    measurements: list[TableMeasurement] = Field(default_factory=list)


class RecommendationTable(_Strict):
    readme: list[str] = Field(default_factory=list, alias="_readme")
    reviewed: date
    machines: dict[str, TableMachine]
    recommendations: list[TableRow] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> RecommendationTable:
        ids = [r.id for r in self.recommendations]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise ValueError(f"duplicated ids: {sorted(dup)}")
        for row in self.recommendations:
            for m in row.measurements:
                if m.machine not in self.machines:
                    raise ValueError(f"{row.id}: unknown machine {m.machine!r}")
        # One model key = one file: two rows may share it only with the same weights.
        by_key: dict[str, tuple[str, str]] = {}
        for row in self.recommendations:
            ref = (row.model.repo, row.model.artifact)
            if by_key.setdefault(row.model.model_key, ref) != ref:
                raise ValueError(f"model_key {row.model.model_key!r} names two different files")
        return self


# ── API responses ────────────────────────────────────────────────────────────


class _Out(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class HardwareGpuOut(_Out):
    index: int
    name: str
    total_mb: int
    budget_mb: int


class HardwareOut(_Out):
    vendor: GpuVendor
    gpus: list[HardwareGpuOut]
    ram_total_mb: int
    ram_available_mb: int
    cpu_cores: int | None
    disk_free_mb: int | None


class RangeOut(_Out):
    min: float
    max: float


class ExpectedOut(_Out):
    """The figure shown for a recommendation, and where it was measured."""

    generation_tps: RangeOut
    prompt_tps: RangeOut | None
    context: int | None
    machine: str
    machine_gpu: str
    placement: str
    #: Measured on a card of another vendor or size class than this server's.
    other_hardware: bool
    date: date
    notes: str | None
    source: str


class BackendNeedOut(_Out):
    type: str
    flavor: str | None
    installed: bool
    installed_flavor: str | None
    why: str | None = None


class RecommendationOut(_Out):
    id: str
    title: str
    summary: str
    source: str
    repo: str
    artifact: str | None
    files: list[str]
    size_mb: int
    model_key: str
    model_id: str
    backend: BackendNeedOut
    also_needs: list[BackendNeedOut]
    requirements: str
    fits: bool
    #: Why it is recommended here (fits), or why not (doesn't).
    reason: str
    warnings: list[str]
    expected: ExpectedOut | None
    #: Why ``expected`` is None although the table has a figure (it was taken
    #: with part of the model in RAM and here the model fits in the GPU).
    expected_note: str | None = None
    registered: bool


class RecommendationsResponse(_Out):
    reviewed: date
    hardware: HardwareOut
    recommendations: list[RecommendationOut]
    excluded: list[RecommendationOut]


StepStatus = Literal["pending", "running", "done", "skipped", "failed"]


class InstallStepOut(_Out):
    key: str
    label: str
    status: StepStatus = "pending"
    progress: float | None = None
    detail: str | None = None
    error: str | None = None


class DownloadProgressOut(_Out):
    job_id: str
    status: str
    progress_pct: float
    speed_mb_s: float | None = None
    eta_seconds: int | None = None
    error: str | None = None


class InstallRunOut(_Out):
    recommendation_id: str
    model_id: str
    model_key: str
    status: Literal["running", "done", "failed"]
    steps: list[InstallStepOut]
    download: DownloadProgressOut | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    started_at: datetime
    finished_at: datetime | None = None
