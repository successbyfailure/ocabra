"""«Get models» recommendations against simulated hardware (backends#48)."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from ocabra.core import model_recommendations as recs
from ocabra.core.model_recommendations import GpuInfo, Hardware, InstalledBackend

TABLE = recs.load_table()


def _nvidia(total_mb: int, budget_mb: int, name: str, ram_mb: int) -> Hardware:
    return Hardware(
        vendor="nvidia",
        gpus=[GpuInfo(index=0, name=name, total_mb=total_mb, budget_mb=budget_mb)],
        ram_total_mb=ram_mb,
        ram_available_mb=ram_mb - 4096,
        cpu_cores=8,
        disk_free_mb=500_000,
    )


NVIDIA_24 = _nvidia(24576, 22800, "NVIDIA GeForce RTX 3090", 65536)
# Mapache: GTX 1660 with a desktop on it, 32 GB of RAM (MemTotal reads a bit less).
NVIDIA_6 = _nvidia(6144, 4700, "NVIDIA GeForce GTX 1660", 31900)
NVIDIA_8 = _nvidia(8192, 7200, "NVIDIA GeForce RTX 3060 Laptop GPU", 31900)
AMD_8 = Hardware(
    vendor="amd",
    gpus=[GpuInfo(index=0, name="AMD Radeon RX 6650 XT", total_mb=8176, budget_mb=7300)],
    ram_total_mb=23900,
    ram_available_mb=20000,
    cpu_cores=6,
    disk_free_mb=200_000,
)
NO_GPU = Hardware(
    vendor="none",
    gpus=[],
    ram_total_mb=16000,
    ram_available_mb=12000,
    cpu_cores=4,
    disk_free_mb=100_000,
)


def _ids(items) -> list[str]:
    return [r.id for r in items]


def _run(hw: Hardware, installed=None, registered=None):
    return recs.recommend(TABLE, hw, installed or {}, registered or set())


def test_la_tabla_del_repo_es_valida_y_cubre_los_cuatro_casos() -> None:
    vendors = {v for row in TABLE.recommendations for v in row.requires.gpu_vendors}
    assert vendors == {"nvidia", "amd", "none"}
    for row in TABLE.recommendations:
        for m in row.measurements:
            assert m.source.startswith(("docs/", "backend/"))
            assert m.machine in TABLE.machines


NVIDIA_12 = _nvidia(12288, 11000, "NVIDIA GeForce RTX 3060", 96000)

GEMMA26 = "gemma4-26b--llamacpp-cuda"
ORNITH = "ornith-1.5-35b--llamacpp-cuda"
QWEN4 = "qwen4-35b-a3b-q4km--llamacpp-cuda"
Q36_RS = "qwen3.6-35b-a3b-ud-q4km--rustingstrata"
Q36_LL = "qwen3.6-35b-a3b-ud-q4km--llamacpp-cuda"
GSQ_RS = "qwen4-35b-a3b-gsq-rco-q3kxl--rustingstrata"
GSQ_LL = "qwen4-35b-a3b-gsq-rco-q3kxl--llamacpp-vulkan"
E4B = "gemma-4-e4b-it-qat-ud-q4kxl--llamacpp"


@pytest.mark.parametrize(
    ("hw", "first"),
    [
        (NVIDIA_24, GEMMA26),
        (NVIDIA_12, ORNITH),
        (NVIDIA_6, Q36_RS),
        (NVIDIA_8, Q36_RS),
        (AMD_8, GSQ_RS),
        (NO_GPU, E4B),
    ],
    ids=["nvidia-24", "nvidia-12", "nvidia-6", "nvidia-8", "amd-8", "sin-gpu"],
)
def test_lo_que_sale_primero_en_cada_hardware(hw, first) -> None:
    fits, _ = _run(hw)
    assert fits[0].id == first


def test_nvidia_24_gb_primero_lo_medido_en_24_gb_y_luego_el_orden_de_la_tabla() -> None:
    fits, excluded = _run(NVIDIA_24)
    assert _ids(fits) == [GEMMA26, ORNITH, QWEN4, Q36_RS, Q36_LL, E4B]
    gemma, ornith = fits[0], fits[1]
    assert gemma.expected.generation_tps.max == 175
    assert gemma.expected.other_hardware is False
    assert gemma.expected.placement == "gpu"
    assert gemma.source == "ollama" and gemma.repo == "gemma4:26b"
    assert "3090" in gemma.expected.machine_gpu
    # Ornith: en 24 GB enseña la medida de la 3090 (entero), no la de la 3060.
    assert ornith.expected.machine_gpu == "RTX 3090 24 GB"
    assert ornith.expected.generation_tps.max == 150
    # Qwen4 Q4_K_M no tiene medida con reparto normal en una sola tarjeta.
    assert fits[2].expected is None and fits[2].expected_note is None
    assert "RAM" in fits[2].summary
    assert {r.id for r in excluded} == {GSQ_RS, GSQ_LL}
    assert all("AMD" in r.reason for r in excluded)


@pytest.mark.parametrize("row_id", [Q36_RS, Q36_LL])
def test_lo_que_cabe_entero_no_ensena_la_cifra_de_una_tarjeta_pequena(row_id) -> None:
    """Qwen3.6 UD-Q4_K_M (20,6 GiB) cabe entero en una 3090: los 33–34 / 13–17
    t/s de la GTX 1660, con casi todo en la RAM, no dicen nada de esa tarjeta."""
    fits, _ = _run(NVIDIA_24)
    rec = next(r for r in fits if r.id == row_id)
    assert rec.expected is None
    assert rec.expected_note.startswith("Sin medir en una tarjeta como la tuya")
    assert "GTX 1660 6 GB" in rec.expected_note
    assert recs.fits_entirely(TABLE.recommendations[3], NVIDIA_24)
    assert not recs.fits_entirely(TABLE.recommendations[3], NVIDIA_6)
    # En la tarjeta pequeña sí se enseña, y es la misma clase.
    small, _ = _run(NVIDIA_6)
    same = next(r for r in small if r.id == row_id)
    assert same.expected is not None and same.expected.other_hardware is False


def test_ningun_resumen_vende_la_gpu_pequena_como_motivo() -> None:
    for row in TABLE.recommendations:
        assert "GPU pequeña" not in row.summary


@pytest.mark.parametrize("hw", [NVIDIA_6, NVIDIA_8], ids=["6gb", "8gb"])
def test_nvidia_6_a_8_gb_recomienda_rustingstrata_y_excluye_lo_de_24_gb(hw) -> None:
    fits, excluded = _run(hw)
    assert _ids(fits) == [Q36_RS, Q36_LL, E4B]
    assert fits[0].expected.generation_tps.min == 33
    assert fits[0].expected.prompt_tps.max == 610
    # Medido en una GTX 1660 de 6 GB: en la de 8 GB se avisa de que es otra tarjeta.
    assert fits[0].expected.other_hardware is (hw is NVIDIA_8)
    big = next(r for r in excluded if r.id == QWEN4)
    assert "20 GB" in big.reason and "la mejor de aquí da" in big.reason
    assert {GEMMA26, ORNITH} <= {r.id for r in excluded}


def test_nvidia_12_gb_ornith_con_la_medida_de_la_3060() -> None:
    fits, _ = _run(NVIDIA_12)
    assert _ids(fits) == [ORNITH, Q36_RS, Q36_LL, E4B]
    ornith = fits[0]
    assert ornith.expected.machine_gpu == "RTX 3060 12 GB"
    assert ornith.expected.placement == "gpu+ram"
    assert ornith.expected.other_hardware is False


def test_amd_8_gb_recomienda_rustingstrata_vulkan_con_llamacpp_vulkan_al_lado() -> None:
    fits, excluded = _run(AMD_8)
    assert _ids(fits) == [GSQ_RS, GSQ_LL, E4B]
    rs = fits[0]
    assert rs.expected.generation_tps.max == 35.5
    assert rs.expected.other_hardware is False
    assert rs.backend.type == "rustingstrata"
    assert [(n.type, n.flavor) for n in rs.also_needs] == [("llamacpp_mks", "vulkan")]
    assert fits[1].backend.flavor == "vulkan"
    # Lo de NVIDIA no se ofrece en una AMD.
    assert all("NVIDIA" in r.reason for r in excluded)
    # La tabla n-gram cuenta en el disco: 18,8 + 21,8 GB.
    assert rs.size_mb > 38_000


def test_sin_gpu_solo_el_modelo_pequeno_y_sin_medir() -> None:
    fits, excluded = _run(NO_GPU)
    assert _ids(fits) == [E4B]
    assert fits[0].expected is None
    assert fits[0].reason.startswith("Sin GPU")
    assert fits[0].backend.flavor == "auto"
    assert len(excluded) == len(TABLE.recommendations) - 1
    assert all("sin GPU" in r.reason for r in excluded)


def _synthetic_table() -> recs.RecommendationTable:
    """Five rows on a 24 GB card: two measured on 24 GB, a faster one on a
    6 GB card, one unmeasured and one measured on 24 GB but slow, listed in
    an order that differs from the speeds."""
    raw = _raw()
    base = raw["recommendations"][0]

    def row(rid: str, machine: str | None, tps: float, placement: str = "gpu") -> dict:
        r = copy.deepcopy(base)
        r["id"] = rid
        r["model"]["model_key"] = rid
        r["model"]["repo"] = f"{rid}:latest"
        r["requires"]["min_vram_mb"] = 1024
        r["requires"]["min_ram_mb"] = 1024
        r["measurements"] = []
        if machine:
            m = copy.deepcopy(base["measurements"][0])
            m.update(machine=machine, placement=placement)
            m["generation_tps"] = {"min": tps, "max": tps}
            r["measurements"] = [m]
        return r

    raw["recommendations"] = [
        row("otra-tarjeta-rapida", "mapache", 300, "gpu"),
        row("sin-medida", None, 0),
        row("lenta-24", "asimov-3090", 40),
        row("rapida-24", "asimov-3090", 120),
        row("otra-tarjeta-lenta", "mapache", 10, "gpu"),
    ]
    return recs.parse_table(raw)


def test_el_orden_no_mezcla_cifras_de_tarjetas_distintas() -> None:
    table = _synthetic_table()
    fits, _ = recs.recommend(table, NVIDIA_24, {}, set())
    assert _ids(fits) == [
        "rapida-24",  # misma clase, la más rápida
        "lenta-24",  # misma clase
        "otra-tarjeta-rapida",  # el resto, en el orden de la tabla aunque sea más rápida
        "sin-medida",
        "otra-tarjeta-lenta",
    ]
    assert fits[2].expected.other_hardware is True


def test_ram_y_disco_insuficientes_lo_dicen() -> None:
    poor = copy.deepcopy(NVIDIA_24)
    poor.ram_total_mb = 16000
    poor.disk_free_mb = 5_000
    fits, excluded = _run(poor)
    reasons = {r.id: r.reason for r in excluded}
    assert "15,6 GB" in reasons["qwen4-35b-a3b-q4km--llamacpp-cuda"]
    assert "RAM" in reasons["qwen4-35b-a3b-q4km--llamacpp-cuda"]
    # 4 GB de pesos + 2 GB de margen no caben en 5 GB libres.
    assert "disco" in reasons["gemma-4-e4b-it-qat-ud-q4kxl--llamacpp"]
    assert fits == []


def test_ram_libre_escasa_avisa_sin_excluir() -> None:
    busy = copy.deepcopy(NVIDIA_6)
    busy.ram_available_mb = 8000
    fits, _ = _run(busy)
    assert any("RAM libres" in w for w in fits[0].warnings)


def test_backend_instalado_con_otro_flavor_avisa_y_marca_instalado() -> None:
    installed = {"llamacpp_mks": InstalledBackend(installed=True, flavor=None)}
    fits, _ = _run(AMD_8, installed=installed)
    vulkan = next(r for r in fits if r.id == "qwen4-35b-a3b-gsq-rco-q3kxl--llamacpp-vulkan")
    assert vulkan.backend.installed is True
    assert any("cuda" in w and "vulkan" in w for w in vulkan.warnings)


def test_modelo_ya_dado_de_alta_se_marca() -> None:
    fits, _ = _run(NO_GPU, registered={"llamacpp_mks/gemma-4-e4b-it-qat-ud-q4_k_xl"})
    assert fits[0].registered is True


def _raw() -> dict:
    with open(recs.TABLE_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def test_la_validacion_rechaza_una_cifra_sin_fuente_o_de_maquina_desconocida() -> None:
    raw = _raw()
    raw["recommendations"][0]["measurements"][0]["source"] = "me lo dijeron"
    with pytest.raises(ValidationError):
        recs.parse_table(raw)
    raw = _raw()
    raw["recommendations"][0]["measurements"][0]["machine"] = "nadie"
    with pytest.raises(ValidationError):
        recs.parse_table(raw)


def test_la_validacion_rechaza_un_fichero_principal_que_no_esta_en_files() -> None:
    raw = _raw()
    raw["recommendations"][2]["model"]["artifact"] = "otro.gguf"  # fila de Hugging Face
    with pytest.raises(ValidationError):
        recs.parse_table(raw)


def test_la_validacion_rechaza_una_clave_para_dos_ficheros() -> None:
    raw = _raw()
    raw["recommendations"][1]["model"]["model_key"] = raw["recommendations"][0]["model"][
        "model_key"
    ]
    with pytest.raises(ValidationError):
        recs.parse_table(raw)


def test_la_validacion_de_un_tag_de_ollama() -> None:
    raw = _raw()
    assert raw["recommendations"][0]["model"]["source"] == "ollama"
    bad = copy.deepcopy(raw)
    bad["recommendations"][0]["model"]["files"][0]["path"] = "gemma4.gguf"
    with pytest.raises(ValidationError):
        recs.parse_table(bad)
    bad = copy.deepcopy(raw)
    bad["recommendations"][0]["model"]["repo"] = "google/gemma4"
    with pytest.raises(ValidationError):
        recs.parse_table(bad)
    bad = copy.deepcopy(raw)
    bad["recommendations"][0]["measurements"][0].pop("placement")
    with pytest.raises(ValidationError):
        recs.parse_table(bad)


async def test_read_hardware_usa_los_presupuestos_del_planificador(monkeypatch) -> None:
    gm = SimpleNamespace(
        vendor="amd",
        get_all_states=AsyncMock(return_value=[SimpleNamespace(index=0)]),
    )
    app_state = SimpleNamespace(model_manager=SimpleNamespace(_gpu_manager=gm))
    budgets = AsyncMock(
        return_value=[
            SimpleNamespace(index=0, name="AMD Radeon RX 6650 XT", total_mb=8176, budget_mb=7300)
        ]
    )
    monkeypatch.setattr("ocabra.core.auto_setup.gpu_budgets", budgets)
    monkeypatch.setattr(
        "ocabra.core.host_memory.read_host_memory",
        lambda: {"total_mb": 24000, "available_mb": 20000, "arc_mb": 0},
    )
    hw = await recs.read_hardware(app_state)
    assert hw.vendor == "amd"
    assert hw.gpus[0].budget_mb == 7300
    assert hw.ram_total_mb == 24000
    assert hw.ram_available_mb < 20000  # descuenta el margen de RAM
    budgets.assert_awaited_once()


async def test_read_hardware_sin_gestor_de_gpu_es_sin_gpu(monkeypatch) -> None:
    monkeypatch.setattr("ocabra.core.host_memory.read_host_memory", lambda: None)
    hw = await recs.read_hardware(SimpleNamespace(model_manager=None))
    assert hw.vendor == "none" and hw.gpus == []
