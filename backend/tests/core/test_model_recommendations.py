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


def test_nvidia_24_gb_lo_mas_rapido_primero_y_la_cifra_dice_donde_se_midio() -> None:
    fits, excluded = _run(NVIDIA_24)
    assert _ids(fits) == [
        "qwen4-35b-a3b-q4km--llamacpp-cuda",
        "qwen3.6-35b-a3b-ud-q4km--rustingstrata",
        "qwen3.6-35b-a3b-ud-q4km--llamacpp-cuda",
        "gemma-4-e4b-it-qat-ud-q4kxl--llamacpp",
    ]
    first, rs = fits[0], fits[1]
    assert first.expected.generation_tps.max == 47
    assert first.expected.other_hardware is False  # medido en una 3090
    assert "3090" in first.expected.machine_gpu
    # La cifra de RustingStrata es de una GTX 1660: se marca y se dice cuál.
    assert rs.expected.other_hardware is True
    assert rs.expected.machine_gpu == "GTX 1660 6 GB"
    assert fits[-1].expected is None  # sin medir
    assert all(r.fits for r in fits)
    assert {r.id for r in excluded} == {
        "qwen4-35b-a3b-gsq-rco-q3kxl--rustingstrata",
        "qwen4-35b-a3b-gsq-rco-q3kxl--llamacpp-vulkan",
    }
    assert all("AMD" in r.reason for r in excluded)


@pytest.mark.parametrize("hw", [NVIDIA_6, NVIDIA_8], ids=["6gb", "8gb"])
def test_nvidia_6_a_8_gb_recomienda_rustingstrata_y_excluye_lo_de_24_gb(hw) -> None:
    fits, excluded = _run(hw)
    assert _ids(fits) == [
        "qwen3.6-35b-a3b-ud-q4km--rustingstrata",
        "qwen3.6-35b-a3b-ud-q4km--llamacpp-cuda",
        "gemma-4-e4b-it-qat-ud-q4kxl--llamacpp",
    ]
    assert fits[0].expected.generation_tps.min == 33
    assert fits[0].expected.prompt_tps.max == 610
    # Medido en una GTX 1660 de 6 GB: en la de 8 GB se avisa de que es otra tarjeta.
    assert fits[0].expected.other_hardware is (hw is NVIDIA_8)
    big = next(r for r in excluded if r.id == "qwen4-35b-a3b-q4km--llamacpp-cuda")
    assert "20 GB" in big.reason and "la mejor de aquí da" in big.reason


def test_amd_8_gb_recomienda_rustingstrata_vulkan_con_llamacpp_vulkan_al_lado() -> None:
    fits, excluded = _run(AMD_8)
    assert _ids(fits) == [
        "qwen4-35b-a3b-gsq-rco-q3kxl--rustingstrata",
        "qwen4-35b-a3b-gsq-rco-q3kxl--llamacpp-vulkan",
        "gemma-4-e4b-it-qat-ud-q4kxl--llamacpp",
    ]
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
    assert _ids(fits) == ["gemma-4-e4b-it-qat-ud-q4kxl--llamacpp"]
    assert fits[0].expected is None
    assert fits[0].reason.startswith("Sin GPU")
    assert fits[0].backend.flavor == "auto"
    assert len(excluded) == len(TABLE.recommendations) - 1
    assert all("sin GPU" in r.reason for r in excluded)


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
    raw["recommendations"][0]["model"]["artifact"] = "otro.gguf"
    with pytest.raises(ValidationError):
        recs.parse_table(raw)


def test_la_validacion_rechaza_una_clave_para_dos_ficheros() -> None:
    raw = _raw()
    raw["recommendations"][1]["model"]["model_key"] = raw["recommendations"][0]["model"][
        "model_key"
    ]
    with pytest.raises(ValidationError):
        recs.parse_table(raw)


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
