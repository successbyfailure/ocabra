"""La caché de expertos que propone el reparto «Auto» pasa la admisión (backends#56).

Batería del tester, 22-12-2026: RX 6650 XT de 8176 MB (15 usados, sin
escritorio), Vulkan, Qwen4-35B-A3B GSQ-RCO Q3_K_XL con los 41 expertos en RAM,
32768 de contexto y 1 hueco. ``/auto-placement`` propuso
``moe_cache_mib 3584`` + ``ubatch 2048`` con 5508 MB proyectados, y la carga
se rechazó: «GPU 0: need 8105 MB, only 7649 MB available after eviction».

``_FakeVulkanFit`` reproduce lo que ``llama-fit-params`` dio en ese nodo,
reconstruido de ``results.jsonl``:

- Con todas las capas en la GPU (expertos en RAM): 3937 MB con ub 512 y 4521
  con ub 2048 a 32k, más la caché. 4521 + 3584 = 8105, la cifra del rechazo;
  3937 + 3584 ≤ 7649 < 3937 + 3840, por eso la búsqueda (con ub 512) se quedó
  en 3584.
- Sin ``gpu_layers`` el backend toma ``settings.llama_cpp_gpu_layers`` (0, todo
  en CPU): en la GPU solo queda el búfer de cómputo (1774 MB con ub 2048), el
  contexto CUDA/Vulkan y la caché. 1774 + 150 + 3584 = 5508, lo que devolvió
  el reparto. En la repetición (caché 4096 y la calibración en −512) volvió a
  salir 5508, y la admisión otra vez 8105: la diferencia no dependía de la caché.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from ocabra.backends.llama_cpp_backend import moe_cache_split_mb
from ocabra.config import settings
from ocabra.core import auto_setup as au
from ocabra.core.runtime_coordinator import _apply_preset_placement_options

TOTAL_MB, USED_MB = 8176, 15
#: Lo que la admisión ve libre: 8161 MB menos el búfer de 512.
BUDGET_MB = TOTAL_MB - USED_MB - settings.vram_buffer_mb
LAYERS = 41

#: Base de un modelo recién registrado (registration_defaults).
BASE_SECTION = {
    "model_path": "/m.gguf",
    "gpu_layers": 99,
    "flash_attn": True,
    "cache_type_k": "q8_0",
    "cache_type_v": "q8_0",
    "kv_unified": True,
    "parallel_slots": 4,
}


class _FakeVulkanFit:
    """``project_memory`` del tester: cuenta ``gpu_layers`` como el backend real."""

    #: Sin la caché, a 32k, por micro-lote: todas las capas en la GPU.
    ON_GPU_32K = {512: 3937, 1024: 4229, 2048: 4521}
    #: Con -ngl 0: solo el cómputo de las matmul grandes que llama.cpp sube a la GPU.
    CPU_ONLY_COMPUTE = {512: 600, 1024: 1100, 2048: 1774}
    KV_MB_PER_1K = 10  # q8_0, 41 capas con 10 de atención completa

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def project_memory(self, model_id, gpus, extra):
        sec = dict(extra.get("llama_cpp") or {})
        self.calls.append(sec)
        if not gpus:
            return {"vram_by_gpu": {}, "estimated_vram_mb": 0, "host_mb": 30000}
        # LlamaCppBackend._build_options: sin la clave, el ajuste global.
        gpu_layers = int(sec.get("gpu_layers", settings.llama_cpp_gpu_layers))
        ub = int(sec.get("ubatch_size") or 512)
        ctx = int(sec.get("ctx_size") or 4096)
        if gpu_layers <= 0:
            vram = self.CPU_ONLY_COMPUTE[ub] + 150
        else:
            vram = self.ON_GPU_32K[ub] + self.KV_MB_PER_1K * (ctx - 32768) // 1024
            # Las capas de expertos que no van a la RAM pesan en la GPU.
            vram += int(350 * (LAYERS - int(sec.get("n_cpu_moe") or 0)))
        vram += sum(moe_cache_split_mb(sec, list(gpus)).values())
        return {"vram_by_gpu": {0: vram}, "estimated_vram_mb": vram, "host_mb": 30000}


def _state():
    return SimpleNamespace(
        backend_model_id="qwen4-35b-a3b-gsq-rco",
        backend_type="llamacpp_mks",
        extra_config={"llama_cpp": dict(BASE_SECTION)},
    )


def _auto_placement(backend, context=32768):
    arch = SimpleNamespace(
        layers=LAYERS, expert_mb_by_layer=(350.0,) * LAYERS, context_length=262144
    )
    budget = au.GpuBudget(0, "AMD Radeon RX 6650 XT", BUDGET_MB, BUDGET_MB)
    with (
        patch.object(au, "gpu_budgets", return_value=[budget]),
        patch("ocabra.core.vram_planner.arch_from_gguf", return_value=arch),
        patch(
            "ocabra.core.host_memory.read_host_memory",
            return_value={"total_mb": 24000, "available_mb": 64000},
        ),
        patch("ocabra.core.cuda_probe.cuda_problem", return_value=None),
    ):
        return asyncio.run(
            au.plan_placement(
                None,
                backend,
                _state(),
                gpus=[0],
                allow_cpu=True,
                context=context,
                slots=1,
                kv="q8",
            )
        )


def _load_projection(backend, placement, context=32768):
    """Lo que proyecta la admisión de la carga: la configuración que monta
    runtime_coordinator para el preset (placement + contexto + huecos)."""
    overrides: dict = {"llama_cpp": {}}
    preset = SimpleNamespace(gpu_indices=[0])
    _apply_preset_placement_options(overrides, _state(), preset, placement)
    section = {**BASE_SECTION, **overrides["llama_cpp"]}
    section.update({"ctx_size": context, "parallel_slots": 1})
    out = asyncio.run(backend.project_memory("m", [0], {"llama_cpp": section}))
    return out["vram_by_gpu"][0]


def test_la_cache_que_propone_el_reparto_pasa_la_admision_a_la_primera():
    backend = _FakeVulkanFit()
    out = _auto_placement(backend)
    assert out["fits"]
    placement = out["placement"]
    assert placement["n_cpu_moe"] == LAYERS and placement.get("moe_cache_mib")

    need = _load_projection(backend, placement)
    assert need <= BUDGET_MB, f"need {need} MB, only {BUDGET_MB} MB available"
    # Lo que el reparto enseña es lo que pedirá la carga, no 2,6 GB menos.
    assert out["vram_by_gpu"][0] == need


def test_con_micro_lote_grande_la_cache_se_recorta_lo_justo_para_caber():
    """Mismas reglas que los peldaños (_offload_on): 2048 se queda si la caché
    no baja de la mitad; la caché es la mayor que cabe con ese micro-lote."""
    backend = _FakeVulkanFit()
    placement = _auto_placement(backend)["placement"]
    assert placement["ubatch_size"] == au.OFFLOAD_UBATCH
    # 4521 + 3072 = 7593 ≤ 7649 < 4521 + 3328.
    assert placement["moe_cache_mib"] == 3072


def test_la_admision_sigue_rechazando_lo_que_no_cabe():
    """El reparto de antes (3584 con ub 2048) pide lo mismo que pidió en el
    tester y no cabe: el arreglo no relaja la admisión."""
    backend = _FakeVulkanFit()
    old = {"gpu_layers": None, "n_cpu_moe": LAYERS, "moe_cache_mib": 3584, "ubatch_size": 2048}
    assert _load_projection(backend, old) == 8105 > BUDGET_MB


def test_el_proyector_cuenta_gpu_layers_none_como_todas_en_la_gpu():
    backend = _FakeVulkanFit()
    project = au._Projector(backend, _state())
    asyncio.run(project([0], {"gpu_layers": None, "ctx_size": 32768}))
    asyncio.run(project([0], {"gpu_layers": 20, "ctx_size": 32768}))
    asyncio.run(project([0], {"ctx_size": 32768}))
    # None = todas (lo que aplica la carga: 999), no «quitar la clave» (0 = CPU).
    assert backend.calls[0]["gpu_layers"] == 999
    # Un número o la ausencia de la clave no cambian: la base manda.
    assert backend.calls[1]["gpu_layers"] == 20
    assert backend.calls[2]["gpu_layers"] == BASE_SECTION["gpu_layers"]
