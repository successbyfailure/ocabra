"""Con un escritorio en la tarjeta, lo que configura oCabra carga a la primera (backends#51).

Mapache, 22-12-2026: GTX 1660 de 6144 MB con el escritorio (Xorg y compañía)
gastando 909. La admisión ve libre 6144 − 909 − 512 (búfer) = 4723 MB.

- llama.cpp: el reparto «Auto» se calcula con ``auto_setup.gpu_budgets``, que
  ya parte de la VRAM libre medida (el escritorio fuera) y deja además
  ``PLAN_MARGIN_MB``. Lo que pidió la carga en Mapache (4842–5098 MB) venía de
  proyectar el reparto con ``-ngl 0`` (backends#56, cd11b310): aquí se usa
  la misma proyección de llama-fit que reproduce ese fallo.
- Los modelos de oCabra ya cargados siguen contando como liberables, y sin
  escritorio el presupuesto es el mismo de siempre.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from ocabra.config import settings
from ocabra.core import auto_setup as au
from ocabra.core.gpu_manager import GPUManager, GPUProcessInfo, GPUState
from tests.test_moe_cache_admission import LAYERS, _FakeVulkanFit, _load_projection, _state

TOTAL_MB = 6144
DESKTOP_MB = 909


def _gpu_manager(*, desktop_mb: int = DESKTOP_MB, models: dict[str, tuple[int, int]] | None = None):
    """GPUManager real con una GTX 1660: el escritorio y, si se dan, modelos de
    oCabra ``{model_id: (pid, MB)}`` (con su bloqueo, como tras una carga)."""
    gm = GPUManager()
    gm._nvml_available = False  # los procesos salen del sondeo (hw-monitor)
    processes = []
    if desktop_mb:
        processes.append(GPUProcessInfo(4242, "/usr/lib/xorg/Xorg", "graphics", desktop_mb))
    used = desktop_mb
    for model_id, (pid, mb) in (models or {}).items():
        processes.append(GPUProcessInfo(pid, "llama-server", "compute", mb))
        gm._locks.setdefault(0, {})[model_id] = mb
        used += mb
    gm._states[0] = GPUState(
        index=0,
        name="NVIDIA GeForce GTX 1660 SUPER",
        total_vram_mb=TOTAL_MB,
        free_vram_mb=TOTAL_MB - used,
        used_vram_mb=used,
        utilization_pct=0,
        temperature_c=40,
        power_draw_w=20,
        power_limit_w=125,
        processes=processes,
    )
    return gm


def _manager(gm, models: dict[str, tuple[int, int]] | None = None):
    states = {
        model_id: SimpleNamespace(
            model_id=model_id, current_gpu=[0], worker_info=SimpleNamespace(pid=pid)
        )
        for model_id, (pid, _mb) in (models or {}).items()
    }
    return SimpleNamespace(_gpu_manager=gm, _states=states)


def _auto_placement(mm, backend, context=32768):
    arch = SimpleNamespace(
        layers=LAYERS, expert_mb_by_layer=(350.0,) * LAYERS, context_length=262144
    )
    with (
        patch("ocabra.core.vram_planner.arch_from_gguf", return_value=arch),
        patch(
            "ocabra.core.host_memory.read_host_memory",
            return_value={"total_mb": 24000, "available_mb": 64000},
        ),
        patch("ocabra.core.cuda_probe.cuda_problem", return_value=None),
    ):
        return asyncio.run(
            au.plan_placement(
                mm, backend, _state(), gpus=[0], allow_cpu=True, context=context, slots=1, kv="q8"
            )
        )


def test_el_presupuesto_deja_fuera_el_escritorio(monkeypatch):
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    gm = _gpu_manager()
    (b,) = asyncio.run(au.gpu_budgets(_manager(gm), [0]))
    # 6144 − 909 − 512 = 4723 es lo que ve libre la admisión; el plan deja su margen.
    assert asyncio.run(gm.get_free_vram(0)) == 4723
    assert b.budget_mb == 4723 - au.PLAN_MARGIN_MB


def test_lo_que_propone_el_reparto_pasa_la_admision_con_escritorio(monkeypatch):
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    gm = _gpu_manager()
    backend = _FakeVulkanFit()
    out = _auto_placement(_manager(gm), backend)
    assert out["fits"]
    need = _load_projection(backend, out["placement"])
    free = asyncio.run(gm.get_free_vram(0))
    assert need <= free, f"need {need} MB, only {free} MB available"
    assert out["vram_by_gpu"][0] == need


def test_los_modelos_de_ocabra_no_cuentan_como_memoria_ajena(monkeypatch):
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    models = {"emb": (901, 700), "stt": (902, 400)}
    gm = _gpu_manager(models=models)
    (b,) = asyncio.run(au.gpu_budgets(_manager(gm, models), [0]))
    # Lo mismo que con la tarjeta solo con el escritorio: se pueden desalojar.
    assert b.budget_mb == 4723 - au.PLAN_MARGIN_MB


def test_sin_escritorio_no_cambia_nada(monkeypatch):
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    gm = _gpu_manager(desktop_mb=0)
    (b,) = asyncio.run(au.gpu_budgets(_manager(gm), [0]))
    assert b.budget_mb == TOTAL_MB - 512 - au.PLAN_MARGIN_MB
    backend = _FakeVulkanFit()
    out = _auto_placement(_manager(gm), backend)
    assert out["fits"]
    assert _load_projection(backend, out["placement"]) <= asyncio.run(gm.get_free_vram(0))


# ── RustingStrata ──────────────────────────────────────────────────────────
#
# Sin tope puesto por el usuario declaraba siempre 6144 MB
# (``_FALLBACK_ESTIMATE_MB``): en Mapache, con 4723 libres, nunca pasaba la
# admisión. Ahora la carga mide lo que la tarjeta da de verdad y lo pide.

from unittest.mock import AsyncMock  # noqa: E402

import pytest  # noqa: E402

from ocabra.backends.base import WorkerInfo  # noqa: E402
from ocabra.backends.rustingstrata_backend import (  # noqa: E402
    _CONTEXT_MB,
    _FIRST_LOAD_CACHE_MB,
    _MIN_EXPERT_MB,
    AUTO_BUDGET_KEY,
    RustingStrataBackend,
)
from ocabra.core.model_manager import LoadPolicy, ModelManager, ModelState  # noqa: E402
from ocabra.core.scheduler import InsufficientVRAMError  # noqa: E402
from ocabra.core.worker_pool import WorkerPool  # noqa: E402

RS_ID = "rustingstrata/qwen3.6-35b-a3b"


def _rs_manager(tmp_path, *, section=None, models=None, desktop_mb=DESKTOP_MB):
    gm = _gpu_manager(desktop_mb=desktop_mb, models=models)
    backend = RustingStrataBackend(gpu_manager=gm)
    started = []

    async def load(model_id, gpu_indices, **kwargs):
        started.append((list(gpu_indices), kwargs["extra_config"]))
        return WorkerInfo(
            backend_type="rustingstrata",
            model_id=model_id,
            gpu_indices=list(gpu_indices),
            port=kwargs["port"],
            pid=0,
            vram_used_mb=1,
        )

    backend.load = load  # the process itself is not started
    wp = WorkerPool()
    wp.register_backend("rustingstrata", backend)
    mm = ModelManager(wp, gpu_manager=gm)
    model = tmp_path / "m.gguf"
    model.touch()
    extra = {"rustingstrata": {"model_path": str(model), "state_dir": str(tmp_path / "st")}}
    extra["rustingstrata"].update(section or {})
    mm._states[RS_ID] = ModelState(
        model_id=RS_ID,
        display_name=RS_ID,
        backend_type="rustingstrata",
        load_policy=LoadPolicy.ON_DEMAND,
        extra_config=extra,
    )
    for model_id, (pid, _mb) in (models or {}).items():
        mm._states[model_id] = ModelState(
            model_id=model_id,
            display_name=model_id,
            backend_type="llamacpp_mks",
            load_policy=LoadPolicy.ON_DEMAND,
            current_gpu=[0],
            worker_info=WorkerInfo(
                backend_type="llamacpp_mks",
                model_id=model_id,
                gpu_indices=[0],
                port=1,
                pid=pid,
                vram_used_mb=_mb,
            ),
        )
    return mm, gm, started


async def _rs_load(mm, *, dense_mb=1500):
    admit = AsyncMock(return_value=[0])
    with (
        patch("ocabra.core.model_manager.publish", new=AsyncMock()),
        patch("ocabra.core.model_manager.set_key", new=AsyncMock()),
        patch("ocabra.core.model_manager.publish_system_alert", new=AsyncMock()),
        patch("ocabra.core.backend_installer.cuda_driver_available", return_value=True),
        patch("ocabra.core.host_memory.gguf_dense_and_expert_mb", return_value=(dense_mb, 20000)),
        patch.object(mm, "_admit_gpu_load", new=admit),
        patch.object(mm, "_record_model_load_stat", new=AsyncMock()),
    ):
        await mm.load(RS_ID)
    return admit.await_args.kwargs


@pytest.mark.asyncio
async def test_rustingstrata_sin_tope_pide_lo_que_la_gpu_da_con_escritorio(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    mm, gm, started = _rs_manager(tmp_path)
    free = await gm.get_free_vram(0)

    kwargs = await _rs_load(mm)

    # 6144 − 909 (escritorio) − 512 (búfer): lo que la admisión ve libre.
    assert kwargs["vram_needed"] == 4723 == free
    assert kwargs["preferred_gpu"] == 0
    ((gpus, extra),) = started
    assert extra["rustingstrata"][AUTO_BUDGET_KEY] == 4723
    # El presupuesto es de esta carga: no se guarda en la configuración.
    assert AUTO_BUDGET_KEY not in mm._states[RS_ID].extra_config["rustingstrata"]
    # Y el motor recibe el tamaño de expertos para ese presupuesto, no «toda la VRAM».
    options = extra["rustingstrata"]
    with patch("ocabra.core.host_memory.gguf_dense_and_expert_mb", return_value=(1500, 20000)):
        expert = mm._worker_pool._backends["rustingstrata"]._expert_budget_mb(
            options, tmp_path / "st"
        )
    assert expert == 4723 - (1500 + _FIRST_LOAD_CACHE_MB + _CONTEXT_MB)


@pytest.mark.asyncio
async def test_rustingstrata_cuenta_como_liberables_los_modelos_de_ocabra(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    models = {"emb": (901, 700)}
    mm, gm, started = _rs_manager(tmp_path, models=models)
    assert await gm.get_free_vram(0) == 4723 - 700

    kwargs = await _rs_load(mm)

    # El embedding se puede desalojar: pide lo mismo que con la tarjeta vacía.
    assert kwargs["vram_needed"] == 4723


@pytest.mark.asyncio
async def test_rustingstrata_respeta_el_tope_del_usuario(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    mm, _gm, started = _rs_manager(tmp_path, section={"vram_budget_mb": 4000})

    kwargs = await _rs_load(mm)

    assert kwargs["vram_needed"] == 4000
    ((_gpus, extra),) = started
    assert AUTO_BUDGET_KEY not in extra["rustingstrata"]


@pytest.mark.asyncio
async def test_rustingstrata_sin_sitio_ni_para_lo_minimo_se_rechaza_claro(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    mm, _gm, started = _rs_manager(tmp_path)

    with pytest.raises(InsufficientVRAMError) as exc:
        await _rs_load(mm, dense_mb=3000)

    minimum = 3000 + _FIRST_LOAD_CACHE_MB + _CONTEXT_MB + _MIN_EXPERT_MB
    assert f"at least {minimum} MB" in str(exc.value)
    assert "GPU 0 can give it 4723 MB" in str(exc.value)
    assert not started


def test_rustingstrata_el_tope_del_usuario_gana_al_calculado(tmp_path):
    backend = RustingStrataBackend()
    model = tmp_path / "m.gguf"
    model.touch()
    options = {"model_path": str(model), "vram_budget_mb": 3000, AUTO_BUDGET_KEY: 4723}
    assert backend._expert_budget_mb(options, tmp_path) == 3000 - _FIRST_LOAD_CACHE_MB - _CONTEXT_MB
    extra = {"rustingstrata": options}
    assert asyncio.run(backend.get_vram_estimate_mb("m", extra)) == 3000
    del options["vram_budget_mb"]
    assert asyncio.run(backend.get_vram_estimate_mb("m", extra)) == 4723
