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


def _gpu_manager(
    *,
    desktop_mb: int = DESKTOP_MB,
    models: dict[str, tuple[int, int]] | None = None,
    total_mb: int = TOTAL_MB,
    index: int = 0,
    gm: GPUManager | None = None,
):
    """GPUManager real con una tarjeta (por defecto la GTX 1660 de Mapache): el
    escritorio y, si se dan, modelos de oCabra ``{model_id: (pid, MB)}`` (con su
    bloqueo, como tras una carga). Con ``gm`` añade otra tarjeta a ese gestor."""
    if gm is None:
        gm = GPUManager()
        gm._nvml_available = False  # los procesos salen del sondeo (hw-monitor)
    processes = []
    if desktop_mb:
        processes.append(GPUProcessInfo(4242, "/usr/lib/xorg/Xorg", "graphics", desktop_mb))
    used = desktop_mb
    for model_id, (pid, mb) in (models or {}).items():
        processes.append(GPUProcessInfo(pid, "llama-server", "compute", mb))
        gm._locks.setdefault(index, {})[model_id] = mb
        used += mb
    gm._states[index] = GPUState(
        index=index,
        name="NVIDIA GeForce GTX 1660 SUPER" if total_mb == TOTAL_MB else "NVIDIA RTX 3090",
        total_vram_mb=total_mb,
        free_vram_mb=total_mb - used,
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
# admisión. Ahora usa lo libre y desaloja solo hasta esos 6144 (o su mínimo),
# sin pasar de lo que el modelo puede usar.

from contextlib import ExitStack  # noqa: E402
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
from ocabra.core.model_manager import (  # noqa: E402
    LoadPolicy,
    ModelManager,
    ModelState,
    ModelStatus,
)
from ocabra.core.scheduler import GPUScheduler, InsufficientVRAMError  # noqa: E402
from ocabra.core.worker_pool import WorkerPool  # noqa: E402

RS_ID = "rustingstrata/qwen3.6-35b-a3b"
BIG_MB = 24576
#: Parte fija de la primera carga sobre los pesos densos (sin cifra aprendida).
FIRST_LOAD_EXTRA_MB = _FIRST_LOAD_CACHE_MB + _CONTEXT_MB


def _rs_manager(tmp_path, *, section=None, cards=None, real_admission=False):
    """Gestor con el RustingStrata sin cargar y ``cards``: ``[{index, total,
    desktop, models}]`` (por defecto, Mapache con su escritorio)."""
    cards = cards or [{"index": 0, "total": TOTAL_MB, "desktop": DESKTOP_MB}]
    gm = None
    for card in cards:
        gm = _gpu_manager(
            desktop_mb=card.get("desktop", 0),
            models=card.get("models"),
            total_mb=card["total"],
            index=card["index"],
            gm=gm,
        )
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
    if real_admission:
        mm._gpu_scheduler = GPUScheduler(gm, mm)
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
    for card in cards:
        for model_id, (pid, mb) in (card.get("models") or {}).items():
            mm._states[model_id] = ModelState(
                model_id=model_id,
                display_name=model_id,
                backend_type="llamacpp_mks",
                load_policy=LoadPolicy.ON_DEMAND,
                status=ModelStatus.LOADED,
                current_gpu=[card["index"]],
                worker_info=WorkerInfo(
                    backend_type="llamacpp_mks",
                    model_id=model_id,
                    gpu_indices=[card["index"]],
                    port=1,
                    pid=pid,
                    vram_used_mb=mb,
                ),
            )
    return mm, gm, started


def _rs_patches(mm, *, dense_mb, experts_mb):
    return (
        patch("ocabra.core.model_manager.publish", new=AsyncMock()),
        patch("ocabra.core.model_manager.set_key", new=AsyncMock()),
        patch("ocabra.core.model_manager.publish_system_alert", new=AsyncMock()),
        patch("ocabra.core.backend_installer.cuda_driver_available", return_value=True),
        patch(
            "ocabra.core.host_memory.gguf_dense_and_expert_mb",
            return_value=(dense_mb, experts_mb),
        ),
        patch.object(mm, "_record_model_load_stat", new=AsyncMock()),
    )


async def _rs_load(mm, *, dense_mb=1500, experts_mb=20000):
    """Carga con la admisión simulada: devuelve lo que se le pidió."""

    async def admit(**kwargs):
        return [kwargs["preferred_gpu"]]

    spy = AsyncMock(side_effect=admit)
    with ExitStack() as stack:
        for p in _rs_patches(mm, dense_mb=dense_mb, experts_mb=experts_mb):
            stack.enter_context(p)
        stack.enter_context(patch.object(mm, "_admit_gpu_load", new=spy))
        await mm.load(RS_ID)
    return spy.await_args.kwargs


async def _rs_load_admitted(mm, *, dense_mb=1500, experts_mb=20000):
    """Carga por la admisión real (planificador y desalojo de oCabra); devuelve
    los modelos que se descargaron."""
    unloaded = []

    async def unload(model_id, *args, **kwargs):
        unloaded.append(model_id)
        raise AssertionError(f"no debía desalojar {model_id}")

    with ExitStack() as stack:
        for p in _rs_patches(mm, dense_mb=dense_mb, experts_mb=experts_mb):
            stack.enter_context(p)
        stack.enter_context(patch.object(mm, "unload", new=unload))
        await mm.load(RS_ID)
    return unloaded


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
    assert expert == 4723 - (1500 + FIRST_LOAD_EXTRA_MB)


@pytest.mark.asyncio
async def test_rustingstrata_en_mapache_desaloja_solo_para_llegar_a_lo_de_antes(
    tmp_path, monkeypatch
):
    """Con un embedding de 700 MB cargado quedan 4023 libres y 4723 liberables.
    Desaloja porque 4723 sigue por debajo de los 6144 que declaraba antes: el
    mismo número que con la regla anterior, pero no por «todo lo liberable»
    (en una tarjeta grande ya no se vacía la GPU, ver los tests siguientes)."""
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    cards = [{"index": 0, "total": TOTAL_MB, "desktop": DESKTOP_MB, "models": {"emb": (901, 700)}}]
    mm, gm, started = _rs_manager(tmp_path, cards=cards)
    assert await gm.get_free_vram(0) == 4723 - 700

    kwargs = await _rs_load(mm)

    assert kwargs["vram_needed"] == 4723


@pytest.mark.asyncio
async def test_rustingstrata_con_sitio_libre_no_desaloja_y_pide_lo_libre(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    cards = [{"index": 0, "total": BIG_MB, "models": {"qwen": (901, 10000)}}]
    mm, gm, started = _rs_manager(tmp_path, cards=cards, real_admission=True)
    free = await gm.get_free_vram(0)
    assert free == BIG_MB - 10000 - 512 > 6144

    unloaded = await _rs_load_admitted(mm)

    assert unloaded == []
    assert mm._states["qwen"].status == ModelStatus.LOADED
    ((gpus, extra),) = started
    assert gpus == [0]
    assert extra["rustingstrata"][AUTO_BUDGET_KEY] == free


@pytest.mark.asyncio
async def test_rustingstrata_con_poco_libre_desaloja_hasta_6144_no_la_tarjeta(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    cards = [{"index": 0, "total": BIG_MB, "models": {"qwen": (901, 20000)}}]
    mm, gm, _started = _rs_manager(tmp_path, cards=cards)
    assert await gm.get_free_vram(0) == BIG_MB - 20000 - 512 < 6144

    kwargs = await _rs_load(mm)
    assert kwargs["vram_needed"] == 6144  # no los 24064 de la tarjeta vacía

    # Si el mínimo del modelo pasa de 6144, sube a ese mínimo y no más.
    mm, _gm, _started = _rs_manager(tmp_path, cards=cards)
    kwargs = await _rs_load(mm, dense_mb=5000)
    assert kwargs["vram_needed"] == 5000 + FIRST_LOAD_EXTRA_MB + _MIN_EXPERT_MB


@pytest.mark.asyncio
async def test_rustingstrata_pequeno_en_gpu_vacia_pide_su_tamano(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    mm, _gm, _started = _rs_manager(tmp_path, cards=[{"index": 0, "total": BIG_MB}])

    kwargs = await _rs_load(mm, dense_mb=1000, experts_mb=3000)

    # Parte fija + todos los expertos: más no lo puede usar.
    assert kwargs["vram_needed"] == 1000 + FIRST_LOAD_EXTRA_MB + 3000


@pytest.mark.asyncio
async def test_rustingstrata_sin_saber_los_expertos_no_se_topa(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    mm, _gm, _started = _rs_manager(tmp_path, cards=[{"index": 0, "total": BIG_MB}])

    kwargs = await _rs_load(mm, dense_mb=1000, experts_mb=0)

    assert kwargs["vram_needed"] == BIG_MB - 512


@pytest.mark.asyncio
async def test_rustingstrata_con_dos_gpus_va_a_la_que_no_hay_que_vaciar(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    cards = [
        {"index": 0, "total": BIG_MB, "models": {"qwen": (901, 20000)}},
        {"index": 1, "total": BIG_MB},
    ]
    mm, _gm, started = _rs_manager(tmp_path, cards=cards, real_admission=True)

    unloaded = await _rs_load_admitted(mm, dense_mb=1000, experts_mb=3000)

    assert unloaded == []
    ((gpus, extra),) = started
    assert gpus == [1]
    assert extra["rustingstrata"][AUTO_BUDGET_KEY] == 1000 + FIRST_LOAD_EXTRA_MB + 3000


@pytest.mark.asyncio
async def test_rustingstrata_sin_permiso_para_desalojar_solo_lo_libre(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    cards = [{"index": 0, "total": BIG_MB, "models": {"qwen": (901, 20000)}}]
    mm, gm, _started = _rs_manager(tmp_path, cards=cards)
    backend = mm._worker_pool._backends["rustingstrata"]
    with patch("ocabra.core.host_memory.gguf_dense_and_expert_mb", return_value=(500, 20000)):
        auto = await mm._rustingstrata_auto_budget(
            mm._states[RS_ID], backend, preferred_gpu=None, release=False
        )
    assert auto.budget_mb == await gm.get_free_vram(0) == BIG_MB - 20000 - 512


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

    minimum = 3000 + FIRST_LOAD_EXTRA_MB + _MIN_EXPERT_MB
    assert f"at least {minimum} MB" in str(exc.value)
    assert "GPU 0 can give it 4723 MB" in str(exc.value)
    assert not started


def test_rustingstrata_el_tope_del_usuario_gana_al_calculado(tmp_path):
    backend = RustingStrataBackend()
    model = tmp_path / "m.gguf"
    model.touch()
    options = {"model_path": str(model), "vram_budget_mb": 3000, AUTO_BUDGET_KEY: 4723}
    assert backend._expert_budget_mb(options, tmp_path) == 3000 - FIRST_LOAD_EXTRA_MB
    extra = {"rustingstrata": options}
    assert asyncio.run(backend.get_vram_estimate_mb("m", extra)) == 3000
    del options["vram_budget_mb"]
    assert asyncio.run(backend.get_vram_estimate_mb("m", extra)) == 4723


@pytest.mark.asyncio
async def test_rustingstrata_no_elige_una_gpu_sin_desalojar_donde_no_cabe(tmp_path, monkeypatch):
    """GPU 0 llena de memoria ajena (libre = liberable = 500) y GPU 1 con un
    modelo de oCabra (4000 libres, 24064 liberables); mínimo del modelo 2500.
    La 0 «no necesita desalojar», pero no llega al mínimo: va a la 1."""
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    cards = [
        {"index": 0, "total": TOTAL_MB, "desktop": TOTAL_MB - 512 - 500},
        {"index": 1, "total": BIG_MB, "models": {"qwen": (901, BIG_MB - 512 - 4000)}},
    ]
    mm, gm, started = _rs_manager(tmp_path, cards=cards)
    assert await gm.get_free_vram(0) == 500 and await gm.get_free_vram(1) == 4000
    dense = 2500 - FIRST_LOAD_EXTRA_MB - _MIN_EXPERT_MB

    kwargs = await _rs_load(mm, dense_mb=dense)

    assert kwargs["preferred_gpu"] == 1
    assert kwargs["vram_needed"] == 6144
    ((gpus, _extra),) = started
    assert gpus == [1]


@pytest.mark.asyncio
async def test_rustingstrata_si_ninguna_llega_el_error_nombra_la_que_mas_da(tmp_path, monkeypatch):
    """Ninguna llega al mínimo (2920): la 0 da 500 sin desalojar y la 1 da 2632
    desalojando su modelo. El error habla de la 1, la que más puede dar."""
    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    cards = [
        {"index": 0, "total": TOTAL_MB, "desktop": TOTAL_MB - 512 - 500},
        {"index": 1, "total": TOTAL_MB, "desktop": 3000, "models": {"emb": (901, 1000)}},
    ]
    mm, gm, started = _rs_manager(tmp_path, cards=cards)
    assert await gm.get_free_vram(1) == TOTAL_MB - 4000 - 512

    with pytest.raises(InsufficientVRAMError) as exc:
        await _rs_load(mm, dense_mb=1000)

    minimum = 1000 + FIRST_LOAD_EXTRA_MB + _MIN_EXPERT_MB
    assert f"at least {minimum} MB" in str(exc.value)
    assert f"GPU 1 can give it {TOTAL_MB - 3000 - 512} MB" in str(exc.value)
    assert not started
