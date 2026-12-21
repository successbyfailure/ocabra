"""Alta automática de peldaños con la proyección de llama.cpp (2026-11-16)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ocabra.core import auto_setup as au


class _Backend:
    """Proyección de juguete: pesos + KV por 1k de contexto, repartidos por
    GPU según tensor_split; cada capa de expertos en CPU saca ``expert`` MB."""

    def __init__(self, weights=16000, kv_per_1k=40.0, compute=600, expert=400):
        self.w, self.kv, self.c, self.e = weights, kv_per_1k, compute, expert

    async def project_memory(self, model_id, gpus, extra):
        sec = extra.get("llama_cpp", {})
        if not gpus:
            return {"vram_by_gpu": {}, "estimated_vram_mb": 0, "host_mb": self.w}
        ctx = int(sec.get("ctx_size", 4096))
        n = int(sec.get("n_cpu_moe") or 0)
        gpu_w = max(0, self.w - n * self.e)
        layers = int(sec["gpu_layers"]) if sec.get("gpu_layers") is not None else 999
        if layers < 30:  # denso: solo las capas en GPU pesan en la GPU
            gpu_w = self.w * layers / 30
        total = gpu_w + self.kv * ctx / 1024
        split = sec.get("tensor_split") or [1.0] * len(gpus)
        per = {g: int(total * s / sum(split)) + self.c for g, s in zip(gpus, split, strict=True)}
        return {"vram_by_gpu": per, "estimated_vram_mb": sum(per.values()), "host_mb": n * self.e}


def _plan(budgets, backend, gpus, cpu, *, layers=30, moe=True, native=262144):
    state = SimpleNamespace(
        backend_model_id="m", extra_config={"llama_cpp": {"model_path": "/m.gguf"}}
    )
    arch = SimpleNamespace(
        layers=layers, expert_mb_by_layer=(1.0,) if moe else (), context_length=native
    )
    blist = [au.GpuBudget(i, n, b, b) for i, n, b in budgets if i in gpus]
    with (
        patch.object(au, "gpu_budgets", return_value=sorted(blist, key=lambda x: -x.budget_mb)),
        patch("ocabra.core.vram_planner.arch_from_gguf", return_value=arch),
    ):
        import asyncio

        return asyncio.get_event_loop().run_until_complete(
            au.plan_setup(None, backend, state, gpus=gpus, allow_cpu=cpu)
        )


RTX = [(0, "NVIDIA RTX 3060", 11000), (1, "NVIDIA RTX 3090", 22500)]


def test_cabe_en_una_gpu_y_se_eligen_dos_da_normal_y_extended():
    plan = _plan(RTX, _Backend(), [0, 1], False)
    keys = [r.key for r in plan.rungs]
    assert keys == ["normal", "extended"]
    normal, ext = plan.rungs
    assert normal.gpus == [1]  # la grande
    assert 8192 <= normal.context < 262144 and normal.context % 4096 == 0
    assert ext.gpus == [1, 0] and ext.context > normal.context
    assert ext.probe and ext.probe["kv_mb_per_1k"] and ext.probe["source"] == "llama_fit"


def test_con_una_sola_gpu_no_hay_extended():
    plan = _plan(RTX, _Backend(), [1], False)
    assert [r.key for r in plan.rungs] == ["normal"]


def test_solo_cabe_entre_las_dos():
    plan = _plan(RTX, _Backend(weights=28000, kv_per_1k=5), [0, 1], False)
    assert len(plan.rungs) == 1 and plan.rungs[0].gpus == [1, 0]
    assert plan.rungs[0].probe is not None


def test_no_cabe_sin_cpu_lo_dice():
    plan = _plan([(0, "GTX 1660", 4500)], _Backend(weights=15000), [0], False)
    assert not plan.rungs and plan.needs_cpu
    assert any("CPU" in w for w in plan.warnings)


def test_moe_que_no_cabe_deja_todos_los_expertos_en_ram():
    """Medido 2026-12-17 (qwen3-coder:30b, 3090): todos los expertos en RAM con
    caché en GPU van 2,3 veces más rápido que capas fijas con la misma VRAM.
    Antes este test dependía de la RAM libre de la máquina (leía MemAvailable
    real) y fallaba cuando había poca."""
    backend = _Backend(weights=15000, kv_per_1k=20, compute=500, expert=450)
    with patch(
        "ocabra.core.host_memory.read_host_memory",
        return_value={"total_mb": 64000, "available_mb": 32000},
    ):
        plan = _plan([(0, "GTX 1660", 4500)], backend, [0], True)
    (rung,) = plan.rungs
    assert rung.placement["n_cpu_moe"] == 30 and rung.context >= au.TARGET_CONTEXT
    assert "RAM" in rung.label


def test_denso_con_cpu_baja_capas():
    plan = _plan([(0, "GTX 1660", 4500)], _Backend(weights=8000, expert=270), [0], True, moe=False)
    (rung,) = plan.rungs
    assert rung.placement["gpu_layers"] is not None and rung.placement["gpu_layers"] < 30


def test_solo_cpu():
    plan = _plan([], _Backend(), [], True)
    (rung,) = plan.rungs
    assert rung.gpus == [] and rung.placement == {"gpu_layers": 0}


class _NoFit:
    """Backend sin llama-fit-params: ninguna proyección."""

    async def project_memory(self, model_id, gpus, extra):
        return None


def _with_ram(available_mb):
    return patch(
        "ocabra.core.host_memory.read_host_memory",
        return_value={"total_mb": available_mb * 2, "available_mb": available_mb},
    )


def test_sin_proyeccion_lo_dice_en_vez_de_no_cabe():
    plan = _plan(RTX, _NoFit(), [0, 1], True)
    assert not plan.rungs and not plan.needs_cpu
    assert plan.warnings == [au.PROJECTION_UNAVAILABLE]


def test_sin_proyeccion_planifica_con_la_formula():
    # Qwen3-8B-like dense GGUF (36 layers, 8 KV heads × 128) of 5 GB: fits a
    # 12 GB card; without llama-fit-params the plan comes from vram_planner.
    from ocabra.core.vram_planner import ModelArch

    arch = ModelArch(36, 8, 128, 128, context_length=40960)
    state = SimpleNamespace(
        backend_model_id="m", extra_config={"llama_cpp": {"model_path": "/m.gguf"}}
    )
    budgets = [au.GpuBudget(0, "NVIDIA GeForce RTX 3060", 11000, 11000)]
    with (
        patch.object(au, "gpu_budgets", return_value=budgets),
        patch("ocabra.core.vram_planner.arch_from_gguf", return_value=arch),
        patch("ocabra.core.host_memory.file_mb", return_value=5000),
        _with_ram(64000),
    ):
        import asyncio

        plan = asyncio.get_event_loop().run_until_complete(
            au.plan_setup(None, _NoFit(), state, gpus=[0], allow_cpu=False)
        )
    (rung,) = plan.rungs
    assert rung.context == 40960 and rung.gpus == [0]
    assert plan.warnings[0] == au.PROJECTION_ESTIMATED
    assert rung.vram_by_gpu[0] < 11000


def test_offload_no_pasa_de_la_ram_libre():
    # 15 GB de MoE en una 1660: hace falta dejar ~13 GB de expertos en RAM.
    backend = _Backend(weights=15000, kv_per_1k=20, compute=500, expert=450)
    with _with_ram(4000):
        plan = _plan([(0, "GTX 1660", 4500)], backend, [0], True)
    assert not plan.rungs
    assert any("RAM libre" in w for w in plan.warnings)
    with _with_ram(64000):
        plan = _plan([(0, "GTX 1660", 4500)], backend, [0], True)
    assert plan.rungs and plan.rungs[0].host_mb <= 64000


def test_cabe_justo_en_la_gpu_con_cpu_anade_peldano_en_ram():
    # Cabe en la 3060 solo con contexto corto: con la CPU marcada, además un
    # peldaño con expertos en RAM que llega a 32k.
    backend = _Backend(weights=9000, kv_per_1k=150, compute=500, expert=300)
    with _with_ram(64000):
        sin_cpu = _plan([(0, "NVIDIA GeForce RTX 3060", 11000)], backend, [0], False)
        con_cpu = _plan([(0, "NVIDIA GeForce RTX 3060", 11000)], backend, [0], True)
    assert [r.key for r in sin_cpu.rungs] == ["normal"]
    assert sin_cpu.rungs[0].context < au.TARGET_CONTEXT
    assert [r.key for r in con_cpu.rungs] == ["normal", "ram"]
    ram = con_cpu.rungs[1]
    assert ram.context >= au.TARGET_CONTEXT and ram.placement["n_cpu_moe"]
    assert ram.label.startswith("3060 ·") and ram.label.endswith("RAM")


def test_etiquetas_de_gpu():
    assert au._gpu_label("NVIDIA GeForce RTX 4060 Laptop GPU") == "4060"
    assert au._gpu_label("NVIDIA GeForce RTX 3090 Ti") == "3090 Ti"
    assert au._gpu_label("NVIDIA H100 80GB HBM3") == "H100"
    assert au._multi_label([0, 1, 2]) == "3 GPU"


@pytest.mark.asyncio
async def test_presupuesto_cuenta_como_el_planificador_con_todo_ocabra_fuera():
    # Mapache: dos encoders de oCabra cargados con PIDs del host distintos de
    # los del contenedor; antes contaban como memoria ajena (budget 147 MB).
    gpu = SimpleNamespace(
        index=0, name="GTX 1660", total_vram_mb=6144, free_vram_mb=646, processes=[]
    )
    asked: list[dict] = []

    async def released(index, models):
        asked.append(models)
        return 4361

    gm = SimpleNamespace(get_all_states=lambda: _aw([gpu]), get_free_vram_if_released=released)
    mm = SimpleNamespace(
        _gpu_manager=gm,
        _states={
            "emb": SimpleNamespace(
                model_id="emb", current_gpu=[0], worker_info=SimpleNamespace(pid=11)
            ),
            "rr": SimpleNamespace(
                model_id="rr", current_gpu=[0], worker_info=SimpleNamespace(pid=12)
            ),
            "cpu": SimpleNamespace(model_id="cpu", current_gpu=[], worker_info=None),
        },
    )
    (b,) = await au.gpu_budgets(mm, [0])
    assert asked == [{"emb": 11, "rr": 12}]
    # en 6 GB el margen pesa más que el umbral; y el margen del plan
    assert b.budget_mb == 4361 - au.PLAN_MARGIN_MB


@pytest.mark.asyncio
async def test_presupuesto_aplica_el_umbral_en_tarjetas_grandes(monkeypatch):
    from ocabra.config import settings

    monkeypatch.setattr(settings, "vram_buffer_mb", 512)
    monkeypatch.setattr(settings, "vram_eviction_threshold", 0.96)
    gpu = SimpleNamespace(
        index=1, name="RTX 3090", total_vram_mb=24576, free_vram_mb=24000, processes=[]
    )

    async def released(index, models):
        return 23500

    gm = SimpleNamespace(get_all_states=lambda: _aw([gpu]), get_free_vram_if_released=released)
    (b,) = await au.gpu_budgets(SimpleNamespace(_gpu_manager=gm, _states={}), [1])
    assert b.budget_mb == 23500 - ((24576 - 512) - int(24576 * 0.96)) - au.PLAN_MARGIN_MB


async def _aw(value):
    return value


@pytest.mark.asyncio
async def test_lo_que_tiene_cargado_ollama_cuenta_como_liberable():
    """Pod de benchmarks (27/11): Ollama aún tenía cargado el modelo recién
    medido y el plan del siguiente de llama.cpp salía con contexto mínimo."""
    gpu = SimpleNamespace(
        index=0,
        name="RTX 4090",
        total_vram_mb=24564,
        free_vram_mb=12000,
        processes=[
            SimpleNamespace(pid=501, process_name="ollama", used_vram_mb=11000),
            SimpleNamespace(pid=77, process_name="Xorg", used_vram_mb=300),
        ],
    )
    asked = []

    async def released(index, models):
        asked.append(dict(models))
        return 22000

    gm = SimpleNamespace(get_all_states=lambda: _aw([gpu]), get_free_vram_if_released=released)
    await au.gpu_budgets(SimpleNamespace(_gpu_manager=gm, _states={}), [0])
    assert asked == [{"ollama-runner:501": 501}]  # el escritorio no


def test_si_no_cabe_por_el_borrador_especulativo_lo_dice():
    backend = _Backend(weights=15000, expert=450)
    state = SimpleNamespace(
        backend_model_id="m",
        extra_config={
            "llama_cpp": {"model_path": "/m.gguf", "speculative": {"spec_type": "draft-mtp"}}
        },
    )
    arch = SimpleNamespace(layers=30, expert_mb_by_layer=(1.0,), context_length=262144)

    class _NoCabe(_Backend):
        async def project_memory(self, model_id, gpus, extra):
            r = await super().project_memory(model_id, gpus, extra)
            r["vram_by_gpu"] = {g: mb + 9000 for g, mb in r["vram_by_gpu"].items()}
            return r

    with (
        patch.object(au, "gpu_budgets", return_value=[au.GpuBudget(0, "GTX 1660", 4500, 4500)]),
        patch("ocabra.core.vram_planner.arch_from_gguf", return_value=arch),
    ):
        import asyncio

        plan = asyncio.get_event_loop().run_until_complete(
            au.plan_setup(None, _NoCabe(weights=15000, expert=450), state, gpus=[0], allow_cpu=True)
        )
    assert not plan.rungs
    assert any("especulativa" in w for w in plan.warnings)
    del backend


def test_avisa_si_la_ram_no_da():
    plan = au.SetupPlan(rungs=[au.Rung("normal", "1660 · 40k · RAM", [0], 40960, host_mb=60000)])
    with patch(
        "ocabra.core.host_memory.read_host_memory",
        return_value={"total_mb": 32768, "available_mb": 20000},
    ):
        au.warn_ram(plan)
    assert plan.warnings and "RAM" in plan.warnings[0]


def test_la_ram_se_mide_contra_la_libre_y_mlock_bloquea_el_fichero():
    # Mapache: gemma4 con sus 30 capas de expertos en RAM (14,5 GB) cabe en
    # 21 GB libres; con mlock bloquea el GGUF entero (17,5 GB) y ya no.
    mem = {"total_mb": 32000, "available_mb": 18000}
    rung = au.Rung("normal", "1660 · 22k · RAM", [0], 22528, host_mb=14564)
    with patch("ocabra.core.host_memory.read_host_memory", return_value=mem):
        plan = au.SetupPlan(rungs=[rung])
        au.warn_ram(plan, mlock=False, model_file_mb=17900)
        assert plan.warnings == []
        plan = au.SetupPlan(rungs=[rung])
        au.warn_ram(plan, mlock=True, model_file_mb=17900)
    assert plan.warnings and "mlock" in plan.warnings[0] and "14.2 GB" in plan.warnings[0]


def test_gpu_por_defecto_inexistente_cae_en_la_de_mas_vram():
    from ocabra.core.gpu_manager import pick_default_gpu_index

    assert pick_default_gpu_index(1, {0: 12288}) == 0  # una sola GPU
    assert pick_default_gpu_index(1, {0: 12288, 1: 24576}) == 1  # existe: se respeta
    assert pick_default_gpu_index(0, {0: 12288, 1: 24576}) == 0
    assert pick_default_gpu_index(5, {0: 12288, 1: 24576, 2: 24576}) == 1
    assert pick_default_gpu_index(1, {}) is None


def test_cuda_driver_available_lee_libcuda(monkeypatch):
    import ctypes

    from ocabra.core import backend_installer as bi

    monkeypatch.undo()  # the real function, not the conftest stand-in

    def _missing(name):
        raise OSError(name)

    monkeypatch.setattr(ctypes, "CDLL", _missing)
    assert bi.cuda_driver_available() is False


def test_ningun_peldano_pasa_de_256k_aunque_el_modelo_admita_1m():
    # Contexto nativo de 1M y KV barata: antes «extended» pedía el millón.
    plan = _plan(RTX, _Backend(weights=8000, kv_per_1k=4), [0, 1], False, native=1048576)
    assert plan.rungs
    assert all(r.context <= au.MAX_CONTEXT for r in plan.rungs)


def test_dos_gpus_una_tarjeta_y_las_dos_hasta_256k():
    # Cabe en la 3090 con contexto corto; con las dos llega al tope.
    plan = _plan(RTX, _Backend(weights=16000, kv_per_1k=40, compute=600), [0, 1], False)
    normal, ext = plan.rungs
    assert normal.gpus == [1] and normal.context < au.MAX_CONTEXT
    assert ext.gpus == [1, 0] and ext.context > normal.context


@pytest.mark.asyncio
async def test_auto_configure_usa_todas_las_gpus_y_la_cpu_por_defecto(monkeypatch):
    seen = {}

    async def fake_plan(mm, backend, state, *, gpus, allow_cpu):
        seen.update(gpus=gpus, cpu=allow_cpu)
        return au.SetupPlan(rungs=[au.Rung("normal", "3090 · 96k", [1], 98304)])

    applied = []

    async def fake_apply(registry, profile, plan):
        applied.append(profile.profile_id)
        return ["normal"]

    monkeypatch.setattr(au, "plan_setup", fake_plan)
    monkeypatch.setattr(au, "apply_setup", fake_apply)
    gm = SimpleNamespace(
        get_all_states=lambda: _aw([SimpleNamespace(index=0), SimpleNamespace(index=1)])
    )
    state = SimpleNamespace(model_id="llamacpp_mks/m", backend_type="llamacpp_mks")
    mm = SimpleNamespace(get_state=lambda mid: _aw(state), _gpu_manager=gm)
    backend = SimpleNamespace(project_memory=lambda *a: None)
    pool = SimpleNamespace(get_backend=lambda bt: _aw(backend))
    llm = SimpleNamespace(profile_id="m", is_default=True, category="llm")
    registry = SimpleNamespace(list_by_model=lambda mid: _aw([llm]))
    app_state = SimpleNamespace(model_manager=mm, worker_pool=pool, profile_registry=registry)

    assert await au.auto_configure(app_state, "llamacpp_mks/m") == []
    assert seen == {"gpus": [0, 1], "cpu": True} and applied == ["m"]

    applied.clear()
    llm.category = "embedding"
    assert await au.auto_configure(app_state, "llamacpp_mks/m") == []
    assert applied == []  # sin peldaños para embeddings


def test_moe_grande_deja_en_ram_solo_lo_que_no_cabe_en_las_gpus():
    """Mistral Small 4 (48 GB) en 3060+3090 con 37 GB de RAM libre: todos los
    expertos en RAM pedían 48 GB de ella y la búsqueda se rendía ahí, aunque
    con ~15 GB en RAM cabía (2026-12-17)."""
    backend = _Backend(weights=48000, kv_per_1k=5, compute=500, expert=1500)
    with _with_ram(37000):
        plan = _plan(RTX, backend, [0, 1], True)
    assert plan.rungs, plan.warnings
    rung = plan.rungs[0]
    assert 0 < rung.placement["n_cpu_moe"] < 30
    assert rung.host_mb <= 37000
    with _with_ram(12000):
        plan = _plan(RTX, backend, [0, 1], True)
    assert not plan.rungs and any("RAM libre" in w for w in plan.warnings)


class _LayerBackend:
    """Como llama.cpp con -sm layer: las capas van en orden a cada GPU según
    tensor_split, y con n_cpu_moe = n las n primeras no llevan sus expertos."""

    def __init__(self, layers=36, attn=150, expert=1200, kv_per_1k=4, compute=500):
        self.l, self.a, self.e, self.kv, self.c = layers, attn, expert, kv_per_1k, compute

    async def project_memory(self, model_id, gpus, extra):
        sec = extra.get("llama_cpp", {})
        n = int(sec.get("n_cpu_moe") or 0)
        ctx = int(sec.get("ctx_size", 4096))
        split = sec.get("tensor_split") or [1.0] * len(gpus)
        bounds, acc = [], 0.0
        for r in split:
            acc += r / sum(split)
            bounds.append(round(acc * self.l))
        per, start = {}, 0
        for g, end in zip(gpus, bounds, strict=True):
            mb = sum(self.a + (0 if i < n else self.e) for i in range(start, end))
            per[g] = int(mb + self.kv * ctx / 1024 * (end - start) / self.l) + self.c
            start = end
        return {"vram_by_gpu": per, "estimated_vram_mb": sum(per.values()), "host_mb": n * self.e}


def test_con_expertos_en_ram_reparte_las_capas_por_lo_que_ocupan():
    """Mistral Small 4 en 3090+3060: repartidas por presupuesto, las capas
    ligeras (expertos en RAM) iban a la 3090, que se quedaba en 3 GB de 23, y
    29 de 36 capas de expertos acababan en RAM (2026-12-17)."""
    backend = _LayerBackend()
    budgets = [(1, "NVIDIA RTX 3090", 22500), (0, "NVIDIA RTX 3060", 11000)]
    with _with_ram(40000):
        plan = _plan(budgets, backend, [1, 0], True, layers=36)
    (rung,) = plan.rungs
    n = rung.placement["n_cpu_moe"]
    # 36*150 + 36*1200 = 48.6 GB; ~33.5 GB of GPU leaves ~13 expert layers in RAM.
    assert n <= 16, rung.placement
    assert rung.placement["tensor_split"] != [22500.0, 11000.0]
    assert min(rung.vram_by_gpu.values()) > 0.8 * 11000


class _UbatchBackend(_Backend):
    """Como _Backend, con el búfer de cómputo proporcional al micro-lote."""

    async def project_memory(self, model_id, gpus, extra):
        sec = extra.get("llama_cpp", {})
        ub = int(sec.get("ubatch_size") or 128)
        out = await super().project_memory(model_id, gpus, extra)
        extra_mb = int(self.c * (ub / 512 - 1)) if ub > 512 else 0
        out["vram_by_gpu"] = {g: mb + extra_mb for g, mb in out["vram_by_gpu"].items()}
        return out


def _plan_with(llama, budgets, backend, gpus):
    state = SimpleNamespace(
        backend_model_id="m", extra_config={"llama_cpp": {"model_path": "/m.gguf", **llama}}
    )
    arch = SimpleNamespace(layers=30, expert_mb_by_layer=(), context_length=262144)
    blist = [au.GpuBudget(i, n, b, b) for i, n, b in budgets if i in gpus]
    with (
        patch.object(au, "gpu_budgets", return_value=sorted(blist, key=lambda x: -x.budget_mb)),
        patch("ocabra.core.vram_planner.arch_from_gguf", return_value=arch),
        _with_ram(64000),
    ):
        import asyncio

        return asyncio.get_event_loop().run_until_complete(
            au.plan_setup(None, backend, state, gpus=gpus, allow_cpu=True)
        )


def test_con_pesos_en_ram_usa_microlotes_grandes_si_el_contexto_aguanta():
    """Mistral Small 4 (2026-12-17): ubatch 2048 leyó 23k de entrada a 884 t/s
    frente a 150 con el de serie; cuesta búfer de cómputo, es decir contexto."""
    backend = _UbatchBackend(weights=8000, kv_per_1k=10, compute=100)
    (rung,) = _plan_with({}, [(0, "GTX 1660", 4500)], backend, [0]).rungs
    assert rung.placement["ubatch_size"] == au.OFFLOAD_UBATCH
    assert rung.context >= au.TARGET_CONTEXT


def test_respeta_el_microlote_del_modelo_y_no_lo_usa_si_cuesta_demasiado_contexto():
    backend = _UbatchBackend(weights=8000, kv_per_1k=10, compute=300)
    (rung,) = _plan_with({"ubatch_size": 512}, [(0, "GTX 1660", 4500)], backend, [0]).rungs
    assert "ubatch_size" not in rung.placement
    # Un búfer enorme mandaría muchas más capas a la RAM: sin él.
    costly = _UbatchBackend(weights=8000, kv_per_1k=10, compute=300)
    costly.c = 1200
    (rung,) = _plan_with({}, [(0, "GTX 1660", 6000)], costly, [0]).rungs
    # (512 no cuesta nada en este juguete: ese sí vale)
    assert rung.placement.get("ubatch_size") in (None, 512)


def test_si_2048_no_cabe_prueba_microlotes_menores():
    """En la 1660 de Mapache 2048 se comía la caché de expertos; 512 (4x el
    de serie) sí cabía (2026-12-17)."""

    class _Steep(_UbatchBackend):
        async def project_memory(self, model_id, gpus, extra):
            sec = extra.get("llama_cpp", {})
            ub = int(sec.get("ubatch_size") or 128)
            out = await _Backend.project_memory(self, model_id, gpus, extra)
            extra_mb = {2048: 3000, 1024: 1500}.get(ub, 0)
            out["vram_by_gpu"] = {g: mb + extra_mb for g, mb in out["vram_by_gpu"].items()}
            return out

    backend = _Steep(weights=8000, kv_per_1k=10, compute=100)
    (rung,) = _plan_with({}, [(0, "GTX 1660", 4500)], backend, [0]).rungs
    assert rung.placement["ubatch_size"] == 512


def test_pesos_mapeados_no_cuentan_la_arc_de_zfs():
    """Ornith-1.5-122B en asimov (2026-12-17): 40 GB de expertos mapeados con
    25 GB libres + 21 GB de ARC; la máquina paginó y generaba a 6 t/s. La ARC
    cede ante memoria fijada, no ante páginas mapeadas: sin contarla, todo en
    RAM por mmap no cabe y queda el reparto parcial fijado."""
    backend = _Backend(weights=15000, kv_per_1k=20, compute=500, expert=450)

    def plan(arc):
        with patch(
            "ocabra.core.host_memory.read_host_memory",
            return_value={"total_mb": 64000, "available_mb": 16000, "arc_mb": arc},
        ):
            return _plan([(0, "RTX", 9000)], backend, [0], True)

    (rung,) = plan(0).rungs
    assert rung.placement["n_cpu_moe"] == 30 and "mmap" not in rung.placement
    (rung,) = plan(9000).rungs
    assert rung.placement["n_cpu_moe"] < 30 and rung.placement["mmap"] is False


def _placement(budgets, backend, gpus, cpu, context, *, slots=1, kv="q8", moe=True):
    state = SimpleNamespace(
        backend_model_id="m", extra_config={"llama_cpp": {"model_path": "/m.gguf"}}
    )
    arch = SimpleNamespace(
        layers=30, expert_mb_by_layer=(1.0,) if moe else (), context_length=262144
    )
    blist = [au.GpuBudget(i, n, b, b) for i, n, b in budgets if i in gpus]
    with (
        patch.object(au, "gpu_budgets", return_value=sorted(blist, key=lambda x: -x.budget_mb)),
        patch("ocabra.core.vram_planner.arch_from_gguf", return_value=arch),
        _with_ram(64000),
    ):
        import asyncio

        return asyncio.get_event_loop().run_until_complete(
            au.plan_placement(
                None, backend, state, gpus=gpus, allow_cpu=cpu, context=context, slots=slots, kv=kv
            )
        )


def test_reparto_auto_todo_en_gpu_si_cabe():
    out = _placement(RTX, _Backend(), [1], True, 32768)
    assert out["fits"] and out["placement"]["n_cpu_moe"] is None
    assert out["vram_by_gpu"][1] <= 22500 and out["max_context"] >= 32768


def test_reparto_auto_saca_expertos_a_ram_si_no_cabe():
    backend = _Backend(weights=15000, kv_per_1k=20, compute=500, expert=450)
    out = _placement([(0, "GTX 1660", 4500)], backend, [0], True, 32768)
    assert out["fits"] and 0 < out["placement"]["n_cpu_moe"] <= 30 and out["host_mb"] > 0


def test_reparto_auto_sin_cpu_no_cabe_y_lo_dice():
    out = _placement([(0, "GTX 1660", 4500)], _Backend(weights=15000), [0], False, 32768)
    assert not out["fits"]


def test_reparto_auto_dos_gpus_reparte_por_presupuesto():
    out = _placement(RTX, _Backend(weights=28000, kv_per_1k=5), [0, 1], False, 32768)
    assert out["fits"] and out["placement"]["tensor_split"] == [11000.0, 22500.0]  # orden de gpus


def test_la_cache_de_expertos_se_recorta_lo_justo_no_a_la_mitad():
    """Ornith-1.5-35B en la 3060 (2026-12-17): la caché del 35 % (6,6 GB) no
    entraba por 120 MB con el micro-lote de 2048 y el plan la partía a 3,3 GB:
    55 t/s a 256k frente a 71 t/s con 6,6 GB y 64k. Ahora busca la mayor que
    deje el contexto objetivo."""
    import asyncio

    calls = []

    class _Project:
        expert_mb_by_layer = (465.8,) * 41  # 19,1 GB: el 35 % son 6,6 GB

        async def __call__(self, gpus, over):
            calls.append(over.get("moe_cache_mib"))
            cache = int(over.get("moe_cache_mib") or 0)
            vram = 2000 + cache + 10 * int(over["ctx_size"]) // 1024
            return {"vram_by_gpu": {0: vram}, "host_mb": 19000}

    project = _Project()
    over = {"gpu_layers": 999, "n_cpu_moe": 41}
    budgets = {0: 6656 + 2000 + 320 - 120}  # 6656 + 2000 + KV(32k) falla por 120 MB
    cache = asyncio.get_event_loop().run_until_complete(
        au._largest_cache(project, [0], over, budgets, au.TARGET_CONTEXT)
    )
    assert cache == 6400  # el paso de 256 MB más grande que cabe, no 3328
    assert len(calls) <= 8  # búsqueda binaria, no lineal

    # Si cabe la del 35 %, se queda con ella sin buscar.
    calls.clear()
    big = asyncio.get_event_loop().run_until_complete(
        au._largest_cache(project, [0], over, {0: 20000}, au.TARGET_CONTEXT)
    )
    assert big == int(19098 * au.MOE_CACHE_SHARE) // 256 * 256 and len(calls) == 1
    # Ni la mínima: sin caché.
    none = asyncio.get_event_loop().run_until_complete(
        au._largest_cache(project, [0], over, {0: 2500}, au.TARGET_CONTEXT)
    )
    assert none == 0


def test_moe_en_ram_usa_la_mayor_cache_que_deja_el_contexto():
    import asyncio

    class _Project:
        expert_mb_by_layer = (465.8,) * 41
        offload_limit_mb = None
        arc_mb = 0

        async def __call__(self, gpus, over):
            cache = int(over.get("moe_cache_mib") or 0)
            vram = 2000 + cache + 10 * int(over["ctx_size"]) // 1024
            return {"vram_by_gpu": {0: vram}, "host_mb": 19000}

    budgets = {0: 6656 + 2000 + 320 - 120}
    ctx, placement, _ = asyncio.get_event_loop().run_until_complete(
        au.moe_in_ram(_Project(), [0], {}, budgets, 262144, au.TARGET_CONTEXT, 41)
    )
    assert placement["moe_cache_mib"] == 6400 and ctx >= au.TARGET_CONTEXT


def test_moe_en_ram_no_cuenta_las_tablas_de_consulta_mapeadas_como_ram():
    """Qwen4-35B-A3B GSQ-RCO (tester, 21/12): su tabla n-gram de 21,8 GB
    (per_layer_token_embd) se lee del fichero unos KB por token. Contada
    entera, un nodo de 24 GB (20,6 GB de límite) «no cabía» con los expertos
    en RAM y el plan caía a 38 de 40 capas de expertos en la CPU."""
    import asyncio

    lookup_mb = 21746

    class _Project:
        expert_mb_by_layer = (350.0,) * 40
        offload_limit_mb = 20600
        arc_mb = 0
        lazy_mb = 0
        ram_need = staticmethod(lambda host_mb: max(0, host_mb - lookup_mb))

        async def __call__(self, gpus, over):
            cache = int(over.get("moe_cache_mib") or 0)
            vram = 2000 + cache + 2 * int(over["ctx_size"]) // 1024
            return {"vram_by_gpu": {0: vram}, "host_mb": 14000 + lookup_mb}

    result = asyncio.get_event_loop().run_until_complete(
        au.moe_in_ram(_Project(), [0], {}, {0: 7600}, 262144, au.TARGET_CONTEXT, 40)
    )
    assert result is not None
    ctx, placement, _ = result
    assert placement["n_cpu_moe"] == 40 and placement.get("moe_cache_mib")
    # Sin tablas que llama.cpp deje mapeadas (lazy_mb 0), fijar leería la tabla
    # entera: se queda con mmap.
    assert placement.get("mmap") is not False


def test_moe_en_ram_fija_los_expertos_aunque_la_tabla_ngram_no_quepa_en_ram():
    """Con --load-mode none llama.cpp sigue leyendo bajo demanda la tabla
    n-gram (21,8 GB, más de 4 GiB): fijar solo mete en RAM los ~14 GB de
    expertos. Contándola, un nodo de 32 GB nunca fijaba Qwen4 (tester, 21/12)
    y se quedaba con mmap, el modo lento (+55 % fijado en el hub)."""
    import asyncio

    lookup_mb = 21746

    class _Project:
        expert_mb_by_layer = (350.0,) * 40
        offload_limit_mb = 20600
        arc_mb = 0
        lazy_mb = lookup_mb
        ram_need = staticmethod(lambda host_mb: max(0, host_mb - lookup_mb))

        async def __call__(self, gpus, over):
            cache = int(over.get("moe_cache_mib") or 0)
            vram = 2000 + cache + 2 * int(over["ctx_size"]) // 1024
            return {"vram_by_gpu": {0: vram}, "host_mb": 14000 + lookup_mb}

    result = asyncio.get_event_loop().run_until_complete(
        au.moe_in_ram(_Project(), [0], {}, {0: 7600}, 262144, au.TARGET_CONTEXT, 40)
    )
    assert result is not None
    _, placement, _ = result
    assert placement["n_cpu_moe"] == 40
    assert placement.get("mmap") is False
