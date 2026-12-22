"""Estimación de memoria con la proyección del propio llama.cpp (2026-11-16).

Referencia real (gemma4:26b, expertos en RAM, 10k, 4 slots, q8, 3060):
proyección 2459+755+541 = 3755 MiB en GPU y 14557+26 en RAM, frente a 3752
medidos; la fórmula de oCabra daba 4371 en GPU y 13809 en RAM.
"""

from __future__ import annotations

import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ocabra.core import llama_fit

SALIDA_REAL = (
    "0.00.065 I llama_fit_params: printing estimated memory in MiB to stdout ...\n"
    "CUDA0 2459 755 541 \n"
    "Host 14557 0 26\n"
)


def test_parse_mapea_cuda_k_a_la_gpu_fisica():
    p = llama_fit.parse_output("CUDA0 100 20 30\nCUDA1 200 40 50\nHost 900 0 5\n", [1, 3])
    assert p.gpus == {
        1: {"model": 100, "context": 20, "compute": 30},
        3: {"model": 200, "context": 40, "compute": 50},
    }
    assert p.vram_by_gpu == {1: 150, 3: 290}
    assert p.vram_total_mb == 440
    assert p.host_mb == 905


def test_parse_salida_real():
    p = llama_fit.parse_output(SALIDA_REAL, [0])
    assert p.vram_total_mb == 3755 and p.host_mb == 14583


def test_parse_sin_nada_util():
    assert llama_fit.parse_output("error: invalid argument\n", [0]) is None


def test_argumentos_como_el_arranque():
    args = llama_fit.args_from_options(
        "/m.gguf",
        {
            "ctx_size": 10240,
            "parallel_slots": 4,
            "gpu_layers": 999,
            "n_cpu_moe": 30,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "flash_attn": True,
            "tensor_split": [1.0, 3.0],
        },
    )
    joined = " ".join(args)
    for esperado in (
        "-m /m.gguf",
        "--fit-print on",
        "-c 10240",
        "-np 4",
        "-ngl 999",
        "--n-cpu-moe 30",
        "-ctk q8_0",
        "-ctv q8_0",
        "-fa on",
        "-ts 1,3",
    ):
        assert esperado in joined
    assert "--kv-unified" not in joined  # la herramienta no lo acepta


def _fake_bin(tmp_path: Path, salida: str, rc: int = 0) -> Path:
    server = tmp_path / "llama-server"
    server.write_text("")
    fit = tmp_path / "llama-fit-params"
    fit.write_text(
        "#!/bin/sh\n"
        f'echo "$CUDA_VISIBLE_DEVICES" > {tmp_path}/visibles\n'
        f"printf '%s' '{salida}'\n"
        f"exit {rc}\n"
    )
    fit.chmod(fit.stat().st_mode | stat.S_IEXEC)
    return server


@pytest.mark.asyncio
async def test_project_ejecuta_la_herramienta_con_las_gpus_visibles(tmp_path):
    server = _fake_bin(tmp_path, SALIDA_REAL)
    modelo = tmp_path / "m.gguf"
    modelo.write_bytes(b"GGUF")
    p = await llama_fit.project(server, str(modelo), [1], ["-m", str(modelo), "--fit-print", "on"])
    assert p is not None and p.vram_by_gpu == {1: 3755}
    assert (tmp_path / "visibles").read_text().strip() == "1"


@pytest.mark.asyncio
async def test_sin_herramienta_o_con_fallo_devuelve_none(tmp_path):
    modelo = tmp_path / "m.gguf"
    modelo.write_bytes(b"GGUF")
    sin = tmp_path / "otro" / "llama-server"
    sin.parent.mkdir()
    sin.write_text("")
    assert await llama_fit.project(sin, str(modelo), [0], ["x"]) is None
    server = _fake_bin(tmp_path, "", rc=1)
    assert await llama_fit.project(server, str(modelo), [0], ["y"]) is None


@pytest.mark.asyncio
async def test_la_carga_usa_la_proyeccion_cuando_hay():
    from ocabra.core.model_manager import ModelManager

    mm = ModelManager(worker_pool=None)
    state = SimpleNamespace(
        model_id="llamacpp_mks/gemma4:26b",
        backend_model_id="gemma4:26b",
        preferred_gpu=0,
        extra_config={"llama_cpp": {"n_cpu_moe": 30}},
    )
    backend = SimpleNamespace(
        project_memory=AsyncMock(return_value={"estimated_vram_mb": 3755, "vram_by_gpu": {0: 3755}})
    )
    assert await mm._project_llama_cpp_vram(state, backend) == 3755
    backend.project_memory.assert_awaited_once_with("gemma4:26b", [0], state.extra_config)
    sin = SimpleNamespace(project_memory=AsyncMock(return_value=None))
    assert await mm._project_llama_cpp_vram(state, sin) == 0


def test_la_vista_previa_traduce_las_partes_y_da_la_ram():
    from ocabra.api.internal.models import _apply_fit_projection

    gpus, est = _apply_fit_projection(
        {
            "vram_breakdown_by_gpu": {0: {"model": 2459, "context": 755, "compute": 541}},
            "estimated_vram_mb": 3755,
            "host_mb": 14583,
        },
        {"model_loading_memory_mb": 4371, "notes": ["Desglose en MB — x"]},
        {0: 6144},
    )
    assert gpus == [
        {"index": 0, "mb": 3755, "breakdown": {"weights": 2459, "kv": 755, "overhead": 541}}
    ]
    assert est["model_loading_memory_mb"] == 3755 and est["host_ram_mb"] == 14583
    assert est["source"] == "llama_fit" and est["fits_current_gpu"] is True
    assert est["formula"]["model_loading_memory_mb"] == 4371


def test_modo_tensor_imprime_meta_y_se_reparte_por_proporcion():
    p = llama_fit.parse_output("Meta() 16000 1600 400\nHost 680 0 48\n", [1, 0], [3.0, 1.0])
    assert p.gpus[1] == {"model": 12000, "context": 1200, "compute": 300}
    assert p.gpus[0] == {"model": 4000, "context": 400, "compute": 100}
    sin_proporcion = llama_fit.parse_output("Meta() 1000 0 0\n", [0, 1])
    assert sin_proporcion.vram_by_gpu == {0: 500, 1: 500}


def test_calibration_offset_follows_real_loads():
    from ocabra.core import llama_fit as lf

    lf._offsets.clear()
    f = "/data/models/qwen3-30b.gguf"
    assert lf.calibration_offset_mb(f, 0) == 0
    # Mapache: qwen3:30b measured 150-190 MB below its projection.
    assert lf.record_measurement(f, 0, 1512, 1665) == -153
    assert lf.record_measurement(f, 0, 3376, 3568) == round((-153 + -192) / 2)
    assert lf.calibration_offset_mb(f, 1) == 0  # per GPU
    assert lf.record_measurement(f, 0, 0, 3568) == lf.calibration_offset_mb(f, 0)  # no reading
    # An embedding (3058 MB) attributed to qwen3:30b (projected 4416) is a
    # wrong reading, not a projection error: ignored.
    lf._offsets.clear()
    assert lf.record_measurement(f, 0, 3058, 4416) == 0
    assert lf.calibration_offset_mb(f, 0) == 0
    lf._offsets.clear()


@pytest.mark.asyncio
async def test_the_draft_is_counted_on_the_main_gpu(tmp_path, monkeypatch):
    """--main-gpu 1 puts the MTP draft on the second visible card; counting it
    on the first made a config that does not fit look like it did."""
    from types import SimpleNamespace

    from ocabra.backends.llama_cpp_backend import LlamaCppBackend
    from ocabra.core import llama_fit

    modelo = tmp_path / "m.gguf"
    modelo.write_bytes(b"GGUF" * 16)
    backend = LlamaCppBackend()
    monkeypatch.setattr(backend, "_resolve_model_file", lambda *a: modelo)
    monkeypatch.setattr(backend, "_get_binary_path", lambda *a: "/bin/llama-server")
    monkeypatch.setattr(
        llama_fit,
        "project",
        AsyncMock(return_value=SimpleNamespace(gpus={0: {"weights": 8000}, 1: {"weights": 20000}}, host={}, host_mb=0)),
    )
    extra = {
        "llama_cpp": {
            "main_gpu": 1,
            "tensor_split": [14, 34],
            "parallel_slots": 2,
            "speculative": {"spec_type": "draft-mtp", "draft_cpu_moe": True},
        }
    }
    out = await backend.project_memory("m", [0, 1], extra)
    assert "draft" in out["vram_breakdown_by_gpu"][1]
    assert "draft" not in out["vram_breakdown_by_gpu"][0]


@pytest.mark.asyncio
async def test_the_draft_goes_into_the_projection_when_the_tool_knows_it(tmp_path, monkeypatch):
    """A llama-fit-params that takes --spec-type projects the draft context
    with the main one, as llama-server fits them: nothing is added on top.
    The calibrated table added 3.3 GB for 4 slots to Qwen4-35B-A3B, whose
    draft took ~0.5 GB, and cost a tester's 8 GB card its expert cache."""
    from types import SimpleNamespace

    from ocabra.backends.llama_cpp_backend import LlamaCppBackend
    from ocabra.core import llama_fit

    modelo = tmp_path / "m.gguf"
    modelo.write_bytes(b"GGUF" * 16)
    backend = LlamaCppBackend()
    monkeypatch.setattr(backend, "_resolve_model_file", lambda *a: modelo)
    monkeypatch.setattr(backend, "_get_binary_path", lambda *a: "/bin/llama-server")
    monkeypatch.setattr(llama_fit, "projects_speculative", AsyncMock(return_value=True))
    project = AsyncMock(return_value=SimpleNamespace(gpus={0: {"weights": 6000}}, host={}, host_mb=0))
    monkeypatch.setattr(llama_fit, "project", project)
    extra = {
        "llama_cpp": {
            "parallel_slots": 4,
            "speculative": {"spec_type": "draft-mtp", "draft_n": 2},
        }
    }
    out = await backend.project_memory("m", [0], extra)
    args = project.call_args.args[3]
    assert args[args.index("--spec-type") + 1] == "draft-mtp"
    assert args[args.index("--spec-draft-n-max") + 1] == "2"
    assert "draft" not in out["vram_breakdown_by_gpu"][0]


@pytest.mark.asyncio
async def test_only_builds_that_list_the_flags_project_the_draft(tmp_path):
    """Older llama-fit-params reject --spec-type: those keep the estimate on top."""
    from ocabra.core import llama_fit

    for listed, expected in (("--spec-type TYPE", True), ("--fit-print [on|off]", False)):
        d = tmp_path / str(expected)
        d.mkdir()
        (d / "llama-server").write_text("")
        fit = d / "llama-fit-params"
        fit.write_text(f"#!/bin/sh\necho '{listed}'\n")
        fit.chmod(0o755)
        assert await llama_fit.projects_speculative(d / "llama-server") is expected
    assert await llama_fit.projects_speculative(tmp_path / "missing" / "llama-server") is False


@pytest.mark.asyncio
async def test_a_draft_the_tool_cannot_measure_falls_back_to_the_estimate(tmp_path, monkeypatch):
    """gemma4's MTP «Assistant» needs the main context to be measured: the
    tool exits with an error and the projection is redone without the draft,
    with the estimate on top."""
    from types import SimpleNamespace

    from ocabra.backends.llama_cpp_backend import LlamaCppBackend
    from ocabra.core import llama_fit

    modelo = tmp_path / "m.gguf"
    modelo.write_bytes(b"GGUF" * 16)
    backend = LlamaCppBackend()
    monkeypatch.setattr(backend, "_resolve_model_file", lambda *a: modelo)
    monkeypatch.setattr(backend, "_get_binary_path", lambda *a: "/bin/llama-server")
    monkeypatch.setattr(llama_fit, "projects_speculative", AsyncMock(return_value=True))
    main_only = SimpleNamespace(gpus={0: {"weights": 6000}}, host={}, host_mb=0)
    project = AsyncMock(side_effect=lambda *a, **k: None if "--spec-type" in a[3] else main_only)
    monkeypatch.setattr(llama_fit, "project", project)
    extra = {"llama_cpp": {"parallel_slots": 1, "speculative": {"spec_type": "draft-mtp"}}}
    out = await backend.project_memory("m", [0], extra)
    assert project.await_count == 2
    assert "--spec-type" not in project.call_args.args[3]
    assert out["vram_breakdown_by_gpu"][0]["draft"] > 0


@pytest.mark.asyncio
async def test_a_big_micro_batch_counts_half_of_its_projected_compute_growth(tmp_path, monkeypatch):
    """Above -ub 512 llama-fit-params' compute grows 2-5x faster than what
    llama-server allocates (3060, 2026-12-22: Ornith-35B with its experts in
    RAM, ub 2048 projected 6256 MB, used 5050). The planner then dropped to
    ub 1024 and lost prefill (backends#12)."""
    from ocabra.backends.llama_cpp_backend import LlamaCppBackend
    from ocabra.core import llama_fit

    modelo = tmp_path / "m.gguf"
    modelo.write_bytes(b"GGUF" * 16)
    backend = LlamaCppBackend()
    monkeypatch.setattr(backend, "_resolve_model_file", lambda *a: modelo)
    monkeypatch.setattr(backend, "_get_binary_path", lambda *a: "/bin/llama-server")
    monkeypatch.setattr(llama_fit, "calibration_offset_mb", lambda *a: 0)

    async def project(server, model, visible, args, split):
        ub = int(args[args.index("-ub") + 1])
        compute = {512: 537, 2048: 2148}[ub]
        return llama_fit.FitProjection(
            gpus={0: {"model": 1302, "context": 745, "compute": compute}}
        )

    monkeypatch.setattr(llama_fit, "project", project)
    big = await backend.project_memory("m", [0], {"llama_cpp": {"ubatch_size": 2048}})
    assert big["vram_breakdown_by_gpu"][0]["compute"] == 537 + (2148 - 537) // 2
    small = await backend.project_memory("m", [0], {"llama_cpp": {"ubatch_size": 512}})
    assert small["vram_breakdown_by_gpu"][0]["compute"] == 537
