"""«No cabe» says when it is the system RAM, and by how much (backends#57).

The tester's VM (24 GB, RX 6650 XT, 2026-12-22): the editor's «Auto» answered
``{'fits': False, 'placement': {'gpu_layers': None, 'n_cpu_moe': 41},
'vramByGpu': {}, 'hostMb': 0, 'maxContext': 0}`` with 9.7 GB of RAM
available, and the panel said «No cabe así ni dejando en la RAM todo lo
posible»: nothing about RAM. The split that fits the GPU was there; it only
needed more RAM than the host had.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from ocabra.core import auto_setup as au
from tests.test_auto_setup import _Backend

GTX_1660 = [(0, "GTX 1660", 4500)]


def _ram(available_mb: int, total_mb: int = 24576):
    return patch(
        "ocabra.core.host_memory.read_host_memory",
        return_value={"total_mb": total_mb, "available_mb": available_mb, "arc_mb": 0},
    )


def _arch():
    return SimpleNamespace(layers=30, expert_mb_by_layer=(1.0,), context_length=262144)


def _state():
    return SimpleNamespace(
        backend_model_id="m", extra_config={"llama_cpp": {"model_path": "/m.gguf"}}
    )


def _placement(available_mb: int, *, cpu: bool = True) -> dict:
    # 15 GB MoE, 450 MB of experts per layer: 26 of its 30 expert layers
    # must go to RAM for 32k to fit a 4.5 GB card (11,700 MB of RAM).
    backend = _Backend(weights=15000, kv_per_1k=20, compute=500, expert=450)
    budgets = [au.GpuBudget(i, n, b, b) for i, n, b in GTX_1660]
    with (
        patch.object(au, "gpu_budgets", return_value=budgets),
        patch("ocabra.core.vram_planner.arch_from_gguf", return_value=_arch()),
        _ram(available_mb),
    ):
        return asyncio.run(
            au.plan_placement(
                None, backend, _state(), gpus=[0], allow_cpu=cpu, context=32768, slots=1
            )
        )


def test_short_of_ram_says_so_with_what_it_needs_and_what_there_is():
    out = _placement(9700)

    assert not out["fits"]
    assert out["ram"] == {
        "needed_mb": 26 * 450,
        "available_mb": 9700,
        "margin_mb": 1024,
        "total_mb": 24576,
    }
    assert out["reason"].startswith("Falta RAM libre del sistema")
    assert "11.4 GB" in out["reason"] and "9.5 GB" in out["reason"]
    assert "de 24 GB" in out["reason"]


def test_with_enough_ram_there_is_no_reason():
    out = _placement(64000)
    assert out["fits"] and out["reason"] is None and out["ram"] is None


def test_a_vram_only_failure_does_not_blame_the_ram():
    out = _placement(9700, cpu=False)
    assert not out["fits"] and out["reason"] is None and out["ram"] is None


def test_the_automatic_setup_says_how_much_ram_it_needs():
    backend = _Backend(weights=15000, kv_per_1k=20, compute=500, expert=450)
    budgets = [au.GpuBudget(i, n, b, b) for i, n, b in GTX_1660]
    with (
        patch.object(au, "gpu_budgets", return_value=budgets),
        patch("ocabra.core.vram_planner.arch_from_gguf", return_value=_arch()),
        _ram(4000),
    ):
        plan = asyncio.run(au.plan_setup(None, backend, _state(), gpus=[0], allow_cpu=True))

    assert not plan.rungs
    (warning,) = [w for w in plan.warnings if "RAM" in w]
    # Before: only «haría falta más RAM libre de la que hay (2.9 GB disponibles)».
    assert "necesita" in warning and "3.9 GB disponibles" in warning


@pytest.mark.asyncio
async def test_auto_placement_endpoint_passes_the_reason_on(monkeypatch):
    from ocabra.api.internal.models import AutoPlacementRequest, auto_placement

    out = {
        "fits": False,
        "placement": {"gpu_layers": None, "n_cpu_moe": 41},
        "vram_by_gpu": {},
        "host_mb": 0,
        "max_context": 0,
        "estimated": False,
        "reason": "Falta RAM del sistema: …",
        "ram": {"needed_mb": 11700, "available_mb": 9700, "margin_mb": 1024, "total_mb": 24576},
    }
    monkeypatch.setattr(au, "plan_placement", AsyncMock(return_value=out))
    state = SimpleNamespace(backend_type="llamacpp_mks")
    backend = SimpleNamespace(project_memory=AsyncMock())
    app_state = SimpleNamespace(
        model_manager=SimpleNamespace(get_state=AsyncMock(return_value=state)),
        worker_pool=SimpleNamespace(get_backend=AsyncMock(return_value=backend)),
    )
    body = AutoPlacementRequest(gpus=[0], cpu=True, context=32768, slots=1)

    res = await auto_placement(
        "llamacpp_mks/m", body, SimpleNamespace(app=SimpleNamespace(state=app_state))
    )

    assert res["vramByGpu"] == {} and res["maxContext"] == 0  # unchanged fields stay
    assert res["reason"] == "Falta RAM del sistema: …"
    assert res["ram"] == {
        "neededMb": 11700,
        "availableMb": 9700,
        "marginMb": 1024,
        "totalMb": 24576,
    }
