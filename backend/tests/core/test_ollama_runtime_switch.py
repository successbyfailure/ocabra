"""Cambio de runtime de un modelo de Ollama (deuda-codigo#2, antes del paso 3).

Un daemon de Ollama solo mantiene una configuración de runner por etiqueta:
cargar la variante de contexto de un perfil obliga a descargar la anterior
que esté LOADED (``_prepare_ollama_runtime_switch``). Nunca con peticiones
en vuelo: espera a que se vacíe hasta ``max_drain_timeout_s`` y, si no, falla
sin descargar nada. No tenía ningún test; es la red del traslado de G3 a
``OllamaInventory``.
"""

import asyncio
from unittest.mock import AsyncMock

import pytest

from ocabra.config import settings
from ocabra.core.model_manager import ModelManager, ModelState, ModelStatus
from ocabra.core.worker_pool import WorkerPool

TAG = "gemma4:12b"
TARGET = "ollama/gemma4:12b::ctx64k"
OLD = "ollama/gemma4:12b::ctx8k"


def _state(model_id: str, **kw) -> ModelState:
    kw.setdefault("backend_model_id", TAG)
    kw.setdefault("status", ModelStatus.LOADED)
    return ModelState(model_id=model_id, display_name=model_id, backend_type="ollama", **kw)


def _manager(*extra: ModelState) -> tuple[ModelManager, ModelState]:
    mm = ModelManager(WorkerPool())
    target = _state(
        TARGET,
        status=ModelStatus.LOADING,
        preferred_gpu=1,
        extra_config={"_runtime": {"context": 65536}},
    )
    mm._states[TARGET] = target
    mm._states[OLD] = _state(OLD, current_gpu=[1])
    for state in extra:
        mm._states[state.model_id] = state
    mm.unload = AsyncMock()
    return mm, target


@pytest.fixture
def fast_sleep(monkeypatch):
    """``asyncio.sleep`` sin esperar, contando las vueltas; ``on_sleep`` corre
    en cada una (para liberar el modelo a mitad de la espera)."""
    real_sleep = asyncio.sleep
    calls: list[float] = []
    hooks: list = []

    async def _sleep(delay, *a, **k):
        calls.append(delay)
        for hook in hooks:
            hook(len(calls))
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", _sleep)
    monkeypatch.setattr(settings, "max_drain_timeout_s", 3)
    return calls, hooks


@pytest.mark.asyncio
async def test_sin_runtime_no_toca_nada(fast_sleep):
    calls, _ = fast_sleep
    mm, target = _manager()
    target.extra_config = {}

    await mm.ollama._prepare_ollama_runtime_switch(target)

    mm.unload.assert_not_awaited()
    assert calls == []


@pytest.mark.asyncio
async def test_anterior_libre_se_descarga_sin_esperar(fast_sleep):
    calls, _ = fast_sleep
    mm, target = _manager(
        # Ni otra etiqueta, ni descargado, ni en otra GPU, ni de otro backend.
        _state("ollama/qwen3:8b", backend_model_id="qwen3:8b"),
        _state("ollama/gemma4:12b::ctx4k", status=ModelStatus.UNLOADED),
        _state("ollama/gemma4:12b::ctx2k", current_gpu=[0]),
        ModelState(
            model_id="llama_cpp/gemma4:12b",
            display_name="x",
            backend_type="llama_cpp",
            backend_model_id=TAG,
            status=ModelStatus.LOADED,
        ),
    )
    # Sin GPU conocida cuenta como hermano (el daemon coloca las capas solo).
    mm._states["ollama/gemma4:12b::nogpu"] = _state("ollama/gemma4:12b::nogpu")

    await mm.ollama._prepare_ollama_runtime_switch(target)

    assert calls == []
    assert [c.args for c in mm.unload.await_args_list] == [
        (OLD,),
        ("ollama/gemma4:12b::nogpu",),
    ]
    assert all(c.kwargs == {"reason": "runtime_context_switch"} for c in mm.unload.await_args_list)


@pytest.mark.asyncio
async def test_sin_gpu_preferida_cualquier_gpu_es_hermano(fast_sleep):
    mm, target = _manager(_state("ollama/gemma4:12b::ctx2k", current_gpu=[0]))
    target.preferred_gpu = None

    await mm.ollama._prepare_ollama_runtime_switch(target)

    assert {c.args[0] for c in mm.unload.await_args_list} == {OLD, "ollama/gemma4:12b::ctx2k"}


@pytest.mark.asyncio
async def test_anterior_ocupado_espera_a_que_se_vacie(fast_sleep):
    calls, hooks = fast_sleep
    mm, target = _manager()
    mm._in_flight[OLD] = 1

    def _free_on_third(n: int) -> None:
        if n == 3:
            mm._in_flight[OLD] = 0

    hooks.append(_free_on_third)

    await mm.ollama._prepare_ollama_runtime_switch(target)

    assert calls == [0.5, 0.5, 0.5]
    mm.unload.assert_awaited_once_with(OLD, reason="runtime_context_switch")


@pytest.mark.asyncio
async def test_anterior_ocupado_todo_el_plazo_falla_sin_descargar(fast_sleep):
    calls, _ = fast_sleep
    mm, target = _manager()
    mm._in_flight[OLD] = 1

    with pytest.raises(RuntimeError, match="cannot switch Ollama context"):
        await mm.ollama._prepare_ollama_runtime_switch(target)

    # max_drain_timeout_s=3 → 6 vueltas de 0,5 s.
    assert calls == [0.5] * 6
    mm.unload.assert_not_awaited()
