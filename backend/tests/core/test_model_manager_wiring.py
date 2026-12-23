"""Mecanismo de la partición de ModelManager (deuda-codigo#2, paso 0).

Fija lo que los pasos siguientes dan por hecho: los tipos se reexportan desde
``model_manager`` (mismo objeto, pickle y parches de módulo igual), los
colaboradores viven en ``ManagerWiring`` detrás de alias con setter, los hooks
resuelven su destino al llamarse y ``__setattr__`` rechaza asignar en la
fachada un método que se ha ido a una pieza.
"""

import pickle
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import ocabra.core.model_manager as mm_module
import ocabra.core.model_state as model_state
from ocabra.core.model_manager import ActiveRequest, ModelManager, ModelState, ModelStatus
from ocabra.core.worker_pool import WorkerPool

_MOVED_TYPES = ("ModelState", "ModelStatus", "LoadPolicy", "ActiveRequest", "_request_attribution")
_WIRED = (
    "worker_pool",
    "gpu_manager",
    "gpu_scheduler",
    "service_manager",
    "session_registry",
    "duration_estimator",
    "batch_priority",
)


def test_types_are_reexported_as_the_same_objects():
    for name in _MOVED_TYPES:
        assert getattr(mm_module, name) is getattr(model_state, name), name


def test_states_survive_pickle():
    state = ModelState(
        model_id="llama_cpp/x",
        display_name="x",
        backend_type="llama_cpp",
        status=ModelStatus.LOADED,
    )
    again = pickle.loads(pickle.dumps(state))
    assert again == state
    assert again.status is ModelStatus.LOADED
    request = ActiveRequest("r1", "llama_cpp/x", 1.0)
    assert pickle.loads(pickle.dumps(request)) == request


def test_module_patch_of_model_status_still_applies():
    class _Fake:
        LOADED = "fake"

    with patch("ocabra.core.model_manager.ModelStatus", _Fake):
        assert mm_module.ModelStatus is _Fake
    assert mm_module.ModelStatus is model_state.ModelStatus


def test_collaborators_live_in_the_shared_wiring():
    pool, gpus = WorkerPool(), MagicMock()
    mm = ModelManager(pool, gpu_manager=gpus)
    assert mm._wiring.worker_pool is pool and mm._worker_pool is pool
    assert mm._gpu_manager is gpus and mm.gpu_manager is gpus
    for name in _WIRED:
        assert f"_{name}" not in vars(mm), name

    scheduler = MagicMock()
    mm._gpu_scheduler = scheduler  # reasignación en caliente, como los tests
    assert mm._wiring.gpu_scheduler is scheduler
    mm.set_duration_estimator("estimator")
    assert mm._wiring.duration_estimator == "estimator"


def test_patching_a_collaborator_restores_it(monkeypatch):
    mm = ModelManager(WorkerPool())
    with patch.object(mm, "_service_manager", "temp"):
        assert mm._wiring.service_manager == "temp"
    assert mm._service_manager is None
    monkeypatch.setattr(mm, "_batch_priority", "temp")
    assert mm._wiring.batch_priority == "temp"
    monkeypatch.undo()
    assert mm._batch_priority is None


def test_deleting_a_collaborator_behaves_like_an_instance_attribute():
    mm = ModelManager(WorkerPool())
    del mm._session_registry
    assert not hasattr(mm, "_session_registry")
    assert getattr(mm, "_session_registry", "default") == "default"
    with pytest.raises(AttributeError):
        del mm._session_registry
    mm._session_registry = "again"
    assert mm._session_registry == "again"


def test_setattr_guard_rejects_moved_methods(monkeypatch):
    mm = ModelManager(WorkerPool())
    monkeypatch.setitem(ModelManager._MOVED, "_evict_one", "vram")
    with pytest.raises(AttributeError, match=r"mm\.vram"):
        mm._evict_one = AsyncMock()
    # Las propiedades con setter y el estado ordinario no se ven afectados.
    mm._gpu_manager = "gpus"
    assert mm._wiring.gpu_manager == "gpus"
    mm._states = {}
    assert mm._states == {}


def test_moved_is_empty_until_a_piece_moves():
    assert ModelManager._MOVED == {}


@pytest.mark.asyncio
async def test_hooks_resolve_their_target_when_called():
    mm = ModelManager(WorkerPool())
    mm.unload = AsyncMock()
    await mm._hooks.unload("m", reason="x")
    mm.unload.assert_awaited_once_with("m", reason="x")
    with patch(
        "ocabra.core.model_manager.publish_system_alert", AsyncMock(return_value=1)
    ) as alert:
        assert await mm._hooks.alert("title") == 1
    alert.assert_awaited_once_with("title")
