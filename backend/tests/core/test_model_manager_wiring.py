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


def test_every_moved_name_points_at_where_it_lives_now():
    mm = ModelManager(WorkerPool())
    assert ModelManager._MOVED
    for name, target in ModelManager._MOVED.items():
        assert not hasattr(ModelManager, name), name
        piece, attr = target.split(".")
        assert callable(getattr(getattr(mm, piece), attr)), target
        with pytest.raises(AttributeError, match=rf"mm\.{piece}\.{attr}"):
            setattr(mm, name, AsyncMock())


def test_catalog_state_is_aliased_on_the_facade():
    mm = ModelManager(WorkerPool())
    for name in ("_states", "_persisted_model_ids", "_default_backends", "_event_listeners"):
        assert getattr(mm, name) is getattr(mm.catalog, name), name
        assert name not in vars(mm), name
    states = {}
    mm._states = states  # reasignación, como hacen seis tests
    assert mm.catalog._states is states
    # El catálogo comparte los colaboradores y los locks por modelo.
    assert mm.catalog._wiring is mm._wiring
    assert mm.catalog._load_locks is mm._load_locks


@pytest.mark.asyncio
async def test_catalog_reaches_the_facade_through_late_hooks():
    """Un test que sustituye ``mm.unload`` o ``mm._persist_state`` sigue
    interceptando la llamada aunque la haga el catálogo."""
    mm = ModelManager(WorkerPool())
    state = ModelState(model_id="mock/m", display_name="m", backend_type="mock")
    mm._states[state.model_id] = state
    mm._persist_state = AsyncMock()
    await mm.touch_last_request_at(state.model_id)
    mm._persist_state.assert_awaited_once_with(state.model_id)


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


def test_request_state_is_aliased_on_the_facade():
    mm = ModelManager(WorkerPool())
    names = (
        "_in_flight",
        "_in_flight_lock",
        "_active_requests",
        "_eviction_claims",
        "_claim_waiters",
        "_went_idle_at",
        "_fresh_until",
        "_served_since_load",
        "_background_only",
        "_maintenance_models",
        "_timeout_counts",
        "_busy_watchdog_task",
    )
    for name in names:
        assert getattr(mm, name) is getattr(mm.requests, name), name
        assert name not in vars(mm), name
    # El tracker lee los estados del catálogo en cada uso, no una copia.
    assert mm.requests._catalog is mm.catalog
    mm._states = {}
    assert mm.requests._catalog._states is mm._states
