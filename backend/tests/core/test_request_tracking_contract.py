"""Contrato del camino de cada petición (deuda-codigo#2, antes del paso 2).

Una sola secuencia que fija todo el estado de peticiones en cada paso:
admisión con tope (``try_begin_request``) → reclamo para expulsar
(``claim_for_eviction``, que se niega con peticiones en vuelo y con la gracia
de recién cargado) → ``rebind_request`` al worker derivado → ``end_request``.
Hasta ahora estaba repartido entre test_admission_layer, test_fresh_load_grace,
test_eviction_followup_grace y test_eviction_race; aquí es la red del traslado
de ese estado a ``RequestTracker``.
"""

import time

import pytest

from ocabra.config import settings
from ocabra.core.model_manager import ModelManager, ModelState, ModelStatus
from ocabra.core.worker_pool import WorkerPool

M = "llama_cpp/chat"
W = "llama_cpp/chat::abc123"


class _Estimator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def mark_start(self, key: str) -> None:
        self.calls.append(("start", key))

    def mark_end(self, key: str) -> None:
        self.calls.append(("end", key))


def _snapshot(mm: ModelManager) -> dict:
    """Todo el estado de peticiones que ve el resto de oCabra."""
    return {
        "in_flight": dict(mm._in_flight),
        "active": {rid: r.model_id for rid, r in mm._active_requests.items()},
        "claims": set(mm._eviction_claims),
        "claim_waiters": dict(mm._claim_waiters),
        "fresh": set(mm._fresh_until),
        "served": dict(mm._served_since_load),
        "background_only": set(mm._background_only),
        "idle": set(mm._went_idle_at),
    }


@pytest.fixture
def mm(monkeypatch):
    monkeypatch.setattr(settings, "max_queued_per_slot", 2)
    manager = ModelManager(WorkerPool())
    for model_id in (M, W):
        manager._states[model_id] = ModelState(
            model_id=model_id,
            display_name=model_id,
            backend_type="llama_cpp",
            status=ModelStatus.LOADED,
        )
    manager.set_duration_estimator(_Estimator())
    return manager


def test_request_path_contract(mm):
    estimator = mm._duration_estimator
    # Recién cargado como lo deja _commit_loaded_state: gracia abierta y
    # contador de servidas a cero. Lo trajo una carga de fondo.
    mm._fresh_until[M] = time.monotonic() + 60
    mm._served_since_load[M] = 0
    mm._served_since_load[W] = 0
    mm._fresh_until[W] = time.monotonic() + 60
    mm._background_only.add(M)
    base = _snapshot(mm)

    # 1. Sin peticiones pero recién cargado: no se puede reclamar.
    assert mm.claim_for_eviction(M) is False
    assert _snapshot(mm) == base

    # 2. Una de fondo: entra, cierra la gracia, cuenta como servida y el
    #    modelo sigue siendo «solo de fondo». El estimador arranca.
    r1 = mm.try_begin_request(M, max_inflight=10, request_class="background", username="ana")
    assert r1 is not None
    assert _snapshot(mm) == {
        **base,
        "in_flight": {M: 1},
        "active": {r1: M},
        "fresh": {W},
        "served": {M: 1, W: 0},
    }
    active = mm._active_requests[r1]
    assert (active.request_class, active.username, active.task) == ("background", "ana", None)
    assert estimator.calls == [("start", M)]

    # 3. Una interactiva: saca al modelo de «solo de fondo»; el estimador no
    #    vuelve a arrancar (ya había una en vuelo).
    r2 = mm.try_begin_request(M, max_inflight=10)
    assert r2 is not None
    assert _snapshot(mm) == {
        **base,
        "in_flight": {M: 2},
        "active": {r1: M, r2: M},
        "fresh": {W},
        "served": {M: 2, W: 0},
        "background_only": set(),
    }
    assert estimator.calls == [("start", M)]

    # 4. Tope: 1 slot (sin _runtime) × max_queued_per_slot 2 = 2. La tercera
    #    se rechaza sin tocar nada.
    assert mm.effective_inflight_cap(M, 10) == 2
    before = _snapshot(mm)
    assert mm.try_begin_request(M, max_inflight=10) is None
    assert _snapshot(mm) == before
    # Un endpoint de encoder no escala por slots.
    assert mm.effective_inflight_cap(M, 10, request_kind="embedding") == 10

    # 5. Con peticiones en vuelo tampoco se puede reclamar.
    assert mm.claim_for_eviction(M) is False
    assert mm.is_busy(M) and mm.inflight_count(M) == 2

    # 6. rebind al worker derivado: el contador se mueve, la gracia del
    #    derivado se cierra y cuenta como servida allí.
    mm.rebind_request(r2, M, W)
    assert _snapshot(mm) == {
        **base,
        "in_flight": {M: 1, W: 1},
        "active": {r1: M, r2: W},
        "fresh": set(),
        "served": {M: 2, W: 1},
        "background_only": set(),
    }
    # Un rebind con el modelo de origen equivocado no hace nada.
    mm.rebind_request(r2, M, W)
    assert mm._in_flight == {M: 1, W: 1}

    # 7. Fin en el derivado: queda inactivo y el estimador lo cierra; un
    #    segundo fin de la misma petición no quita el hueco de otra.
    mm.end_request(W, r2)
    assert mm._in_flight == {M: 1}
    assert set(mm._went_idle_at) == {W}
    assert mm._states[W].last_request_at is not None
    assert estimator.calls == [("start", M), ("end", W)]
    mm.end_request(W, r2)
    assert mm._in_flight == {M: 1}

    # 8. Fin de la última: inactivo, y ahora sí se puede reclamar.
    mm.end_request(M, r1)
    assert _snapshot(mm) == {
        **base,
        "in_flight": {},
        "active": {},
        "fresh": set(),
        "served": {M: 2, W: 1},
        "background_only": set(),
        "idle": {M, W},
    }
    assert estimator.calls == [("start", M), ("end", W), ("end", M)]
    assert mm.claim_for_eviction(M) is True
    assert mm.is_eviction_claimed(M)
    assert mm._eviction_claims == {M}

    # 9. El reclamo no bloquea la admisión (eso lo hace ensure_loaded): la
    #    petición entra y espera al unload, y no cuenta como «en el worker».
    r3 = mm.try_begin_request(M, max_inflight=10)
    assert r3 is not None
    mm.begin_claim_wait(M)
    assert mm._claim_waiters == {M: 1}
    assert mm.inflight_count(M) == 1
    assert mm.requests._on_worker_count(M) == 0
    mm.end_claim_wait(M)
    assert mm._claim_waiters == {}
    assert mm.requests._on_worker_count(M) == 1
    mm.end_request(M, r3)

    # 10. Soltar el reclamo deja todo como al final del paso 8.
    mm.release_eviction_claim(M)
    assert not mm.is_eviction_claimed(M)
    assert _snapshot(mm)["claims"] == set()
    assert mm._in_flight == {} and mm._active_requests == {}


def test_fresh_grace_expires_on_read(mm):
    """La gracia de recién cargado caduca sola y se borra al leerla."""
    mm._fresh_until[M] = time.monotonic() - 1
    assert mm.is_fresh(M) is False
    assert M not in mm._fresh_until
    assert mm.claim_for_eviction(M) is True


def test_legacy_end_without_request_id_only_decrements(mm):
    r1 = mm.try_begin_request(M, max_inflight=0)
    r2 = mm.try_begin_request(M, max_inflight=0)
    mm.end_request(M)
    assert mm._in_flight == {M: 1}
    assert set(mm._active_requests) == {r1, r2}
    assert M not in mm._went_idle_at
