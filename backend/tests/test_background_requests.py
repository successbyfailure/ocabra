"""Clase de petición «de fondo» (core/background_requests.py) por la pila real.

Una petición con clave ``background``: cede ante el tráfico interactivo (en la
admisión de todos los endpoints y como lote en la reja de reparto justo), no
ocupa más que los slots del worker, no expulsa al cargar y, cuando tiene que
esperar, responde 503 ``background_waiting`` con ``Retry-After``. Las
interactivas y los lotes se comportan como antes.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from ocabra.core import background_requests as br
from tests._request_stack import install_request_stack as _install
from tests.test_vram_eviction import _add_loaded_model, _make_mm


class _Session:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _profile(pid: str, base: str) -> SimpleNamespace:
    return SimpleNamespace(
        profile_id=pid,
        base_model_id=base,
        load_overrides=None,
        enabled=True,
        is_default=True,
        profile_kind="execution",
        request_defaults={},
        assets=None,
    )


def _app(*profiles: SimpleNamespace) -> FastAPI:
    by_id = {p.profile_id: p for p in profiles or (_profile("chat-public", "llama/chat"),)}

    async def get(pid):
        return by_id.get(pid)

    async def list_by_model(_mid):
        return []

    async def resolve_alias(_pid):
        return None

    app = FastAPI()
    app.state.model_manager = _make_mm()
    app.state.profile_registry = SimpleNamespace(
        get=get, list_by_model=list_by_model, resolve_alias=resolve_alias
    )
    return app


def _ctx(request_class: str = "background") -> SimpleNamespace:
    return SimpleNamespace(
        user_id="owner",
        username="owner",
        api_key_name="Entrenamiento (temporal)",
        is_anonymous=False,
        request_class=request_class,
    )


def _post(app: FastAPI, path: str, body: dict, request_class: str | None = "background"):
    headers = {"Authorization": "Bearer sk-x"} if request_class else {}
    with (
        patch(
            "ocabra.api._deps_auth._resolve_api_key",
            new=AsyncMock(return_value=_ctx(request_class or "interactive")),
        ),
        patch("ocabra.database.AsyncSessionLocal", new=lambda: _Session()),
    ):
        return TestClient(app).post(path, json=body, headers=headers)


def _chat(model: str = "chat-public") -> dict:
    return {"model": model, "messages": [{"role": "user", "content": "hola"}]}


@pytest.fixture
def record_stat():
    with patch("ocabra.stats.collector._record_stat", new=AsyncMock()) as mock:
        yield mock


# ── admisión ─────────────────────────────────────────────────────────────


def test_de_fondo_entra_marcada_y_sin_tocar_las_estadisticas_de_lotes(record_stat):
    from ocabra.core.inference.admission import (
        is_background_request,
        is_batch_origin_request,
        yields_to_interactive,
    )

    app = _app()
    _add_loaded_model(app.state.model_manager, "llama/chat", gpu_indices=[0])
    seen: dict = {}

    @app.post("/v1/chat/completions")
    async def _endpoint(request: Request):
        (active,) = app.state.model_manager.active_requests_snapshot()
        seen.update(
            ctx=br.current_request_class.get(),
            background=is_background_request(request),
            yields=yields_to_interactive(request),
            batch=is_batch_origin_request(request),
            active=active.request_class,
        )
        return JSONResponse({})

    _install(app)
    assert _post(app, "/v1/chat/completions", _chat()).status_code == 200
    assert seen == {
        "ctx": "background",
        "background": True,
        "yields": True,
        "batch": False,  # las estadísticas no la cuentan como lote
        "active": "background",
    }
    assert br.current_request_class.get() == "interactive"  # deshecho al acabar


def test_interactiva_no_cambia(record_stat):
    from ocabra.core.inference.admission import yields_to_interactive

    app = _app()
    mm = app.state.model_manager
    _add_loaded_model(mm, "llama/chat", gpu_indices=[0])
    mm.try_begin_request("llama/chat", 0)  # otra interactiva en curso
    seen: dict = {}

    @app.post("/v1/chat/completions")
    async def _endpoint(request: Request):
        seen["yields"] = yields_to_interactive(request)
        seen["ctx"] = br.current_request_class.get()
        seen["classes"] = sorted(a.request_class for a in mm.active_requests_snapshot())
        return JSONResponse({})

    _install(app)
    assert _post(app, "/v1/chat/completions", _chat(), "interactive").status_code == 200
    assert seen == {"yields": False, "ctx": "interactive", "classes": ["interactive"] * 2}


@pytest.fixture
def no_queue(monkeypatch):
    """Sin espera en cola: la de fondo que compite responde 503 al momento."""
    from ocabra.config import settings

    monkeypatch.setattr(settings, "background_queue_max_wait_s", 0.0)


def test_de_fondo_espera_si_hay_trafico_interactivo_en_su_modelo(record_stat, no_queue):
    app = _app()
    mm = app.state.model_manager
    _add_loaded_model(mm, "llama/chat", gpu_indices=[0])
    mm.try_begin_request("llama/chat", 0)

    @app.post("/v1/chat/completions")
    async def _unreachable():
        raise AssertionError("debe esperar fuera")

    _install(app)
    response = _post(app, "/v1/chat/completions", _chat())
    assert response.status_code == 503
    assert response.headers["retry-after"] == str(br.RETRY_AFTER_COMPETING_S)
    error = response.json()["error"]
    assert error["code"] == "background_waiting" and error["type"] == "server_error"
    assert "llama/chat" in error["message"]
    assert mm.inflight_count("llama/chat") == 1  # nada añadido ni filtrado
    kwargs = record_stat.await_args.kwargs
    assert (kwargs["status_code"], kwargs["error_message"]) == (503, "background_waiting")
    assert br.current_request_class.get() == "interactive"


def test_audio_de_fondo_tambien_cede(record_stat, no_queue):
    """``/v1/audio/*`` no pasa por la reja: la admisión hace que ceda igual."""
    app = _app(_profile("tts-1", "tts/voz"))
    mm = app.state.model_manager
    _add_loaded_model(mm, "tts/voz", gpu_indices=[0])
    _add_loaded_model(mm, "llama/otro", gpu_indices=[0])
    mm.try_begin_request("llama/otro", 0)  # interactiva en la misma GPU

    @app.post("/v1/audio/speech")
    async def _unreachable():
        raise AssertionError("debe esperar fuera")

    _install(app)
    response = _post(app, "/v1/audio/speech", {"model": "tts-1", "input": "hola"})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "background_waiting"


def test_trafico_en_otra_gpu_o_de_lotes_no_la_frena(record_stat):
    app = _app(_profile("tts-1", "tts/voz"))
    mm = app.state.model_manager
    _add_loaded_model(mm, "tts/voz", gpu_indices=[0])
    _add_loaded_model(mm, "llama/otro", gpu_indices=[1])
    mm.try_begin_request("llama/otro", 0)  # interactiva, otra GPU
    mm.try_begin_request("tts/voz", 0, request_class="batch")  # un lote en el suyo

    @app.post("/v1/audio/speech")
    async def _endpoint():
        return JSONResponse({})

    _install(app)
    assert _post(app, "/v1/audio/speech", {"model": "tts-1", "input": "x"}).status_code == 200


def test_de_fondo_no_ocupa_mas_que_los_slots_del_worker(record_stat, monkeypatch):
    monkeypatch.setattr(br, "SLOT_WAIT_S", 0.0)
    app = _app()
    mm = app.state.model_manager
    _add_loaded_model(mm, "llama/chat", gpu_indices=[0])
    mm.try_begin_request("llama/chat", 0, request_class="background")

    @app.post("/v1/chat/completions")
    async def _unreachable():
        raise AssertionError("el slot ya lo ocupa otra de fondo")

    _install(app)
    response = _post(app, "/v1/chat/completions", _chat())
    assert response.status_code == 503
    assert response.headers["retry-after"] == str(br.RETRY_AFTER_BUSY_S)
    assert response.json()["error"]["code"] == "background_waiting"


def test_los_lotes_se_marcan_como_lote(record_stat):
    from ocabra.api._deps_auth import INTERNAL_TOKEN, INTERNAL_TOKEN_HEADER

    app = _app()
    mm = app.state.model_manager
    seen: dict = {}

    @app.post("/v1/chat/completions")
    async def _endpoint():
        (active,) = mm.active_requests_snapshot()
        seen["class"] = active.request_class
        return JSONResponse({})

    _install(app)
    TestClient(app).post(
        "/v1/chat/completions",
        json=_chat(),
        headers={INTERNAL_TOKEN_HEADER: INTERNAL_TOKEN, "X-Internal-Request-Origin": "batch"},
    )
    assert seen == {"class": "batch"}


# ── reja de reparto justo ────────────────────────────────────────────────


def test_la_reja_recibe_is_batch_para_las_de_fondo():
    from ocabra.core.inference.pipeline import RequestDescriptor, resolve_admission_kwargs

    descriptor = RequestDescriptor(
        request_kind="chat", capability="chat", dispatch_path="/v1/chat/completions",
        applies_fair_share=True,
    )  # fmt: skip
    state = SimpleNamespace(backend_type="mock", extra_config={}, live_context=None)
    user = SimpleNamespace(user_id="u", username="u")

    def request(**state_fields):
        return SimpleNamespace(state=SimpleNamespace(**state_fields), headers={})

    with patch("ocabra.core.inference.admission.fairness_slots", return_value=2):
        background = resolve_admission_kwargs(
            descriptor, request(request_class="background"), state, user
        )
        interactive = resolve_admission_kwargs(descriptor, request(), state, user)
    assert background["is_batch"] is True
    assert interactive["is_batch"] is False


async def test_en_la_reja_la_de_fondo_cede_el_slot_a_la_interactiva():
    from ocabra.core.fair_slot_gate import FairSlotGate

    gate = FairSlotGate(slots=1)
    await gate.acquire("ocupante")
    order: list[str] = []

    async def take(user: str, is_batch: bool) -> None:
        await gate.acquire(user, is_batch=is_batch)
        order.append(user)
        await gate.release(is_batch=is_batch)

    background = asyncio.create_task(take("fondo", True))
    await asyncio.sleep(0.01)  # la de fondo llega antes
    interactive = asyncio.create_task(take("usuario", False))
    await asyncio.sleep(0.01)
    await gate.release()
    await asyncio.gather(background, interactive)
    assert order == ["usuario", "fondo"]


# ── competencia y elección de GPU ────────────────────────────────────────


class _Gpus:
    def __init__(self, free: dict[int, int], service_locked: set[int] = frozenset()):
        self.free = free
        self.locked = set(service_locked)

    async def get_all_states(self):
        return [SimpleNamespace(index=i) for i in self.free]

    async def get_free_vram(self, index: int) -> int:
        return self.free[index]

    def has_service_lock(self, index: int) -> bool:
        return index in self.locked


async def test_eleccion_de_gpu_mas_libre_sin_lock_de_servicio():
    from ocabra.core.scheduler import GPUScheduler

    scheduler = GPUScheduler(_Gpus({0: 6_000, 1: 20_000, 2: 9_000}, service_locked={1}))
    assert await scheduler.pick_background_gpu() == 2
    assert await scheduler.pick_background_gpu(8_000) == 2
    assert await scheduler.pick_background_gpu(10_000) is None
    assert await scheduler.pick_background_gpu(allowed_gpus=[0]) == 0
    # Empate: la de menor índice.
    assert await GPUScheduler(_Gpus({0: 5_000, 1: 5_000})).pick_background_gpu() == 0


async def test_competencia_de_un_modelo_sin_cargar_mira_la_gpu_donde_iria():
    mm = _make_mm()
    _add_loaded_model(mm, "llama/en-0", gpu_indices=[0])
    _add_loaded_model(mm, "llama/en-1", gpu_indices=[1])
    from ocabra.core.model_manager import ModelState

    mm._states["tts/frio"] = ModelState(model_id="tts/frio", display_name="t", backend_type="mock")
    scheduler = SimpleNamespace(pick_background_gpu=AsyncMock(return_value=1))
    mm.try_begin_request("llama/en-0", 0)
    assert await br.interactive_competitor(mm, "tts/frio", scheduler) is None
    mm.try_begin_request("llama/en-1", 0)
    assert await br.interactive_competitor(mm, "tts/frio", scheduler) is not None


async def test_modelo_en_cpu_solo_compite_con_su_propio_trafico():
    mm = _make_mm()
    _add_loaded_model(mm, "llama/gpu", gpu_indices=[0])
    cpu = _add_loaded_model(mm, "piper/voz")
    cpu.current_gpu = []
    mm.try_begin_request("llama/gpu", 0)
    assert await br.interactive_competitor(mm, "piper/voz") is None
    mm.try_begin_request("piper/voz", 0)
    assert await br.interactive_competitor(mm, "piper/voz") is not None


# ── carga ────────────────────────────────────────────────────────────────


def _loading_mm(status, load_side_effect):
    from ocabra.core.model_manager import ModelStatus

    state = SimpleNamespace(
        model_id="tts/voz", status=status, error_message=None, preferred_gpu=None,
        last_request_at=None,
    )  # fmt: skip
    mm = SimpleNamespace(
        get_state=AsyncMock(return_value=state),
        load=AsyncMock(side_effect=load_side_effect),
        gpu_manager=None,
        touch_last_request_at=AsyncMock(),
        is_eviction_claimed=lambda _m: False,
    )
    return mm, state, ModelStatus


async def test_carga_de_fondo_sin_vram_libre_es_503_background_waiting():
    from ocabra.core.inference.loading import _do_ensure_loaded_inner
    from ocabra.core.model_manager import ModelStatus
    from ocabra.core.scheduler import InsufficientVRAMError

    mm, _, _ = _loading_mm(ModelStatus.CONFIGURED, InsufficientVRAMError("no cabe"))
    token = br.current_request_class.set(br.BACKGROUND)
    try:
        with pytest.raises(HTTPException) as err:
            await _do_ensure_loaded_inner(mm, "tts/voz")
    finally:
        br.current_request_class.reset(token)
    assert err.value.status_code == 503
    assert err.value.headers == {"Retry-After": str(br.RETRY_AFTER_NO_VRAM_S)}
    assert err.value.detail["error"]["code"] == "background_waiting"


async def test_carga_interactiva_sin_vram_sigue_siendo_409():
    from ocabra.core.inference.loading import _do_ensure_loaded_inner
    from ocabra.core.model_manager import ModelStatus
    from ocabra.core.scheduler import InsufficientVRAMError

    mm, _, _ = _loading_mm(ModelStatus.CONFIGURED, InsufficientVRAMError("no cabe"))
    with pytest.raises(HTTPException) as err:
        await _do_ensure_loaded_inner(mm, "tts/voz")
    assert err.value.status_code == 409
    assert err.value.detail["error"]["code"] == "insufficient_vram"


async def test_interactiva_que_esperaba_una_carga_de_fondo_fallida_carga_ella(monkeypatch):
    from ocabra.core.inference import loading
    from ocabra.core.model_manager import ModelStatus

    monkeypatch.setattr(loading.asyncio, "sleep", AsyncMock())
    state = SimpleNamespace(
        model_id="tts/voz", status=ModelStatus.LOADING, error_message=None,
        preferred_gpu=None, last_request_at=None,
    )  # fmt: skip
    polls = {"n": 0}

    async def get_state(_model_id):
        polls["n"] += 1
        if polls["n"] == 3:  # la de fondo se rinde: vuelve a CONFIGURED
            state.status = ModelStatus.CONFIGURED
        return state

    async def load(_model_id):
        state.status = ModelStatus.LOADED

    mm = SimpleNamespace(
        get_state=get_state,
        load=AsyncMock(side_effect=load),
        touch_last_request_at=AsyncMock(),
        is_eviction_claimed=lambda _m: False,
        background_load_gave_up=lambda _m: True,
    )
    result = await loading._do_ensure_loaded_inner(mm, "tts/voz")
    assert result.status == ModelStatus.LOADED
    mm.load.assert_awaited_once_with("tts/voz")


# ── claves ───────────────────────────────────────────────────────────────


def test_los_esquemas_de_claves_aceptan_solo_las_dos_clases():
    from pydantic import ValidationError

    from ocabra.api.internal.auth import CreateApiKeyRequest, UpdateApiKeyRequest
    from ocabra.api.internal.users import CreateUserApiKeyRequest

    assert CreateApiKeyRequest(name="k").request_class == "interactive"
    assert CreateApiKeyRequest(name="k", request_class="background").request_class == "background"
    assert CreateUserApiKeyRequest(name="k").request_class == "interactive"
    for bad in (
        lambda: CreateApiKeyRequest(name="k", request_class="urgent"),
        lambda: UpdateApiKeyRequest(request_class="batch"),
        lambda: CreateUserApiKeyRequest(name="k", request_class=""),
    ):
        with pytest.raises(ValidationError):
            bad()


def test_migracion_0066():
    from pathlib import Path

    source = (
        Path(__file__).resolve().parent.parent / "alembic/versions/0066_api_key_request_class.py"
    ).read_text()
    assert 'down_revision = "0065"' in source
    assert "request_class IN ('interactive', 'background')" in source
    assert 'drop_column("api_keys", "request_class")' in source


def test_begin_request_keeps_the_background_class_of_the_key():
    """Las peticiones que no admite el middleware (audio multipart, imágenes…)
    se registran con la clase de su clave: antes una de fondo contaba como
    interactiva y frenaba a las demás de fondo (07/12)."""
    from types import SimpleNamespace

    from ocabra.core.request_tracker import RequestTracker

    # begin_request llama a try_begin_request dentro de RequestTracker.
    mm = RequestTracker.__new__(RequestTracker)
    seen = {}

    def fake_try(model_id, max_inflight, **kwargs):
        seen.update(kwargs)
        return "r1"

    mm.try_begin_request = fake_try
    bg = SimpleNamespace(
        user_id="u", username="x", api_key_name="k", request_class="background", is_anonymous=False
    )
    mm.begin_request("whisper/x", user=bg)
    assert seen["request_class"] == "background"
    mm.begin_request(
        "whisper/x",
        user=SimpleNamespace(
            user_id="u",
            username="x",
            api_key_name=None,
            request_class="interactive",
            is_anonymous=False,
        ),
    )
    assert seen["request_class"] == "interactive"
    mm.begin_request("whisper/x", user=None)
    assert seen["request_class"] == "interactive"


# ── Desalojo de los modelos que solo usa el tráfico de fondo ─────────────────


def _room_mm(fits_after: int):
    """ModelManager cuyo planificador da hueco tras ``fits_after`` descargas."""
    from ocabra.core.model_manager import ModelState, ModelStatus

    mm = _make_mm()
    unloaded: list[str] = []

    async def fake_unload(model_id, reason="manual"):
        unloaded.append(model_id)
        mm._states[model_id].status = ModelStatus.UNLOADED

    async def picker(vram, allowed):
        return 0 if len(unloaded) >= fits_after else None

    mm.unload = fake_unload
    mm._gpu_scheduler = SimpleNamespace(pick_background_gpu=picker)
    target = ModelState(model_id="mock/qwen-tts", display_name="q", backend_type="mock")
    mm._states[target.model_id] = target
    return mm, target, unloaded


@pytest.mark.asyncio
async def test_la_carga_de_fondo_quita_el_motor_que_solo_usaba_ella():
    from datetime import UTC, datetime, timedelta

    mm, target, unloaded = _room_mm(fits_after=1)
    old = datetime.now(UTC) - timedelta(minutes=2)
    _add_loaded_model(mm, "mock/chatterbox", last_request_at=old)
    _add_loaded_model(mm, "mock/otro-de-fondo", last_request_at=datetime.now(UTC))
    _add_loaded_model(mm, "mock/whisper", last_request_at=old - timedelta(hours=1))
    mm._background_only.update({"mock/chatterbox", "mock/otro-de-fondo"})
    assert await mm._make_room_for_background(target) == ["mock/chatterbox"]
    # whisper no lo cargó una petición de fondo: ni se mira
    assert unloaded == ["mock/chatterbox"]


@pytest.mark.asyncio
async def test_nunca_quita_uno_que_ha_tocado_un_usuario_o_que_esta_en_uso():
    from datetime import UTC, datetime

    mm, target, unloaded = _room_mm(fits_after=99)
    _add_loaded_model(mm, "mock/chatterbox", last_request_at=datetime.now(UTC))
    _add_loaded_model(mm, "mock/ocupado", in_flight=1)
    mm._background_only.update({"mock/chatterbox", "mock/ocupado"})
    # Una petición interactiva sobre chatterbox lo saca del conjunto para siempre
    request_id = mm.try_begin_request("mock/chatterbox", 0, request_class="interactive")
    mm.end_request("mock/chatterbox", request_id)
    assert await mm._make_room_for_background(target) == []
    assert unloaded == []


@pytest.mark.asyncio
async def test_una_peticion_de_fondo_no_lo_saca_del_conjunto():
    mm, _target, _unloaded = _room_mm(fits_after=0)
    _add_loaded_model(mm, "mock/chatterbox")
    mm._background_only.add("mock/chatterbox")
    request_id = mm.try_begin_request("mock/chatterbox", 0, request_class="background")
    mm.end_request("mock/chatterbox", request_id)
    assert "mock/chatterbox" in mm._background_only


@pytest.mark.asyncio
async def test_descarga_un_warm_ocioso_pero_no_uno_reciente_ni_un_pin():
    """07/12: un embedding «warm» usado una vez a las 21:47 tuvo parado más de
    una hora un trabajo de palabras de activación."""
    from datetime import UTC, datetime, timedelta

    mm, target, unloaded = _room_mm(fits_after=99)
    now = datetime.now(UTC)
    _add_loaded_model(
        mm, "mock/embedding", load_policy="warm", last_request_at=now - timedelta(hours=1)
    )
    _add_loaded_model(
        mm, "mock/reciente", load_policy="warm", last_request_at=now - timedelta(minutes=5)
    )
    _add_loaded_model(mm, "mock/fijo", load_policy="pin", last_request_at=now - timedelta(days=1))
    _add_loaded_model(
        mm,
        "mock/en-uso",
        load_policy="on_demand",
        last_request_at=now - timedelta(hours=2),
        in_flight=1,
    )
    assert await mm._make_room_for_background(target) == ["mock/embedding"]


@pytest.mark.asyncio
async def test_primero_los_suyos_y_para_en_cuanto_cabe():
    from datetime import UTC, datetime, timedelta

    mm, target, unloaded = _room_mm(fits_after=1)
    now = datetime.now(UTC)
    _add_loaded_model(
        mm, "mock/embedding", load_policy="warm", last_request_at=now - timedelta(days=1)
    )
    _add_loaded_model(mm, "mock/chatterbox", last_request_at=now)
    mm._background_only.add("mock/chatterbox")
    assert await mm._make_room_for_background(target) == ["mock/chatterbox"]


# ── espera en cola y sin más tráfico (2026-12-14) ─────────────────────────


class _Estimator:
    def __init__(self, expected_s: float) -> None:
        self.expected_s = expected_s

    async def estimate(self, _model_id, **_kw):
        return SimpleNamespace(expected_s=self.expected_s)


async def test_espera_en_cola_si_le_va_a_tocar_pronto(monkeypatch):
    """Tráfico interactivo que acabará pronto: espera y entra cuando acaba."""
    monkeypatch.setattr(br, "COMPETING_POLL_S", 0.01)
    mm = _make_mm()
    _add_loaded_model(mm, "llama/chat", gpu_indices=[0])
    mm._duration_estimator = _Estimator(2.0)
    rid = mm.try_begin_request("llama/chat", 0)

    async def finish():
        await asyncio.sleep(0.05)
        mm.end_request("llama/chat", rid)

    task = asyncio.create_task(finish())
    result = await br.admission_wait(mm, "llama/chat", slots=1, queue_wait_s=60)
    await task
    assert result is None


async def test_si_no_le_va_a_tocar_a_tiempo_503_con_lo_que_falta():
    mm = _make_mm()
    _add_loaded_model(mm, "llama/chat", gpu_indices=[0])
    mm._duration_estimator = _Estimator(200.0)
    mm.try_begin_request("llama/chat", 0)
    response = await br.admission_wait(mm, "llama/chat", slots=1, queue_wait_s=60)
    assert response is not None and response.status_code == 503
    assert response.headers["retry-after"] == "200"


async def test_si_se_pasa_del_plazo_esperando_503(monkeypatch):
    """Prevista corta pero el tráfico no acaba: no espera más del plazo."""
    monkeypatch.setattr(br, "COMPETING_POLL_S", 0.01)
    mm = _make_mm()
    _add_loaded_model(mm, "llama/chat", gpu_indices=[0])
    mm._duration_estimator = _Estimator(0.0)
    mm.try_begin_request("llama/chat", 0)
    response = await br.admission_wait(mm, "llama/chat", slots=1, queue_wait_s=0.05)
    assert response is not None and response.status_code == 503


def test_trafico_interactivo_solo_cuenta_el_interactivo():
    mm = _make_mm()
    _add_loaded_model(mm, "llama/chat", gpu_indices=[0])
    assert br.interactive_traffic(mm) is False
    mm.try_begin_request("llama/chat", 0, request_class="background")
    mm.try_begin_request("llama/chat", 0, request_class="batch")
    assert br.interactive_traffic(mm) is False
    mm.try_begin_request("llama/chat", 0)
    assert br.interactive_traffic(mm) is True


async def test_carga_de_fondo_sin_mas_trafico_carga_como_interactiva(monkeypatch):
    """Sin tráfico interactivo, la carga de fondo no lleva las restricciones
    de fondo (puede hacer sitio como una interactiva)."""
    mm = _make_mm()
    seen = {}
    original = mm._load_model.__func__

    async def spy(self, model_id, force_gpu=None, allow_pressure_eviction=True):
        if br.is_background():
            return await original(self, model_id, force_gpu, allow_pressure_eviction)
        seen["class"] = br.current_request_class.get()
        return "cargado"

    monkeypatch.setattr(type(mm), "_load_model", spy)
    token = br.current_request_class.set(br.BACKGROUND)
    try:
        assert await mm._load_model("llama/chat") == "cargado"
        assert br.current_request_class.get() == br.BACKGROUND
    finally:
        br.current_request_class.reset(token)
    assert seen == {"class": br.INTERACTIVE}
