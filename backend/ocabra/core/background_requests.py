"""Clase de petición «de fondo» (``api_keys.request_class = 'background'``).

Una petición autenticada con una clave ``background`` (las temporales de los
trabajos de palabras de activación nacen así) es trabajo de fondo: vale más que
espere a que molestar al tráfico de los usuarios. Contrato en
``docs/tasks/wakeword-training-plan.md`` («Clase de petición de fondo»):

* **Cede el turno.** En la reja de reparto justo va como un lote (``is_batch``:
  nunca toma un slot libre si hay una petición interactiva esperando). Además,
  en la admisión (``AdmissionMiddleware``, todos los endpoints, también
  ``/v1/audio/*``, que no pasan por la reja) no empieza mientras haya tráfico
  interactivo en curso que compita por su modelo o por su GPU (misma regla que
  los benchmarks, ``core/traffic_competition.py``), y nunca ocupa más
  peticiones a la vez que slots tiene el worker: no se encola dentro del
  worker ni gasta el cupo de admisión que necesitan las interactivas.
* **No expulsa nada.** Su carga va con ``allow_pressure_eviction=False`` y los
  pasos que harían sitio (expulsar, encoger contextos, recargar sin visión,
  hacer hueco a whisper) se saltan mientras el ``ContextVar``
  :data:`current_request_class` vale ``background``. Si el modelo no está
  cargado, se carga en la GPU con más VRAM libre sin lock de servicio
  (``GPUScheduler.pick_background_gpu``), nunca haciendo hueco. Única
  excepción: puede descargar los modelos ociosos que solo ha usado el tráfico
  de fondo (los cargó una petición de fondo y nadie más los ha tocado), p. ej.
  el motor de voz anterior de un trabajo de palabras de activación
  (``ModelManager._make_room_for_background``), y los ``on_demand``/``warm``
  que lleven :data:`BACKGROUND_EVICT_IDLE_S` sin peticiones (un ``warm`` solo
  se va por presión: sin esto el trabajo podía esperar para siempre). Nunca
  los PIN ni uno con peticiones en curso.
* **Espera en la cola si le va a tocar pronto; si no, fuera.** Con tráfico
  interactivo compitiendo, se prevé cuándo acabará (``DurationEstimator``):
  si es antes de ``background_queue_max_wait_s`` espera en la admisión a que
  le toque; si no (o se pasa de ese plazo esperando), responde 503
  ``background_waiting`` con ``Retry-After`` ≈ lo que falta. El cliente
  reintenta (el entrenador de palabras de activación, sin límite de tiempo).
* **Sin más tráfico, como una interactiva.** Si no hay ninguna petición
  interactiva en curso cuando tiene que cargar su modelo, carga como lo haría
  una interactiva (puede hacer sitio con las reglas normales de expulsión):
  ceder el turno no puede significar quedarse sin servicio cuando no hay nadie
  a quien cedérselo (2026-12-14: Fulcrum no podía usar ``ravenx`` mientras
  ``gemma4:26b``, PIN y ocioso, ocupaba la 3090).

Las sesiones del panel son siempre interactivas; los lotes siguen siendo lotes.
"""

from __future__ import annotations

import asyncio
import time
from contextvars import ContextVar
from typing import Any

from fastapi import HTTPException
from fastapi.responses import JSONResponse

INTERACTIVE = "interactive"
BACKGROUND = "background"
BATCH = "batch"
#: Valores admitidos en ``api_keys.request_class``.
REQUEST_CLASSES = (INTERACTIVE, BACKGROUND)

WAITING_CODE = "background_waiting"

#: Segundos de ``Retry-After`` según el motivo de la espera.
RETRY_AFTER_COMPETING_S = 15
RETRY_AFTER_NO_VRAM_S = 30
RETRY_AFTER_BUSY_S = 10

#: Un modelo on_demand/warm sin peticiones desde hace tanto puede descargarlo
#: una carga de fondo que no cabe (se recarga en su siguiente petición).
BACKGROUND_EVICT_IDLE_S = 15 * 60

#: Cuánto espera en la admisión una petición de fondo a que se libere uno de
#: los slots que ocupan otras de fondo, antes de devolver 503.
SLOT_WAIT_S = 20.0
POLL_S = 0.25
#: Sondeo mientras espera a que acabe el tráfico interactivo que compite.
COMPETING_POLL_S = 0.5
#: Tope del ``Retry-After`` previsto (el cliente vuelve a preguntar igual).
RETRY_AFTER_MAX_S = 300
#: Lo que falta de una petición interactiva que ya ha pasado de lo previsto.
OVERDUE_REMAINING_S = 5.0

#: Clase de la petición en curso. La fija ``AdmissionMiddleware`` en la tarea de
#: la petición (como ``current_peer_rules``); el cargador de modelos la lee.
current_request_class: ContextVar[str] = ContextVar("ocabra_request_class", default=INTERACTIVE)


def is_background() -> bool:
    """Si la petición en curso (esta tarea) es de fondo."""
    return current_request_class.get() == BACKGROUND


def waiting_body(message: str) -> dict[str, Any]:
    """Cuerpo del 503 ``background_waiting`` (forma de error de OpenAI)."""
    return {"error": {"code": WAITING_CODE, "message": message, "type": "server_error"}}


def waiting_response(message: str, retry_after: int) -> JSONResponse:
    """503 ``background_waiting`` como respuesta (admisión)."""
    return JSONResponse(
        status_code=503,
        headers={"Retry-After": str(int(retry_after))},
        content=waiting_body(message),
    )


def waiting_error(message: str, retry_after: int = RETRY_AFTER_NO_VRAM_S) -> HTTPException:
    """503 ``background_waiting`` como excepción (dentro del endpoint)."""
    return HTTPException(
        status_code=503,
        detail=waiting_body(message),
        headers={"Retry-After": str(int(retry_after))},
    )


def _class_of(active: Any) -> str:
    return str(getattr(active, "request_class", None) or INTERACTIVE)


async def _own_gpus(model_manager: Any, model_id: str, gpu_scheduler: Any) -> set[int] | None:
    """GPUs que ocupa (o en las que se cargaría) ``model_id``.

    ``None`` = cargado en CPU: solo compite el tráfico de su propio modelo.
    """
    state = await model_manager.get_state(model_id)
    if state is not None and str(getattr(state.status, "value", state.status)) == "loaded":
        gpus = set(state.current_gpu or ())
        return gpus or None
    if gpu_scheduler is not None:
        try:
            gpu = await gpu_scheduler.pick_background_gpu(0)
        except Exception:  # noqa: BLE001 — sin predicción: compite con todo
            gpu = None
        if gpu is not None:
            return {int(gpu)}
    return set()


async def interactive_competitor(
    model_manager: Any, model_id: str, gpu_scheduler: Any = None
) -> Any | None:
    """La petición interactiva en curso que compite con ``model_id``, o ``None``.

    Interactiva = ni de fondo ni de un lote (``ActiveRequest.request_class``).
    Compite si va al mismo modelo, a uno que comparte GPU con él (o con la GPU
    donde se cargaría si no está cargado) o a uno sin cargar.
    """
    from ocabra.core.model_ids import strip_worker_suffix
    from ocabra.core.traffic_competition import competes_for_resources

    own_gpus = await _own_gpus(model_manager, model_id, gpu_scheduler)
    own_base = strip_worker_suffix(model_id)
    for active in model_manager.active_requests_snapshot():
        if _class_of(active) != INTERACTIVE:
            continue
        if own_gpus is None:  # en CPU
            if strip_worker_suffix(str(active.model_id)) == own_base:
                return active
            continue
        if await competes_for_resources(
            model_manager, {"modelId": active.model_id}, {model_id}, own_gpus
        ):
            return active
    return None


async def interactive_competitors(
    model_manager: Any, model_id: str, gpu_scheduler: Any = None
) -> list[Any]:
    """Todas las peticiones interactivas en curso que compiten con ``model_id``
    (misma regla que :func:`interactive_competitor`)."""
    from ocabra.core.model_ids import strip_worker_suffix
    from ocabra.core.traffic_competition import competes_for_resources

    own_gpus = await _own_gpus(model_manager, model_id, gpu_scheduler)
    own_base = strip_worker_suffix(model_id)
    found = []
    for active in model_manager.active_requests_snapshot():
        if _class_of(active) != INTERACTIVE:
            continue
        if own_gpus is None:
            if strip_worker_suffix(str(active.model_id)) == own_base:
                found.append(active)
            continue
        if await competes_for_resources(
            model_manager, {"modelId": active.model_id}, {model_id}, own_gpus
        ):
            found.append(active)
    return found


def interactive_traffic(model_manager: Any) -> bool:
    """Si hay alguna petición interactiva en curso (o esperando turno) en
    cualquier modelo. Sin ninguna, una de fondo se atiende como interactiva."""
    try:
        snapshot = model_manager.active_requests_snapshot()
    except Exception:  # noqa: BLE001 — sin datos: prudente, hay tráfico
        return True
    return any(_class_of(active) == INTERACTIVE for active in snapshot)


async def _remaining_s(model_manager: Any, active: Any) -> float:
    """Segundos que se prevé que le quedan a una petición en curso."""
    estimator = getattr(model_manager, "_duration_estimator", None)
    started = getattr(active, "started_at", None)
    elapsed = max(0.0, time.time() - float(started)) if started else 0.0
    if estimator is None:
        return max(OVERDUE_REMAINING_S, RETRY_AFTER_COMPETING_S - elapsed)
    try:
        estimate = await estimator.estimate(
            str(getattr(active, "profile_id", None) or active.model_id),
            input_tokens=getattr(active, "input_tokens_estimate", None),
            max_tokens=getattr(active, "max_output_tokens", None),
        )
        expected = float(estimate.expected_s)
    except Exception:  # noqa: BLE001 — sin previsión: la por defecto
        expected = float(RETRY_AFTER_COMPETING_S)
    return max(OVERDUE_REMAINING_S, expected - elapsed)


async def expected_wait_s(model_manager: Any, competitors: list[Any]) -> float:
    """Cuándo se prevé que acabe el tráfico que compite: el que más tarde
    (corren a la vez en sus slots)."""
    waits = [await _remaining_s(model_manager, active) for active in competitors]
    return max(waits) if waits else 0.0


def background_inflight(model_manager: Any, model_id: str) -> int:
    """Peticiones de fondo en curso en ``model_id`` (cualquier worker suyo)."""
    from ocabra.core.model_ids import strip_worker_suffix

    base = strip_worker_suffix(model_id)
    return sum(
        1
        for active in model_manager.active_requests_snapshot()
        if _class_of(active) == BACKGROUND and strip_worker_suffix(str(active.model_id)) == base
    )


async def admission_wait(
    model_manager: Any,
    model_id: str,
    *,
    slots: int,
    gpu_scheduler: Any = None,
    max_wait_s: float | None = None,
    queue_wait_s: float | None = None,
) -> JSONResponse | None:
    """Turno de una petición de fondo en la admisión.

    Devuelve ``None`` cuando puede empezar —el llamante tiene que marcarla en
    vuelo **sin ``await`` de por medio**, para que dos de fondo no ocupen el
    mismo hueco— o el 503 ``background_waiting`` con el que rechazarla:

    * hay tráfico interactivo compitiendo por su modelo o su GPU → si se prevé
      que acabe antes de ``queue_wait_s`` (``background_queue_max_wait_s``),
      espera a que acabe; si no, o si pasa ese plazo esperando, 503 con
      ``Retry-After`` ≈ lo que se prevé que falta;
    * las de fondo ya ocupan los ``slots`` del worker → espera (sondeando) hasta
      ``max_wait_s`` a que acabe una; si no, 503.
    """
    from ocabra.config import settings

    limit = max(1, int(slots or 1))
    start = time.monotonic()
    slot_wait_s = SLOT_WAIT_S if max_wait_s is None else max_wait_s
    deadline: float | None = None  # counts from when it starts waiting for a slot
    queue_wait_s = float(
        settings.background_queue_max_wait_s if queue_wait_s is None else queue_wait_s
    )
    queue_deadline = start + max(0.0, queue_wait_s)
    while True:
        competitors = await interactive_competitors(model_manager, model_id, gpu_scheduler)
        if competitors:
            expected = await expected_wait_s(model_manager, competitors)
            left = queue_deadline - time.monotonic()
            if expected > left:
                retry = int(min(RETRY_AFTER_MAX_S, max(RETRY_AFTER_BUSY_S, round(expected))))
                return waiting_response(
                    f"Interactive traffic is using '{model_id}' or its GPU and is "
                    f"expected to need about {round(expected)} s more; background "
                    "requests wait for their turn.",
                    retry,
                )
            await asyncio.sleep(COMPETING_POLL_S)
            continue
        if background_inflight(model_manager, model_id) < limit:
            return None
        if deadline is None:
            deadline = time.monotonic() + slot_wait_s
        if time.monotonic() >= deadline:
            return waiting_response(
                f"Every slot of '{model_id}' is busy with background requests.",
                RETRY_AFTER_BUSY_S,
            )
        await asyncio.sleep(POLL_S)
