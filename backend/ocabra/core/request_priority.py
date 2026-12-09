"""Prioridad de las peticiones en la reja de reparto justo (``FairSlotGate``).

Tres niveles, de más a menos prioridad:

* **Realtime**: la conversación de voz (y los pasos de su agente). Hay
  alguien delante del altavoz esperando.
* **Interactiva**: chat normal, completions, embeddings… de cualquier clave.
* **Lote / fondo**: Batches y claves ``background`` (nunca toman un slot
  libre si espera algo de arriba).

Dentro de cada nivel sigue mandando «el menos servido primero». Una
interactiva que lleva esperando más de ``priority_interactive_max_wait_s``
sube al nivel de Realtime, para que la voz no la deje esperando sin límite.

La reja no puede interrumpir lo que ya genera; para que un turno de voz no
espere a que acabe una respuesta larga, la sesión puede **reservar un slot**
(``realtime_slot_reservation``): ``turn`` lo pide al empezar a hablar la
persona (mientras habla y el STT transcribe se libera uno) y ``connected`` lo
mantiene mientras la sesión está abierta. La petición del turno usa esa
reserva en vez de ponerse a la cola (``current_slot_reservation``).
"""

from __future__ import annotations

import asyncio
import time
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import structlog

if TYPE_CHECKING:
    from ocabra.core.fair_slot_gate import FairSlotGate

logger = structlog.get_logger(__name__)

REALTIME = 0
INTERACTIVE = 1
BATCH = 2
NAMES = {REALTIME: "realtime", INTERACTIVE: "interactive", BATCH: "batch"}

RESERVATION_MODES = ("off", "turn", "connected")


def _settings():
    from ocabra.config import settings

    return settings


def request_priority(is_batch: bool) -> int:
    """Nivel de la petición que corre en esta tarea."""
    if is_batch:
        return BATCH
    from ocabra.core.session_registry import current_session_id

    if current_session_id.get() and bool(_settings().realtime_priority_enabled):
        return REALTIME
    return INTERACTIVE


def effective_tier(priority: int, queued_at: float, now: float | None = None) -> int:
    """Nivel con el que compite ahora una petición en cola (sube por espera)."""
    if priority != INTERACTIVE:
        return priority
    limit = float(_settings().priority_interactive_max_wait_s or 0)
    if limit > 0 and (now if now is not None else time.monotonic()) - queued_at >= limit:
        return REALTIME
    return priority


class SlotReservation:
    """Un slot de la reja guardado para el próximo turno de una sesión de voz.

    Se pide en segundo plano (si no hay slot libre, espera en cola con nivel
    Realtime). La primera petición del turno a ese mismo worker lo consume
    con :meth:`take`; si el turno no llega a pedir nada, :meth:`release` lo
    devuelve. Ninguno de los dos espera a la red.
    """

    def __init__(self, gate: FairSlotGate, model_id: str, user_key: str) -> None:
        self.gate = gate
        self.model_id = model_id
        self.lease_id: int | None = None
        self.consumed = False
        self.released = False
        self.created_at = time.monotonic()
        self._task = asyncio.create_task(self._acquire(user_key), name="realtime-slot-reserve")

    async def _acquire(self, user_key: str) -> None:
        admission = await self.gate.acquire(user_key, priority=REALTIME, reserved=True)
        if self.released or self.consumed:
            await self.gate.release(lease_id=admission.lease_id)
            return
        self.lease_id = admission.lease_id
        logger.info(
            "realtime_slot_reserved",
            model_id=self.model_id,
            waited_ms=admission.queue_ms,
        )

    @property
    def held(self) -> bool:
        return self.lease_id is not None and not self.consumed and not self.released

    def take(self, model_id: str) -> int | None:
        """El lease para la petición del turno, o None (otro worker, ya usado,
        o aún en cola: entonces se retira de la cola y la petición entra con
        su propio nivel Realtime)."""
        if self.consumed or self.released or model_id != self.model_id:
            return None
        self.consumed = True
        if self.lease_id is None:
            self._task.cancel()
            return None
        return self.lease_id

    async def release(self) -> None:
        if self.released:
            return
        self.released = True
        if not self._task.done():
            self._task.cancel()
            return
        if self.lease_id is not None and not self.consumed:
            await self.gate.release(lease_id=self.lease_id)


#: Quien quiere saber si la petición de esta tarea se queda esperando turno en
#: la reja: se llama con ``"queued"`` al quedarse en cola y con ``"admitted"``
#: al entrar (solo si estuvo en cola). La respuesta Realtime lo usa para que
#: su música de espera cuente el estado. Nunca debe lanzar.
current_admission_observer: ContextVar[Any] = ContextVar("ocabra_admission_observer", default=None)


#: Reserva de la sesión de voz que corre en esta tarea (la fija la respuesta
#: Realtime en su contexto); ``WorkerPool.forward_*`` la consume.
current_slot_reservation: ContextVar[SlotReservation | None] = ContextVar(
    "ocabra_slot_reservation", default=None
)


def describe(priority: int) -> str:
    return NAMES.get(priority, str(priority))


def snapshot_reservation(res: SlotReservation | None) -> dict[str, Any] | None:
    if res is None:
        return None
    return {
        "modelId": res.model_id,
        "held": res.held,
        "consumed": res.consumed,
        "ageMs": int((time.monotonic() - res.created_at) * 1000),
    }
