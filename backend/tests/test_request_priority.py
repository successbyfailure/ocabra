"""Niveles de prioridad de la reja (core/request_priority, 0.193)."""

from __future__ import annotations

import asyncio
import contextvars

import pytest

from ocabra.config import settings
from ocabra.core import request_priority as rp
from ocabra.core.fair_slot_gate import FairSlotGate
from ocabra.core.session_registry import current_session_id


async def _queued(gate: FairSlotGate, user: str, **kw) -> asyncio.Task:
    task = asyncio.create_task(gate.acquire(user, **kw))
    await asyncio.sleep(0)
    return task


@pytest.mark.asyncio
async def test_realtime_goes_ahead_of_normal_requests(monkeypatch):
    monkeypatch.setattr(settings, "priority_interactive_max_wait_s", 0)
    gate = FairSlotGate(slots=1)
    first = await gate.acquire("busy")
    normal = await _queued(gate, "bob")
    voice = await _queued(gate, "glados", priority=rp.REALTIME)
    await gate.release(lease_id=first.lease_id)
    await asyncio.sleep(0)
    assert voice.done() and not normal.done()
    await gate.release(lease_id=voice.result().lease_id)
    await asyncio.sleep(0)
    assert normal.done()


@pytest.mark.asyncio
async def test_a_task_inside_a_voice_session_is_realtime(monkeypatch):
    monkeypatch.setattr(settings, "realtime_priority_enabled", True)
    ctx = contextvars.copy_context()
    ctx.run(current_session_id.set, "sess_1")
    assert ctx.run(rp.request_priority, False) == rp.REALTIME
    assert rp.request_priority(False) == rp.INTERACTIVE
    assert ctx.run(rp.request_priority, True) == rp.BATCH  # a batch stays a batch
    monkeypatch.setattr(settings, "realtime_priority_enabled", False)
    assert ctx.run(rp.request_priority, False) == rp.INTERACTIVE


@pytest.mark.asyncio
async def test_a_normal_request_waiting_too_long_moves_up(monkeypatch):
    monkeypatch.setattr(settings, "priority_interactive_max_wait_s", 5)
    assert rp.effective_tier(rp.INTERACTIVE, queued_at=100.0, now=104.0) == rp.INTERACTIVE
    assert rp.effective_tier(rp.INTERACTIVE, queued_at=100.0, now=105.0) == rp.REALTIME
    assert rp.effective_tier(rp.BATCH, queued_at=0.0, now=1000.0) == rp.BATCH
    monkeypatch.setattr(settings, "priority_interactive_max_wait_s", 0)
    assert rp.effective_tier(rp.INTERACTIVE, queued_at=0.0, now=1000.0) == rp.INTERACTIVE


@pytest.mark.asyncio
async def test_reservation_takes_the_next_slot_and_the_turn_uses_it():
    gate = FairSlotGate(slots=2)
    a = await gate.acquire("alice")
    b = await gate.acquire("bob")
    reservation = rp.SlotReservation(gate, "w", "glados")
    await asyncio.sleep(0)
    other = await _queued(gate, "carol")
    await gate.release(lease_id=a.lease_id)  # the freed slot goes to the voice session
    await asyncio.sleep(0)
    assert reservation.held and not other.done()
    assert gate.requests_snapshot()["leases"][-1]["reserved"] is True
    # the turn's request swaps the reservation for its own lease, without queueing
    lease = reservation.take("w")
    turn = await asyncio.wait_for(gate.acquire("glados", reservation=lease), 1)
    assert not other.done()
    await gate.release(lease_id=turn.lease_id)
    await gate.release(lease_id=b.lease_id)
    await asyncio.sleep(0)
    assert other.done()


@pytest.mark.asyncio
async def test_an_unused_reservation_is_given_back():
    gate = FairSlotGate(slots=1)
    reservation = rp.SlotReservation(gate, "w", "glados")
    await asyncio.sleep(0)
    assert reservation.held
    waiting = await _queued(gate, "bob")
    await reservation.release()
    await asyncio.sleep(0)
    assert waiting.done()
    assert reservation.take("w") is None


@pytest.mark.asyncio
async def test_a_reservation_still_queued_is_withdrawn_when_released():
    gate = FairSlotGate(slots=1)
    busy = await gate.acquire("alice")
    reservation = rp.SlotReservation(gate, "w", "glados")
    await asyncio.sleep(0)
    assert not reservation.held
    await reservation.release()
    await asyncio.sleep(0)
    await gate.release(lease_id=busy.lease_id)
    await asyncio.sleep(0)
    assert gate.snapshot()["in_flight"] == 0  # nothing leaked


def _voice_session(monkeypatch, slots: int):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from ocabra.core import realtime_session as rs_mod
    from ocabra.core.inference import admission

    monkeypatch.setattr(admission, "fairness_slots", lambda state: slots)
    ws = MagicMock()
    ws.send_text = AsyncMock()
    pool = MagicMock()
    made = []

    async def reserve_slot(model_id, user_key, n):
        res = SimpleNamespace(consumed=False, released=False, release=AsyncMock())
        made.append(res)
        return res

    pool.reserve_slot = reserve_slot
    mm = MagicMock()
    mm.get_state = AsyncMock(return_value=SimpleNamespace())
    session = rs_mod.RealtimeSession(
        ws=ws,
        model_id="llama_cpp/x",
        worker_pool=pool,
        model_manager=mm,
        user=SimpleNamespace(user_id="u1", username="u", is_anonymous=False),
    )
    session.llm_worker_key = "llama_cpp/x"
    session._llm_ready.set()  # noqa: SLF001
    return session, made


@pytest.mark.asyncio
async def test_turn_mode_reserves_when_the_person_speaks_and_gives_it_back(monkeypatch):
    monkeypatch.setattr(settings, "realtime_priority_enabled", True)
    monkeypatch.setattr(settings, "realtime_slot_reservation", "turn")
    session, made = _voice_session(monkeypatch, slots=4)
    await session._reserve_slot("ready")  # noqa: SLF001
    assert made == []
    await session._reserve_slot("speech")  # noqa: SLF001
    await session._reserve_slot("speech")  # noqa: SLF001 - one per turn
    assert len(made) == 1
    await session._release_slot()  # noqa: SLF001 - empty turn / answered
    made[0].release.assert_awaited_once()


@pytest.mark.asyncio
async def test_connected_mode_keeps_one_but_never_the_only_slot(monkeypatch):
    monkeypatch.setattr(settings, "realtime_priority_enabled", True)
    monkeypatch.setattr(settings, "realtime_slot_reservation", "connected")
    session, made = _voice_session(monkeypatch, slots=1)
    await session._reserve_slot("ready")  # noqa: SLF001
    assert made == []
    session, made = _voice_session(monkeypatch, slots=4)
    await session._reserve_slot("speech")  # noqa: SLF001
    assert made == []
    await session._reserve_slot("ready")  # noqa: SLF001
    assert len(made) == 1
    await session._unregister_workers()  # noqa: SLF001 - closing the session releases it
    made[0].release.assert_awaited_once()


@pytest.mark.asyncio
async def test_no_reservation_when_off_or_priority_disabled(monkeypatch):
    monkeypatch.setattr(settings, "realtime_slot_reservation", "turn")
    monkeypatch.setattr(settings, "realtime_priority_enabled", False)
    session, made = _voice_session(monkeypatch, slots=4)
    await session._reserve_slot("speech")  # noqa: SLF001
    monkeypatch.setattr(settings, "realtime_priority_enabled", True)
    monkeypatch.setattr(settings, "realtime_slot_reservation", "off")
    await session._reserve_slot("speech")  # noqa: SLF001
    assert made == []
