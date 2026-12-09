"""Unit tests for RouterResolver.

Bloque 20, Etapa 6.

Verifies the resolver's decision walk under the enumerated cases:

    1. primary_loaded (loaded always wins, in-flight count irrelevant)
    2. loadable_no_disruption (unloaded, no busy neighbours → load here)
    3. session_veto → next
    4. loaded but busy → still stay (queueing beats cold-start fallback)
    5. unloaded target + neighbour busy → skip (would disrupt)
    6. loop detected → skip
    7. missing / disabled target → skip
    8. nested router → delegates
    9. routing_enabled=False → skipped entirely (plain profile)
   10. no target survives → falls back to router's own base
   11. router honors first-loadable ordering

Updated 2026-09-15: previously the resolver skipped LOADED-but-busy
targets when the estimator predicted a long remaining wait. That heuristic
caused a production ping-pong (Ollama serving + router picks vLLM 26b →
pressure-eviction fails → worker stuck in error). The rule now is:
loaded wins, period.

The resolver has three collaborators (ProfileRegistry, ModelManager,
optional DurationEstimator + SessionRegistry). All are mocked with tiny
dataclasses so the tests exercise the resolver's own control flow, not
the collaborators' side effects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ocabra.core.router_resolver import NoRoutableTargetError, RouterResolver


class _Status(str, Enum):
    CONFIGURED = "configured"
    LOADING = "loading"
    LOADED = "loaded"
    UNLOADED = "unloaded"
    ERROR = "error"


@dataclass
class _FakeProfile:
    profile_id: str
    base_model_id: str
    enabled: bool = True
    routing_targets: list[str] | None = None
    load_overrides: dict | None = None


@dataclass
class _FakeState:
    status: _Status = _Status.LOADED
    model_id: str = ""


@dataclass
class _FakeProfileRegistry:
    profiles: dict[str, _FakeProfile] = field(default_factory=dict)

    async def get(self, profile_id: str) -> _FakeProfile | None:
        return self.profiles.get(profile_id)


@dataclass
class _FakeModelManager:
    states: dict[str, _FakeState] = field(default_factory=dict)
    busy: set[str] = field(default_factory=set)

    async def get_state(self, model_id: str):
        # Import inside the function to avoid a hard import at module level.
        from ocabra.core.model_manager import ModelStatus

        state = self.states.get(model_id)
        if state is None:
            return None
        # Adapt _FakeState.status to the real ModelStatus enum the resolver
        # imports at runtime.
        state.status = ModelStatus(state.status.value)
        state.model_id = model_id
        return state

    def is_busy(self, model_id: str) -> bool:
        return model_id in self.busy

    def any_busy_worker_except(self, target_id, *, also_exclude=()) -> bool:
        excluded = {target_id, *also_exclude}
        return any(m not in excluded for m in self.busy)


def _make_resolver(
    *profiles, **kwargs
) -> tuple[RouterResolver, _FakeProfileRegistry, _FakeModelManager]:
    registry = _FakeProfileRegistry(profiles={p.profile_id: p for p in profiles})
    mm = _FakeModelManager(states=kwargs.get("states", {}))
    if "busy" in kwargs:
        mm.busy = set(kwargs["busy"])
    sr = kwargs.get("session_registry")
    est = kwargs.get("estimator")
    resolver = RouterResolver(
        profile_registry=registry,
        model_manager=mm,
        duration_estimator=est,
        session_registry=sr,
    )
    return resolver, registry, mm


class TestBasicResolution:
    @pytest.mark.asyncio
    async def test_primary_loaded_wins(self):
        router = _FakeProfile("g", "vllm/base", routing_targets=["t1", "t2"])
        t1 = _FakeProfile("t1", "vllm/a")
        t2 = _FakeProfile("t2", "vllm/b")
        resolver, _, _ = _make_resolver(
            router,
            t1,
            t2,
            states={"vllm/a": _FakeState(_Status.LOADED)},
        )
        result = await resolver.pick(router)
        assert result.target_profile_id == "t1"
        assert result.reason == "primary_loaded"

    @pytest.mark.asyncio
    async def test_falls_back_when_primary_unloaded(self):
        """Primary UNLOADED but loadable — the resolver still picks it as
        the winner. The 'wait vs fallback' decision is Etapa 3+, ordering
        is respected."""
        router = _FakeProfile("g", "vllm/base", routing_targets=["t1", "t2"])
        t1 = _FakeProfile("t1", "vllm/a")
        t2 = _FakeProfile("t2", "vllm/b")
        resolver, _, _ = _make_resolver(
            router,
            t1,
            t2,
            states={"vllm/a": _FakeState(_Status.UNLOADED)},
        )
        result = await resolver.pick(router)
        assert result.target_profile_id == "t1"
        assert result.reason == "loadable_no_disruption"

    @pytest.mark.asyncio
    async def test_lower_priority_warm_target_beats_higher_priority_cold_one(self):
        """Reproduced in production 2026-10-29: a Realtime session evicted
        the router's #1 target (t1) to load its own STT worker, then the
        router's very next REST request walked the list and — under the
        old single-pass rule — tried to reload t1 instead of just using t2,
        which was sitting there warm the whole time (t1 was 'not loaded',
        and nothing was 'busy' by the disruption check at that instant, so
        the old code judged t1 'safe to cold-start').

        The two-pass rule: scan the WHOLE list for anything warm first.
        t1 UNLOADED, t2 LOADED → t2 wins, no attempt to touch t1 at all."""
        router = _FakeProfile("g", "llama_cpp/base", routing_targets=["t1", "t2"])
        t1 = _FakeProfile("t1", "llama_cpp/gemma4-26b")
        t2 = _FakeProfile("t2", "llama_cpp/qwen3.8-27b")
        resolver, _, _ = _make_resolver(
            router,
            t1,
            t2,
            states={
                "llama_cpp/gemma4-26b": _FakeState(_Status.UNLOADED),
                "llama_cpp/qwen3.8-27b": _FakeState(_Status.LOADED),
            },
            busy=set(),  # nothing busy — the old code would've cold-started t1 here
        )
        result = await resolver.pick(router)
        assert result.target_profile_id == "t2"
        assert result.reason == "primary_loaded"

    @pytest.mark.asyncio
    async def test_no_target_survives_returns_no_immediate_winner(self):
        """A router never falls through to a fictitious base model."""
        router = _FakeProfile("g", "vllm/base", routing_targets=["missing1", "missing2"])
        resolver, _, _ = _make_resolver(router)
        with pytest.raises(NoRoutableTargetError):
            await resolver.pick(router)


class TestSessionVeto:
    @pytest.mark.asyncio
    async def test_session_held_target_is_skipped(self):
        router = _FakeProfile("g", "vllm/base", routing_targets=["t1", "t2"])
        t1 = _FakeProfile("t1", "vllm/a")
        t2 = _FakeProfile("t2", "vllm/b")
        registry_mock = MagicMock()
        # has_active_session_holding recibe exclude_session_id como keyword-only
        # desde el arreglo del auto-veto (2026-10-30); el doble tiene que
        # aceptarlo o la llamada real revienta con TypeError.
        registry_mock.has_active_session_holding = lambda k, *, exclude_session_id=None: (
            k == "vllm/a"
        )
        resolver, _, _ = _make_resolver(
            router,
            t1,
            t2,
            states={
                "vllm/a": _FakeState(_Status.LOADED),
                "vllm/b": _FakeState(_Status.LOADED),
            },
            session_registry=registry_mock,
        )
        result = await resolver.pick(router)
        # vllm/a is loaded but reserved — must go to vllm/b instead.
        assert result.target_profile_id == "t2"
        assert result.reason == "primary_loaded"

    @pytest.mark.asyncio
    async def test_session_held_target_beats_a_cold_load_that_would_disrupt(self):
        """2026-11-11: during a voice session on qwen3.8:27b, openclaw's agent
        asked the same router; the router vetoed the loaded qwen3.8, forced a
        cold load of gemma4:26b that had nowhere to fit, and every request got
        409. Sharing the session's worker is slower but answers."""
        router = _FakeProfile("g", "vllm/base", routing_targets=["t1", "t2"])
        t1 = _FakeProfile("t1", "vllm/qwen")
        t2 = _FakeProfile("t2", "vllm/gemma")
        registry_mock = MagicMock()
        registry_mock.has_active_session_holding = lambda k, *, exclude_session_id=None: (
            k == "vllm/qwen"
        )
        resolver, _, _ = _make_resolver(
            router,
            t1,
            t2,
            states={
                "vllm/qwen": _FakeState(_Status.LOADED),
                "vllm/gemma": _FakeState(_Status.UNLOADED),
            },
            busy={"vllm/qwen"},  # the voice session is talking
            session_registry=registry_mock,
        )
        result = await resolver.pick(router)

        assert result.target_profile_id == "t1"
        assert result.reason == "shared_with_session"

    @pytest.mark.asyncio
    async def test_a_cold_target_that_loads_without_disruption_still_beats_sharing(self):
        router = _FakeProfile("g", "vllm/base", routing_targets=["t1", "t2"])
        t1 = _FakeProfile("t1", "vllm/qwen")
        t2 = _FakeProfile("t2", "vllm/gemma")
        registry_mock = MagicMock()
        registry_mock.has_active_session_holding = lambda k, *, exclude_session_id=None: (
            k == "vllm/qwen"
        )
        resolver, _, _ = _make_resolver(
            router,
            t1,
            t2,
            states={
                "vllm/qwen": _FakeState(_Status.LOADED),
                "vllm/gemma": _FakeState(_Status.UNLOADED),
            },
            busy=set(),
            session_registry=registry_mock,
        )
        result = await resolver.pick(router)

        assert result.target_profile_id == "t2"
        assert result.reason == "loadable_no_disruption"

    @pytest.mark.asyncio
    async def test_cold_load_on_the_card_of_a_session_held_worker_shares_it(self):
        """2026-12-09: two voice sessions on recomendado-sota. The second
        one's agent skipped the warm ornith (held by the first session) and
        tried qwen3.8:27b on the same GPU 1, which cannot fit because a
        session's worker is not evictable: two 409s after ~25 s each."""
        router = _FakeProfile("g", "vllm/base", routing_targets=["t1", "t2"])
        t1 = _FakeProfile("t1", "vllm/ornith")
        t2 = _FakeProfile("t2", "vllm/qwen")
        registry_mock = MagicMock()
        registry_mock.has_active_session_holding = lambda k, *, exclude_session_id=None: (
            k == "vllm/ornith"
        )
        held = _FakeState(_Status.LOADED)
        held.current_gpu = [1]
        cold = _FakeState(_Status.UNLOADED)
        cold.preferred_gpu = 1
        resolver, _, _ = _make_resolver(
            router,
            t1,
            t2,
            states={"vllm/ornith": held, "vllm/qwen": cold},
            busy=set(),  # the other session is between turns
            session_registry=registry_mock,
        )
        result = await resolver.pick(router)

        assert result.target_profile_id == "t1"
        assert result.reason == "shared_with_session"
        assert ("t2", "gpu_held_by_session") in [
            (a.target_profile_id, a.outcome) for a in result.considered
        ]

    @pytest.mark.asyncio
    async def test_cold_load_on_another_card_still_beats_sharing(self):
        router = _FakeProfile("g", "vllm/base", routing_targets=["t1", "t2"])
        t1 = _FakeProfile("t1", "vllm/ornith")
        t2 = _FakeProfile("t2", "vllm/qwen")
        registry_mock = MagicMock()
        registry_mock.has_active_session_holding = lambda k, *, exclude_session_id=None: (
            k == "vllm/ornith"
        )
        held = _FakeState(_Status.LOADED)
        held.current_gpu = [1]
        cold = _FakeState(_Status.UNLOADED)
        cold.preferred_gpu = 0
        resolver, _, _ = _make_resolver(
            router,
            t1,
            t2,
            states={"vllm/ornith": held, "vllm/qwen": cold},
            busy=set(),
            session_registry=registry_mock,
        )
        result = await resolver.pick(router)

        assert result.target_profile_id == "t2"
        assert result.reason == "loadable_no_disruption"

    @pytest.mark.asyncio
    async def test_session_does_not_veto_the_target_it_already_holds(self):
        """Una sesion que vuelve a resolver su propio router no puede vetarse a
        si misma. Antes del 2026-10-30 su propia reserva sobre el worker que
        acababa de calentar hacia que el router lo diese por no disponible y
        cayese a un objetivo genuinamente frio, mostrando ~1s de "cargando" al
        abrir cada sesion."""
        router = _FakeProfile("g", "vllm/base", routing_targets=["t1", "t2"])
        t1 = _FakeProfile("t1", "vllm/a")
        t2 = _FakeProfile("t2", "vllm/b")

        registry_mock = MagicMock()

        def _tiene_sesion(k, *, exclude_session_id=None):
            # vllm/a lo retiene la sesion "s-1" y nadie mas.
            if k != "vllm/a":
                return False
            return exclude_session_id != "s-1"

        registry_mock.has_active_session_holding = _tiene_sesion
        resolver, _, _ = _make_resolver(
            router,
            t1,
            t2,
            states={
                "vllm/a": _FakeState(_Status.LOADED),
                "vllm/b": _FakeState(_Status.LOADED),
            },
            session_registry=registry_mock,
        )

        # Otra sesion si ve el veto y se va al segundo objetivo.
        ajena = await resolver.pick(router)
        assert ajena.target_profile_id == "t2"

        # La propia sesion se queda con el modelo que ya tiene caliente.
        propia = await resolver.pick(router, exclude_session_id="s-1")
        assert propia.target_profile_id == "t1"


class TestBusyHandling:
    @pytest.mark.asyncio
    async def test_loaded_target_wins_even_when_busy(self):
        """Loaded targets always win regardless of in-flight load. Queueing
        against a hot worker is strictly cheaper than a cold start on the
        fallback, and the router's ``fallback`` list is for the case
        ``primary can't load``, not ``primary is loaded but slow``."""
        router = _FakeProfile("g", "vllm/base", routing_targets=["t1", "t2"])
        t1 = _FakeProfile("t1", "vllm/a")
        t2 = _FakeProfile("t2", "vllm/b")
        resolver, _, _ = _make_resolver(
            router,
            t1,
            t2,
            states={
                "vllm/a": _FakeState(_Status.LOADED),
                "vllm/b": _FakeState(_Status.LOADED),
            },
            busy={"vllm/a"},  # even 100 concurrent requests would not skip
        )
        result = await resolver.pick(router)
        assert result.target_profile_id == "t1"
        assert result.reason == "primary_loaded"

    @pytest.mark.asyncio
    async def test_unloaded_target_skipped_when_neighbour_busy(self):
        """Primary is UNLOADED, another worker is currently serving. Loading
        the primary here would likely need to evict the busy neighbour — the
        safer choice is to skip to the next candidate."""
        router = _FakeProfile("g", "vllm/base", routing_targets=["t1", "t2"])
        t1 = _FakeProfile("t1", "vllm/a")
        t2 = _FakeProfile("t2", "vllm/b")
        resolver, _, _ = _make_resolver(
            router,
            t1,
            t2,
            states={
                "vllm/a": _FakeState(_Status.UNLOADED),
                "vllm/b": _FakeState(_Status.UNLOADED),
            },
            busy={"vllm/other-model"},  # unrelated but currently busy
        )
        result = await resolver.pick(router)
        # Both immediate loads would disrupt a busy neighbour. The router
        # still returns its first viable target, never a fictitious own base.
        assert result.reason == "forced_fallback"
        assert result.target_profile_id == "t1"

    @pytest.mark.asyncio
    async def test_unloaded_target_accepted_when_no_neighbour_busy(self):
        """Primary UNLOADED, GPU quiet elsewhere → load it. This is the
        common cold-start case for the router's first target."""
        router = _FakeProfile("g", "vllm/base", routing_targets=["t1", "t2"])
        t1 = _FakeProfile("t1", "vllm/a")
        t2 = _FakeProfile("t2", "vllm/b")
        resolver, _, _ = _make_resolver(
            router,
            t1,
            t2,
            states={"vllm/a": _FakeState(_Status.UNLOADED)},
            busy=set(),
        )
        result = await resolver.pick(router)
        assert result.target_profile_id == "t1"
        assert result.reason == "loadable_no_disruption"

    @pytest.mark.asyncio
    async def test_router_self_busy_does_not_disqualify_first_target(self):
        """Regression 2026-09-15: the stats middleware credits the router's
        own base_model_id with the in-flight counter for the current request.
        Without masking, ``any_busy_worker_except`` sees the router as a
        busy neighbour of every target and skips them all — the resolver
        would always fall through to ``no_immediate_winner`` and then to
        the router's base. Now the router's own base_model_id is masked
        from the busy check."""
        router = _FakeProfile("g", "ollama/gemma4:26b", routing_targets=["t1", "t2"])
        t1 = _FakeProfile("t1", "ollama/gemma4:26b-ctx160k")
        t2 = _FakeProfile("t2", "ollama/gemma4:26b")
        resolver, _, _ = _make_resolver(
            router,
            t1,
            t2,
            states={
                "ollama/gemma4:26b-ctx160k": _FakeState(_Status.UNLOADED),
                "ollama/gemma4:26b": _FakeState(_Status.UNLOADED),
            },
            # Middleware credited the current request under router.base_model_id
            busy={"ollama/gemma4:26b"},
        )
        result = await resolver.pick(router)
        assert result.target_profile_id == "t1"
        assert result.reason == "loadable_no_disruption"


class TestLoopAndMissing:
    @pytest.mark.asyncio
    async def test_missing_target_is_skipped(self):
        router = _FakeProfile("g", "vllm/base", routing_targets=["missing", "t1"])
        t1 = _FakeProfile("t1", "vllm/a")
        resolver, _, _ = _make_resolver(
            router,
            t1,
            states={"vllm/a": _FakeState(_Status.LOADED)},
        )
        result = await resolver.pick(router)
        assert result.target_profile_id == "t1"

    @pytest.mark.asyncio
    async def test_disabled_target_is_skipped(self):
        router = _FakeProfile("g", "vllm/base", routing_targets=["t1", "t2"])
        t1 = _FakeProfile("t1", "vllm/a", enabled=False)
        t2 = _FakeProfile("t2", "vllm/b")
        resolver, _, _ = _make_resolver(
            router,
            t1,
            t2,
            states={"vllm/b": _FakeState(_Status.LOADED)},
        )
        result = await resolver.pick(router)
        assert result.target_profile_id == "t2"

    @pytest.mark.asyncio
    async def test_self_reference_loop_is_skipped(self):
        """Router A → A must not recurse indefinitely — the visited set
        catches the immediate cycle and moves on."""
        router = _FakeProfile("g", "vllm/base", routing_targets=["g", "t1"])
        t1 = _FakeProfile("t1", "vllm/a")
        resolver, _, _ = _make_resolver(
            router,
            t1,
            states={"vllm/a": _FakeState(_Status.LOADED)},
        )
        result = await resolver.pick(router)
        assert result.target_profile_id == "t1"


class TestFeatureFlag:
    @pytest.mark.asyncio
    async def test_flag_off_treats_router_as_plain_profile(self, monkeypatch):
        """When ``routing_enabled=False`` the resolver never activates —
        the whole subsystem behaves as if no router existed. Emergency kill
        switch for prod."""
        from ocabra.config import settings

        monkeypatch.setattr(settings, "routing_enabled", False)
        router = _FakeProfile("g", "vllm/base", routing_targets=["t1"])
        t1 = _FakeProfile("t1", "vllm/a")
        resolver, _, _ = _make_resolver(router, t1)
        assert resolver.is_router(router) is False


class TestServiceReservedPreferredGpu:
    """2026-12-08: with the 3060 reserved by a wake-word training,
    ``recomendado-stt`` skipped its first two whispers (preferred GPU 0) and
    cold-loaded the third on the 3090, though the first one fits there."""

    class _GM:
        def __init__(self, locked: set[int]) -> None:
            self._states = {0: object(), 1: object()}
            self._locked = locked

        def has_service_lock(self, index: int) -> bool:
            return index in self._locked

    def _resolver(self, locked: set[int]) -> RouterResolver:
        resolver, _, _ = _make_resolver(_FakeProfile("g", "x", routing_targets=[]))
        resolver._gpu_manager = self._GM(locked)  # noqa: SLF001
        return resolver

    def test_other_free_gpu_means_not_blocked(self):
        state = SimpleNamespace(preferred_gpu=0, extra_config={})
        assert not self._resolver({0})._service_blocks(state)  # noqa: SLF001

    def test_blocked_when_no_other_gpu_is_usable(self):
        resolver = self._resolver({0})
        disabled = SimpleNamespace(
            preferred_gpu=0, extra_config={"whisper": {"disabled_gpus": [1]}}
        )
        assert resolver._service_blocks(disabled)  # noqa: SLF001
        assert self._resolver({0, 1})._service_blocks(  # noqa: SLF001
            SimpleNamespace(preferred_gpu=0, extra_config={})
        )

    def test_no_reservation_or_no_preference_never_blocks(self):
        assert not self._resolver(set())._service_blocks(  # noqa: SLF001
            SimpleNamespace(preferred_gpu=0, extra_config={})
        )
        assert not self._resolver({0})._service_blocks(  # noqa: SLF001
            SimpleNamespace(preferred_gpu=None, extra_config={})
        )
