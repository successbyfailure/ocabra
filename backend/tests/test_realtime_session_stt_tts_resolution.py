"""Realtime sessions must accept a ROUTER profile (not just a direct model_id)
as the configured ``realtime_default_stt_model``/``realtime_default_tts_model``.

Mirrors the LLM target's resolution (``resolve_realtime_model_id()`` in
``ocabra.api.openai.realtime``): a plain profile resolves to its base model, a
router profile is resolved through the ``RouterResolver``, and anything else
(a literal model/backend id, or an unknown string) passes through unchanged.
Resolved once per connect in ``RealtimeSession._resolve_stt_tts_defaults()``,
not per-turn — same scope as the LLM path.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ocabra.core.realtime_session import RealtimeSession


def _profile(pid: str, base: str | None, enabled: bool = True) -> SimpleNamespace:
    return SimpleNamespace(profile_id=pid, base_model_id=base, enabled=enabled)


def _registry(profiles: dict) -> MagicMock:
    registry = MagicMock()
    registry.get = AsyncMock(side_effect=lambda pid: profiles.get(pid))
    return registry


def _make_session(
    *,
    monkeypatch: pytest.MonkeyPatch,
    default_stt: str = "",
    default_tts: str = "",
    profile_registry: MagicMock | None = None,
    router_resolver: MagicMock | None = None,
) -> RealtimeSession:
    monkeypatch.setattr("ocabra.config.settings.realtime_default_stt_model", default_stt)
    monkeypatch.setattr("ocabra.config.settings.realtime_default_tts_model", default_tts)

    ws = MagicMock()
    ws.send_text = AsyncMock()

    model_manager = MagicMock()
    model_manager.list_states = AsyncMock(return_value=[])

    worker_pool = MagicMock()
    worker_pool.get_worker = MagicMock(return_value=None)

    return RealtimeSession(
        ws=ws,
        model_id="vllm/some-llm",
        worker_pool=worker_pool,
        model_manager=model_manager,
        profile_registry=profile_registry,
        router_resolver=router_resolver,
    )


@pytest.mark.asyncio
async def test_router_profile_default_resolves_through_the_router_resolver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router_profile = _profile("recomendado-stt", None)
    target_profile = _profile("whisper-large-v3", "whisper/openai/whisper-large-v3")
    registry = _registry({"recomendado-stt": router_profile, "whisper-large-v3": target_profile})
    resolver = MagicMock()
    resolver.is_router.return_value = True
    resolver.pick = AsyncMock(return_value=SimpleNamespace(target_profile_id="whisper-large-v3"))

    session = _make_session(
        monkeypatch=monkeypatch,
        default_stt="recomendado-stt",
        profile_registry=registry,
        router_resolver=resolver,
    )
    await session._resolve_stt_tts_defaults()  # noqa: SLF001

    assert session.stt_model_id == "whisper/openai/whisper-large-v3"
    resolver.pick.assert_awaited_once()


@pytest.mark.asyncio
async def test_non_router_profile_default_resolves_to_its_base_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _registry({"kokoro-profile": _profile("kokoro-profile", "tts/kokoro")})
    resolver = MagicMock()
    resolver.is_router.return_value = False
    resolver.pick = AsyncMock()

    session = _make_session(
        monkeypatch=monkeypatch,
        default_tts="kokoro-profile",
        profile_registry=registry,
        router_resolver=resolver,
    )
    await session._resolve_stt_tts_defaults()  # noqa: SLF001

    assert session.tts_model_id == "tts/kokoro"
    resolver.pick.assert_not_awaited()


@pytest.mark.asyncio
async def test_unconfigured_defaults_stay_none(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = _registry({})

    session = _make_session(monkeypatch=monkeypatch, profile_registry=registry)
    await session._resolve_stt_tts_defaults()  # noqa: SLF001

    assert session.stt_model_id is None
    assert session.tts_model_id is None
    registry.get.assert_not_awaited()


@pytest.mark.asyncio
async def test_unknown_string_default_falls_back_to_the_literal_model_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _registry({})

    session = _make_session(
        monkeypatch=monkeypatch,
        default_stt="whisper/custom-worker-id",
        profile_registry=registry,
    )
    await session._resolve_stt_tts_defaults()  # noqa: SLF001

    assert session.stt_model_id == "whisper/custom-worker-id"


@pytest.mark.asyncio
async def test_no_injected_profile_registry_skips_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct construction without a profile_registry (e.g. existing tests that
    don't wire one up) must keep today's literal-passthrough behaviour instead
    of erroring out on a missing dependency."""
    session = _make_session(monkeypatch=monkeypatch, default_stt="some-literal-id")
    assert session.stt_model_id == "some-literal-id"

    await session._resolve_stt_tts_defaults()  # noqa: SLF001

    assert session.stt_model_id == "some-literal-id"


# ── STT sin sitio junto al LLM de la sesión (08/12) ───────────


@pytest.mark.asyncio
async def test_stt_from_a_router_falls_back_to_the_next_target_when_it_does_not_load(monkeypatch):
    """Glados-box3, 2026-12-08: ``recomendado-stt`` picked whisper-latam (GPU),
    which only fit by evicting the session's own LLM. With the LLM held by the
    session that load fails; the session must try the router's next target
    (the CPU whisper.cpp) instead of ending without STT."""
    profiles = {
        "recomendado-stt": _profile("recomendado-stt", None),
        "latam": _profile("latam", "whisper/latam"),
        "cpu": _profile("cpu", "whisper_cpp/turbo-cpu"),
    }
    registry = _registry(profiles)
    registry.list_by_model = AsyncMock(
        side_effect=lambda base: [p for p in profiles.values() if p.base_model_id == base]
    )
    router = MagicMock()
    router.is_router = MagicMock(side_effect=lambda p: p.base_model_id is None)
    picks = []

    async def pick(profile, **kwargs):
        picks.append(set(kwargs.get("exclude_targets") or ()))
        excluded = kwargs.get("exclude_targets") or set()
        target = "cpu" if "latam" in excluded else "latam"
        return SimpleNamespace(target_profile_id=target)

    router.pick = AsyncMock(side_effect=pick)
    session = _make_session(
        monkeypatch=monkeypatch,
        default_stt="recomendado-stt",
        profile_registry=registry,
        router_resolver=router,
    )
    await session._resolve_stt_tts_defaults()  # noqa: SLF001
    assert session.stt_model_id == "whisper/latam"

    loads = []

    async def load_model(role, model_id, **kwargs):
        loads.append((model_id, kwargs.get("report", True)))
        return model_id == "whisper_cpp/turbo-cpu"

    session._load_model_with_progress = load_model  # noqa: SLF001
    session._register_workers = AsyncMock()  # noqa: SLF001

    assert await session._load_stt() is True  # noqa: SLF001
    assert session.stt_model_id == "whisper_cpp/turbo-cpu"
    assert loads[0] == ("whisper/latam", False)  # the failure is not sent to the client
    assert picks[-1] == {"latam"}
    session._register_workers.assert_awaited()  # noqa: SLF001 - holds the new STT


@pytest.mark.asyncio
async def test_run_holds_the_llm_before_choosing_and_loading_the_stt(monkeypatch):
    session = _make_session(monkeypatch=monkeypatch, default_stt="whisper/x")
    order = []

    async def register(*, only_llm=False):
        order.append(("register", only_llm))

    async def resolve():
        order.append(("resolve_stt", None))
        raise RuntimeError("stop here")

    session._register_workers = register  # noqa: SLF001
    session._resolve_stt_tts_defaults = resolve  # noqa: SLF001
    with pytest.raises(RuntimeError, match="stop here"):
        await session.run()
    assert order[:2] == [("register", True), ("resolve_stt", None)]
