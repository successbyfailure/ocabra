from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest

from ocabra.core.service_manager import ServiceManager


class _FakeGPUManager:
    def __init__(self) -> None:
        self.locks: dict[tuple[int, str], int] = {}

    async def lock_vram(self, gpu_index: int, amount_mb: int, owner: str, label=None) -> None:
        self.locks[(gpu_index, owner)] = amount_mb

    async def unlock_vram(self, gpu_index: int, owner: str) -> None:
        self.locks.pop((gpu_index, owner), None)


@pytest.mark.asyncio
async def test_service_manager_refresh_sets_service_alive(monkeypatch) -> None:
    events: list[tuple[str, dict]] = []
    states: dict[str, dict] = {}

    async def fake_publish(channel: str, data: dict) -> None:
        events.append((channel, data))

    async def fake_set_key(key: str, data: dict, ttl: int | None = None) -> None:
        _ = ttl
        states[key] = data

    async def fake_get(self, url: str, *args, **kwargs):
        _ = args, kwargs
        return httpx.Response(200, json={"ok": True}, request=httpx.Request("GET", url))

    monkeypatch.setattr("ocabra.core.service_manager.publish", fake_publish)
    monkeypatch.setattr("ocabra.core.service_manager.set_key", fake_set_key)
    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    manager = ServiceManager()
    state = await manager.refresh("comfyui")

    assert state.service_alive is True
    # comfyui has runtime_loaded_when_alive=True, so status is "active" after health check
    assert state.status == "active"
    assert events[-1][0] == "service:events"
    assert states["service:state:comfyui"]["service_alive"] is True


@pytest.mark.asyncio
async def test_refresh_releases_unmaterialized_reservation_for_stopped_container(
    monkeypatch,
) -> None:
    async def fake_publish(channel: str, data: dict) -> None:
        _ = channel, data

    async def fake_set_key(key: str, data: dict, ttl: int | None = None) -> None:
        _ = key, data, ttl

    async def not_alive(self, state) -> bool:
        _ = self, state
        return False

    monkeypatch.setattr("ocabra.core.service_manager.publish", fake_publish)
    monkeypatch.setattr("ocabra.core.service_manager.set_key", fake_set_key)
    monkeypatch.setattr(ServiceManager, "_check_service_alive", not_alive)
    monkeypatch.setattr(ServiceManager, "_is_container_running", not_alive)

    manager = ServiceManager()
    gpu_manager = _FakeGPUManager()
    manager.set_gpu_manager(gpu_manager)  # type: ignore[arg-type]

    # La GPU no se fija a fuego: el indice sale de la configuracion del
    # servicio (el default del codigo y el del .env de produccion no coinciden,
    # asi que un 0 literal ataba el test a un entorno concreto). Lo que importa
    # es que la reserva cae en la GPU preferida del servicio.
    gpu_esperada = manager._require("comfyui").preferred_gpu
    assert gpu_esperada is not None
    await manager.reserve_gpu_vram("comfyui", 5903)
    assert gpu_manager.locks == {(gpu_esperada, "service:comfyui"): 5903}

    state = await manager.refresh("comfyui")

    assert state.status == "unreachable"
    assert state.vram_reserved_at is None
    assert gpu_manager.locks == {}


@pytest.mark.asyncio
async def test_refresh_keeps_startup_reservation_while_container_runs(monkeypatch) -> None:
    async def fake_publish(channel: str, data: dict) -> None:
        _ = channel, data

    async def fake_set_key(key: str, data: dict, ttl: int | None = None) -> None:
        _ = key, data, ttl

    async def not_alive(self, state) -> bool:
        _ = self, state
        return False

    async def container_running(self, state) -> bool:
        _ = self, state
        return True

    monkeypatch.setattr("ocabra.core.service_manager.publish", fake_publish)
    monkeypatch.setattr("ocabra.core.service_manager.set_key", fake_set_key)
    monkeypatch.setattr(ServiceManager, "_check_service_alive", not_alive)
    monkeypatch.setattr(ServiceManager, "_is_container_running", container_running)

    manager = ServiceManager()
    gpu_manager = _FakeGPUManager()
    manager.set_gpu_manager(gpu_manager)  # type: ignore[arg-type]

    # La GPU no se fija a fuego: el indice sale de la configuracion del
    # servicio (el default del codigo y el del .env de produccion no coinciden,
    # asi que un 0 literal ataba el test a un entorno concreto). Lo que importa
    # es que la reserva cae en la GPU preferida del servicio.
    gpu_esperada = manager._require("comfyui").preferred_gpu
    assert gpu_esperada is not None
    await manager.reserve_gpu_vram("comfyui", 5903)
    state = await manager.refresh("comfyui")

    assert state.status == "unreachable"
    assert state.vram_reserved_at is not None
    assert gpu_manager.locks == {(gpu_esperada, "service:comfyui"): 5903}


@pytest.mark.asyncio
async def test_service_manager_touch_updates_runtime(monkeypatch) -> None:
    async def fake_publish(channel: str, data: dict) -> None:
        _ = channel, data

    async def fake_set_key(key: str, data: dict, ttl: int | None = None) -> None:
        _ = key, data, ttl

    monkeypatch.setattr("ocabra.core.service_manager.publish", fake_publish)
    monkeypatch.setattr("ocabra.core.service_manager.set_key", fake_set_key)

    manager = ServiceManager()
    state = await manager.get_state("a1111")
    assert state is not None
    state.service_alive = True

    updated = await manager.touch(
        "a1111",
        runtime_loaded=True,
        active_model_ref="sdxl-base",
        detail="proxy-activity",
    )

    assert updated.runtime_loaded is True
    assert updated.active_model_ref == "sdxl-base"
    assert updated.status == "active"
    assert updated.last_activity_at is not None


@pytest.mark.asyncio
async def test_service_manager_idle_unload(monkeypatch) -> None:
    async def fake_publish(channel: str, data: dict) -> None:
        _ = channel, data

    async def fake_set_key(key: str, data: dict, ttl: int | None = None) -> None:
        _ = key, data, ttl

    calls: list[tuple[str, str]] = []

    async def fake_request(self, method: str, url: str, **kwargs):
        calls.append((method, url))
        return httpx.Response(200, json={"ok": True}, request=httpx.Request(method, url))

    monkeypatch.setattr("ocabra.core.service_manager.publish", fake_publish)
    monkeypatch.setattr("ocabra.core.service_manager.set_key", fake_set_key)
    monkeypatch.setattr(httpx.AsyncClient, "request", fake_request)

    manager = ServiceManager()
    state = await manager.get_state("comfyui")
    assert state is not None
    state.service_alive = True
    state.runtime_loaded = True
    state.last_activity_at = datetime.now(UTC) - timedelta(
        seconds=state.idle_unload_after_seconds + 5
    )

    await manager.check_idle_unloads()

    # comfyui has unload_path="/free" so the unload() method calls it via HTTP POST.
    # Other GET calls may precede it (e.g. generation metric polling).
    post_calls = [(m, u) for m, u in calls if m == "POST"]
    assert post_calls
    assert post_calls[0][0] == "POST"
    assert post_calls[0][1].endswith("/free")
    assert state.runtime_loaded is False
    # After REST-based unload, status is "idle" if service still alive
    assert state.status == "idle"


@pytest.mark.asyncio
async def test_set_enabled_disables_service_runtime(monkeypatch) -> None:
    async def fake_publish(channel: str, data: dict) -> None:
        _ = channel, data

    async def fake_set_key(key: str, data: dict, ttl: int | None = None) -> None:
        _ = key, data, ttl

    monkeypatch.setattr("ocabra.core.service_manager.publish", fake_publish)
    monkeypatch.setattr("ocabra.core.service_manager.set_key", fake_set_key)

    manager = ServiceManager()
    state = await manager.get_state("comfyui")
    assert state is not None
    state.service_alive = True
    state.runtime_loaded = True
    state.active_model_ref = "flux"

    updated = await manager.set_enabled("comfyui", enabled=False)

    assert updated.enabled is False
    assert updated.status == "disabled"
    assert updated.service_alive is False
    assert updated.runtime_loaded is False
    assert updated.active_model_ref is None


@pytest.mark.asyncio
async def test_refresh_disabled_service_falls_back_to_health_check(monkeypatch) -> None:
    called = False

    async def fake_publish(channel: str, data: dict) -> None:
        _ = channel, data

    async def fake_set_key(key: str, data: dict, ttl: int | None = None) -> None:
        _ = key, data, ttl

    async def fake_get(self, url: str, *args, **kwargs):
        nonlocal called
        _ = self, args, kwargs
        called = True
        return httpx.Response(200, json={"ok": True}, request=httpx.Request("GET", url))

    monkeypatch.setattr("ocabra.core.service_manager.publish", fake_publish)
    monkeypatch.setattr("ocabra.core.service_manager.set_key", fake_set_key)
    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    manager = ServiceManager()
    state = await manager.get_state("comfyui")
    assert state is not None
    state.enabled = False

    updated = await manager.refresh("comfyui")

    assert updated.enabled is False
    assert updated.status == "disabled"
    assert updated.service_alive is True
    assert updated.runtime_loaded is False
    assert updated.detail == "disabled_but_service_alive"
    assert called is True


@pytest.mark.asyncio
async def test_start_disabled_service_raises(monkeypatch) -> None:
    async def fake_publish(channel: str, data: dict) -> None:
        _ = channel, data

    async def fake_set_key(key: str, data: dict, ttl: int | None = None) -> None:
        _ = key, data, ttl

    monkeypatch.setattr("ocabra.core.service_manager.publish", fake_publish)
    monkeypatch.setattr("ocabra.core.service_manager.set_key", fake_set_key)

    manager = ServiceManager()
    await manager.set_enabled("trellis2", enabled=False)

    with pytest.raises(RuntimeError):
        await manager.start_service("trellis2")


@pytest.mark.asyncio
async def test_compose_up_uses_services_profile_and_pull(monkeypatch) -> None:
    """The argv is built by the docker agent's operation, not by the manager."""
    called_args: list[str] = []

    async def fake_exec(argv, timeout=120.0):  # noqa: ASYNC109
        called_args.extend(argv)
        return {"code": 0, "stdout": "ok", "stderr": ""}

    monkeypatch.setattr("ocabra.docker_agent.ops._exec", fake_exec)
    monkeypatch.setattr("ocabra.core.docker_ops.settings.docker_agent_url", "")

    manager = ServiceManager()
    state = await manager.get_state("trellis2")
    assert state is not None

    await manager._compose_up(state)

    assert called_args[:2] == ["docker", "compose"]
    assert "--profile" in called_args
    assert "services" in called_args
    assert "--pull" in called_args
    assert "missing" in called_args
    assert "--build" in called_args
    assert called_args[-1] == state.compose_service_name


@pytest.mark.asyncio
async def test_start_container_bg_rebuilds_on_failed_docker_start(monkeypatch) -> None:
    async def fake_publish(channel: str, data: dict) -> None:
        _ = channel, data

    async def fake_set_key(key: str, data: dict, ttl: int | None = None) -> None:
        _ = key, data, ttl

    async def fake_docker(self, op: str, **args: str):
        if op == "container.inspect":
            return 0, "exited", ""
        if op == "container.action" and args["action"] == "start":
            return 1, "", "failed to start"
        raise AssertionError(f"unexpected docker operation: {op} {args}")

    compose_up_calls: list[str] = []

    async def fake_compose_up(self, state):
        compose_up_calls.append(state.service_id)

    async def fake_check_service_alive(self, state):
        return True

    monkeypatch.setattr("ocabra.core.service_manager.publish", fake_publish)
    monkeypatch.setattr("ocabra.core.service_manager.set_key", fake_set_key)
    monkeypatch.setattr(ServiceManager, "_docker", fake_docker)
    monkeypatch.setattr(ServiceManager, "_compose_up", fake_compose_up)
    monkeypatch.setattr(ServiceManager, "_check_service_alive", fake_check_service_alive)

    manager = ServiceManager()
    state = await manager.get_state("trellis2")
    assert state is not None
    state.service_alive = False
    state.status = "unknown"

    await manager._start_container_bg(state)

    assert compose_up_calls == ["trellis2"]


@pytest.mark.asyncio
async def test_set_enabled_persists_overrides(monkeypatch) -> None:
    async def fake_publish(channel: str, data: dict) -> None:
        _ = channel, data

    async def fake_set_key(key: str, data: dict, ttl: int | None = None) -> None:
        _ = key, data, ttl

    called = False

    async def fake_persist(self) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr("ocabra.core.service_manager.publish", fake_publish)
    monkeypatch.setattr("ocabra.core.service_manager.set_key", fake_set_key)
    monkeypatch.setattr(ServiceManager, "_persist_overrides", fake_persist)

    manager = ServiceManager()
    state = await manager.get_state("comfyui")
    assert state is not None
    state.runtime_loaded = False
    state.service_alive = False

    await manager.set_enabled("comfyui", enabled=False)

    assert called is True


@pytest.mark.asyncio
async def test_start_applies_loaded_overrides(monkeypatch) -> None:
    from ocabra.config import settings

    async def fake_publish(channel: str, data: dict) -> None:
        _ = channel, data

    async def fake_set_key(key: str, data: dict, ttl: int | None = None) -> None:
        _ = key, data, ttl

    a1111_calls = 0

    async def fake_get(self, url: str, *args, **kwargs):
        nonlocal a1111_calls
        _ = args, kwargs
        if url.startswith(settings.a1111_base_url.rstrip("/")):
            a1111_calls += 1
        return httpx.Response(200, json={"ok": True}, request=httpx.Request("GET", url))

    async def fake_load(self) -> None:
        state = await self.get_state("a1111")
        assert state is not None
        state.enabled = False

    monkeypatch.setattr("ocabra.core.service_manager.publish", fake_publish)
    monkeypatch.setattr("ocabra.core.service_manager.set_key", fake_set_key)
    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    monkeypatch.setattr(ServiceManager, "_load_persisted_overrides", fake_load)

    manager = ServiceManager()
    await manager.start()

    state = await manager.get_state("a1111")
    assert state is not None
    assert state.enabled is False
    assert state.status == "disabled"
    # start() now calls refresh() for all services including disabled ones,
    # which triggers a health-check probe; the key assertion is that the
    # service is correctly marked as disabled after loading overrides.


@pytest.mark.asyncio
async def test_refresh_disabled_service_marks_external_runtime(monkeypatch) -> None:
    async def fake_publish(channel: str, data: dict) -> None:
        _ = channel, data

    async def fake_set_key(key: str, data: dict, ttl: int | None = None) -> None:
        _ = key, data, ttl

    async def fake_is_running(self, state) -> bool:  # noqa: ANN001
        _ = self, state
        return True

    monkeypatch.setattr("ocabra.core.service_manager.publish", fake_publish)
    monkeypatch.setattr("ocabra.core.service_manager.set_key", fake_set_key)
    monkeypatch.setattr(ServiceManager, "_is_container_running", fake_is_running)

    manager = ServiceManager()
    state = await manager.get_state("a1111")
    assert state is not None
    state.enabled = False

    updated = await manager.refresh("a1111")

    assert updated.enabled is False
    assert updated.status == "disabled"
    assert updated.service_alive is True
    assert updated.runtime_loaded is False
    assert updated.detail is not None
    assert "disabled_but_container_running" in updated.detail


@pytest.mark.asyncio
async def test_set_enabled_stops_running_container_even_if_service_not_marked_alive(monkeypatch) -> None:
    async def fake_publish(channel: str, data: dict) -> None:
        _ = channel, data

    async def fake_set_key(key: str, data: dict, ttl: int | None = None) -> None:
        _ = key, data, ttl

    async def fake_is_running(self, state) -> bool:  # noqa: ANN001
        _ = self, state
        return True

    stop_calls: list[str] = []

    async def fake_stop(self, state) -> None:  # noqa: ANN001
        _ = self
        stop_calls.append(state.service_id)

    monkeypatch.setattr("ocabra.core.service_manager.publish", fake_publish)
    monkeypatch.setattr("ocabra.core.service_manager.set_key", fake_set_key)
    monkeypatch.setattr(ServiceManager, "_is_container_running", fake_is_running)
    monkeypatch.setattr(ServiceManager, "_stop_container", fake_stop)

    manager = ServiceManager()
    state = await manager.get_state("a1111")
    assert state is not None
    state.enabled = True
    state.service_alive = False
    state.runtime_loaded = False

    await manager.set_enabled("a1111", enabled=False)

    assert stop_calls == ["a1111"]


@pytest.mark.asyncio
async def test_slow_unload_of_one_service_does_not_block_another(monkeypatch) -> None:
    """BUG-34: one lock for every service, held across the unload's HTTP call,
    made a stuck service (here comfyui, whose /free never answers) block the
    unload of any other — including the pressure eviction the model load gate
    runs. Locks are per service now."""
    import asyncio

    async def fake_publish(channel: str, data: dict) -> None:
        _ = channel, data

    async def fake_set_key(key: str, data: dict, ttl: int | None = None) -> None:
        _ = key, data, ttl

    stuck = asyncio.Event()
    entered = asyncio.Event()

    async def fake_request(self, method: str, url: str, **kwargs):
        if url.endswith("/free"):
            entered.set()
            await stuck.wait()
        return httpx.Response(200, json={"ok": True}, request=httpx.Request(method, url))

    async def fake_post(self, url: str, *args, **kwargs):
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr("ocabra.core.service_manager.publish", fake_publish)
    monkeypatch.setattr("ocabra.core.service_manager.set_key", fake_set_key)
    monkeypatch.setattr(httpx.AsyncClient, "request", fake_request)
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    manager = ServiceManager()
    for sid in ("comfyui", "a1111"):
        st = await manager.get_state(sid)
        st.enabled = True
        st.service_alive = True
        st.runtime_loaded = True
        st.is_generating = False

    slow = asyncio.create_task(manager.unload("comfyui", reason="pressure"))
    await asyncio.wait_for(entered.wait(), 1)
    try:
        other = await asyncio.wait_for(manager.unload("a1111", reason="pressure"), 1)
        assert other.runtime_loaded is False
    finally:
        stuck.set()
        await slow
    assert (await manager.get_state("comfyui")).runtime_loaded is False


@pytest.mark.asyncio
async def test_failed_unload_still_publishes_and_raises(monkeypatch) -> None:
    published: list[str] = []

    async def fake_publish(channel: str, data: dict) -> None:
        published.append(channel)

    async def fake_set_key(key: str, data: dict, ttl: int | None = None) -> None:
        _ = key, data, ttl

    async def fake_request(self, method: str, url: str, **kwargs):
        return httpx.Response(500, request=httpx.Request(method, url))

    monkeypatch.setattr("ocabra.core.service_manager.publish", fake_publish)
    monkeypatch.setattr("ocabra.core.service_manager.set_key", fake_set_key)
    monkeypatch.setattr(httpx.AsyncClient, "request", fake_request)

    manager = ServiceManager()
    st = await manager.get_state("comfyui")
    st.enabled = True
    st.service_alive = True
    st.runtime_loaded = True
    with pytest.raises(httpx.HTTPStatusError):
        await manager.unload("comfyui", reason="manual")
    assert st.runtime_loaded is True
    assert published
