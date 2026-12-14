"""Clase de petición «de fondo» frente a la VRAM (core/background_requests.py).

Con el mundo falso de ``vram_world`` (3060 de 12 GB + 3090 de 24 GB, el
``GPUManager`` y el ``GPUScheduler`` reales): una carga hecha por una petición
de fondo nunca expulsa ni encoge nada, se coloca en la GPU con más VRAM libre
sin lock de servicio y, si no cabe, deja el modelo como estaba. Las cargas
interactivas no cambian.

Todo eso vale mientras haya tráfico interactivo (el fixture ``background`` lo
simula). Sin ninguno, la de fondo carga como una interactiva (0.208.0).
"""

from __future__ import annotations

import pytest

from ocabra.config import settings
from ocabra.core.background_requests import (
    BACKGROUND,
    BACKGROUND_EVICT_IDLE_S,
    current_request_class,
)
from ocabra.core.model_manager import LoadPolicy, ModelStatus
from ocabra.core.scheduler import InsufficientVRAMError
from tests.core.vram_world import GPU_3060, GPU_3090, Env, assert_quiescent

#: Uso reciente: por debajo de ``BACKGROUND_EVICT_IDLE_S``.
RECENT_S = 300


@pytest.fixture(autouse=True)
def _fast_drains(monkeypatch):
    monkeypatch.setattr(settings, "pressure_eviction_drain_timeout_s", 1)
    monkeypatch.setattr(settings, "max_drain_timeout_s", 5)


@pytest.fixture
def env():
    with Env(publish_lag_s=0.05) as e:
        yield e


@pytest.fixture
def background(monkeypatch):
    """Petición de fondo con tráfico interactivo en curso en otro sitio."""
    from ocabra.core import background_requests

    monkeypatch.setattr(background_requests, "interactive_traffic", lambda _mm: True)
    token = current_request_class.set(BACKGROUND)
    try:
        yield
    finally:
        current_request_class.reset(token)


async def _crowded_3090(env: Env, warm_idle_s: int = 1_000) -> None:
    """3060 llena con un PIN duro; en la 3090, expulsables que no dejan sitio.

    Las de fondo usan ``warm_idle_s`` por debajo de ``BACKGROUND_EVICT_IDLE_S``:
    desde la 0.186.7 un on_demand/warm ocioso más tiempo sí lo pueden descargar.
    """
    await env.resident("whisper", 11_500, [GPU_3060], policy=LoadPolicy.PIN, pin_permanent=True)
    await env.resident("od", 8_000, [GPU_3090], last_used_s_ago=10)
    await env.resident(
        "warm", 8_000, [GPU_3090], policy=LoadPolicy.WARM, last_used_s_ago=warm_idle_s
    )


async def test_carga_de_fondo_sin_sitio_no_expulsa_y_deja_el_modelo_como_estaba(env, background):
    await _crowded_3090(env, warm_idle_s=RECENT_S)
    env.configure("tts", 10_000, preferred_gpu=GPU_3090)
    with pytest.raises(InsufficientVRAMError):
        await env.mm.load("tts")
    assert env.backend.unloads == []
    assert env.status("od") == env.status("warm") == ModelStatus.LOADED
    # Ni ERROR ni alerta: es lo esperado para una de fondo.
    assert env.status("tts") == ModelStatus.CONFIGURED
    assert env.mm._states["tts"].error_message is None
    assert env.mm.background_load_gave_up("tts")
    assert_quiescent(env)


async def test_de_fondo_descarga_un_warm_ocioso_mas_de_15_min(env, background):
    """0.186.7: un warm sin peticiones desde hace más de BACKGROUND_EVICT_IDLE_S
    sí lo descarga una carga de fondo (el on_demand reciente y el PIN, no)."""
    await _crowded_3090(env, warm_idle_s=BACKGROUND_EVICT_IDLE_S + 100)
    env.configure("tts", 10_000, preferred_gpu=GPU_3090)
    await env.mm.load("tts")
    assert env.backend.unloads == ["warm"]
    assert env.status("od") == ModelStatus.LOADED
    assert env.status("tts") == ModelStatus.LOADED


async def test_sin_trafico_interactivo_la_de_fondo_hace_sitio_como_una_interactiva(env):
    """0.208.0: sin nadie a quien ceder el turno, la carga de fondo expulsa
    como una interactiva (antes esperaba para siempre tras un PIN ocioso)."""
    await _crowded_3090(env, warm_idle_s=RECENT_S)
    env.configure("tts", 10_000, preferred_gpu=GPU_3090)
    token = current_request_class.set(BACKGROUND)
    try:
        await env.mm.load("tts")
    finally:
        current_request_class.reset(token)
    assert env.status("tts") == ModelStatus.LOADED
    assert env.backend.unloads
    assert_quiescent(env)


async def test_la_misma_carga_interactiva_si_hace_sitio(env):
    """Invariante: la clase interactiva sigue expulsando como siempre."""
    await _crowded_3090(env)
    env.configure("tts", 10_000, preferred_gpu=GPU_3090)
    await env.mm.load("tts")
    assert env.backend.unloads == ["od"]
    assert env.status("tts") == ModelStatus.LOADED
    assert not env.mm.background_load_gave_up("tts")


async def test_colocacion_forzada_de_fondo_tampoco_expulsa(env, background):
    await _crowded_3090(env, warm_idle_s=RECENT_S)
    env.configure("tts", 10_000, extra_config={"_runtime": {"gpu_indices": [GPU_3090]}})
    with pytest.raises(InsufficientVRAMError):
        await env.mm.load("tts")
    assert env.backend.unloads == []
    assert_quiescent(env)


async def test_de_fondo_va_a_la_gpu_con_mas_hueco_e_interactiva_a_la_preferida(env, background):
    env.configure("tts", 4_000, preferred_gpu=GPU_3060)
    await env.mm.load("tts")
    assert env.mm._states["tts"].current_gpu == [GPU_3090]


async def test_interactiva_respeta_preferred_gpu(env):
    env.configure("tts", 4_000, preferred_gpu=GPU_3060)
    await env.mm.load("tts")
    assert env.mm._states["tts"].current_gpu == [GPU_3060]


async def test_de_fondo_evita_la_gpu_con_lock_de_servicio(env, background):
    await env.gpu.lock_vram(GPU_3090, 1_000, "service:wakeword-x")
    env.configure("tts", 4_000)
    await env.mm.load("tts")
    assert env.mm._states["tts"].current_gpu == [GPU_3060]


async def test_de_fondo_no_encoge_ni_expulsa_por_los_atajos(env, background):
    """Los pasos que hacen sitio fuera de la admisión también se niegan."""
    await _crowded_3090(env)
    mm = env.mm
    assert await mm._evict_one("x", "od", gpu_index=GPU_3090, needed_mb=1, reason="t") is None
    assert await mm._evict_last_resort_for_space("x", GPU_3090, 8_000) == 0
    assert await mm._try_shrink_for_space("od", GPU_3090, 1_000) == 0
    assert await mm._shrink_candidate_for_load("od", GPU_3090, 1_000) is False
    assert await mm._evict_cheap_then_shrink("x", GPU_3090, 1_000) is False
    assert await mm.evict_for_whisper("whisper", needed_mb=1_000) is False
    assert await mm.release_vision_by_reload("od", None) is False
    assert env.backend.unloads == []
