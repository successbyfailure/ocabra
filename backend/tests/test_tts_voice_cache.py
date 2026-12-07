"""Caché de voz de referencia en los workers TTS (Chatterbox y Qwen3-TTS Base).

Corre en el venv de la api, sin torch ni chatterbox: el modelo es un doble que
imita ``generate``/``prepare_conditionals`` y ``create_voice_clone_prompt``.
"""

from __future__ import annotations

import base64
import contextlib
import os
import sys
import types

import pytest

from workers import chatterbox_worker as cw
from workers import tts_worker as tw


@pytest.fixture(autouse=True)
def _fake_torch(monkeypatch):
    fake = types.ModuleType("torch")
    fake.inference_mode = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, "torch", fake)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


# ---------------------------------------------------------------------------
# Chatterbox
# ---------------------------------------------------------------------------


class FakeChatterbox:
    """Como ChatterboxTTS 0.1.7: con ``audio_prompt_path`` prepara ``self.conds``;
    sin él usa los que tenga."""

    def __init__(self) -> None:
        self.conds = {"voice": "default"}
        self.prepared: list[bytes] = []
        self.used: list[object] = []
        self.paths: list[str] = []

    def prepare_conditionals(self, path, exaggeration=0.5):
        with open(path, "rb") as fh:
            data = fh.read()
        self.prepared.append(data)
        self.conds = {"voice": data, "exaggeration": exaggeration}

    def generate(self, text, audio_prompt_path=None, exaggeration=0.5, **kwargs):
        if audio_prompt_path:
            self.paths.append(audio_prompt_path)
            self.prepare_conditionals(audio_prompt_path, exaggeration=exaggeration)
        else:
            assert self.conds is not None
        self.used.append(self.conds)
        return b"wav"


@pytest.fixture
def chatterbox(monkeypatch):
    rt = cw.ChatterboxRuntime()
    rt.model_id = "chatterbox/ResembleAI/chatterbox"
    rt.model = FakeChatterbox()
    rt.default_conds = rt.model.conds
    monkeypatch.setattr(cw, "_tensor_to_wav", lambda wav, sr: wav)
    return rt


def test_chatterbox_hit_skips_preparing_the_voice(chatterbox):
    rt = chatterbox
    for _ in range(3):
        cw._synthesize(rt, "hola", reference_audio=_b64(b"voz-a"))
    assert rt.model.prepared == [b"voz-a"]
    assert rt.model.used == [rt.model.used[0]] * 3
    assert rt.voice_cache.stats() == {"hits": 2, "misses": 1, "size": 1, "max_size": 64}
    # El fichero temporal de la preparación no se queda en disco.
    assert not os.path.exists(rt.model.paths[0])


def test_chatterbox_different_audio_is_a_miss(chatterbox):
    rt = chatterbox
    cw._synthesize(rt, "uno", reference_audio=_b64(b"voz-a"))
    cw._synthesize(rt, "dos", reference_audio=_b64(b"voz-b"))
    cw._synthesize(rt, "tres", reference_audio=_b64(b"voz-a"))
    assert rt.model.prepared == [b"voz-a", b"voz-b"]
    assert [c["voice"] for c in rt.model.used] == [b"voz-a", b"voz-b", b"voz-a"]


def test_chatterbox_exaggeration_does_not_split_the_cache(chatterbox):
    """``generate`` rehace ``emotion_adv`` si la exageración no coincide, así que
    la misma voz con otra exageración reutiliza lo preparado y se le pasa la nueva."""
    rt = chatterbox
    calls = []
    original = rt.model.generate

    def spy(**kwargs):
        calls.append(kwargs.get("exaggeration"))
        return original(**kwargs)

    rt.model.generate = spy
    cw._synthesize(rt, "uno", reference_audio=_b64(b"voz-a"), exaggeration=0.3)
    cw._synthesize(rt, "dos", reference_audio=_b64(b"voz-a"), exaggeration=0.9)
    assert rt.model.prepared == [b"voz-a"]
    assert calls == [0.3, 0.9]


def test_chatterbox_without_reference_uses_the_default_voice(chatterbox):
    """Antes, tras clonar una voz, una petición sin referencia heredaba la clonada."""
    rt = chatterbox
    cw._synthesize(rt, "uno", reference_audio=_b64(b"voz-a"))
    cw._synthesize(rt, "dos")
    assert rt.model.used[-1] == {"voice": "default"}


def test_chatterbox_voice_ref_path_is_hashed_and_kept(chatterbox, tmp_path, monkeypatch):
    rt = chatterbox
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"voz-fichero")
    monkeypatch.setattr(cw, "_is_voice_ref_path_safe", lambda path: True)
    cw._synthesize(rt, "uno", voice_ref=str(ref))
    cw._synthesize(rt, "dos", reference_audio=_b64(b"voz-fichero"))
    assert rt.model.prepared == [b"voz-fichero"]
    assert rt.model.paths == [str(ref)]
    assert ref.exists()  # la referencia del usuario no se borra


def test_chatterbox_failed_generation_is_not_cached(chatterbox):
    rt = chatterbox

    def boom(**kwargs):
        raise ValueError("idioma no soportado")

    rt.model.generate = boom
    with pytest.raises(ValueError):
        cw._synthesize(rt, "uno", reference_audio=_b64(b"voz-a"))
    assert rt.voice_cache.stats()["size"] == 0


def test_chatterbox_turbo_pads_before_preparing(chatterbox, monkeypatch, tmp_path):
    rt = chatterbox
    rt.is_turbo = True
    padded = tmp_path / "padded.wav"

    def fake_pad(path, min_seconds):
        padded.write_bytes(open(path, "rb").read() * 2)
        return str(padded)

    monkeypatch.setattr(cw, "_repeat_to_min_duration", fake_pad)
    cw._synthesize(rt, "uno", reference_audio=_b64(b"corta"))
    cw._synthesize(rt, "dos", reference_audio=_b64(b"corta"))
    assert rt.model.prepared == [b"cortacorta"]
    assert not padded.exists()


def test_voice_cache_evicts_least_recently_used():
    cache = cw.VoiceCache(max_entries=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # «a» pasa a ser la más reciente
    cache.put("c", 3)
    assert cache.get("b") is None
    assert cache.get("a") == 1 and cache.get("c") == 3
    assert cache.stats()["size"] == 2


def test_chatterbox_info_exposes_cache_stats(monkeypatch):
    from fastapi.testclient import TestClient

    app = cw.create_app("chatterbox/ResembleAI/chatterbox", [])
    monkeypatch.setattr(cw.runtime, "voice_cache", cw.VoiceCache())
    body = TestClient(app).get("/info").json()
    assert body["voice_cache"] == {"hits": 0, "misses": 0, "size": 0, "max_size": 64}


# ---------------------------------------------------------------------------
# Qwen3-TTS Base
# ---------------------------------------------------------------------------


class FakeQwen:
    def __init__(self) -> None:
        self.prompts: list[tuple[bytes, str | None, bool]] = []
        self.generated: list[object] = []

    def create_voice_clone_prompt(self, ref_audio, ref_text=None, x_vector_only_mode=False):
        with open(ref_audio, "rb") as fh:
            item = (fh.read(), ref_text, x_vector_only_mode)
        self.prompts.append(item)
        return [item]

    def generate_voice_clone(self, text, language=None, voice_clone_prompt=None, **kwargs):
        assert "ref_audio" not in kwargs
        self.generated.append(voice_clone_prompt)
        return [[0.0, 0.1]], 24000


@pytest.fixture
def qwen(monkeypatch):
    rt = tw.TTSRuntime()
    rt.family = "qwen"
    rt.qwen_type = "base"
    rt.qwen_model = FakeQwen()
    monkeypatch.setattr(tw, "_numpy_to_wav", lambda wav, sr: b"wav")
    return rt


def _qwen(rt, audio: bytes, ref_text: str | None = None) -> bytes:
    return tw._synthesize_qwen(
        rt, "hola", "alloy", 1.0, "Spanish", _b64(audio), ref_text, None, None
    )


def test_qwen_prompt_is_reused(qwen):
    for _ in range(3):
        _qwen(qwen, b"voz-a")
    assert qwen.qwen_model.prompts == [(b"voz-a", None, True)]
    assert all(p is qwen.qwen_model.generated[0] for p in qwen.qwen_model.generated)
    assert qwen.voice_cache.stats()["hits"] == 2


def test_qwen_key_includes_audio_text_and_mode(qwen):
    _qwen(qwen, b"voz-a")
    _qwen(qwen, b"voz-b")
    _qwen(qwen, b"voz-a", "hola qué tal")
    _qwen(qwen, b"voz-a", "otra cosa")
    _qwen(qwen, b"voz-a", "hola qué tal")
    assert qwen.qwen_model.prompts == [
        (b"voz-a", None, True),
        (b"voz-b", None, True),
        (b"voz-a", "hola qué tal", False),
        (b"voz-a", "otra cosa", False),
    ]


def test_qwen_info_exposes_cache_stats():
    from fastapi.testclient import TestClient

    app = tw.create_app("tts/Qwen/Qwen3-TTS-12Hz-1.7B-Base", [])
    body = TestClient(app).get("/info").json()
    assert set(body["voice_cache"]) == {"hits", "misses", "size", "max_size"}


# ---------------------------------------------------------------------------
# GPU rota: el worker se da de baja para que oCabra lo reinicie (06/12)
# ---------------------------------------------------------------------------


def test_cuda_fatal_errors_are_recognised():
    from workers._audio_common import is_cuda_fatal

    assert is_cuda_fatal(RuntimeError("CUDA error: device-side assert triggered"))
    assert not is_cuda_fatal(RuntimeError("Model not loaded"))
    assert not is_cuda_fatal(ValueError("bad reference"))


def test_chatterbox_drops_the_model_after_a_cuda_assert(chatterbox):
    rt = chatterbox

    def broken(**_kwargs):
        raise RuntimeError("CUDA error: device-side assert triggered")

    rt.model.generate = broken
    with pytest.raises(RuntimeError):
        cw._synthesize(rt, "hola")
    assert rt.model is None and "GPU" in (rt.error or "")


def test_chatterbox_keeps_the_model_after_an_ordinary_error(chatterbox):
    rt = chatterbox

    def broken(**_kwargs):
        raise RuntimeError("texto demasiado largo")

    rt.model.generate = broken
    with pytest.raises(RuntimeError):
        cw._synthesize(rt, "hola")
    assert rt.model is not None


def test_chatterbox_poisoned_health_asks_the_caller_to_retry(monkeypatch):
    from fastapi.testclient import TestClient

    app = cw.create_app("chatterbox/ResembleAI/chatterbox-multilingual", [0])
    monkeypatch.setattr(cw.runtime, "model", None)
    monkeypatch.setattr(cw.runtime, "error", "GPU en mal estado")

    response = TestClient(app).get("/health")

    assert response.status_code == 503
    assert response.headers["retry-after"] == str(cw.CUDA_RESTART_RETRY_S)
