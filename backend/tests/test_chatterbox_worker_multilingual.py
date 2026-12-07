"""Chatterbox multilingüe: elección del modelo por id e idioma que se le pasa."""

from types import SimpleNamespace

import pytest

from workers.chatterbox_worker import (
    _install_multilingual_token_guard,
    _is_multilingual,
    _language_code,
)


def test_multilingual_is_chosen_by_model_id():
    assert _is_multilingual("chatterbox/ResembleAI/chatterbox-multilingual")
    assert _is_multilingual("chatterbox/chatterbox-mtl")
    assert not _is_multilingual("chatterbox/ResembleAI/chatterbox")
    assert not _is_multilingual("chatterbox/ResembleAI/chatterbox-turbo")


def test_language_names_and_codes_map_to_chatterbox_ids():
    assert _language_code("Spanish") == "es"
    assert _language_code("es") == "es"
    assert _language_code("es-ES") == "es"
    assert _language_code("pt_BR") == "pt"
    assert _language_code("Auto") == "en"
    assert _language_code(None) == "en"


def test_multilingual_guard_drops_every_token_outside_s3gen_vocabulary():
    np = pytest.importorskip("numpy")
    module = SimpleNamespace(drop_invalid_tokens=lambda tokens: tokens[1:-1])
    _install_multilingual_token_guard(module, 6561)

    result = module.drop_invalid_tokens(np.array([6561, 0, 6560, 6925, -1, 23, 6562]))

    assert result.tolist() == [0, 6560, 23]
    # Installing twice must not wrap/log/filter the same call twice.
    guarded = module.drop_invalid_tokens
    _install_multilingual_token_guard(module, 6561)
    assert module.drop_invalid_tokens is guarded


def test_multilingual_guard_refuses_an_entirely_invalid_sequence():
    np = pytest.importorskip("numpy")
    module = SimpleNamespace(drop_invalid_tokens=lambda tokens: tokens)
    _install_multilingual_token_guard(module, 4)

    with pytest.raises(RuntimeError, match="no valid speech tokens"):
        module.drop_invalid_tokens(np.array([4, 8, -1]))


def test_short_reference_is_repeated_for_turbo(tmp_path):
    """Turbo exige ≥5 s de referencia: una de 2 s se repite hasta pasarlos."""
    np = pytest.importorskip("numpy")  # corre en el venv de Chatterbox, no en el de la api
    sf = pytest.importorskip("soundfile")

    from workers.chatterbox_worker import _repeat_to_min_duration

    short = tmp_path / "short.wav"
    sf.write(short, np.random.default_rng(0).uniform(-0.3, 0.3, 32000).astype("float32"), 16000)
    out = _repeat_to_min_duration(str(short), 5.0)
    assert out != str(short)
    assert sf.info(out).duration >= 5.0

    long = tmp_path / "long.wav"
    sf.write(long, np.zeros(16000 * 6, dtype="float32"), 16000)
    assert _repeat_to_min_duration(str(long), 5.0) == str(long)


def test_vram_estimates_match_measured_usage():
    """Estimaciones medidas el 07/12: con 8 GB las peticiones de fondo no
    cabían en la VRAM libre de la 3060."""
    import asyncio

    from ocabra.backends.chatterbox_backend import ChatterboxBackend
    from ocabra.backends.tts_backend import TTSBackend

    cb = ChatterboxBackend.__new__(ChatterboxBackend)
    tts = TTSBackend.__new__(TTSBackend)
    assert asyncio.run(cb.get_vram_estimate_mb("ResembleAI/chatterbox-multilingual")) == 4608
    assert asyncio.run(cb.get_vram_estimate_mb("ResembleAI/chatterbox-turbo")) == 4096
    assert asyncio.run(tts.get_vram_estimate_mb("Qwen/Qwen3-TTS-12Hz-1.7B-Base")) == 5120
