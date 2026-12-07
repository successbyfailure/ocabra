"""Chatterbox multilingüe: elección del modelo por id e idioma que se le pasa."""

import pytest

from workers.chatterbox_worker import _is_multilingual, _language_code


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
