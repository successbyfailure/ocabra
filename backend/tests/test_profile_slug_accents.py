"""Los ids de perfil derivados del nombre transliteran las tildes en vez de
perder la letra («Clonación» daba «clonacin»)."""

from ocabra.core.profile_registry import _ascii


def test_accents_are_transliterated():
    assert _ascii("Qwen3-TTS (clonación)") == "Qwen3-TTS (clonacion)"
    assert _ascii("Chatterbox multilingüe") == "Chatterbox multilingue"
    assert _ascii("Año Ñandú") == "Ano Nandu"
