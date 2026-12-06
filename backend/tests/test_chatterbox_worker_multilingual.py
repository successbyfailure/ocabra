"""Chatterbox multilingüe: elección del modelo por id e idioma que se le pasa."""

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
