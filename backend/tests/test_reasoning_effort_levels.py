"""Niveles de reasoning_effort por plantilla (Qwen 4: low/high/xhigh), 05/12.

Antes oCabra mandaba el «medium» por defecto y llama-server respondía 400; y
un «high» se convertía siempre en «xhigh» (el alias pensado para Qwen 3.5).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ocabra.core import worker_pool as wp
from ocabra.core.inference import reasoning as r

QWEN4 = ("low", "high", "xhigh")
QWEN38 = ("low", "medium", "xhigh")


@pytest.fixture(autouse=True)
def _clean():
    r._TEMPLATE_EFFORT_LEVELS.clear()
    yield
    r._TEMPLATE_EFFORT_LEVELS.clear()


@pytest.mark.parametrize(
    "levels,asked,used",
    [
        (QWEN4, "medium", "high"),  # empate low/high → el superior
        (QWEN4, "high", "high"),
        (QWEN4, "minimal", "low"),
        (QWEN38, "high", "xhigh"),
        (QWEN38, "medium", "medium"),
        (QWEN38, "max", "xhigh"),
    ],
)
def test_nivel_admitido_mas_cercano(levels, asked, used):
    assert r.nearest_effort(asked, levels) == used


def test_aprende_la_lista_del_400_de_llama_server_con_el_json_escapado():
    raw = '{"error":{"code":400,"message":"reasoning_effort \\"medium\\" is not supported by the chat template, supported levels: low, high, xhigh"}}'
    assert r.learn_effort_levels_from_error("llamacpp_mks/q4::0123456789ab", raw) == QWEN4
    # La misma clave para el worker, el id del backend y el modelo base.
    assert r.effort_levels("q4") == QWEN4
    assert r.effort_levels("llamacpp_mks/q4") == QWEN4


def _state(**over):
    return SimpleNamespace(
        model_id="llamacpp_mks/q4", backend_model_id="q4", backend_type="llamacpp_mks",
        capabilities=SimpleNamespace(reasoning=True), extra_config={}, **over,
    )


def test_con_niveles_conocidos_se_manda_el_mas_cercano_y_no_el_alias():
    r.remember_effort_levels("q4", QWEN4)
    for asked, used in (("medium", "high"), ("high", "high"), ("low", "low")):
        body = r.to_backend_body(_state(), {"model": "x", "messages": [], "reasoning_effort": asked})
        assert body["reasoning_effort"] == used
        assert body["chat_template_kwargs"]["reasoning_effort"] == used


def test_sin_niveles_conocidos_sigue_el_alias_de_siempre():
    body = r.to_backend_body(_state(), {"model": "x", "messages": [], "reasoning_effort": "high"})
    assert body["reasoning_effort"] == "xhigh"


def test_el_reintento_reescribe_los_dos_sitios_y_no_insiste_si_no_cambia_nada():
    msg = "reasoning_effort \"medium\" is not supported by the chat template, supported levels: low, high, xhigh"
    body = {"reasoning_effort": "medium", "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"}}
    retry = wp._effort_retry_body("llamacpp_mks/q4::0123456789ab", body, 400, msg)
    assert retry["reasoning_effort"] == "high"
    assert retry["chat_template_kwargs"]["reasoning_effort"] == "high"
    assert wp._effort_retry_body("llamacpp_mks/q4", retry, 400, msg) is None
    assert wp._effort_retry_body("llamacpp_mks/q4", body, 500, msg) is None
