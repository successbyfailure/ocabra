"""Autodestilación: aceptar lo que la base acierta y racionalizar lo que falla."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import self_distill as sd  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def _call(city, unit=None, cid="c1"):
    args = {"city": city, **({"unit": unit} if unit else {})}
    return {"id": cid, "type": "function", "function": {"name": "get_weather", "arguments": args}}


def _row(reference):
    return {
        "uid": "u1",
        "category": "parallel",
        "source": "s",
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Tiempo en Bilbao y Sevilla"},
            reference,
        ],
    }


class FakeClient:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, tools, plain):
        self.calls.append((messages, plain))
        return self.replies.pop(0)


def _api(calls=None, content="", reasoning=""):
    msg = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    if calls:
        msg["tool_calls"] = [
            {"id": c["id"], "type": "function",
             "function": {"name": c["function"]["name"], "arguments": json.dumps(c["function"]["arguments"])}}
            for c in calls
        ]  # fmt: skip
    return msg


REF = {
    "role": "assistant",
    "content": "",
    "tool_calls": [_call("Bilbao"), _call("Sevilla", cid="c2")],
}


def test_calls_match_is_order_and_case_insensitive_and_allows_optional_args():
    gen = [_call("sevilla ", "c", "x"), _call("BILBAO", cid="y")]
    assert sd.calls_match(REF["tool_calls"], gen, TOOLS)
    assert not sd.calls_match(REF["tool_calls"], [_call("Bilbao")], TOOLS)
    assert not sd.calls_match(REF["tool_calls"], [_call("Bilbao"), _call("Madrid")], TOOLS)


def test_base_answer_kept_with_its_own_reasoning():
    client = FakeClient(_api([_call("Sevilla"), _call("Bilbao")], reasoning="dos ciudades"))
    example, outcome = sd.distill(_row(REF), client, plain=False)
    assert outcome == "self" and example["thinking"] is True
    last = example["messages"][-1]
    assert last["reasoning_content"] == "dos ciudades"
    assert [c["function"]["arguments"]["city"] for c in last["tool_calls"]] == ["Sevilla", "Bilbao"]
    # La base que no razona también vale (aprende cuándo no pensar).
    client = FakeClient(_api([_call("Sevilla"), _call("Bilbao")]))
    example, _ = sd.distill(_row(REF), client, plain=False)
    assert "reasoning_content" not in example["messages"][-1] and example["thinking"] is True


def test_wrong_answer_is_rationalized_with_the_reference_reply():
    client = FakeClient(
        _api([_call("Bilbao")], reasoning="solo una"),
        _api([_call("Bilbao"), _call("Sevilla")], reasoning="Hay dos ciudades: dos llamadas."),
    )
    example, outcome = sd.distill(_row(REF), client, plain=False)
    assert outcome == "rationalized"
    last = example["messages"][-1]
    assert last["tool_calls"] == REF["tool_calls"]
    assert last["reasoning_content"] == "Hay dos ciudades: dos llamadas."
    # La nota va solo en la petición, nunca en el ejemplo.
    assert "Internal note" in client.calls[1][0][0]["content"]
    assert "Internal note" not in example["messages"][0]["content"]


def test_rationalization_that_mentions_the_note_is_dropped():
    client = FakeClient(
        _api([_call("Bilbao")]),
        _api([_call("Bilbao"), _call("Sevilla")], reasoning="As the internal note says..."),
    )
    assert sd.distill(_row(REF), client, plain=False) == (None, "leak_or_empty")


def test_plain_mode_falls_back_to_reference_without_reasoning():
    client = FakeClient(_api([_call("Bilbao")], reasoning="x"))
    example, outcome = sd.distill(_row(REF), client, plain=True)
    assert outcome == "reference" and example["thinking"] is False
    assert example["messages"][-1] == REF
    assert client.calls[0][1] is True


def test_no_call_reference_accepts_any_text_without_calls():
    ref = {"role": "assistant", "content": "No tengo herramienta para eso."}
    client = FakeClient(_api(content="No puedo hacerlo con estas herramientas."))
    example, outcome = sd.distill(_row(ref), client, plain=False)
    assert outcome == "self"
    client = FakeClient(
        _api([_call("Bilbao")]), _api(content="No puedo.", reasoning="No hay herramienta.")
    )
    assert sd.distill(_row(ref), client, plain=False)[1] == "rationalized"
