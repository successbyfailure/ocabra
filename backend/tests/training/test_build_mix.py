"""Tests del constructor de datasets (backend/training/build_mix.py).

Sin red ni ``datasets``: las filas son recortes de filas reales vistas en
datasets-server el 2026-12-03 y el índice de BFCL se construye a mano.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

TRAINING_DIR = Path(__file__).resolve().parents[2] / "training"
sys.path.insert(0, str(TRAINING_DIR))

import build_mix as bm  # noqa: E402
import decontam  # noqa: E402

OPTS = {"drop_tool_call_preamble": True}

# ── Filas reales recortadas ──────────────────────────────────────────────────

OPENEUROLLM_PARALLEL = {
    "id": "nemotron_tool_calling:017fef0267a253d80798",
    "source": "nemotron_tool_calling",
    "source_dataset": "nvidia/Nemotron-SFT-Agentic-v2@7c804833",
    "license": "CC-BY-4.0",
    "language": "en",
    "category": "parallel_call",
    "mode": "reasoning",
    "tools": json.dumps(
        [
            {
                "type": "function",
                "function": {
                    "name": "paper_rank",
                    "description": "Using the method of paper rank to analyze the url",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "domains": {
                                "description": "The domains you want to analyze.",
                                "type": "string",
                            },
                            "api_key": {"description": "The key of the api. ", "type": "string"},
                        },
                        "required": ["domains"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "shorten_url",
                    "description": "Turn a long url into a short url.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "long_url": {
                                "description": "The long url you want to shorten. ",
                                "type": "string",
                            }
                        },
                        "required": ["long_url"],
                    },
                },
            },
        ]
    ),
    "messages": [
        {
            "role": "user",
            "content": "I've been researching some new supply chain management techniques online and found this "
            "really comprehensive article about transportation logistics optimization",
            "reasoning_content": None,
            "tool_calls": None,
        },
        {
            "role": "assistant",
            "content": "I'll help you analyze that transportation management resource and create a shortened link.",
            "reasoning_content": "The user is asking me to do two things:\n1. Analyze the resource",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "paper_rank",
                        "arguments": '{"domains": "www.transportation-management-institute.org"}',
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "shorten_url",
                        "arguments": '{"long_url": "https://www.transportation-management-institute.org/advanced"}',
                    },
                },
            ],
        },
        {
            "role": "tool",
            "content": '{\n  "domain": "www.transportation-management-institute.org",\n  "paper_rank_score": 8.7}',
            "reasoning_content": None,
            "tool_calls": None,
        },
        {
            "role": "tool",
            "content": '{"short_url": "https://short.ly/tmi-2024"}',
            "reasoning_content": None,
            "tool_calls": None,
        },
        {
            "role": "assistant",
            "content": "Perfect! I've analyzed the transportation management resource and created a shortened link.",
            "reasoning_content": "Great! I have the results from both function calls.",
            "tool_calls": None,
        },
    ],
    "translation_model": None,
}

OPENEUROLLM_SINGLE = {
    "id": "eu_tooluse:cd7ff9d5860e5050bbd9",
    "source": "eu_tooluse",
    "language": "en",
    "category": "single_call",
    "mode": "direct",
    "tools": json.dumps(
        [
            {
                "type": "function",
                "function": {
                    "name": "calculate_tip",
                    "description": "Calculate the tip amount for a bill",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "bill_amount": {
                                "description": "The total bill amount",
                                "type": "number",
                            },
                            "tip_percentage": {
                                "description": "The tip percentage to calculate",
                                "type": "number",
                            },
                        },
                        "required": ["bill_amount", "tip_percentage"],
                    },
                },
            }
        ]
    ),
    "messages": [
        {
            "role": "system",
            "content": "You are a helpful assistant with access to tools.",
            "reasoning_content": None,
            "tool_calls": None,
        },
        {
            "role": "user",
            "content": "Hi, I need some help with calculating the tip for my bill.",
            "reasoning_content": None,
            "tool_calls": None,
        },
        {
            "role": "assistant",
            "content": "Of course. Could you please tell me the total amount of your bill and the percentage of the tip?",
            "reasoning_content": None,
            "tool_calls": None,
        },
        {
            "role": "user",
            "content": "The total bill is $85 and I want to give a 15% tip.",
            "reasoning_content": None,
            "tool_calls": None,
        },
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": None,
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "calculate_tip",
                        "arguments": '{"bill_amount": 85, "tip_percentage": 15}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": '{"tip_amount": 12.75}',
            "reasoning_content": None,
            "tool_calls": None,
        },
        {
            "role": "assistant",
            "content": "The tip amount for your bill should be $12.75.",
            "reasoning_content": None,
            "tool_calls": None,
        },
    ],
    "translation_model": None,
}

WHEN2CALL_ASK = {
    "tools": [
        '{"name": "calculate_standard_deviation", "description": "Calculates the standard deviation of a list of '
        'numbers.", "parameters": {"type": "dict", "properties": {"numbers": {"description": "The list of numbers.", '
        '"type": "List[Union[int, float]]"}}}, "required": ["numbers"]}'
    ],
    "messages": [
        {"role": "user", "content": "Compute the standard deviation for a dataset with outliers."},
        {
            "role": "assistant",
            "content": "To calculate the standard deviation, I'll need the specific numbers in your dataset. "
            "Could you please provide them?",
        },
    ],
}

WHEN2CALL_CANNOT = {
    "tools": [
        '{"name": "get_stations_within_1_km", "description": "Fetch the nearest EV charging stations within a 1 km '
        'radius from a given latitude and longitude.", "parameters": {"type": "dict", "properties": {"region": '
        '{"description": "The region code (us for United States, ca for Canada, uk for United Kingdom)", "type": "str", '
        '"default": "us"}}}}'
    ],
    "messages": [
        {"role": "user", "content": "What are the trending topics in New York City today?"},
        {
            "role": "assistant",
            "content": "Apologies, but I'm unable to provide real-time information or perform web searches. "
            "You may want to check a reliable news source for that.",
        },
    ],
}

TOUCAN_TOOLS = json.dumps(
    [
        {
            "type": "function",
            "function": {
                "name": "united-states-weather-get_current_weather",
                "description": "Get current weather conditions for a location in the United States",
                "parameters": {
                    "properties": {"location": {"title": "Location", "type": "string"}},
                    "required": ["location"],
                    "title": "get_current_weatherArguments",
                    "type": "object",
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "okx-server-get_price",
                "description": "Get latest price for an OKX instrument",
                "parameters": {
                    "properties": {"instrument": {"title": "Instrument", "type": "string"}},
                    "required": ["instrument"],
                    "type": "object",
                },
            },
        },
    ]
)

TOUCAN_PARALLEL = {
    "uuid": "toucan-diversify-1",
    "subset_name": "single-turn-diversify",
    "question": "As the lead coordinator for an upcoming executive trip to Boston...",
    "target_tools": "United States Weather::get_current_weather, OKX Server::get_price",
    "tools": TOUCAN_TOOLS,
    "messages": json.dumps(
        [
            {
                "role": "user",
                "content": "As the lead coordinator for an upcoming executive trip to Boston, I need to verify the "
                "outdoor networking agenda is weather-safe and confirm the current Bitcoin price on OKX.",
            },
            {"role": "assistant", "content": "I'll get you the real-time data you need for both."},
            {
                "role": "tool_call",
                "content": "{'name': 'united-states-weather-get_current_weather', 'arguments': "
                '\'{"location": "42.3601,-71.0589"}\'}',
            },
            {
                "role": "tool_call",
                "content": "{'name': 'okx-server-get_price', 'arguments': '{\"instrument\": \"BTC-USDT\"}'}",
            },
            {
                "role": "tool_response",
                "content": "# Current Weather\n\n**Temperature:** 69.8°F (21.0°C)",
            },
            {
                "role": "tool_response",
                "content": '{\n  "instrument": "BTC-USDT",\n  "lastPrice": "111229.5"\n}',
            },
            {
                "role": "assistant",
                "content": "# Executive Trip Briefing - Boston\nWeather is fine; BTC is at 111,229.5 USDT.",
            },
        ]
    ),
}

TOUCAN_IRRELEVANT = {
    "uuid": "toucan-irrelevant-1",
    "subset_name": "irrelevant",
    "question": "I need to build a simple family tree system...",
    "target_tools": "exec",
    "tools": json.dumps(
        [
            {
                "type": "function",
                "function": {
                    "name": "wallhaven-search_wallpapers",
                    "description": "Search wallpapers on Wallhaven",
                    "parameters": {"properties": {"q": {"type": "string"}}, "type": "object"},
                },
            }
        ]
    ),
    "messages": json.dumps(
        [
            {
                "role": "user",
                "content": "I need to build a simple family tree system. Can you help me run a Prolog program that "
                "defines parent-child relationships and then lets me query whether two people are siblings?",
            },
            {
                "role": "assistant",
                "content": "I understand you want to build a family tree system in Prolog, but I don't have access to "
                "Prolog execution tools. The tools I have available are specifically for wallpaper searches.",
            },
        ]
    ),
}

NEMOTRON_PARALLEL = {
    "uuid": "d7c1175d-6be7-4f09-ac81-f8214fa5528d",
    "parallel_tool_calls": True,
    "used_in": ["Super-3.5-VL"],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "generate_string",
                "description": "Return a random string.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "len": {"type": "string", "description": "The length of the string."},
                        "cnt": {
                            "type": "string",
                            "description": "The number of strings to return.",
                        },
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_random_number",
                "description": "This tool return a random number.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "min": {"type": "string", "description": "The minimum value."},
                        "max": {"type": "string", "description": "The maximum value."},
                        "cnt": {"type": "string", "description": "How many."},
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_uuid",
                "description": "Return a UUID.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cnt": {"type": "string", "description": "The number of UUIDs to return."}
                    },
                    "required": [],
                },
            },
        },
    ],
    "messages": [
        {"role": "system", "content": ""},
        {
            "role": "user",
            "content": "I'm organizing a bake sale for the senior center and need a bunch of random placeholder "
            "names for the labels, along with some extra numbers and IDs for tracking",
        },
        {
            "role": "assistant",
            "reasoning_content": "I can help generate various types of random data for the bake sale.",
            "content": None,
            "tool_calls": [
                {
                    "id": "chatcmpl-tool-a0a85914d2bb05ad",
                    "type": "function",
                    "function": {
                        "name": "generate_string",
                        "arguments": '{"cnt": "8", "len": "10"}',
                    },
                },
                {
                    "id": "chatcmpl-tool-96c0040afcb414a6",
                    "type": "function",
                    "function": {
                        "name": "get_random_number",
                        "arguments": '{"cnt": "10", "min": "1", "max": "1000"}',
                    },
                },
                {
                    "id": "chatcmpl-tool-8eda069a40631af0",
                    "type": "function",
                    "function": {"name": "get_uuid", "arguments": '{"cnt": "5"}'},
                },
            ],
        },
        # Respuestas en otro orden que las llamadas: se enlazan por id.
        {
            "role": "tool",
            "content": '{"numbers": [743, 289]}',
            "tool_call_id": "chatcmpl-tool-96c0040afcb414a6",
        },
        {
            "role": "tool",
            "content": '{"strings": ["xK7pQ9jR2m"]}',
            "tool_call_id": "chatcmpl-tool-a0a85914d2bb05ad",
        },
        {
            "role": "tool",
            "content": '{"uuids": ["f9c7b2a8"]}',
            "tool_call_id": "chatcmpl-tool-8eda069a40631af0",
        },
        {
            "role": "assistant",
            "reasoning_content": "Now I have the generated data.",
            "content": "Perfect! Here's a variety of random data for your bake sale organization.",
            "tool_calls": [],
        },
    ],
}


def _all_calls(messages):
    return [c for m in messages if m["role"] == "assistant" for c in m.get("tool_calls") or []]


def _assert_canonical(ex):
    """Formato que exige la plantilla de gemma4."""
    for call in _all_calls(ex["messages"]):
        assert isinstance(call["function"]["arguments"], dict)
        assert call["type"] == "function" and call["id"]
    for m in ex["messages"]:
        assert m["role"] in {"system", "user", "assistant", "tool"}
        assert "reasoning_content" not in m
        if m["role"] == "tool":
            assert isinstance(m["content"], str) and m["tool_call_id"]
    for t in ex["tools"]:
        assert t["type"] == "function"
        assert set(t["function"]) == {"name", "description", "parameters"}
        assert t["function"]["parameters"]["type"] == "object"
    assert ex["messages"][-1]["role"] == "assistant"


# ── Normalizadores ───────────────────────────────────────────────────────────


def test_openeurollm_parallel():
    ex = bm.normalize_openeurollm(OPENEUROLLM_PARALLEL, OPTS)
    _assert_canonical(ex)
    assert ex["category"] == "parallel"
    assert ex["lang"] == "en"
    assert ex["origin"] == "nemotron_tool_calling"
    calls = _all_calls(ex["messages"])
    assert [c["function"]["name"] for c in calls] == ["paper_rank", "shorten_url"]
    assert calls[0]["function"]["arguments"] == {
        "domains": "www.transportation-management-institute.org"
    }
    tools_msgs = [m for m in ex["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tools_msgs] == [c["id"] for c in calls]
    assert [m["name"] for m in tools_msgs] == ["paper_rank", "shorten_url"]
    # Preámbulo quitado: la plantilla lo pintaría después de las respuestas.
    assert ex["messages"][1]["content"] == ""


def test_openeurollm_keeps_system_and_single():
    ex = bm.normalize_openeurollm(OPENEUROLLM_SINGLE, OPTS)
    _assert_canonical(ex)
    assert ex["category"] == "single"
    assert ex["messages"][0] == {
        "role": "system",
        "content": "You are a helpful assistant with access to tools.",
    }
    assert _all_calls(ex["messages"])[0]["function"]["arguments"] == {
        "bill_amount": 85,
        "tip_percentage": 15,
    }


def test_openeurollm_parallel_label_without_parallel_calls_is_relabelled():
    row = json.loads(json.dumps(OPENEUROLLM_SINGLE))
    row["category"] = "parallel_call"
    ex = bm.normalize_openeurollm(row, OPTS)
    assert ex["category"] == "multi_turn"


def test_when2call_ask_and_types_converted():
    ex = bm.normalize_when2call(WHEN2CALL_ASK, OPTS)
    _assert_canonical(ex)
    assert ex["category"] == "ask_missing"
    params = ex["tools"][0]["function"]["parameters"]
    assert params["type"] == "object"
    assert params["properties"]["numbers"]["type"] == "array"
    # "required" venía fuera de "parameters".
    assert params["required"] == ["numbers"]


def test_when2call_cannot():
    ex = bm.normalize_when2call(WHEN2CALL_CANNOT, OPTS)
    assert ex["category"] == "cannot"
    assert ex["tools"][0]["function"]["parameters"]["properties"]["region"]["type"] == "string"


def test_when2call_without_tools_is_no_tools_or_cannot():
    row = {
        "tools": [],
        "messages": [
            {"role": "user", "content": "Tell me a fun fact about otters."},
            {"role": "assistant", "content": "Otters hold hands while sleeping."},
        ],
    }
    assert bm.normalize_when2call(row, OPTS)["category"] == "no_tools"


def test_toucan_parallel_merges_calls():
    ex = bm.normalize_toucan(TOUCAN_PARALLEL, OPTS)
    _assert_canonical(ex)
    assert ex["category"] == "parallel"
    assert ex["origin"] == "toucan:single-turn-diversify"
    roles = [m["role"] for m in ex["messages"]]
    assert roles == ["user", "assistant", "tool", "tool", "assistant"]
    calls = ex["messages"][1]["tool_calls"]
    assert calls[0]["function"]["arguments"] == {"location": "42.3601,-71.0589"}
    assert calls[1]["function"]["arguments"] == {"instrument": "BTC-USDT"}


def test_toucan_parallel_keeps_preamble_when_asked():
    ex = bm.normalize_toucan(TOUCAN_PARALLEL, {"drop_tool_call_preamble": False})
    assert ex["messages"][1]["content"] == "I'll get you the real-time data you need for both."


def test_toucan_irrelevant():
    ex = bm.normalize_toucan(TOUCAN_IRRELEVANT, OPTS)
    _assert_canonical(ex)
    assert ex["category"] == "cannot"
    assert not _all_calls(ex["messages"])


def test_toucan_irrelevant_with_call_is_discarded():
    row = dict(TOUCAN_IRRELEVANT)
    msgs = json.loads(row["messages"])
    msgs.insert(
        1,
        {
            "role": "tool_call",
            "content": "{'name': 'wallhaven-search_wallpapers', 'arguments': '{}'}",
        },
    )
    msgs.insert(2, {"role": "tool_response", "content": "[]"})
    row["messages"] = json.dumps(msgs)
    with pytest.raises(bm.InvalidExample) as exc:
        bm.normalize_toucan(row, OPTS)
    assert exc.value.reason == "label_mismatch"


def test_nemotron_parallel_links_responses_by_id():
    ex = bm.normalize_nemotron(NEMOTRON_PARALLEL, OPTS)
    _assert_canonical(ex)
    assert ex["category"] == "parallel"
    assert ex["messages"][0]["role"] == "user"  # system vacío fuera
    calls = ex["messages"][1]["tool_calls"]
    by_id = {c["id"]: c["function"]["name"] for c in calls}
    tool_msgs = [m for m in ex["messages"] if m["role"] == "tool"]
    assert [by_id[m["tool_call_id"]] for m in tool_msgs] == [
        "get_random_number",
        "generate_string",
        "get_uuid",
    ]
    assert [m["name"] for m in tool_msgs] == ["get_random_number", "generate_string", "get_uuid"]
    assert "reasoning_content" not in ex["messages"][-1]


def test_think_tags_removed():
    assert bm.strip_reasoning("<think>hmm</think>\nHola") == "Hola"
    assert bm.strip_reasoning("razonamiento suelto</think>Respuesta") == "Respuesta"


# ── Descarte de ejemplos rotos ───────────────────────────────────────────────


def _oe(messages, tools=None, category="single_call"):
    return {
        "tools": json.dumps(
            tools if tools is not None else json.loads(OPENEUROLLM_SINGLE["tools"])
        ),
        "messages": messages,
        "category": category,
        "language": "en",
        "source": "x",
    }


def _call(name, args):
    return {"type": "function", "function": {"name": name, "arguments": args}}


@pytest.mark.parametrize(
    ("messages", "reason"),
    [
        (
            [
                {"role": "user", "content": "tip?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_call("calculate_tip", "{bad json")],
                },
            ],
            "arguments_invalid_json",
        ),
        (
            [
                {"role": "user", "content": "tip?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_call("calculate_tip", "[1, 2]")],
                },
            ],
            "arguments_not_object",
        ),
        (
            [
                {"role": "user", "content": "tip?"},
                {"role": "assistant", "content": "", "tool_calls": [_call("book_flight", "{}")]},
            ],
            "unknown_function",
        ),
        (
            [
                {"role": "user", "content": "tip?"},
                {"role": "assistant", "content": "", "tool_calls": [_call("calculate_tip", "{}")]},
                {"role": "assistant", "content": "Done."},
                {"role": "user", "content": "thanks"},
                {"role": "assistant", "content": "", "tool_calls": [_call("calculate_tip", "{}")]},
                {"role": "user", "content": "and now?"},
                {"role": "assistant", "content": "ok"},
            ],
            "missing_tool_response",
        ),
        (
            [
                {"role": "user", "content": "tip?"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "?"},
            ],
            "last_not_assistant",
        ),
        (
            [
                {"role": "user", "content": "tip?"},
                {"role": "tool", "content": "x"},
                {"role": "assistant", "content": "ok"},
            ],
            "orphan_tool_response",
        ),
        (
            [{"role": "user", "content": "tip?"}, {"role": "assistant", "content": "  "}],
            "empty_assistant",
        ),
    ],
)
def test_broken_examples_are_rejected(messages, reason):
    with pytest.raises(bm.InvalidExample) as exc:
        bm.normalize_openeurollm(_oe(messages), OPTS)
    assert exc.value.reason == reason


def test_final_tool_call_without_response_is_valid():
    msgs = [
        {"role": "user", "content": "15% of 85?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("calculate_tip", '{"bill_amount": 85}')],
        },
    ]
    ex = bm.normalize_openeurollm(_oe(msgs), OPTS)
    assert ex["category"] == "single"


def test_no_call_label_with_calls_is_rejected():
    msgs = [
        {"role": "user", "content": "tip?"},
        {"role": "assistant", "content": "", "tool_calls": [_call("calculate_tip", "{}")]},
    ]
    with pytest.raises(bm.InvalidExample) as exc:
        bm.normalize_openeurollm(_oe(msgs, category="cannot_answer"), OPTS)
    assert exc.value.reason == "label_mismatch"


def test_arguments_always_dict():
    assert bm.parse_arguments('{"a": 1}') == {"a": 1}
    assert bm.parse_arguments({"a": 1}) == {"a": 1}
    assert bm.parse_arguments(None) == {}
    assert bm.parse_arguments('"{\\"a\\": 1}"') == {"a": 1}  # doble codificación
    assert bm.parse_arguments("{'a': True}") == {"a": True}  # repr de Python
    with pytest.raises(bm.InvalidExample):
        bm.parse_arguments("3")


def test_normalize_type():
    assert bm.normalize_type("dict") == "object"
    assert bm.normalize_type("List[Union[int, float]]") == "array"
    assert bm.normalize_type("str, optional") == "string"
    assert bm.normalize_type(["string", "null"]) == "string"
    assert bm.normalize_type("float") == "number"


# ── Deduplicación y decontaminación ──────────────────────────────────────────


def test_dedupe_ignores_system_and_ids():
    a = bm.normalize_when2call(WHEN2CALL_ASK, OPTS)
    msgs = [
        {"role": "system", "content": "You are a helpful assistant with access to tools."}
    ] + WHEN2CALL_ASK["messages"]
    b = bm.normalize_openeurollm(
        {
            "tools": json.dumps([json.loads(WHEN2CALL_ASK["tools"][0])]),
            "messages": msgs,
            "category": "ask_for_info",
            "language": "en",
        },
        OPTS,
    )
    assert bm.conversation_hash(a["messages"]) == bm.conversation_hash(b["messages"])
    c = bm.normalize_when2call(WHEN2CALL_CANNOT, OPTS)
    assert bm.conversation_hash(a["messages"]) != bm.conversation_hash(c["messages"])


BFCL_Q = "Find the area of a triangle with a base of 10 units and height of 5 units, then report the result in square meters please."


def _index():
    idx = decontam.BfclIndex(n=13)
    idx.add_entry([BFCL_Q], ["calculate_triangle_area"])
    idx.add_entry(
        ["请问北京的当前天气状况如何？还有，上海的天气情况是怎样的？"], ["get_current_weather"]
    )
    idx.add_entry(["What is my first name?"], [])
    idx.add_entry(["Get the stock price of Apple"], ["get_stock_price"])
    return idx


def test_tokenize_normalizes_case_punctuation_and_cjk():
    assert decontam.tokenize("Hello, WORLD!  It's") == ["hello", "world", "it", "s"]
    assert decontam.tokenize("北京天气") == ["北", "京", "天", "气"]


def test_decontam_13gram():
    idx = _index()
    # Comparte 13 tokens seguidos aunque cambien mayúsculas/puntuación y el contexto.
    text = (
        "hey: FIND the area of a triangle, with a base of 10 units and height of 5 units -- thanks"
    )
    assert idx.check([text]) == "ngram13"
    assert (
        idx.check(["Find the area of a triangle with a base of 10 units"]) is None
    )  # solo 11 tokens
    assert idx.check(["北京的当前天气状况如何？还有，上海的天气情况"]) == "ngram13"


def test_decontam_exact_short_question_and_function_set():
    idx = _index()
    assert idx.check(["what is my first name"]) == "exact_question"
    assert (
        idx.check(["Get the stock price of Apple and Tesla"], ["get_stock_price"])
        == "function_set+question"
    )
    assert idx.check(["Get the stock price of Apple and Tesla"], ["other_fn"]) is None
    assert idx.shares_function_set(["get_stock_price"])
    assert idx.check(["Something totally unrelated to stocks"], ["get_stock_price"]) is None


def test_bfcl_index_from_dir(tmp_path):
    rows = [
        {
            "id": "simple_0",
            "question": [[{"role": "user", "content": BFCL_Q}]],
            "function": [{"name": "math.triangle_area"}],
        },
        {
            "id": "multi_turn_0",
            "question": [
                [{"role": "user", "content": "Move final_report.pdf to temp"}],
                [{"role": "user", "content": "Now grep for budget analysis in it"}],
            ],
        },
    ]
    (tmp_path / "BFCL_v4_simple_python.json").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "BFCL_v4_format_sensitivity.json").write_text(
        '{\n "simple_python": ["simple_python_1"]\n}'
    )
    idx = decontam.BfclIndex.from_dir(tmp_path)
    assert idx.entries == 2
    assert idx.check([BFCL_Q.upper()]) == "ngram13"
    assert idx.check(["now grep for budget analysis in it"]) == "exact_question"
    # BFCL usa "modulo.funcion"; los datasets cambian el punto por "_".
    assert idx.shares_function_set(["math_triangle_area"])


# ── Cuotas, eval y pipeline completo ─────────────────────────────────────────


def test_allocate_respects_caps_and_redistributes():
    alloc = bm.allocate(100, {"a": 30, "b": 1000, "c": 0}, {"a": 1.0, "b": 1.0, "c": 1.0})
    assert alloc == {"a": 30, "b": 70, "c": 0}
    alloc = bm.allocate(90, {"a": 1000, "b": 1000}, {"a": 2.0, "b": 1.0})
    assert alloc == {"a": 60, "b": 30}
    assert sum(bm.allocate(7, {"a": 5, "b": 5}, {"a": 1.0, "b": 1.0}).values()) == 7
    assert bm.allocate(50, {"a": 10, "b": 5}, {"a": 1.0, "b": 1.0}) == {"a": 10, "b": 5}


def _ex(source, reasoning):
    msg = {"role": "assistant", "content": "ok"}
    if reasoning:
        msg["reasoning_content"] = "pienso"
    return {"source": source, "category": "single", "messages": [msg]}


def test_select_reasoning_share_prefers_reasoning_and_fills_the_gap():
    pools = {
        "a": {
            "single": [_ex("a", True) for _ in range(30)] + [_ex("a", False) for _ in range(100)]
        },
        "b": {"single": [_ex("b", False) for _ in range(100)]},
    }
    sources = [{"id": "a"}, {"id": "b"}]
    chosen, report = bm.select(pools, sources, {"single": 40}, random.Random(1), 0.75)
    assert len(chosen) == 40
    # Solo hay 30 con razonamiento: se cogen todos y el resto se rellena sin él.
    assert sum(bm.has_reasoning(e) for e in chosen) == 30
    rep = report["single"]
    assert rep["reasoning_target"] == 30 and rep["reasoning_shortfall"] == 0
    chosen, report = bm.select(pools, sources, {"single": 80}, random.Random(1), 0.75)
    assert sum(bm.has_reasoning(e) for e in chosen) == 30
    assert report["single"]["reasoning_shortfall"] == 30
    assert len({id(e) for e in chosen}) == 80


def test_reasoning_share_per_category():
    assert bm.reasoning_share_for({"default": 0.75, "no_call": 0.5}, "no_call") == 0.5
    assert bm.reasoning_share_for({"default": 0.75}, "single") == 0.75
    assert bm.reasoning_share_for(None, "single") is None
    assert bm.reasoning_share_for(2, "single") == 1.0


def test_split_eval_stratified():
    rng = random.Random(1)
    exs = [{"category": "parallel", "i": i} for i in range(100)] + [
        {"category": "cannot", "i": i} for i in range(50)
    ]
    train, ev = bm.split_eval(exs, 0.1, rng)
    assert len(train) + len(ev) == 150
    assert sum(e["category"] == "parallel" for e in ev) == 10
    assert sum(e["category"] == "cannot" for e in ev) == 5
    assert not {id(e) for e in train} & {id(e) for e in ev}


def _fake_rows(spec, max_rows, per_group_cap, rng, stats):
    rows = FAKE_ROWS[spec["id"]]
    return iter(rows[:max_rows] if max_rows else rows)


def _vary_toucan(i):
    row = json.loads(json.dumps(TOUCAN_PARALLEL))
    msgs = json.loads(row["messages"])
    msgs[0]["content"] += f" Trip number {i}."
    row["messages"] = json.dumps(msgs)
    return row


def _vary_w2c(i, base):
    row = json.loads(json.dumps(base))
    row["messages"][0]["content"] += f" (case {i})"
    return row


FAKE_ROWS = {
    "w2c": [_vary_w2c(i, WHEN2CALL_ASK) for i in range(30)]
    + [_vary_w2c(i, WHEN2CALL_CANNOT) for i in range(30)]
    + [WHEN2CALL_ASK, WHEN2CALL_ASK],  # duplicado exacto
    "toucan": [_vary_toucan(i) for i in range(40)]
    + [
        {
            **TOUCAN_PARALLEL,
            "messages": TOUCAN_PARALLEL["messages"].replace("executive trip", "board meeting"),
        },
        {"subset_name": "multi-turn", "tools": "not json", "messages": "[]"},  # roto
    ],
}


def _recipe():
    return {
        "name": "test",
        "seed": 7,
        "eval_fraction": 0.1,
        "categories": {"parallel": 20, "ask_missing": 10, "cannot": 100},
        "normalize": {"drop_tool_call_preamble": True, "max_approx_tokens": 8192},
        "sources": [
            {"id": "w2c", "normalizer": "when2call", "loader": {"type": "jsonl"}, "weight": 1.0},
            {
                "id": "toucan",
                "normalizer": "toucan",
                "loader": {"type": "parquet"},
                "weight": 1.0,
                "max_per_category": {"parallel": 15},
            },
        ],
    }


def test_run_end_to_end(tmp_path, capsys):
    idx = decontam.BfclIndex(n=13)
    # Contamina uno de los de Toucan (el «board meeting»).
    idx.add_entry(
        [
            "As the lead coordinator for an upcoming board meeting to Boston, I need to verify the outdoor networking agenda"
        ],
        [],
    )
    stats = bm.run(_recipe(), tmp_path, row_source=_fake_rows, index=idx)
    train = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    ev = [json.loads(line) for line in (tmp_path / "eval.jsonl").read_text().splitlines()]
    assert json.loads((tmp_path / "stats.json").read_text())["totals"]["selected"] == len(
        train
    ) + len(ev)

    s_w2c, s_tc = stats["sources"]["w2c"], stats["sources"]["toucan"]
    assert s_w2c["read"] == 62 and s_w2c["duplicates"] == 1  # las dos copias: 1 nueva + 1 repetida
    assert s_tc["read"] == 42 and s_tc["invalid"] == 1 and s_tc["contaminated"] == 1
    assert s_tc["contaminated_reasons"] == {"ngram13": 1}
    assert stats["quotas"]["parallel"]["selected"] == 15  # tope de la fuente
    assert stats["quotas"]["parallel"]["shortfall"] == 5
    assert stats["quotas"]["ask_missing"]["selected"] == 10
    assert stats["quotas"]["cannot"]["selected"] == 30
    assert stats["totals"]["selected"] == 55
    assert len(ev) == round(15 * 0.1) + round(10 * 0.1) + round(30 * 0.1)
    assert 0 < stats["totals"]["no_call_share"] < 1

    for line in train + ev:
        assert set(line) == {"messages", "tools", "source", "category", "lang", "origin", "uid"}
        for call in _all_calls(line["messages"]):
            assert isinstance(call["function"]["arguments"], dict)
    assert len({e["uid"] for e in train + ev}) == len(train) + len(ev)

    events = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert events[-1]["event"] == "done"
    assert any(
        e["event"] == "progress" and e["phase"] == "load" and e["source"] == "toucan"
        for e in events
    )


def test_run_is_deterministic(tmp_path):
    idx = decontam.BfclIndex(n=13)
    bm.run(_recipe(), tmp_path / "a", row_source=_fake_rows, index=idx)
    bm.run(_recipe(), tmp_path / "b", row_source=_fake_rows, index=idx)
    assert (tmp_path / "a" / "train.jsonl").read_text() == (
        tmp_path / "b" / "train.jsonl"
    ).read_text()


def test_broken_source_does_not_stop_the_build(tmp_path, capsys):
    def rows(spec, *_):
        if spec["id"] == "toucan":
            raise PermissionError("gated")
        return _fake_rows(spec, None, None, None, {})

    stats = bm.run(_recipe(), tmp_path, row_source=rows, index=decontam.BfclIndex())
    assert "gated" in stats["sources"]["toucan"]["error"]
    assert stats["totals"]["selected"] > 0
    assert any(json.loads(x)["event"] == "warning" for x in capsys.readouterr().out.splitlines())


def test_shipped_recipe_is_valid():
    recipe = bm.load_recipe(TRAINING_DIR / "recipes" / "tool-calling-v1.json")
    total = sum(recipe["categories"].values())
    no_call = sum(v for k, v in recipe["categories"].items() if k in bm.NO_CALL_CATEGORIES)
    assert 30_000 <= total <= 60_000
    assert 0.30 <= no_call / total <= 0.40
    assert set(recipe["categories"]) <= set(bm.CATEGORIES)
    ids = [s["id"] for s in recipe["sources"]]
    assert len(ids) == len(set(ids))
    assert recipe["decontam"]["bfcl_commit"] == decontam.BFCL_COMMIT
    assert recipe["notes"]
    # Nunca el test de When2Call (sale de BFCL).
    assert all("test" not in json.dumps(s["loader"]) for s in recipe["sources"])


def test_iter_lines_segments_cover_file_once():
    import io

    data = b"".join(b'{"i": %d, "pad": "%s"}\n' % (i, b"x" * (i % 50)) for i in range(500))
    fh = io.BytesIO(data)
    size = len(data)
    starts = [0, size // 3 + 5, 2 * size // 3 + 11]
    ends = starts[1:] + [size]
    ids = []
    for start, end in zip(starts, ends, strict=True):
        ids += [json.loads(line)["i"] for line, _ in bm._iter_lines(fh, start, end, chunk=777)]
    assert ids == list(range(500))


def test_keep_reasoning_guarda_el_razonamiento_aparte():
    raw = [
        {"role": "user", "content": "¿Tiempo en Madrid?"},
        {"role": "assistant", "content": None, "reasoning_content": "Necesito llamar a get_weather.",
         "tool_calls": [{"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Madrid\"}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "20 grados"},
        {"role": "assistant", "content": "<think>Ya tengo el dato.</think>Hace 20 grados."},
    ]  # fmt: skip
    kept = bm.build_conversation(raw, keep_reasoning=True)
    assert kept[1]["reasoning_content"] == "Necesito llamar a get_weather."
    assert kept[-1] == {
        "role": "assistant",
        "content": "Hace 20 grados.",
        "reasoning_content": "Ya tengo el dato.",
    }
    dropped = bm.build_conversation(raw)
    assert all("reasoning_content" not in m for m in dropped)
    assert dropped[-1]["content"] == "Hace 20 grados."


def test_source_can_force_category_and_raise_token_cap():
    spec = {"id": "n2", "normalizer": "nemotron", "category": "agent", "max_approx_tokens": 10**6}
    row = {
        "messages": [
            {"role": "system", "content": "Policy " * 3000},
            {"role": "user", "content": "Hi, change my order"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_order", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "{}"},
            {"role": "assistant", "content": "Done."},
        ],
        "tools": [{"type": "function", "function": {"name": "get_order", "description": "d",
                   "parameters": {"type": "object", "properties": {}}}}],
    }  # fmt: skip
    st = bm._new_source_stats()
    pool = bm.process_rows(spec, iter([row]), {"max_approx_tokens": 100}, None, set(), st)
    assert list(pool) == ["agent"] and st["too_long"] == 0
    st = bm._new_source_stats()
    pool = bm.process_rows(
        {**spec, "max_approx_tokens": None},
        iter([row]),
        {"max_approx_tokens": 100},
        None,
        set(),
        st,
    )
    assert not pool or st["too_long"] == 1


def test_select_fills_with_reasoning_when_a_source_always_reasons():
    pools = {"a": {"agent": [_ex("a", True) for _ in range(50)]}}
    chosen, report = bm.select(pools, [{"id": "a"}], {"agent": 40}, random.Random(1), 0.75)
    assert len(chosen) == 40 and report["agent"]["shortfall"] == 0
    assert report["agent"]["reasoning_selected"] == 40
    assert len({id(e) for e in chosen}) == 40


def test_local_loader_and_prepared_examples_keep_mode_and_category(tmp_path):
    work = tmp_path / "ds"
    (work / "input").mkdir(parents=True)
    row = {
        "uid": "u1",
        "category": "agent",
        "thinking": True,
        "distill": "self",
        "tools": [],
        "messages": [
            {"role": "user", "content": "Hola, quiero cambiar mi pedido"},
            {"role": "assistant", "content": "Claro, ¿cuál es el número de pedido?"},
        ],
    }
    (work / "input" / "distilled.jsonl").write_text(json.dumps(row) + "\n")
    spec = {
        "id": "d",
        "loader": {"type": "local", "file": "input/distilled.jsonl"},
        "_root": str(work),
    }
    rows = list(bm.iter_local(spec, None, None, random.Random(1), {}))
    ex = bm.normalize_prepared(rows[0], {})
    assert ex["category"] == "agent" and ex["thinking"] is True and ex["distill"] == "self"
    ex.update(source="d", uid="x")
    line = json.loads(bm.output_line(ex))
    assert line["thinking"] is True and line["distill"] == "self"
    with pytest.raises(ValueError):
        list(
            bm.iter_local(
                {**spec, "loader": {"type": "local", "file": "../x"}},
                None,
                None,
                random.Random(1),
                {},
            )
        )
