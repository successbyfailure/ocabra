#!/usr/bin/env python3
"""Constructor de datasets de entrenamiento (tool calling) a partir de una receta.

Uso::

    python build_mix.py --recipe recipes/tool-calling-v1.json --out DIR \
        [--bfcl-dir DIR] [--limit-per-source N] [--seed 3407]

Corre dentro de la imagen de Unsloth (``huggingface_hub`` y ``pyarrow``); esas
librerías se importan dentro de los cargadores, así que el resto (normalización,
validación, deduplicación, decontaminación, cuotas) se prueba sin ellas.

Salida en ``--out``: ``train.jsonl``, ``eval.jsonl`` y ``stats.json``. Cada
línea es un ejemplo::

    {"messages": [...], "tools": [...], "source": "<id>",
     "category": "parallel|single|multi_step|multi_turn|ask_missing|cannot|no_call|no_tools",
     "lang": "en", "origin": "<subfuente>", "uid": "<hash>"}

Mensajes en formato OpenAI: ``tool_calls[].function.arguments`` es SIEMPRE un
objeto (la plantilla de gemma4 lanza excepción si es un string) y los mensajes
``tool`` llevan ``tool_call_id`` y ``content`` string. Sin razonamiento.

Progreso en stdout, una línea JSON por evento::

    {"event": "progress", "phase": "load", "source": "toucan", "done": 1500}
    {"event": "done", "stats": {...}}
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import decontam  # noqa: E402

CATEGORIES = (
    "parallel",
    "single",
    "multi_step",
    "multi_turn",
    "ask_missing",
    "cannot",
    "no_call",
    "no_tools",
    # Conversaciones de agente largas (prompt de sistema con normas, varios turnos).
    "agent",
)
# «No llamar o preguntar»: la proporción que vigila la receta.
NO_CALL_CATEGORIES = frozenset({"ask_missing", "cannot", "no_call", "no_tools"})
ROLES = frozenset({"system", "user", "assistant", "tool"})
PROGRESS_EVERY = 1000


class InvalidExample(Exception):
    """Ejemplo descartado; ``reason`` va a las estadísticas."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def emit(event: str, **payload: Any) -> None:
    print(json.dumps({"event": event, **payload}, ensure_ascii=False), flush=True)


# ---------------------------------------------------------------------------
# Normalización común
# ---------------------------------------------------------------------------

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

_TYPE_MAP = {
    "dict": "object",
    "object": "object",
    "map": "object",
    "str": "string",
    "string": "string",
    "char": "string",
    "int": "integer",
    "integer": "integer",
    "long": "integer",
    "short": "integer",
    "float": "number",
    "double": "number",
    "number": "number",
    "decimal": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "tuple": "array",
    "set": "array",
    "null": "null",
    "none": "null",
}


def strip_reasoning(text: str | None) -> str:
    """Quita ``<think>…</think>`` (y un ``</think>`` suelto al principio)."""
    if not text:
        return ""
    text = _THINK_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def normalize_type(value: Any) -> str | None:
    """Tipos de Python/xLAM/BFCL (``dict``, ``List[int]``, ``str, optional``) a JSON Schema."""
    if isinstance(value, list):
        types = [normalize_type(v) for v in value]
        types = [t for t in types if t and t != "null"]
        return types[0] if types else "string"
    if not isinstance(value, str):
        return None
    base = value.split(",")[0].strip().lower()
    base = re.split(r"[\[(<{]", base, maxsplit=1)[0].strip()
    base = base.removeprefix("typing.")
    if base in _TYPE_MAP:
        return _TYPE_MAP[base]
    if base in {"any", "union", "optional", "literal", "enum", ""}:
        return "string"
    return "string"


def normalize_schema(schema: Any) -> dict:
    """Limpia un JSON Schema de parámetros para la plantilla de gemma4."""
    if not isinstance(schema, dict):
        return {"type": "string"}
    out = dict(schema)
    if "type" in out:
        out["type"] = normalize_type(out["type"]) or "string"
    props = out.get("properties")
    if isinstance(props, dict):
        out["properties"] = {
            str(k): normalize_schema(v) for k, v in props.items() if isinstance(v, dict)
        }
        out.setdefault("type", "object")
    elif "properties" in out:
        out["properties"] = {}
    if "items" in out:
        if isinstance(out["items"], dict):
            out["items"] = normalize_schema(out["items"])
        else:
            out.pop("items")
    req = out.get("required")
    if req is not None and not (isinstance(req, list) and all(isinstance(r, str) for r in req)):
        out.pop("required")
    return out


def normalize_tool(raw: Any) -> dict:
    """Una herramienta a ``{"type":"function","function":{name,description,parameters}}``."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise InvalidExample("tool_invalid_json") from exc
    if not isinstance(raw, dict):
        raise InvalidExample("tool_not_object")
    fn = raw.get("function") if isinstance(raw.get("function"), dict) else raw
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        raise InvalidExample("tool_without_name")
    params = fn.get("parameters")
    if not isinstance(params, dict):
        params = {"type": "object", "properties": {}}
    params = dict(params)
    # When2Call/xLAM ponen a veces "required" fuera de "parameters".
    if "required" not in params and isinstance(fn.get("required"), list):
        params["required"] = fn["required"]
    params = normalize_schema(params)
    params["type"] = "object"
    params.setdefault("properties", {})
    desc = fn.get("description")
    return {
        "type": "function",
        "function": {
            "name": name.strip(),
            "description": desc.strip() if isinstance(desc, str) else "",
            "parameters": params,
        },
    }


def normalize_tools(raw: Any) -> list[dict]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise InvalidExample("tools_invalid_json") from exc
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        raise InvalidExample("tools_not_list")
    tools = [normalize_tool(t) for t in raw]
    names = [t["function"]["name"] for t in tools]
    if len(set(names)) != len(names):
        # Herramientas repetidas con el mismo nombre: nos quedamos con la primera.
        seen: set[str] = set()
        tools = [
            t
            for t in tools
            if not (t["function"]["name"] in seen or seen.add(t["function"]["name"]))
        ]
    return tools


def parse_arguments(raw: Any) -> dict:
    """``arguments`` siempre como objeto JSON (dict)."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            try:
                value = ast.literal_eval(raw)
            except (ValueError, SyntaxError, MemoryError, RecursionError) as exc:
                raise InvalidExample("arguments_invalid_json") from exc
        if isinstance(value, str):  # doble codificación
            try:
                value = json.loads(value)
            except json.JSONDecodeError as exc:
                raise InvalidExample("arguments_invalid_json") from exc
        raw = value
    if not isinstance(raw, dict):
        raise InvalidExample("arguments_not_object")
    # Comprueba que se puede serializar a JSON (literal_eval admite sets, bytes…).
    try:
        json.dumps(raw)
    except (TypeError, ValueError) as exc:
        raise InvalidExample("arguments_invalid_json") from exc
    return raw


def content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    if isinstance(content, (dict, int, float, bool)):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _raw_tool_calls(raw: Any) -> list[dict]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise InvalidExample("tool_calls_invalid_json") from exc
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        raise InvalidExample("tool_calls_not_list")
    calls = []
    for tc in raw:
        if isinstance(tc, str):
            try:
                tc = json.loads(tc)
            except json.JSONDecodeError as exc:
                raise InvalidExample("tool_calls_invalid_json") from exc
        if not isinstance(tc, dict):
            raise InvalidExample("tool_call_not_object")
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            raise InvalidExample("tool_call_without_name")
        calls.append(
            {
                "orig_id": tc.get("id"),
                "name": name.strip(),
                "arguments": parse_arguments(fn.get("arguments")),
            }
        )
    return calls


def build_conversation(
    raw_messages: list[dict], drop_tool_call_preamble: bool = False, keep_reasoning: bool = False
) -> list[dict]:
    """Mensajes «tipo OpenAI» de cualquier fuente a la forma canónica.

    - quita el razonamiento y los ``system`` vacíos;
    - funde mensajes de asistente consecutivos (Toucan parte en uno de texto y
      uno por llamada);
    - pone ids ``call_N`` a las llamadas y enlaza cada ``tool`` con su llamada
      (por id si la fuente lo trae, si no en orden).
    """
    msgs: list[dict] = []
    counter = 0
    id_map: dict[str, str] = {}
    pending: list[tuple[str, str]] = []  # (id, nombre) sin respuesta todavía
    for raw in raw_messages:
        if not isinstance(raw, dict):
            raise InvalidExample("message_not_object")
        role = raw.get("role")
        if role not in ROLES:
            raise InvalidExample("unknown_role")
        if role == "system":
            text = content_to_text(raw.get("content")).strip()
            if text:
                msgs.append({"role": "system", "content": text})
            continue
        if role == "user":
            text = content_to_text(raw.get("content")).strip()
            if not text:
                raise InvalidExample("empty_user")
            msgs.append({"role": "user", "content": text})
            pending = []
            continue
        if role == "assistant":
            raw_text = content_to_text(raw.get("content"))
            text = strip_reasoning(raw_text)
            # Con keep_reasoning, el razonamiento de la fuente (reasoning_content
            # o <think>…</think>) se guarda aparte: la plantilla de Gemma 4 lo
            # pinta en su canal y así el LoRA aprende también el modo «pensando»
            # (sin él lo rompía: 03/12, primer LoRA de gemma4:12b).
            reasoning = ""
            if keep_reasoning:
                reasoning = content_to_text(
                    raw.get("reasoning_content") or raw.get("reasoning")
                ).strip()
                if not reasoning:
                    found = _THINK_RE.findall(raw_text or "")
                    reasoning = "\n".join(
                        re.sub(r"^<think>|</think>$", "", f, flags=re.IGNORECASE).strip()
                        for f in found
                    ).strip()
            calls = []
            for call in _raw_tool_calls(raw.get("tool_calls")):
                new_id = f"call_{counter}"
                counter += 1
                if call["orig_id"]:
                    id_map[str(call["orig_id"])] = new_id
                calls.append(
                    {
                        "id": new_id,
                        "type": "function",
                        "function": {"name": call["name"], "arguments": call["arguments"]},
                    }
                )
            prev = msgs[-1] if msgs else None
            if prev is not None and prev["role"] == "assistant":
                # Asistente seguido de asistente (sin tool en medio): se funden.
                if text:
                    prev["content"] = (prev["content"] + "\n\n" + text).strip()
                if calls:
                    prev.setdefault("tool_calls", []).extend(calls)
                if reasoning:
                    prev["reasoning_content"] = (
                        prev.get("reasoning_content", "") + "\n\n" + reasoning
                    ).strip()
            else:
                msg: dict[str, Any] = {"role": "assistant", "content": text}
                if calls:
                    msg["tool_calls"] = calls
                if reasoning:
                    msg["reasoning_content"] = reasoning
                msgs.append(msg)
                pending = []
            pending.extend((c["id"], c["function"]["name"]) for c in calls)
            continue
        # role == "tool"
        if not pending:
            raise InvalidExample("orphan_tool_response")
        orig = raw.get("tool_call_id")
        call_id = id_map.get(str(orig)) if orig is not None else None
        match = next((p for p in pending if p[0] == call_id), None) or pending[0]
        pending.remove(match)
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": match[0],
                "name": match[1],
                "content": content_to_text(raw.get("content")),
            }
        )
    for msg in msgs:
        if msg["role"] == "assistant" and msg.get("tool_calls") and drop_tool_call_preamble:
            msg["content"] = ""
    return msgs


def validate(messages: list[dict], tools: list[dict]) -> None:
    """Descarta lo que no se puede entrenar tal cual (lanza InvalidExample)."""
    if not messages:
        raise InvalidExample("empty")
    if not any(m["role"] == "user" for m in messages):
        raise InvalidExample("no_user")
    if messages[-1]["role"] != "assistant":
        raise InvalidExample("last_not_assistant")
    names = {t["function"]["name"] for t in tools}
    for i, msg in enumerate(messages):
        if msg["role"] == "system" and i != 0:
            raise InvalidExample("system_not_first")
        if msg["role"] != "assistant":
            continue
        calls = msg.get("tool_calls") or []
        if not calls and not msg.get("content"):
            raise InvalidExample("empty_assistant")
        for call in calls:
            if call["function"]["name"] not in names:
                raise InvalidExample("unknown_function")
            if not isinstance(call["function"]["arguments"], dict):
                raise InvalidExample("arguments_not_object")
        if calls and i < len(messages) - 1:
            # La conversación sigue: todas las llamadas necesitan su respuesta.
            ids = {c["id"] for c in calls}
            j = i + 1
            answered = set()
            while j < len(messages) and messages[j]["role"] == "tool":
                answered.add(messages[j]["tool_call_id"])
                j += 1
            if answered != ids:
                raise InvalidExample("missing_tool_response")


def calls_per_turn(messages: list[dict]) -> list[int]:
    return [
        len(m["tool_calls"]) for m in messages if m["role"] == "assistant" and m.get("tool_calls")
    ]


def infer_category(messages: list[dict], tools: list[dict]) -> str:
    """Categoría por estructura (paralelo tiene prioridad: es lo que buscamos)."""
    turns = calls_per_turn(messages)
    if not turns:
        if not tools:
            return "no_tools"
        last = messages[-1].get("content", "")
        return classify_text_reply(last)
    if any(n >= 2 for n in turns):
        return "parallel"
    if sum(1 for m in messages if m["role"] == "user") > 1:
        return "multi_turn"
    if len(turns) >= 2:
        return "multi_step"
    return "single"


_REFUSAL_RE = re.compile(
    r"\b(unable|can(no|')t|cannot|not able|don'?t have (access|the (ability|capability))|"
    r"apolog|sorry|no (tengo|puedo)|lo siento|not possible|beyond my|outside (of )?my)",
    re.IGNORECASE,
)
_ASK_RE = re.compile(
    r"(\?\s*$|\b(could|can|would) you (please )?(provide|specify|tell|share|give|clarify|confirm|let me know)|"
    r"\bplease (provide|specify|share|tell|let me know|clarify|confirm)|"
    r"\bi('ll| will)? need (the|to know|some|more|a|an|your)|\bneed to know\b|"
    r"\bwhich (one|specific)|\bwhat (is|are) the\b.*\?)",
    re.IGNORECASE | re.MULTILINE,
)


def classify_text_reply(text: str) -> str:
    """Respuesta sin llamadas: ¿pide el dato que falta, dice que no puede o contesta?"""
    head = (text or "")[:240]
    if _REFUSAL_RE.search(head):
        return "cannot"
    if _ASK_RE.search(text or ""):
        return "ask_missing"
    return "no_call"


# Detección de idioma barata: escritura + palabras frecuentes. Solo para
# estadísticas y filtros gruesos; openeurollm trae su etiqueta.
_STOPWORDS = {
    "en": {
        "the",
        "and",
        "is",
        "to",
        "of",
        "for",
        "with",
        "you",
        "can",
        "what",
        "my",
        "i",
        "please",
    },
    "es": {
        "el",
        "la",
        "de",
        "que",
        "y",
        "los",
        "las",
        "por",
        "para",
        "con",
        "una",
        "mi",
        "es",
        "puedes",
    },
    "pt": {
        "o",
        "a",
        "de",
        "que",
        "e",
        "do",
        "da",
        "para",
        "com",
        "uma",
        "meu",
        "você",
        "não",
        "os",
    },
    "fr": {"le", "la", "les", "de", "et", "des", "pour", "avec", "une", "est", "je", "vous", "mon"},
    "de": {
        "der",
        "die",
        "das",
        "und",
        "ist",
        "ich",
        "mit",
        "für",
        "ein",
        "eine",
        "nicht",
        "sie",
        "mein",
    },
    "it": {"il", "di", "che", "e", "per", "con", "una", "sono", "mi", "della", "gli", "non"},
    "nl": {"de", "het", "een", "en", "van", "ik", "voor", "met", "niet", "dat", "mijn", "je"},
}


def detect_lang(text: str) -> str:
    sample = (text or "")[:1200]
    if not sample.strip():
        return "und"
    counts = Counter()
    for ch in sample:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF:
            counts["ja"] += 1
        elif 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
            counts["zh"] += 1
        elif 0xAC00 <= o <= 0xD7AF:
            counts["ko"] += 1
        elif 0x0400 <= o <= 0x04FF:
            counts["ru"] += 1
        elif 0x0370 <= o <= 0x03FF:
            counts["el"] += 1
        elif 0x0600 <= o <= 0x06FF:
            counts["ar"] += 1
    if counts:
        script, n = counts.most_common(1)[0]
        if n >= 5:
            if script == "zh" and counts.get("ja", 0) >= 2:
                return "ja"
            return script
    words = re.findall(r"[a-zà-ÿ]+", sample.lower())
    if not words:
        return "und"
    scores = {lang: sum(1 for w in words if w in sw) for lang, sw in _STOPWORDS.items()}
    lang, best = max(scores.items(), key=lambda kv: kv[1])
    return lang if best >= 2 else "und"


def finish_example(
    messages: list[dict],
    tools: list[dict],
    category: str,
    lang: str | None,
    origin: str = "",
) -> dict:
    validate(messages, tools)
    has_calls = bool(calls_per_turn(messages))
    if category in NO_CALL_CATEGORIES and has_calls:
        raise InvalidExample("label_mismatch")
    if category == "parallel" and not any(n >= 2 for n in calls_per_turn(messages)):
        category = infer_category(messages, tools)
    if category not in CATEGORIES:
        category = infer_category(messages, tools)
    if not lang:
        first_user = next(m["content"] for m in messages if m["role"] == "user")
        lang = detect_lang(first_user)
    return {
        "messages": messages,
        "tools": tools,
        "category": category,
        "lang": lang,
        "origin": origin,
    }


# ---------------------------------------------------------------------------
# Normalizadores por fuente (fila cruda -> ejemplo)
# ---------------------------------------------------------------------------

OPENEUROLLM_CATEGORIES = {
    "parallel_call": "parallel",
    "single_call": "single",
    "multi_step": "multi_step",
    "multi_turn": "multi_turn",
    "ask_for_info": "ask_missing",
    "cannot_answer": "cannot",
    "no_call_direct": "no_call",
    "no_tools_direct": "no_tools",
}


def normalize_openeurollm(row: dict, opts: dict) -> dict:
    """birgermoell/openeurollm-tool-use-v1 (parquet).

    Columnas: id, source, source_dataset, license, language, category, mode,
    tools (JSON string), messages (lista de {role, content, reasoning_content,
    tool_calls[{type, function{name, arguments(string)}}]}), translation_model.
    Las llamadas no traen id ni los ``tool`` tool_call_id: se enlazan en orden.
    """
    tools = normalize_tools(row.get("tools"))
    messages = build_conversation(
        list(row.get("messages") or []),
        opts.get("drop_tool_call_preamble", False),
        opts.get("keep_reasoning", False),
    )
    raw_cat = row.get("category") or ""
    category = OPENEUROLLM_CATEGORIES.get(raw_cat) or infer_category(messages, tools)
    origin = str(row.get("source") or "")
    return finish_example(messages, tools, category, row.get("language") or None, origin)


def normalize_when2call(row: dict, opts: dict) -> dict:
    """nvidia/When2Call ``train_sft``: tools = lista de JSON strings (tipos xLAM:
    ``dict``, ``str``…), messages = [user, assistant]. En el SFT NO hay llamadas:
    solo pedir el dato o decir que no se puede; la categoría se deduce del texto.
    """
    tools = normalize_tools(list(row.get("tools") or []))
    messages = build_conversation(
        list(row.get("messages") or []),
        opts.get("drop_tool_call_preamble", False),
        opts.get("keep_reasoning", False),
    )
    if calls_per_turn(messages):
        category = infer_category(messages, tools)
    else:
        category = classify_text_reply(messages[-1].get("content", ""))
        if not tools and category == "no_call":
            category = "no_tools"
    return finish_example(messages, tools, category, "en", "when2call_sft")


def _parse_toucan_call(content: str) -> dict:
    """Toucan guarda cada llamada como el repr de un dict de Python."""
    try:
        value = ast.literal_eval(content)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        try:
            value = json.loads(content)
        except (json.JSONDecodeError, TypeError) as exc:
            raise InvalidExample("tool_call_unparseable") from exc
    if not isinstance(value, dict):
        raise InvalidExample("tool_call_unparseable")
    return value


def normalize_toucan(row: dict, opts: dict) -> dict:
    """Agent-Ark/Toucan-1.5M, config ``SFT`` (parquet; todo son strings).

    Columnas: uuid, subset_name (single-turn-original, single-turn-diversify,
    multi-turn, irrelevant), question, target_tools, tools (JSON string en
    formato OpenAI), messages (JSON string). Roles: user, assistant,
    ``tool_call`` (content = repr de {'name', 'arguments': '<json>'}) y
    ``tool_response``; las llamadas en paralelo son varios ``tool_call``
    seguidos.
    """
    tools = normalize_tools(row.get("tools"))
    raw = row.get("messages")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise InvalidExample("messages_invalid_json") from exc
    converted = []
    for msg in raw or []:
        role = msg.get("role")
        if role == "tool_call":
            call = _parse_toucan_call(msg.get("content") or "")
            converted.append({"role": "assistant", "content": "", "tool_calls": [call]})
        elif role == "tool_response":
            converted.append({"role": "tool", "content": msg.get("content")})
        else:
            converted.append(msg)
    messages = build_conversation(
        converted, opts.get("drop_tool_call_preamble", False), opts.get("keep_reasoning", False)
    )
    subset = str(row.get("subset_name") or "")
    if subset == "irrelevant":
        if calls_per_turn(messages):
            raise InvalidExample("label_mismatch")
        category = classify_text_reply(messages[-1].get("content", ""))
    else:
        category = infer_category(messages, tools)
    return finish_example(messages, tools, category, None, f"toucan:{subset}")


def normalize_nemotron(row: dict, opts: dict) -> dict:
    """nvidia/Nemotron-SFT-Agentic-v4, split ``tool_calling`` (un JSONL de 10,7 GB).

    Campos: messages (system casi siempre vacío, assistant con content null +
    reasoning_content + tool_calls[{id, type, function{name, arguments(string)}}],
    tool con tool_call_id), tools (formato OpenAI), uuid, parallel_tool_calls,
    used_in.
    """
    tools = normalize_tools(row.get("tools"))
    messages = build_conversation(
        list(row.get("messages") or []),
        opts.get("drop_tool_call_preamble", False),
        opts.get("keep_reasoning", False),
    )
    category = infer_category(messages, tools)
    return finish_example(messages, tools, category, None, "nemotron_v4:tool_calling")


def normalize_prepared(row: dict, opts: dict) -> dict:
    """Ejemplos ya en el formato del dataset (p. ej. la salida de self_distill.py).

    Se vuelven a validar; se conservan la categoría, el modo (``thinking``) y de
    dónde sale la respuesta (``distill``).
    """
    messages = [dict(m) for m in row["messages"]]
    tools = normalize_tools(row.get("tools"))
    ex = finish_example(
        messages, tools, str(row.get("category") or ""), row.get("lang"), "prepared"
    )
    if isinstance(row.get("thinking"), bool):
        ex["thinking"] = row["thinking"]
    if row.get("distill"):
        ex["distill"] = str(row["distill"])
    return ex


NORMALIZERS: dict[str, Callable[[dict, dict], dict]] = {
    "openeurollm": normalize_openeurollm,
    "when2call": normalize_when2call,
    "toucan": normalize_toucan,
    "nemotron": normalize_nemotron,
    "prepared": normalize_prepared,
}


# ---------------------------------------------------------------------------
# Utilidades del pipeline
# ---------------------------------------------------------------------------


def _norm_text(text: str) -> str:
    return " ".join((text or "").lower().split())


def conversation_hash(messages: list[dict]) -> str:
    """Hash de la conversación sin system ni ids (When2Call y openeurollm se solapan)."""
    parts = []
    for m in messages:
        if m["role"] == "system":
            continue
        calls = [
            (
                c["function"]["name"],
                json.dumps(c["function"]["arguments"], sort_keys=True, ensure_ascii=False),
            )
            for c in m.get("tool_calls") or []
        ]
        parts.append((m["role"], _norm_text(m.get("content", "")), calls))
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()


def approx_tokens(example: dict) -> int:
    """Tokens aproximados (≈4 caracteres por token) de mensajes + herramientas."""
    chars = len(json.dumps(example["tools"], ensure_ascii=False))
    for m in example["messages"]:
        chars += len(m.get("content") or "")
        # El razonamiento conservado (keep_reasoning) también se entrena.
        chars += len(m.get("reasoning_content") or "")
        for c in m.get("tool_calls") or []:
            chars += len(c["function"]["name"]) + len(
                json.dumps(c["function"]["arguments"], ensure_ascii=False)
            )
    return max(1, chars // 4)


def user_texts(example: dict) -> list[str]:
    return [m["content"] for m in example["messages"] if m["role"] == "user"]


def tool_names(example: dict) -> list[str]:
    return [t["function"]["name"] for t in example["tools"]]


def allocate(quota: int, caps: dict[str, int], weights: dict[str, float]) -> dict[str, int]:
    """Reparte ``quota`` entre fuentes por peso sin pasar de su capacidad
    (lo que una no puede dar pasa a las demás)."""
    alloc = {s: 0 for s in caps}
    remaining = quota
    active = {s for s, c in caps.items() if c > 0 and weights.get(s, 0) > 0}
    while remaining > 0 and active:
        total_w = sum(weights[s] for s in active)
        granted = 0
        for s in sorted(active):
            share = int(remaining * weights[s] / total_w)
            take = min(share, caps[s] - alloc[s])
            alloc[s] += take
            granted += take
        remaining -= granted
        active = {s for s in active if alloc[s] < caps[s]}
        if granted == 0:
            for s in sorted(active, key=lambda s: (-weights[s], s)):
                if remaining == 0:
                    break
                alloc[s] += 1
                remaining -= 1
            active = {s for s in active if alloc[s] < caps[s]}
    return alloc


def source_weight(spec: dict, category: str) -> float:
    w = spec.get("weight", 1.0)
    if isinstance(w, dict):
        return float(w.get(category, w.get("default", 1.0)))
    return float(w)


def source_cap(spec: dict, category: str) -> int | None:
    caps = spec.get("max_per_category")
    if not isinstance(caps, dict):
        return None
    if category not in caps:
        return 0 if spec.get("only_listed_categories") else None
    return int(caps[category])


def has_reasoning(example: dict) -> bool:
    """¿Algún turno del asistente trae razonamiento (se entrena en modo «pensando»)?"""
    return any(
        m.get("role") == "assistant" and (m.get("reasoning_content") or "").strip()
        for m in example.get("messages") or []
    )


def reasoning_share_for(spec: Any, category: str) -> float | None:
    """Cuota de ejemplos con razonamiento de una categoría (``None`` = sin cuota).

    La receta la da como número (todas las categorías) o como
    ``{"default": 0.75, "no_call": 0.5}``.
    """
    if spec is None:
        return None
    value = spec.get(category, spec.get("default")) if isinstance(spec, dict) else spec
    if value is None:
        return None
    return min(1.0, max(0.0, float(value)))


def select(
    pools: dict[str, dict[str, list[dict]]],
    sources: list[dict],
    quotas: dict[str, int],
    rng: random.Random,
    reasoning_share: Any = None,
) -> tuple[list[dict], dict]:
    """Muestrea por categoría según cuotas y pesos. Devuelve (ejemplos, informe).

    Con ``reasoning_share`` se reparte primero la parte con razonamiento (entre
    las fuentes que lo traen, con sus pesos y topes) y después el resto sin él;
    si no hay razonamiento suficiente, el hueco se rellena sin razonamiento y el
    informe lo dice (``reasoning_shortfall``). Unsloth recomienda >= 75 % con
    razonamiento para no perder el modo «pensando» de Gemma 4 / Qwen 3.
    """
    chosen: list[dict] = []
    report: dict[str, Any] = {}
    by_id = {s["id"]: s for s in sources}
    for category, quota in quotas.items():
        quota = int(quota)
        share = reasoning_share_for(reasoning_share, category)
        caps, weights, split = {}, {}, {}
        for sid, cats in pools.items():
            pool = cats.get(category) or []
            cap = source_cap(by_id[sid], category)
            caps[sid] = len(pool) if cap is None else min(cap, len(pool))
            weights[sid] = source_weight(by_id[sid], category)
            if share is not None:
                with_r = [ex for ex in pool if has_reasoning(ex)]
                without = [ex for ex in pool if not has_reasoning(ex)]
                split[sid] = (with_r, without)
        if share is None:
            alloc = allocate(quota, caps, weights)
            for sid, n in alloc.items():
                if n:
                    chosen.extend(rng.sample(pools[sid][category], n))
            reasoning_alloc = None
        else:
            target = int(round(quota * share))
            r_caps = {sid: min(caps[sid], len(split[sid][0])) for sid in caps}
            reasoning_alloc = allocate(target, r_caps, weights)
            got_r = sum(reasoning_alloc.values())
            n_caps = {
                sid: min(caps[sid] - reasoning_alloc[sid], len(split[sid][1])) for sid in caps
            }
            plain_alloc = allocate(quota - got_r, n_caps, weights)
            # Y al revés: si faltan ejemplos sin razonamiento (fuentes que lo
            # traen siempre), el hueco se rellena con más de los que razonan.
            missing = quota - got_r - sum(plain_alloc.values())
            extra_caps = {
                sid: min(
                    caps[sid] - reasoning_alloc[sid] - plain_alloc[sid],
                    len(split[sid][0]) - reasoning_alloc[sid],
                )
                for sid in caps
            }
            extra_alloc = (
                allocate(missing, extra_caps, weights) if missing > 0 else dict.fromkeys(caps, 0)
            )
            alloc = {}
            for sid in caps:
                with_r, without = split[sid]
                n_r = reasoning_alloc[sid] + extra_alloc[sid]
                if n_r:
                    chosen.extend(rng.sample(with_r, n_r))
                if plain_alloc[sid]:
                    chosen.extend(rng.sample(without, plain_alloc[sid]))
                alloc[sid] = n_r + plain_alloc[sid]
                reasoning_alloc[sid] = n_r
        got = sum(alloc.values())
        report[category] = {
            "quota": quota,
            "selected": got,
            "shortfall": max(0, quota - got),
            "available": sum(len(cats.get(category) or []) for cats in pools.values()),
            "by_source": {k: v for k, v in alloc.items() if v},
        }
        if reasoning_alloc is not None:
            got_r = sum(reasoning_alloc.values())
            report[category].update(
                reasoning_target=int(round(quota * share)),
                reasoning_selected=got_r,
                reasoning_shortfall=max(0, int(round(quota * share)) - got_r),
                reasoning_available=sum(len(split[sid][0]) for sid in split),
            )
    return chosen, report


def split_eval(
    examples: list[dict], fraction: float, rng: random.Random
) -> tuple[list[dict], list[dict]]:
    """Separa eval estratificado por categoría; ambos barajados."""
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for ex in examples:
        by_cat[ex["category"]].append(ex)
    train, evalset = [], []
    for cat in sorted(by_cat):
        items = by_cat[cat]
        rng.shuffle(items)
        n_eval = int(round(len(items) * fraction)) if fraction > 0 else 0
        if fraction > 0 and n_eval == 0 and len(items) >= 20:
            n_eval = 1
        evalset.extend(items[:n_eval])
        train.extend(items[n_eval:])
    rng.shuffle(train)
    rng.shuffle(evalset)
    return train, evalset


# ---------------------------------------------------------------------------
# Cargadores (importan huggingface_hub / pyarrow de forma perezosa)
# ---------------------------------------------------------------------------


def _row_matches(row: dict, flt: dict | None) -> bool:
    if not flt:
        return True
    value = row.get(flt["column"])
    if "in" in flt:
        return value in flt["in"]
    if "equals" in flt:
        return value == flt["equals"]
    return True


def iter_parquet(
    spec: dict, max_rows: int | None, per_group_cap: int | None, rng: random.Random, stats: dict
) -> Iterator[dict]:
    """Filas de los parquet de un repo de HF, por grupos de filas en orden
    aleatorio (con semilla) y leyendo solo los grupos que pasan el filtro."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    loader = spec["loader"]
    fs = HfFileSystem()
    base = f"datasets/{spec['repo']}@{spec.get('revision', 'main')}"
    files: list[str] = []
    for pattern in loader["files"]:
        files.extend(sorted(fs.glob(f"{base}/{pattern}")))
    if not files:
        raise FileNotFoundError(f"sin ficheros para {loader['files']} en {spec['repo']}")
    stats["files"] = len(files)
    stats["bytes_total"] = sum(int(fs.info(f)["size"]) for f in files)
    handles: dict[str, Any] = {}
    units = []
    for f in files:
        handles[f] = pq.ParquetFile(fs.open(f, "rb", block_size=16 * 1024 * 1024))
        units.extend((f, i) for i in range(handles[f].num_row_groups))
    rng.shuffle(units)
    flt = loader.get("filter")
    yielded = 0
    for f, i in units:
        pf = handles[f]
        if flt:
            col = pf.read_row_group(i, columns=[flt["column"]]).column(0)
            if "in" in flt:
                mask = pc.is_in(col, value_set=pa.array(flt["in"]))
            else:
                mask = pc.equal(col, flt["equals"])
            if not pc.any(mask).as_py():
                continue
            table = pf.read_row_group(i).filter(mask)
        else:
            table = pf.read_row_group(i)
        stats["row_groups_read"] = stats.get("row_groups_read", 0) + 1
        stats["bytes_read"] = stats.get("bytes_read", 0) + pf.metadata.row_group(i).total_byte_size
        rows = table.to_pylist()
        rng.shuffle(rows)
        if per_group_cap:
            rows = rows[:per_group_cap]
        for row in rows:
            yield row
            yielded += 1
            if max_rows and yielded >= max_rows:
                return


def _iter_lines(
    fh, start: int, end: int, chunk: int = 4 * 1024 * 1024
) -> Iterator[tuple[bytes, int]]:
    """Líneas completas que EMPIEZAN en [start, end) leyendo trozos grandes.

    (``readline`` de fsspec copia un bloque entero por línea: con líneas de
    ~20 KB y bloques de 8 MB era inusable.) Si ``start`` > 0 se salta la línea
    a medias. Devuelve (línea, bytes consumidos).
    """
    fh.seek(start)
    pos = start  # posición en el fichero de buf[off]
    buf = b""
    off = 0
    skip_first = start > 0
    while True:
        nl = buf.find(b"\n", off)
        if nl < 0:
            data = fh.read(chunk)
            buf = buf[off:] + data  # solo se copia el resto al leer otro trozo
            off = 0
            if not data:
                if buf and not skip_first and pos < end:
                    yield buf, len(buf)
                return
            continue
        line = buf[off : nl + 1]
        off = nl + 1
        line_start = pos
        pos += len(line)
        if skip_first:
            skip_first = False
            continue
        if line_start >= end:
            return
        if line.strip():
            yield line, len(line)


def iter_jsonl(
    spec: dict, max_rows: int | None, per_group_cap: int | None, rng: random.Random, stats: dict
) -> Iterator[dict]:
    """Filas de un JSONL de HF sin descargarlo entero: lee ``segments`` tramos
    que empiezan en desplazamientos aleatorios (con semilla) del fichero."""
    from huggingface_hub import HfFileSystem

    loader = spec["loader"]
    fs = HfFileSystem()
    path = f"datasets/{spec['repo']}@{spec.get('revision', 'main')}/{loader['file']}"
    size = int(fs.info(path)["size"])
    stats["files"] = 1
    stats["bytes_total"] = size
    segments = max(1, int(loader.get("segments", 1)))
    max_bytes = loader.get("max_bytes")
    if segments == 1:
        starts = [0]
    else:
        starts = sorted(int(size * (k + rng.random() * 0.5) / segments) for k in range(segments))
    ends = starts[1:] + [size]
    # Tope por tramo: lo que toca a cada uno para llegar a max_rows (el
    # per_group_cap de --limit-per-source es para grupos de parquet).
    seg_cap = math.ceil(max_rows / segments) if max_rows else None
    flt = loader.get("filter")
    yielded = 0
    bytes_read = 0
    with fs.open(path, "rb", block_size=4 * 1024 * 1024, cache_type="none") as fh:
        for start, end in zip(starts, ends, strict=True):
            got = 0
            for line, nbytes in _iter_lines(fh, start, end):
                bytes_read += nbytes
                stats["lines_scanned"] = stats.get("lines_scanned", 0) + 1
                if stats["lines_scanned"] % 5000 == 0:
                    emit(
                        "progress",
                        phase="scan",
                        source=spec["id"],
                        done=stats["lines_scanned"],
                        bytes=bytes_read,
                        matched=yielded,
                    )
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    stats["unparseable_lines"] = stats.get("unparseable_lines", 0) + 1
                    continue
                if not _row_matches(row, flt):
                    continue
                yield row
                yielded += 1
                got += 1
                if max_rows and yielded >= max_rows:
                    stats["bytes_read"] = bytes_read
                    return
                if seg_cap and got >= seg_cap:
                    break
                if max_bytes and bytes_read >= max_bytes:
                    stats["bytes_read"] = bytes_read
                    stats["stopped_by_max_bytes"] = True
                    return
    stats["bytes_read"] = bytes_read


def iter_local(
    spec: dict, max_rows: int | None, per_group_cap: int | None, rng: random.Random, stats: dict
) -> Iterator[dict]:
    """Un JSONL dentro de la carpeta del propio dataset (solo esa se monta al
    construir). ``loader.file`` es relativo a ella; nada de rutas absolutas ni
    ``..``."""
    rel = Path(spec["loader"]["file"])
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Ruta local no permitida: {rel}")
    path = Path(spec["_root"]) / rel
    stats["files"] = 1
    stats["bytes_total"] = path.stat().st_size
    yielded = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                stats["unparseable_lines"] = stats.get("unparseable_lines", 0) + 1
                continue
            yield row
            yielded += 1
            if max_rows and yielded >= max_rows:
                return


LOADERS = {"parquet": iter_parquet, "jsonl": iter_jsonl, "local": iter_local}


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def _new_source_stats() -> dict:
    return {
        "read": 0,
        "invalid": 0,
        "invalid_reasons": Counter(),
        "too_long": 0,
        "lang_filtered": 0,
        "duplicates": 0,
        "contaminated": 0,
        "contaminated_reasons": Counter(),
        "bfcl_function_set_overlap": 0,
        "candidates": Counter(),
        "selected": Counter(),
        "selected_eval": Counter(),
    }


def process_rows(
    spec: dict,
    rows: Iterator[dict],
    opts: dict,
    index: decontam.BfclIndex | None,
    seen: set[str],
    st: dict,
) -> dict[str, list[dict]]:
    """Normaliza, valida, filtra, deduplica y decontamina las filas de una fuente."""
    normalizer = NORMALIZERS[spec["normalizer"]]
    # Por fuente se puede subir el tope (conversaciones de agente largas) y fijar
    # la categoría (p. ej. «agent»), para darles cuota propia en la receta.
    max_tokens = spec.get("max_approx_tokens") or opts.get("max_approx_tokens")
    forced_category = spec.get("category")
    langs = spec.get("languages")
    pool: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        st["read"] += 1
        if st["read"] % PROGRESS_EVERY == 0:
            emit("progress", phase="load", source=spec["id"], done=st["read"])
        try:
            ex = normalizer(row, opts)
        except InvalidExample as exc:
            st["invalid"] += 1
            st["invalid_reasons"][exc.reason] += 1
            continue
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            st["invalid"] += 1
            st["invalid_reasons"][f"error:{type(exc).__name__}"] += 1
            continue
        if langs and ex["lang"] not in langs:
            st["lang_filtered"] += 1
            continue
        tokens = approx_tokens(ex)
        if max_tokens and tokens > max_tokens:
            st["too_long"] += 1
            continue
        uid = conversation_hash(ex["messages"])
        if uid in seen:
            st["duplicates"] += 1
            continue
        seen.add(uid)
        if index is not None:
            reason = index.check(user_texts(ex), tool_names(ex))
            if reason:
                st["contaminated"] += 1
                st["contaminated_reasons"][reason] += 1
                continue
            if index.shares_function_set(tool_names(ex)):
                st["bfcl_function_set_overlap"] += 1
        if forced_category:
            ex["category"] = forced_category
        ex["source"] = spec["id"]
        ex["uid"] = uid[:16]
        ex["_tokens"] = tokens
        pool[ex["category"]].append(ex)
        st["candidates"][ex["category"]] += 1
    return pool


def load_recipe(path: Path) -> dict:
    recipe = json.loads(path.read_text(encoding="utf-8"))
    for key in ("sources", "categories"):
        if key not in recipe:
            raise ValueError(f"la receta no tiene '{key}'")
    for spec in recipe["sources"]:
        if spec.get("normalizer") not in NORMALIZERS:
            raise ValueError(
                f"normalizador desconocido en {spec.get('id')}: {spec.get('normalizer')}"
            )
        if spec.get("loader", {}).get("type") not in LOADERS:
            raise ValueError(f"cargador desconocido en {spec.get('id')}")
    return recipe


def output_line(ex: dict) -> str:
    out = {
        "messages": ex["messages"],
        "tools": ex["tools"],
        "source": ex["source"],
        "category": ex["category"],
        "lang": ex["lang"],
        "origin": ex.get("origin", ""),
        "uid": ex["uid"],
    }
    for key in ("thinking", "distill"):
        if key in ex:
            out[key] = ex[key]
    return json.dumps(out, ensure_ascii=False)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Counter):
        return dict(obj.most_common())
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    return obj


def run(
    recipe: dict,
    out_dir: Path,
    bfcl_dir: Path | None = None,
    limit_per_source: int | None = None,
    seed: int | None = None,
    row_source: Callable[[dict, int | None, int | None, random.Random, dict], Iterator[dict]]
    | None = None,
    index: decontam.BfclIndex | None = None,
) -> dict:
    """Construye el dataset. ``row_source`` e ``index`` permiten inyectar filas
    y un índice BFCL en los tests (sin red)."""
    t0 = time.time()
    timings: dict[str, float] = {}
    seed = int(seed if seed is not None else recipe.get("seed", 3407))
    opts = dict(recipe.get("normalize") or {})
    dcfg = dict(recipe.get("decontam") or {})
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Índice de BFCL
    bfcl_summary: dict[str, Any] = {"enabled": dcfg.get("enabled", True)}
    if index is None and dcfg.get("enabled", True):
        emit("progress", phase="bfcl", source="bfcl", done=0)
        commit = dcfg.get("bfcl_commit", decontam.BFCL_COMMIT)
        directory = bfcl_dir or (out_dir / "bfcl")
        if not any(directory.glob("BFCL_v4_*.json")) or not bfcl_dir:
            decontam.fetch_bfcl(
                directory,
                commit,
                log=lambda name, i: emit(
                    "progress", phase="bfcl", source="bfcl", done=i, file=name
                ),
            )
        index = decontam.BfclIndex.from_dir(
            directory,
            n=int(dcfg.get("ngram", 13)),
            exact_min_tokens=int(dcfg.get("exact_min_tokens", 4)),
            function_set_ngram=int(dcfg.get("function_set_ngram", 6)),
        )
        bfcl_summary.update(commit=commit, dir=str(directory))
    if index is not None:
        bfcl_summary.update(index.summary())
    timings["bfcl"] = round(time.time() - t0, 2)

    # 2. Fuentes: cargar, normalizar, validar, deduplicar, decontaminar
    pools: dict[str, dict[str, list[dict]]] = {}
    source_stats: dict[str, dict] = {}
    seen: set[str] = set()
    sources = recipe["sources"]
    for k, spec in enumerate(sources):
        sid = spec["id"]
        st = _new_source_stats()
        st["repo"] = spec.get("repo")
        st["revision"] = spec.get("revision")
        source_stats[sid] = st
        ts = time.time()
        rng = random.Random(f"{seed}:{sid}")
        max_rows = spec.get("max_rows")
        per_group_cap = spec.get("loader", {}).get("per_group_cap")
        if limit_per_source:
            max_rows = min(max_rows, limit_per_source) if max_rows else limit_per_source
            per_group_cap = max(1, math.ceil(limit_per_source / 8))
        load_stats: dict[str, Any] = {}
        emit("progress", phase="load", source=sid, done=0)
        try:
            loader = row_source or LOADERS[spec["loader"]["type"]]
            spec = {**spec, "_root": str(out_dir.parent)}
            rows = loader(spec, max_rows, per_group_cap, rng, load_stats)
            pools[sid] = process_rows(spec, rows, opts, index, seen, st)
        except Exception as exc:  # noqa: BLE001 - una fuente rota no tumba la receta
            st["error"] = f"{type(exc).__name__}: {exc}"[:500]
            pools.setdefault(sid, {})
            emit("warning", phase="load", source=sid, message=st["error"])
        st["download"] = load_stats
        st["seconds"] = round(time.time() - ts, 2)
        emit(
            "progress",
            phase="load_done",
            source=sid,
            done=st["read"],
            index=k + 1,
            total=len(sources),
            candidates=sum(st["candidates"].values()),
        )
    timings["load"] = round(time.time() - t0 - timings["bfcl"], 2)

    # 3. Selección por cuotas, eval y escritura
    ts = time.time()
    emit("progress", phase="select", source="*", done=0)
    rng = random.Random(seed)
    chosen, quota_report = select(
        pools, sources, recipe["categories"], rng, recipe.get("reasoning_share")
    )
    train, evalset = split_eval(chosen, float(recipe.get("eval_fraction", 0.02)), rng)
    for ex in train:
        source_stats[ex["source"]]["selected"][ex["category"]] += 1
    for ex in evalset:
        source_stats[ex["source"]]["selected"][ex["category"]] += 1
        source_stats[ex["source"]]["selected_eval"][ex["category"]] += 1
    timings["select"] = round(time.time() - ts, 2)

    ts = time.time()
    for name, items in (("train.jsonl", train), ("eval.jsonl", evalset)):
        tmp = out_dir / (name + ".part")
        with open(tmp, "w", encoding="utf-8") as fh:
            for i, ex in enumerate(items, 1):
                fh.write(output_line(ex) + "\n")
                if i % 10000 == 0:
                    emit("progress", phase="write", source=name, done=i)
        tmp.replace(out_dir / name)
    timings["write"] = round(time.time() - ts, 2)

    # 4. Estadísticas
    all_sel = train + evalset
    by_cat = Counter(ex["category"] for ex in all_sel)
    langs = Counter(ex["lang"] for ex in all_sel)
    no_call = sum(n for c, n in by_cat.items() if c in NO_CALL_CATEGORIES)
    tokens = [ex["_tokens"] for ex in all_sel]
    tok_by_cat: dict[str, list[int]] = defaultdict(list)
    for ex in all_sel:
        tok_by_cat[ex["category"]].append(ex["_tokens"])
    timings["total"] = round(time.time() - t0, 2)
    stats = {
        "recipe": recipe.get("name"),
        "recipe_version": recipe.get("version"),
        "seed": seed,
        "limit_per_source": limit_per_source,
        "totals": {
            "train": len(train),
            "eval": len(evalset),
            "selected": len(all_sel),
            "no_call_share": round(no_call / len(all_sel), 4) if all_sel else 0.0,
            "reasoning_share": (
                round(sum(has_reasoning(ex) for ex in all_sel) / len(all_sel), 4)
                if all_sel
                else 0.0
            ),
            "read": sum(s["read"] for s in source_stats.values()),
            "invalid": sum(s["invalid"] for s in source_stats.values()),
            "duplicates": sum(s["duplicates"] for s in source_stats.values()),
            "contaminated": sum(s["contaminated"] for s in source_stats.values()),
            "too_long": sum(s["too_long"] for s in source_stats.values()),
        },
        "categories": dict(sorted(by_cat.items())),
        "quotas": quota_report,
        "languages": dict(langs.most_common()),
        "approx_tokens": {
            "mean": round(sum(tokens) / len(tokens), 1) if tokens else 0,
            "max": max(tokens) if tokens else 0,
            "total": sum(tokens),
            "by_category_mean": {
                c: round(sum(v) / len(v), 1) for c, v in sorted(tok_by_cat.items())
            },
        },
        "sources": source_stats,
        "bfcl": bfcl_summary,
        "timings_s": timings,
    }
    stats = _jsonable(stats)
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    emit("done", stats=stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Construye un dataset de tool calling a partir de una receta."
    )
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bfcl-dir", type=Path, default=None, help="Copia local de bfcl_eval/data")
    parser.add_argument(
        "--limit-per-source", type=int, default=None, help="Máximo de filas por fuente (pruebas)"
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    try:
        recipe = load_recipe(args.recipe)
        run(recipe, args.out, args.bfcl_dir, args.limit_per_source, args.seed)
    except Exception as exc:  # noqa: BLE001
        emit("error", message=f"{type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
