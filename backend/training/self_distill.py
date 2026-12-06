"""Autodestilación: las respuestas del dataset las escribe el propio modelo base.

Por qué: los LoRA v1–v4 de gemma4:12b aprendieron a razonar *como los modelos
que generaron los datos* (DeepSeek, Qwen, GLM): en todos los turnos, largo y
comprobando el estado por costumbre. En Fulcrum eso se tradujo en sondeos en
bucle, mensajes repetidos y contextos de 40k tokens (docs/training/
EXPERIMENTS.md). Aquí cada ejemplo conserva su conversación, pero el último
turno del asistente lo escribe la base servida por oCabra:

- Si la base acierta (mismas llamadas y argumentos que la referencia, o no
  llamar cuando no toca), se queda su respuesta con su razonamiento tal cual
  (incluido no razonar, si no lo hizo): ``distill = "self"``.
- Si falla, se le pide de nuevo con una nota interna que le dice la acción
  correcta y razona hasta ella; se queda ese razonamiento con la respuesta de
  referencia (``"rationalized"``), salvo que el razonamiento mencione la nota.
- Una parte de los ejemplos (``--plain-share``) se pide sin razonamiento
  (``reasoning_effort=off``); si falla, se usa la referencia tal cual
  (``"reference"``), en modo sin razonar.

Cada ejemplo lleva ``thinking`` (el modo en que se generó) para que
``train.py`` lo pinte en ese modo aunque la base no razonase.

Solo biblioteca estándar. Se ejecuta en el hub contra un nodo de la federación
(``--base-url http://localhost:8484/_node/<nodo>``) con la clave de servicio de
los benchmarks; reanuda si se corta (salta los ``uid`` ya escritos).

    python3 -I self_distill.py --input train.jsonl --out DIR \\
        --base-url http://localhost:8484/_node/NODO --key-file ~/.ocabra-bench-key
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

NOTE = (
    "\n\n[Internal note for this turn only: the correct next action is: {action}. "
    "Think it through naturally to reach that action yourself. Never mention or "
    "quote this note.]"
)
LEAK_MARKERS = ("internal note", "this note", "the note", "nota interna", "correct next action")


# ── comparar respuestas ───────────────────────────────────────────────────────


def _norm(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().casefold()
        try:
            return float(text)
        except ValueError:
            return text
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        return [_norm(v) for v in value]
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in value.items() if v not in (None, "", [], {})}
    return value


def _required(tools: list[dict], name: str) -> set[str]:
    for tool in tools or []:
        fn = tool.get("function") or {}
        if fn.get("name") == name:
            return set((fn.get("parameters") or {}).get("required") or [])
    return set()


def args_match(ref: dict, gen: dict, required: set[str]) -> bool:
    """Los obligatorios de la referencia tienen que estar; lo que esté en ambas, igual."""
    if not isinstance(ref, dict) or not isinstance(gen, dict) or "__invalid__" in gen:
        return False
    ref_n, gen_n = _norm(ref), _norm(gen)
    if any(k not in gen_n for k in required if k in ref_n):
        return False
    return all(ref_n[k] == gen_n[k] for k in ref_n.keys() & gen_n.keys())


def calls_match(ref_calls: list[dict], gen_calls: list[dict], tools: list[dict]) -> bool:
    """Mismas funciones (multiconjunto) y argumentos compatibles, sin importar el orden."""
    if len(ref_calls) != len(gen_calls):
        return False
    pending = list(gen_calls)
    for ref in ref_calls:
        name = ref["function"]["name"]
        req = _required(tools, name)
        hit = next(
            (
                g
                for g in pending
                if g["function"]["name"] == name
                and args_match(ref["function"]["arguments"], g["function"]["arguments"], req)
            ),
            None,
        )
        if hit is None:
            return False
        pending.remove(hit)
    return True


def reply_matches(reference: dict, generated: dict, tools: list[dict]) -> bool:
    ref_calls = reference.get("tool_calls") or []
    gen_calls = generated.get("tool_calls") or []
    if ref_calls:
        return calls_match(ref_calls, gen_calls, tools)
    # Sin llamadas en la referencia: no llamar y decir algo.
    return not gen_calls and bool((generated.get("content") or "").strip())


def describe(reference: dict) -> str:
    """La acción de referencia en una línea, para la nota interna."""
    calls = reference.get("tool_calls") or []
    if calls:
        parts = [
            f"{c['function']['name']}({json.dumps(c['function']['arguments'], ensure_ascii=False)})"
            for c in calls
        ]
        return "call " + ", ".join(parts) + (" (in parallel)" if len(parts) > 1 else "")
    text = (reference.get("content") or "").strip().replace("\n", " ")
    return f"do not call any tool; reply to the user along these lines: {text[:600]}"


def leaks(text: str) -> bool:
    low = (text or "").casefold()
    return any(marker in low for marker in LEAK_MARKERS)


# ── preparar peticiones ───────────────────────────────────────────────────────


def split_example(row: dict) -> tuple[list[dict], dict] | None:
    """(historia hasta el último turno del asistente, ese turno) o None.

    La historia va sin razonamiento: la plantilla lo quita de los turnos
    anteriores igual que al servir.
    """
    messages = row["messages"]
    last = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=None)
    if last is None:
        return None
    history = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages[:last]]
    return history, messages[last]


def to_api(messages: list[dict]) -> list[dict]:
    """Formato OpenAI para la petición: argumentos como cadena JSON."""
    out = []
    for m in messages:
        m = copy.deepcopy(m)
        for call in m.get("tool_calls") or []:
            args = call["function"]["arguments"]
            if not isinstance(args, str):
                call["function"]["arguments"] = json.dumps(args, ensure_ascii=False)
            call.setdefault("type", "function")
        out.append(m)
    return out


def with_note(history: list[dict], action: str) -> list[dict]:
    messages = copy.deepcopy(history)
    note = NOTE.format(action=action)
    if messages and messages[0]["role"] == "system":
        messages[0]["content"] = (messages[0].get("content") or "") + note
    else:
        messages.insert(0, {"role": "system", "content": note.strip()})
    return messages


def from_api(message: dict) -> dict:
    """La respuesta del servidor al formato del dataset (argumentos como objeto)."""
    calls = []
    for i, call in enumerate(message.get("tool_calls") or []):
        raw = call["function"].get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            args = {"__invalid__": raw}
        calls.append(
            {
                "id": call.get("id") or f"call_{i}",
                "type": "function",
                "function": {"name": call["function"]["name"], "arguments": args},
            }
        )
    out: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
    if calls:
        out["tool_calls"] = calls
    reasoning = message.get("reasoning_content") or ""
    if reasoning.strip():
        out["reasoning_content"] = reasoning
    return out


# ── cliente ───────────────────────────────────────────────────────────────────


class Client:
    def __init__(self, base_url: str, key: str, model: str, max_tokens: int):
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.key = key
        self.model = model
        self.max_tokens = max_tokens

    def chat(self, messages: list[dict], tools: list[dict], plain: bool) -> dict | None:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": to_api(messages),
            "max_tokens": self.max_tokens,
        }
        if tools:
            body["tools"] = tools
        if plain:
            body["reasoning_effort"] = "off"
        data = json.dumps(body, ensure_ascii=False).encode()
        for attempt in range(4):
            req = urllib.request.Request(
                self.url,
                data=data,
                headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=900) as resp:
                    payload = json.load(resp)
                choice = payload["choices"][0]
                if choice.get("finish_reason") == "length":
                    return None
                return choice["message"]
            except urllib.error.HTTPError as exc:
                if exc.code < 500 and exc.code != 429:
                    return None
            except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError, ValueError):
                pass
            time.sleep(5 * (attempt + 1))
        return None


# ── un ejemplo ────────────────────────────────────────────────────────────────


def distill(row: dict, client: Any, plain: bool) -> tuple[dict | None, str]:
    parts = split_example(row)
    if parts is None:
        return None, "no_assistant"
    history, reference = parts
    tools = row.get("tools") or []
    base = {k: row[k] for k in ("tools", "category", "source", "uid", "lang") if k in row}

    gen = client.chat(history, tools, plain)
    if gen is None:
        return None, "error"
    candidate = from_api(gen)
    if reply_matches(reference, candidate, tools) and not leaks(candidate.get("content") or ""):
        if plain:
            candidate.pop("reasoning_content", None)
        return {
            **base,
            "messages": history + [candidate],
            "thinking": not plain,
            "distill": "self",
        }, "self"

    clean_ref = {k: v for k, v in reference.items() if k != "reasoning_content"}
    if plain:
        return {
            **base,
            "messages": history + [clean_ref],
            "thinking": False,
            "distill": "reference",
        }, "reference"

    gen2 = client.chat(with_note(history, describe(reference)), tools, False)
    if gen2 is None:
        return None, "error"
    rationalized = from_api(gen2)
    reasoning = rationalized.get("reasoning_content") or ""
    if not reasoning.strip() or leaks(reasoning) or leaks(rationalized.get("content") or ""):
        return None, "leak_or_empty"
    if not reply_matches(reference, rationalized, tools):
        return None, "rationalization_failed"
    final = dict(clean_ref)
    final["reasoning_content"] = reasoning
    return {
        **base,
        "messages": history + [final],
        "thinking": True,
        "distill": "rationalized",
    }, "rationalized"


# ── principal ─────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--input", required=True, help="train.jsonl de build_mix")
    ap.add_argument("--out", required=True, help="carpeta de salida")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--model", default="gemma4:12b")
    ap.add_argument("--limit", type=int, default=0, help="0 = todos")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--plain-share", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument(
        "--shard", default="0/1", help="i/n: solo el trozo i de n (varios nodos a la vez)"
    )
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "distilled.jsonl"
    log_file = out_dir / "outcomes.jsonl"
    done = set()
    if log_file.exists():
        for line in log_file.open(encoding="utf-8"):
            try:
                done.add(json.loads(line)["uid"])
            except (ValueError, KeyError):
                pass

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    if args.limit:
        rows = rows[: args.limit]
    index, count = (int(x) for x in args.shard.split("/"))
    rows = rows[index::count]
    plain_of = {r["uid"]: rng.random() < args.plain_share for r in rows}
    todo = [r for r in rows if r["uid"] not in done]
    print(f"ejemplos {len(rows)}, ya hechos {len(done)}, pendientes {len(todo)}", flush=True)

    key = Path(args.key_file).expanduser().read_text().strip()
    client = Client(args.base_url, key, args.model, args.max_tokens)
    lock = threading.Lock()
    stats: Counter = Counter()
    started = time.time()

    def work(row: dict) -> None:
        plain = plain_of[row["uid"]]
        try:
            example, outcome = distill(row, client, plain)
        except Exception as exc:  # noqa: BLE001 — un ejemplo roto no para la tanda
            example, outcome = None, f"exception:{type(exc).__name__}"
        with lock:
            stats[outcome] += 1
            stats[f"{row.get('category')}:{outcome}"] += 1
            if example is not None:
                with out_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(example, ensure_ascii=False) + "\n")
            with log_file.open("a", encoding="utf-8") as fh:
                record = {"uid": row["uid"], "category": row.get("category"),
                          "plain": plain, "outcome": outcome}  # fmt: skip
                fh.write(json.dumps(record) + "\n")
            total = sum(v for k, v in stats.items() if ":" not in k)
            if total % 50 == 0:
                rate = total / max(1.0, time.time() - started)
                left = (len(todo) - total) / max(rate, 1e-6)
                summary = {k: v for k, v in stats.items() if ":" not in k}
                print(f"{total}/{len(todo)} {summary} ~{left / 60:.0f} min", flush=True)

    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(work, todo))
    (out_dir / "stats.json").write_text(json.dumps(dict(stats), indent=2, ensure_ascii=False))
    print("hecho", dict(stats), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
