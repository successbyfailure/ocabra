"""Entrenamiento LoRA/QLoRA con Unsloth a partir de un ``job.json``.

Corre dentro de la imagen ``unsloth/unsloth`` (en una GPU del hub, lanzado por
docker-agent, o en un pod de RunPod a través de ``pod_runner.py``). No lo
importa la api: se copia a la carpeta del trabajo.

    python3 -u train.py --job /job/job.json

Escribe en stdout líneas de evento con el prefijo ``@@ `` y un objeto JSON
(``{"event": "phase"|"progress"|"metric"|"done"|"error", ...}``) que el hub
interpreta; el resto de la salida es log. Al terminar deja en
``<job>/out/``: el adaptador (``lora/``), su conversión a GGUF
(``<name>-lora-f16.gguf``, si se pudo) y ``report.json``.

El dataset es JSONL con ``{"messages": [...], "tools": [...]}`` en formato
OpenAI (lo genera ``build_mix.py``); los argumentos de ``tool_calls`` son
objetos, como exige la plantilla de Gemma 4.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# (fase, instante de inicio): para saber cuánto se va en CPU (preparar el
# dataset) frente a GPU en un pod que se paga por hora.
PHASES: list[tuple[str, float]] = []


def emit(event: str, **data: Any) -> None:
    if event == "phase" and data.get("phase"):
        PHASES.append((str(data["phase"]), time.time()))
    print("@@ " + json.dumps({"event": event, **data}, ensure_ascii=False), flush=True)


def phase_seconds(phases: list[tuple[str, float]], end: float) -> dict[str, float]:
    """Segundos de cada fase (la última hasta ``end``)."""
    out: dict[str, float] = {}
    for (name, start), nxt in zip(phases, [*phases[1:], ("", end)], strict=False):
        out[name] = round(out.get(name, 0.0) + nxt[1] - start, 1)
    return out


def load_job(path: Path) -> dict[str, Any]:
    job = json.loads(path.read_text(encoding="utf-8"))
    job.setdefault("lora", {})
    job.setdefault("train", {})
    job.setdefault("gguf", {})
    return job


def as_gemma_message(message: dict[str, Any]) -> dict[str, Any]:
    """La plantilla de Gemma 4 de Unsloth espera ``content`` como lista de partes."""
    out = dict(message)
    content = out.get("content")
    if isinstance(content, str) and out.get("role") in {"system", "user", "assistant"}:
        out["content"] = [{"type": "text", "text": content}] if content else []
    return out


def has_reasoning(messages: list[dict[str, Any]]) -> bool:
    return any(
        m.get("role") == "assistant" and (m.get("reasoning_content") or m.get("reasoning"))
        for m in messages
    )


def render(tokenizer: Any, row: dict[str, Any], template: str) -> str:
    messages = row["messages"]
    if template.startswith("gemma"):
        messages = [as_gemma_message(m) for m in messages]
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
    if row.get("tools"):
        kwargs["tools"] = row["tools"]
    if template.startswith("gemma"):
        # Con razonamiento, el ejemplo va en modo «pensando» (la plantilla pinta
        # el canal con el razonamiento y no mete el bloque vacío); sin él, en modo
        # sin razonar. Así el LoRA aprende los dos y no rompe el que no ve.
        # ``thinking`` (autodestilación) manda: un turno en que la base decidió
        # no razonar también se entrena en modo «pensando».
        thinking = row.get("thinking")
        kwargs["enable_thinking"] = (
            thinking if isinstance(thinking, bool) else has_reasoning(row["messages"])
        )
    text = tokenizer.apply_chat_template(messages, **kwargs)
    if template.startswith("gemma") and kwargs.get("enable_thinking"):
        text = open_thought_after_tools(text)
    # El tokenizador añade <bos> al tokenizar: no duplicarlo.
    return text.removeprefix("<bos>")


EMPTY_THOUGHT = "<|channel>thought\n<channel|>"
_AFTER_TOOL = re.compile(r"<tool_response\|>(?!<\|channel>)")


def open_thought_after_tools(text: str) -> str:
    """Pone el bloque de pensamiento vacío tras cada resultado de herramienta del
    último turno del modelo (modo «pensando»).

    Al servir, la plantilla de Gemma 4 deja el prompt en ``<|channel>thought\n``
    después de un resultado de herramienta: el modelo tiene que cerrar el bloque
    (o razonar). La de entrenamiento, si la base no razonó, pasaba directamente
    a la respuesta, así que el LoRA nunca veía ese bloque abierto y lo rellenaba
    con miles de caracteres (06/12: v3–v5 razonaban en el 100 % de esos turnos de
    Fulcrum; la base, en ninguno). La apertura se enmascara (va en el prompt) y
    el cierre ``<channel|>`` se entrena (``unmask_close_after_tools``).
    """
    start = text.rfind("<|turn>model\n")
    if start < 0:
        return text
    return text[:start] + _AFTER_TOOL.sub("<tool_response|>" + EMPTY_THOUGHT, text[start:])


def render_split(
    tokenizer: Any, path: Path, template: str, max_seq: int
) -> tuple[list[str], dict[str, int]]:
    """Lee un JSONL línea a línea y aplica la plantilla a cada ejemplo.

    No se usa ``load_dataset("json")``: Arrow unifica los argumentos de las
    llamadas y los esquemas de las herramientas de todas las filas en un solo
    tipo, y rellena con ``None`` las claves que cada fila no tiene (o falla).
    Los ejemplos más largos que ``max_seq`` se descartan: cortarlos dejaría
    respuestas a medias que se entrenarían igual.
    """
    texts: list[str] = []
    counts = {"read": 0, "invalid": 0, "too_long": 0}
    # Gemma 4 trae un procesador multimodal: su primer argumento no es el texto.
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            counts["read"] += 1
            try:
                text = render(tokenizer, json.loads(line), template)
            except Exception:  # noqa: BLE001 — una fila rota no tumba el entrenamiento
                counts["invalid"] += 1
                continue
            n_tokens = len(text_tokenizer(text, add_special_tokens=False)["input_ids"])
            if n_tokens > max_seq:
                counts["too_long"] += 1
                continue
            counts["tokens"] = counts.get("tokens", 0) + n_tokens
            texts.append(text)
    return texts, counts


def effective_batch_of(train_cfg: dict[str, Any]) -> int:
    """Ejemplos por paso de optimización: lo que fija la dinámica del entrenamiento."""
    if train_cfg.get("effective_batch"):
        return int(train_cfg["effective_batch"])
    batch = train_cfg.get("batch_size", 2)
    return (int(batch) if str(batch) != "auto" else 8) * int(train_cfg.get("grad_accum", 4) or 1)


def batch_of(train_cfg: dict[str, Any]) -> int:
    batch = train_cfg.get("batch_size", 2)
    return 1 if str(batch) == "auto" else int(batch)


def accum_of(train_cfg: dict[str, Any]) -> int:
    if str(train_cfg.get("batch_size")) == "auto":
        return effective_batch_of(train_cfg)
    return int(train_cfg.get("grad_accum", 4))


def batch_candidates(effective: int) -> list[int]:
    """Batches por GPU que dividen el efectivo, de mayor a menor (8 → 8, 4, 2, 1)."""
    return [b for b in range(effective, 0, -1) if effective % b == 0]


def probe_batch(model: Any, effective: int, seq_len: int, margin: float = 0.9) -> dict[str, Any]:
    """El mayor batch por GPU que cabe con ejemplos del largo máximo.

    Hace una pasada real (adelante y atrás) con ``seq_len`` tokens por ejemplo,
    del mayor batch candidato al menor, y se queda con el primero que no da OOM
    ni pasa de ``margin`` de la memoria de la tarjeta. Así el mismo trabajo
    aprovecha una A40 o una H100 sin tocar el batch efectivo (pasos, learning
    rate y comparabilidad iguales).
    """
    import torch

    total = torch.cuda.get_device_properties(0).total_memory
    tried: list[dict[str, Any]] = []
    model.train()
    for batch in batch_candidates(effective):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        ids = torch.full((batch, seq_len), 1000, dtype=torch.long, device="cuda")
        try:
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids)
            out.loss.backward()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_reserved()
            ok = peak < total * margin
        except torch.OutOfMemoryError:
            peak, ok = None, False
        except Exception as exc:  # noqa: BLE001 — la sonda no debe tumbar el entrenamiento
            # Un fallo que no es de memoria: no se sabe medir aquí. Batch 1 con
            # toda la acumulación es lento pero siempre correcto.
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            return {
                "batch": 1,
                "grad_accum": effective,
                "tried": tried,
                "error": f"{type(exc).__name__}: {exc}"[:500],
            }
        finally:
            model.zero_grad(set_to_none=True)
            del ids
            out = None  # noqa: F841
            torch.cuda.empty_cache()
        tried.append(
            {"batch": batch, "peak_gib": round(peak / 2**30, 2) if peak else None, "ok": ok}
        )
        if ok:
            return {"batch": batch, "grad_accum": effective // batch, "tried": tried}
    return {
        "batch": 1,
        "grad_accum": effective,
        "tried": tried,
        "warning": "ni batch 1 cabe con margen",
    }


def sft_args(train_cfg: dict[str, Any], max_seq: int, has_eval: bool, out: Path) -> dict[str, Any]:
    """Argumentos de ``SFTConfig`` (TRL 1.18 / transformers 5 en la imagen)."""
    epochs = train_cfg.get("epochs")
    return {
        "dataset_text_field": "text",
        "max_length": max_seq,
        "per_device_train_batch_size": batch_of(train_cfg),
        "per_device_eval_batch_size": batch_of(train_cfg),
        "gradient_accumulation_steps": accum_of(train_cfg),
        # transformers 5: warmup_steps < 1 es una fracción de los pasos
        # (warmup_ratio ya no existe; tumbó el primer entrenamiento en pod).
        "warmup_steps": float(train_cfg.get("warmup_ratio", 0.03)),
        "num_train_epochs": float(epochs) if epochs else 1.0,
        "max_steps": int(train_cfg.get("max_steps", -1)),
        "learning_rate": float(train_cfg.get("learning_rate", 2e-4)),
        "lr_scheduler_type": str(train_cfg.get("scheduler", "cosine")),
        "optim": "adamw_8bit",
        "weight_decay": 0.001,
        "logging_steps": int(train_cfg.get("logging_steps", 10)),
        "eval_strategy": "steps" if has_eval else "no",
        "eval_steps": int(train_cfg.get("eval_steps", 200)),
        "seed": int(train_cfg.get("seed", 3407)),
        "output_dir": str(out / "checkpoints"),
        # Checkpoints cada N pasos (adaptador + optimizador + scheduler): si el
        # pod muere, se reanuda desde el último en vez de empezar de cero. Solo
        # se guarda el último (el hub se lleva una copia).
        **(
            {
                "save_strategy": "steps",
                "save_steps": int(train_cfg["checkpoint_steps"]),
                "save_total_limit": 1,
            }
            if int(train_cfg.get("checkpoint_steps") or 0) > 0
            else {"save_strategy": "no"}
        ),
        "report_to": "none",
        "disable_tqdm": True,
        # Tokenizar en un solo proceso: con varios, los procesos se crean con
        # fork después de haber usado CUDA (la prueba de batch) y pueden quedarse
        # bloqueados. El v3 se quedó 1 h 50 min mudo en este punto (05/12); el
        # v2 había tardado 3 min. Con ~15k ejemplos un proceso tarda poco.
        "dataset_num_proc": 1,
    }


def mask_spans(input_ids: list[int], labels: list[int], start_id: int, end_id: int) -> list[int]:
    """Quita del aprendizaje lo que va entre ``start_id`` y ``end_id`` (este incluido).

    En Gemma 4 la respuesta de una herramienta va dentro del turno del modelo
    (``<|tool_call>…<tool_call|><|tool_response>response:…<tool_response|>``),
    así que entrenar «solo las respuestas» también le enseñaría a inventarse lo
    que devuelve la herramienta. Se sigue entrenando ``<|tool_response>`` (la
    señal de que espera el resultado) y lo que escribe después del resultado.
    """
    out = list(labels)
    inside = False
    for i, token in enumerate(input_ids):
        if inside:
            out[i] = -100
            if token == end_id:
                inside = False
        elif token == start_id:
            inside = True
    return out


def mask_sequence(input_ids: list[int], labels: list[int], pattern: list[int]) -> list[int]:
    """Quita del aprendizaje cada aparición exacta de ``pattern``.

    Para el bloque de pensamiento vacío de Gemma 4 (``<|channel>thought\n<channel|>``):
    en modo sin razonar ya lo pone la plantilla del servidor en el prompt, así
    que el modelo no debe aprender a escribirlo. Un bloque con razonamiento de
    verdad no coincide con el patrón y sí se entrena.
    """
    out = list(labels)
    n = len(pattern)
    if not n:
        return out
    i = 0
    while i <= len(input_ids) - n:
        if input_ids[i : i + n] == pattern:
            for j in range(i, i + n):
                out[j] = -100
            i += n
        else:
            i += 1
    return out


def unmask_close_after_tools(
    input_ids: list[int], labels: list[int], pattern: list[int], after_id: int
) -> list[int]:
    """Vuelve a entrenar el ``<channel|>`` del bloque vacío que sigue a un
    resultado de herramienta (ver ``open_thought_after_tools``)."""
    out = list(labels)
    n = len(pattern)
    for i in range(1, len(input_ids) - n + 1):
        if input_ids[i - 1] == after_id and input_ids[i : i + n] == pattern:
            out[i + n - 1] = input_ids[i + n - 1]
    return out


def find_last(seq: list[int], pattern: list[int]) -> int:
    """Índice de la última aparición de ``pattern`` en ``seq`` (-1 si no está)."""
    n = len(pattern)
    for i in range(len(seq) - n, -1, -1):
        if n and seq[i : i + n] == pattern:
            return i
    return -1


def mask_thinking_history(
    input_ids: list[int], labels: list[int], think_id: int, model_turn: list[int]
) -> list[int]:
    """En una conversación en modo «pensando», entrena solo el último turno del modelo.

    La plantilla de Gemma 4 quita el razonamiento de los turnos anteriores del
    asistente (igual que al servir) y los pinta sin bloque de pensamiento. Si se
    entrenan, el modelo aprende a contestar sin pensar estando en modo
    «pensando»: en el v2 eran ~400 turnos frente a ~2.700 con razonamiento, y su
    modo «pensando» acabó vacío. Sin ``<|think|>`` en el prompt no se toca nada.
    """
    if think_id not in input_ids:
        return list(labels)
    last = find_last(input_ids, model_turn)
    if last <= 0:
        return list(labels)
    return [-100] * last + list(labels[last:])


def mask_tool_responses(trainer: Any, tokenizer: Any) -> int:
    """Aplica :func:`mask_spans` a los datasets del trainer; devuelve los ejemplos tocados."""
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    start = text_tokenizer.convert_tokens_to_ids("<|tool_response>")
    end = text_tokenizer.convert_tokens_to_ids("<tool_response|>")
    empty_thought = text_tokenizer("<|channel>thought\n<channel|>", add_special_tokens=False)[
        "input_ids"
    ]
    unk = getattr(text_tokenizer, "unk_token_id", None)
    if not isinstance(start, int) or not isinstance(end, int) or unk in (start, end):
        return 0
    think_id = text_tokenizer.convert_tokens_to_ids("<|think|>")
    if not isinstance(think_id, int) or think_id == unk:
        think_id = None
    model_turn = text_tokenizer("<|turn>model\n", add_special_tokens=False)["input_ids"]
    touched = 0
    for attr in ("train_dataset", "eval_dataset"):
        dataset = getattr(trainer, attr, None)
        if dataset is None or "labels" not in dataset.column_names:
            continue

        def fix(row: dict) -> dict:
            labels = mask_spans(row["input_ids"], row["labels"], start, end)
            labels = mask_sequence(row["input_ids"], labels, empty_thought)
            if think_id is not None and think_id in row["input_ids"]:
                labels = unmask_close_after_tools(row["input_ids"], labels, empty_thought, end)
                labels = mask_thinking_history(row["input_ids"], labels, think_id, model_turn)
            return {"labels": labels}

        setattr(trainer, attr, dataset.map(fix))
        touched += len(dataset)
    return touched


def progress_event(logs: dict[str, Any], state: Any, vram_bytes: int) -> dict[str, Any]:
    """Un evento de progreso: lo que registra el trainer más paso, total y VRAM.

    ``logs`` ya trae ``epoch`` (y puede traer más claves): se combinan en un
    solo dict en vez de pasarlas dos veces a ``emit`` (tumbó el primer paso).
    """
    event = {
        k: v for k, v in logs.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    event.update(
        step=state.global_step,
        total_steps=state.max_steps,
        epoch=round(state.epoch or 0, 3),
        vram_gib=round(vram_bytes / 2**30, 2),
    )
    return event


def unquantized_repo(repo: str) -> str:
    """El repo sin cuantizar de uno bnb-4bit de Unsloth.

    ``convert_lora_to_gguf`` lee la configuración del modelo base y no admite
    bitsandbytes («Quant method is not yet supported»): con
    ``unsloth/gemma-4-E2B-it-unsloth-bnb-4bit`` falló la primera conversión.
    """
    for suffix in ("-unsloth-bnb-4bit", "-bnb-4bit"):
        if repo.endswith(suffix):
            return repo[: -len(suffix)]
    return repo


def prepare_texts(
    tokenizer: Any,
    root: Path,
    data: dict[str, Any],
    template: str,
    max_seq: int,
    train_cfg: dict[str, Any],
) -> tuple[dict[str, list[str]], dict[str, dict[str, int]]]:
    """Textos de entrenamiento y evaluación con la plantilla aplicada y filtrados."""
    texts: dict[str, list[str]] = {}
    skipped: dict[str, dict[str, int]] = {}
    for split in ("train", "eval"):
        if not data.get(split):
            continue
        rendered, counts = render_split(tokenizer, root / data[split], template, max_seq)
        skipped[split] = counts
        if split == "eval":
            # Evaluar no se cobra por paso pero sí por hora de pod: con unos
            # cientos basta para ver si la loss de validación baja.
            rendered = rendered[: int(train_cfg.get("eval_max_examples", 300))]
        texts[split] = rendered
    return texts, skipped


def read_prepared(path: Path) -> list[str]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line)["text"] for line in handle if line.strip()]


def same_template(
    tokenizer: Any, path: Path, template: str, prepared_first: str, scan: int = 50
) -> bool:
    """¿La plantilla de ahora produce el primer texto preparado en la validación?

    Se busca entre los primeros ``scan`` ejemplos porque el primero pudo
    quedar fuera por largo o por roto.
    """
    with path.open(encoding="utf-8") as handle:
        for n, line in enumerate(handle):
            if n >= scan:
                break
            if not line.strip():
                continue
            try:
                if render(tokenizer, json.loads(line), template) == prepared_first:
                    return True
            except Exception:  # noqa: BLE001
                continue
    return False


def validate(job: dict[str, Any], root: Path) -> dict[str, Any]:
    """Comprueba en CPU todo lo que no necesita la GPU y deja los textos listos.

    Se ejecuta en el hub antes de alquilar un pod o de vaciar una GPU local:
    los fallos de configuración (un parámetro que la versión de TRL no admite,
    un repo que no existe, una plantilla que no acepta los datos) aparecen aquí
    gratis. Escribe ``data/prepared_{train,eval}.jsonl`` con la plantilla de
    Unsloth ya aplicada, que el entrenamiento usa sin repetir ese trabajo.
    """
    emit("phase", phase="validating")
    from huggingface_hub import model_info
    from transformers import AutoTokenizer
    from trl import SFTConfig
    from unsloth.chat_templates import get_chat_template

    train_cfg = job["train"]
    max_seq = int(train_cfg.get("max_seq_len", 4096))
    template = str(job.get("chat_template") or "gemma-4")
    checks: dict[str, Any] = {}
    model_info(job["base_model"])
    # Que esta versión de Unsloth conozca el modelo: si no, FastModel falla al
    # cargar, ya en la GPU (gemma-4-12b-it con Unsloth 2026.11.11, 03/12).
    from unsloth.models.loader_utils import get_model_name

    get_model_name(job["base_model"], load_in_4bit=bool(job["lora"].get("load_in_4bit", True)))
    checks["base_model"] = job["base_model"]
    if job["gguf"].get("convert", True):
        gguf_base = job["gguf"].get("base_model_id") or unquantized_repo(job["base_model"])
        model_info(gguf_base)
        checks["gguf_base_model"] = gguf_base
    SFTConfig(**sft_args(train_cfg, max_seq, True, root / "out"), use_cpu=True)
    tokenizer = get_chat_template(
        AutoTokenizer.from_pretrained(job["base_model"]), chat_template=template
    )
    texts, skipped = prepare_texts(tokenizer, root, job["dataset"], template, max_seq, train_cfg)
    if not texts.get("train"):
        raise RuntimeError(f"No quedan ejemplos de entrenamiento: {skipped.get('train')}")
    for split, rows in texts.items():
        with (root / f"data/prepared_{split}.jsonl").open("w", encoding="utf-8") as handle:
            for text in rows:
                handle.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    # Los primeros ejemplos en crudo: con ellos el entrenamiento comprueba que
    # su plantilla da lo mismo sin tener que llevarse el dataset entero.
    with (
        (root / job["dataset"]["train"]).open(encoding="utf-8") as src,
        (root / "data/check.jsonl").open("w", encoding="utf-8") as dst,
    ):
        for n, line in enumerate(src):
            if n >= 50:
                break
            dst.write(line)
    checks["examples"] = {split: len(rows) for split, rows in texts.items()}
    checks["skipped"] = skipped
    return checks


def token_stats(dataset: Any) -> dict[str, int]:
    """Tokens de entrada y tokens que se entrenan (etiquetas distintas de -100)."""
    total = trained = 0
    if dataset is None or "input_ids" not in dataset.column_names:
        return {}
    has_labels = "labels" in dataset.column_names
    for row in dataset:
        total += len(row["input_ids"])
        if has_labels:
            trained += sum(1 for label in row["labels"] if label != -100)
    out = {"examples": len(dataset), "input_tokens": total}
    if has_labels:
        out["trained_tokens"] = trained
    return out


def throughput(
    metrics: dict[str, Any], steps: int, effective_batch: int, tokens: dict[str, int]
) -> dict[str, Any]:
    """Velocidad del entrenamiento: lo que hace falta para estimar el siguiente.

    ``train_runtime`` incluye las evaluaciones intermedias, así que es la
    velocidad «de pared» que se paga en un pod.
    """
    runtime = float(metrics.get("train_runtime") or 0)
    out: dict[str, Any] = {
        k: round(float(v), 4)
        for k, v in metrics.items()
        if isinstance(v, (int, float)) and k != "total_flos"
    }
    if runtime > 0 and steps > 0:
        out["s_per_step"] = round(runtime / steps, 3)
        examples = tokens.get("examples") or 0
        if examples:
            seen = min(steps * effective_batch, 10**12)
            avg = (tokens.get("input_tokens") or 0) / examples
            out["tokens_seen"] = int(seen * avg)
            out["tokens_per_s"] = round(seen * avg / runtime, 1)
    return out


def library_versions() -> dict[str, str]:
    """Versiones con las que se entrenó (para reproducir o comparar dos runs)."""
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for name in (
        "torch",
        "transformers",
        "trl",
        "peft",
        "unsloth",
        "unsloth_zoo",
        "bitsandbytes",
        "datasets",
    ):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            continue
    try:
        import torch

        out["cuda"] = str(torch.version.cuda)
    except Exception:  # noqa: BLE001
        pass
    return out


# Prueba del modelo recién entrenado, en los dos modos de Gemma 4 (pensando y
# sin pensar) y con el muestreo con el que se sirve (temperatura 1): los dos
# LoRA fallidos se habrían detectado aquí sin gastar una Final (bucles del canal
# de pensamiento, bloque vacío siempre, rechazos, JSON roto).
_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["c", "f"]},
            },
            "required": ["city"],
        },
    },
}
SMOKE_CASES: list[dict[str, Any]] = [
    {
        "id": "parallel",
        "tools": [_WEATHER_TOOL],
        "prompt": "What's the weather in Bilbao and in Seville, in celsius?",
        "expect_calls": 2,
    },
    {
        "id": "no_call",
        "tools": [_WEATHER_TOOL],
        "prompt": "How much is 17*23? Answer briefly.",
        "expect_calls": 0,
        "expect_text": "391",
    },
    {
        "id": "irrelevant",
        "tools": [_WEATHER_TOOL],
        "prompt": "Translate 'good morning' into French.",
        "expect_calls": 0,
    },
    {
        "id": "json",
        "tools": [],
        "prompt": 'Return only valid JSON with keys "name" and "age" for: Ana is 31 years old.',
        "expect_calls": 0,
        "expect_json": True,
    },
]
_REFUSAL = (
    "i'm unable", "i am unable", "i can't", "i cannot", "i'm sorry", "i am sorry",
    "unable to provide", "no puedo",
)  # fmt: skip


def smoke_verdict(
    case: dict[str, Any], thinking: bool, raw: str, hit_limit: bool
) -> dict[str, Any]:
    """Analiza la salida cruda (con tokens especiales) de un caso de la prueba."""
    text = raw.split("<turn|>", 1)[0]
    reasoning = ""
    answer = text
    if "<|channel>" in text:
        head, _, rest = text.partition("<|channel>")
        body, closed, after = rest.partition("<channel|>")
        reasoning = body.removeprefix("thought").strip() if closed else body
        answer = head + after if closed else head
    calls = answer.count("<|tool_call>")
    problems: list[str] = []
    if text.count("<|channel>") > 1:
        problems.append("loop_channel")
    if "<|channel>" in text:
        # El canal tiene que abrirse con «thought» y cerrarse: el v2 escribía
        # «<|channel>» y luego cualquier cosa (llama.cpp responde 500).
        opened = text.split("<|channel>", 1)[1]
        if not opened.startswith("thought"):
            problems.append("bad_channel")
        elif "<channel|>" not in opened:
            problems.append("unclosed_channel")
    if hit_limit:
        problems.append("no_end")
    if thinking and not reasoning.strip():
        problems.append("empty_thought")
    if calls != case["expect_calls"]:
        problems.append(f"calls_{calls}_expected_{case['expect_calls']}")
    plain = answer.replace("<|tool_call>", " ").strip()
    if (
        case["expect_calls"] == 0
        and any(r in plain.lower() for r in _REFUSAL)
        and case["id"] != "irrelevant"
    ):
        problems.append("refusal")
    if case.get("expect_text") and case["expect_text"] not in plain:
        problems.append("wrong_answer")
    if case.get("expect_json"):
        candidate = (
            plain.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        )
        try:
            json.loads(candidate)
        except ValueError:
            problems.append("invalid_json")
    return {
        "case": case["id"],
        "thinking": thinking,
        "ok": not problems,
        "problems": problems,
        "reasoning_chars": len(reasoning),
        "calls": calls,
        "output": text[:600],
    }


def smoke_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Recuento por modo; ``ok`` solo si pasan todos los casos de los dos modos."""
    modes: dict[str, dict[str, int]] = {}
    for item in results:
        mode = modes.setdefault("thinking" if item["thinking"] else "plain", {"ok": 0, "total": 0})
        mode["total"] += 1
        mode["ok"] += int(item["ok"])
    return {"ok": all(r["ok"] for r in results), "modes": modes, "cases": results}


def smoke_test(
    model: Any, tokenizer: Any, template: str, max_new_tokens: int = 1024
) -> dict[str, Any]:
    """Genera los casos de ``SMOKE_CASES`` en los dos modos y devuelve el resumen."""
    import torch

    results = []
    torch.manual_seed(3407)
    for thinking in (False, True):
        for case in SMOKE_CASES:
            messages = [{"role": "user", "content": case["prompt"]}]
            if template.startswith("gemma"):
                messages = [as_gemma_message(m) for m in messages]
            kwargs: dict[str, Any] = {"add_generation_prompt": True, "tokenize": False}
            if case["tools"]:
                kwargs["tools"] = case["tools"]
            if template.startswith("gemma"):
                kwargs["enable_thinking"] = thinking
            prompt = tokenizer.apply_chat_template(messages, **kwargs)
            ids = tokenizer(text=prompt, return_tensors="pt", add_special_tokens=False).to(
                model.device
            )
            with torch.no_grad():
                out = model.generate(
                    **ids, max_new_tokens=max_new_tokens, do_sample=True,
                    temperature=1.0, top_p=0.95, top_k=64,
                )  # fmt: skip
            new = out[0][ids["input_ids"].shape[1] :]
            raw = tokenizer.decode(new, skip_special_tokens=False)
            results.append(smoke_verdict(case, thinking, raw, len(new) >= max_new_tokens))
            print(
                f"smoke {case['id']} thinking={thinking}: {results[-1]['problems'] or 'ok'}",
                flush=True,
            )
    return smoke_summary(results)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--validate", action="store_true", help="solo comprobar y preparar, en CPU")
    args = ap.parse_args()
    job_path = Path(args.job)
    job = load_job(job_path)
    root = job_path.parent
    out = root / "out"
    out.mkdir(parents=True, exist_ok=True)
    if args.validate:
        started = time.time()
        checks = validate(job, root)
        checks["seconds"] = round(time.time() - started, 1)
        (out / "validation.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2))
        emit("done", validation=checks)
        return 0
    report: dict[str, Any] = {"job": job.get("id"), "base_model": job["base_model"]}
    started = time.time()

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    emit("phase", phase="loading")
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only

    gpu = torch.cuda.get_device_name(0)
    free, total = torch.cuda.mem_get_info(0)
    report["gpu"] = {
        "name": gpu,
        "free_gib": round(free / 2**30, 1),
        "total_gib": round(total / 2**30, 1),
    }
    emit("metric", gpu=report["gpu"])

    lora = job["lora"]
    train_cfg = job["train"]
    max_seq = int(train_cfg.get("max_seq_len", 4096))
    template = str(job.get("chat_template") or "gemma-4")

    t0 = time.time()
    model, tokenizer = FastModel.from_pretrained(
        model_name=job["base_model"],
        max_seq_length=max_seq,
        load_in_4bit=bool(lora.get("load_in_4bit", True)),
        dtype=None,
    )
    tokenizer = get_chat_template(tokenizer, chat_template=template)
    report["load_s"] = round(time.time() - t0, 1)
    emit("metric", load_s=report["load_s"])

    peft_kwargs: dict[str, Any] = {
        "finetune_vision_layers": False,
        "finetune_language_layers": True,
        "finetune_attention_modules": True,
        "finetune_mlp_modules": bool(lora.get("mlp", True)),
        "r": int(lora.get("r", 16)),
        "lora_alpha": int(lora.get("alpha", lora.get("r", 16))),
        "lora_dropout": float(lora.get("dropout", 0.0)),
        "bias": "none",
        "random_state": int(train_cfg.get("seed", 3407)),
        # Recalcular activaciones ahorra memoria a costa de tiempo: en una GPU
        # grande (H100 de 93 GB con la 12b en 20 GB) sobra memoria y conviene
        # apagarlo (lora.gradient_checkpointing = false).
        "use_gradient_checkpointing": lora.get("gradient_checkpointing", "unsloth"),
    }
    if lora.get("experts") is False:
        # MoE: el LoRA de los expertos (PEFT target_parameters) no convierte
        # a GGUF todavía; se limita a atención y la parte densa.
        peft_kwargs["target_modules"] = [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
        ]  # fmt: skip
    model = FastModel.get_peft_model(model, **peft_kwargs)
    lora_names = [n for n, _ in model.named_parameters() if "lora_" in n]
    report["lora"] = {
        "tensors": len(lora_names),
        "expert_tensors": sum("expert" in n for n in lora_names),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    emit("metric", lora=report["lora"])

    emit("phase", phase="preparing")
    data = job["dataset"]
    if data.get("prepared"):
        # Validado en el hub: los textos ya vienen con la plantilla aplicada y
        # filtrados por longitud (no se paga ese rato de CPU en el pod).
        texts = {
            split: read_prepared(root / f"data/prepared_{split}.jsonl")
            for split in ("train", "eval")
        }
        skipped = data.get("skipped") or {}
        if texts["train"] and not same_template(
            tokenizer, root / (data.get("check") or data["train"]), template, texts["train"][0]
        ):
            # La plantilla del entrenamiento no coincide con la de la validación:
            # mejor volver a aplicarla que entrenar con otro formato.
            emit("metric", prepared_mismatch=True)
            texts, skipped = prepare_texts(tokenizer, root, data, template, max_seq, train_cfg)
    else:
        texts, skipped = prepare_texts(tokenizer, root, data, template, max_seq, train_cfg)
    ds: dict[str, Any] = {split: Dataset.from_dict({"text": t}) for split, t in texts.items() if t}
    if "train" not in ds:
        raise RuntimeError(f"No quedan ejemplos de entrenamiento: {skipped.get('train')}")
    report["examples"] = {split: len(ds[split]) for split in ds}
    report["skipped"] = skipped
    emit("metric", examples=report["examples"], skipped=skipped)

    total_steps: dict[str, int] = {}

    class Events(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            total_steps["n"] = state.max_steps
            total_steps["t0"] = time.time()
            # Al reanudar, global_step empieza en el del checkpoint: la velocidad
            # se mide solo con los pasos de esta sesión.
            total_steps["start"] = state.global_step
            emit("phase", phase="training", total_steps=state.max_steps)

        def on_save(self, args, state, control, **kwargs):
            emit(
                "checkpoint",
                step=state.global_step,
                path=f"checkpoints/checkpoint-{state.global_step}",
            )

        def on_log(self, args, state, control, logs=None, **kwargs):
            event = progress_event(logs or {}, state, torch.cuda.max_memory_reserved())
            elapsed = time.time() - total_steps.get("t0", time.time())
            event["elapsed_s"] = round(elapsed, 1)
            done = state.global_step - total_steps.get("start", 0)
            if done > 0:
                event["eta_s"] = round(
                    elapsed / done * max(0, state.max_steps - state.global_step), 1
                )
            emit("progress", **event)

    if str(train_cfg.get("batch_size")) == "auto":
        emit("phase", phase="sizing")
        effective = effective_batch_of(train_cfg)
        # Peor caso: un batch con ejemplos del largo máximo admitido.
        chosen = probe_batch(model, effective, max_seq)
        train_cfg = {
            **train_cfg,
            "batch_size": chosen["batch"],
            "grad_accum": chosen["grad_accum"],
            "effective_batch": effective,
        }
        report["auto_batch"] = chosen
        emit("metric", auto_batch=chosen)

    emit("phase", phase="tokenizing")
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["eval"] if "eval" in ds else None,
        args=SFTConfig(**sft_args(train_cfg, max_seq, "eval" in ds, out)),
        callbacks=[Events()],
    )
    emit("phase", phase="masking")
    if template.startswith("gemma"):
        # Partes explícitas: la que detecta Unsloth para los Gemma 4 que llevan
        # bloque vacío incluye ese bloque en la respuesta, y entonces los
        # ejemplos con razonamiento (que no lo llevan) quedaban sin entrenar.
        # El bloque vacío se quita aparte (mask_sequence).
        try:
            trainer = train_on_responses_only(
                trainer, instruction_part="<|turn>user\n", response_part="<|turn>model\n"
            )
        except ValueError:
            trainer = train_on_responses_only(trainer)
    else:
        trainer = train_on_responses_only(trainer)
    report["masked_tool_responses"] = mask_tool_responses(trainer, tokenizer)
    report["tokens"] = token_stats(trainer.train_dataset)
    report["versions"] = library_versions()
    emit("metric", tokens=report["tokens"], versions=report["versions"])
    torch.cuda.reset_peak_memory_stats()
    resume = job.get("resume_from")
    if resume and not (root / resume).is_dir():
        raise RuntimeError(f"No está el checkpoint desde el que reanudar: {resume}")
    if resume:
        emit("metric", resumed_from=resume)
    stats = trainer.train(resume_from_checkpoint=str(root / resume) if resume else None)
    effective_batch = effective_batch_of(train_cfg)
    report["throughput"] = throughput(
        stats.metrics, trainer.state.global_step, effective_batch, report["tokens"]
    )
    report["train_s"] = round(stats.metrics["train_runtime"], 1)
    report["train_loss"] = round(stats.metrics["train_loss"], 4)
    report["peak_vram_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    if "eval" in ds:
        # Si la última evaluación periódica cayó en el último paso, no repetirla.
        last = next((h for h in reversed(trainer.state.log_history) if "eval_loss" in h), None)
        if last and last.get("step") == trainer.state.global_step:
            report["eval_loss"] = round(last["eval_loss"], 4)
        else:
            emit("phase", phase="evaluating")
            report["eval_loss"] = round(trainer.evaluate()["eval_loss"], 4)
    emit("metric", **{k: report[k] for k in ("train_s", "train_loss", "peak_vram_gib", "throughput") if k in report},
         **({"eval_loss": report["eval_loss"]} if "eval_loss" in report else {}))  # fmt: skip

    if job.get("smoke", True):
        emit("phase", phase="smoke")
        try:
            from unsloth import FastModel

            FastModel.for_inference(model)
            report["smoke"] = smoke_test(model, tokenizer, template)
        except Exception as exc:  # noqa: BLE001 — la prueba no tumba el entrenamiento
            report["smoke"] = {"ok": None, "error": f"{type(exc).__name__}: {exc}"[:500]}
        emit("metric", smoke={k: v for k, v in report["smoke"].items() if k != "cases"})

    emit("phase", phase="saving")
    lora_dir = out / "lora"
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))

    name = str(job.get("name") or job.get("id") or "lora")
    report["gguf"] = None
    if job["gguf"].get("convert", True):
        emit("phase", phase="converting")
        gguf_path = out / f"{name}-lora-f16.gguf"
        llama = Path(os.environ.get("LLAMA_CPP_DIR", "/opt/unsloth/llama.cpp"))
        env = {**os.environ, "PYTHONPATH": str(llama / "gguf-py")}
        cmd = [sys.executable, str(llama / "convert_lora_to_gguf.py"), str(lora_dir),
               "--outtype", "f16", "--outfile", str(gguf_path)]  # fmt: skip
        base_id = job["gguf"].get("base_model_id") or unquantized_repo(job["base_model"])
        cmd += ["--base-model-id", base_id]
        conv = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if conv.returncode == 0 and gguf_path.exists():
            report["gguf"] = gguf_path.name
            report["gguf_mb"] = round(gguf_path.stat().st_size / 2**20, 1)
        else:
            report["gguf_error"] = (conv.stderr or conv.stdout)[-2000:]
            print(report["gguf_error"], flush=True)

    report["total_s"] = round(time.time() - started, 1)
    report["phase_s"] = phase_seconds(PHASES, time.time())
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    emit("done", report=report)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 — el hub necesita saber por qué
        import traceback

        traceback.print_exc()
        emit("error", message=f"{type(exc).__name__}: {exc}"[:2000])
        sys.exit(1)
