"""Serial deployment probes. Only the long-document suite scores answer quality."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
import urllib.request
from pathlib import Path


def document(lines: int, depth: float) -> tuple[str, str]:
    key = hashlib.sha256(f"ocabra-v1/{lines}/{depth}".encode()).hexdigest()[:12]
    records = [
        f"Registro {i}: inventario ordinario, referencia {i * 137 % 10007}." for i in range(lines)
    ]
    records.insert(int(lines * depth), f"Clave de auditoría: {key}")
    return "\n".join(records) + "\nDevuelve únicamente la clave de auditoría.", key


def measure(model: str, prompt: str, limit: int) -> dict:
    messages = [{"role": "user", "content": prompt}]
    request = urllib.request.Request(
        os.environ["OPENAI_COMPATIBLE_URL"].rstrip("/") + "/v1/chat/completions",
        data=json.dumps(
            {
                "model": model,
                "messages": messages,
                "max_tokens": limit,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        ).encode(),
        headers={
            "Authorization": "Bearer " + os.environ["OPENAI_COMPATIBLE_KEY"],
            "Content-Type": "application/json",
        },
    )
    start = time.monotonic()
    first = last = finish = None
    parts = []
    usage = {}
    timings = {}
    done = False
    with urllib.request.urlopen(request, timeout=600) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(str(chunk["error"]))
            usage = chunk.get("usage") or usage
            timings = chunk.get("timings") or timings
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    last = time.monotonic()
                    first = first or last
                parts.append(delta.get("content") or "")
                finish = choice.get("finish_reason") or finish
    answer = "".join(parts).strip()
    if not done or first is None or not answer:
        raise RuntimeError("El modelo no produjo una respuesta de texto completa")
    ttft = first - start
    inp, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
    return {
        "messages": messages,
        "response": answer,
        "finish_reason": finish,
        "prompt_tokens": inp,
        "completion_tokens": out,
        "ttft_s": ttft,
        "prefill_tok_s": timings.get("prompt_per_second") or (inp / ttft if inp and ttft else None),
        "prefill_source": "motor" if timings.get("prompt_per_second") else "entrada / TTFT",
        "decode_tok_s": timings.get("predicted_per_second")
        or ((out - 1) / (last - first) if out and out > 1 and last > first else None),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--models", required=True)
    parser.add_argument(
        "--mode", choices=["quick", "speed", "documents", "screen_documents"], required=True
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("El umbral debe estar entre 0 y 1")
    output = args.source_root / "results_deployment"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.mode.endswith("documents"):
        sizes = (128,) if args.mode == "screen_documents" else (128, 512, 1024)
        for lines in sizes:
            for depth in (0.1, 0.5, 0.9):
                prompt, key = document(lines, depth)
                row = measure(args.models, prompt, 128)
                correct = row["response"] == key
                rows.append(
                    {
                        **row,
                        "case_id": f"{lines}-{depth}",
                        "depth": depth,
                        "lines": lines,
                        "passed": correct,
                        "score": int(correct),
                        "expected": key,
                    }
                )
        metrics = {"retrieval_accuracy": statistics.mean(r["score"] for r in rows)}
    else:
        if args.mode == "speed":
            measure(args.models, "Saluda en español.", 128)
        for lines in [0] if args.mode == "quick" else [12, 128, 512]:
            prefix = "\n".join(
                f"Entrada {lines}-{i}: se archivó el documento." for i in range(lines)
            )
            row = measure(args.models, prefix + "\nEnumera los meses del año.", 128)
            rows.append({**row, "case_id": f"speed-{lines}"})
        metrics = {}
        for name in ("prefill_tok_s", "decode_tok_s", "ttft_s"):
            values = [r[name] for r in rows if r[name] is not None]
            if values:
                metrics[name] = statistics.median(values)
    (output / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = {
        "benchmark": args.mode,
        "model": args.models,
        "cases": len(rows),
        "metrics": metrics,
        "status": "completed",
        "threshold": args.threshold,
        "samples": [
            {k: v for k, v in r.items() if k not in ("messages", "response")} for r in rows
        ],
    }
    (output / "results.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
