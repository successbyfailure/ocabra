#!/usr/bin/env python3
"""Generate oCabra responses and score them with Google's official IFEval."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_SCORER_DEPENDENCIES = ("absl-py", "langdetect", "nltk", "immutabledict")


def _safe_model(model: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in model)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _write_progress(completed: int, total: int, stage: str) -> None:
    raw_path = os.environ.get("OCABRA_BENCHMARK_PROGRESS_PATH")
    if not raw_path:
        return
    path = Path(raw_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(
            {
                "completed": completed,
                "total": total,
                "unit": "casos",
                "stage": stage,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


# 500 y 529 («sobrecargado», kimi en Nvidia NIM): también pasajeros.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504, 529})
RETRY_DELAY_S = 10.0
# Lo que puede tardar en volver un nodo (reinicio del hub, túnel reconectando).
RETRY_WINDOW_S = 900.0


class CaseTimeout(RuntimeError):
    """Un caso que no contestó ni tras los reintentos: cuenta como fallado, no
    tumba la ejecución (si son muchos, ``timeout_rate`` invalida la nota)."""


def _retry_after(exc: urllib.error.HTTPError) -> float:
    try:
        return min(60.0, max(1.0, float(exc.headers.get("Retry-After") or RETRY_DELAY_S)))
    except (TypeError, ValueError):
        return RETRY_DELAY_S


# Tope de salida, razonamiento incluido. Con 4096 los modelos que razonan lo
# agotaban y devolvían la respuesta vacía (nemotron-ultra, 50-58 % de los casos;
# nemotron-super, 19 % de la final), que el scorer cuenta como instrucción no
# seguida. Igual que el resto de pruebas de chat de calidad (Escriba usa 16384).
MAX_OUTPUT_TOKENS = 16384
# Espera máxima por respuesta y reintentos si se agota. Con 600 s y sin
# reintento, un único caso colgado tumbaba los 541: el 01/12 falló así IFEval
# full en 6 de 7 modelos de Nvidia NIM (el proveedor a veces no contesta). 15 min
# cubren una generación legítima de 16384 tokens a 20-30 tok/s; un cuelgue se
# repite hasta TIMEOUT_RETRIES veces antes de dar el caso (y la ejecución) por
# perdidos.
REQUEST_TIMEOUT_S = 900
TIMEOUT_RETRIES = 2


def _request(prompt: str, model: str) -> tuple[str, float, dict[str, object]]:
    base_url = os.environ["OPENAI_COMPATIBLE_URL"].rstrip("/")
    endpoint = f"{base_url}/v1/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": MAX_OUTPUT_TOKENS,
        }
    ).encode()
    request = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Authorization": f"Bearer {os.environ['OPENAI_COMPATIBLE_KEY']}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    deadline = time.monotonic() + RETRY_WINDOW_S
    timeouts = 0
    while True:
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
                payload = json.loads(response.read().decode())
            break
        except urllib.error.HTTPError as exc:
            # Pasajero (el nodo del benchmark reconectando, cola llena): se espera.
            if exc.code in RETRYABLE_STATUS and time.monotonic() < deadline:
                time.sleep(_retry_after(exc))
                continue
            raise RuntimeError(f"IFEval no pudo generar una respuesta: {exc}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                if timeouts < TIMEOUT_RETRIES:
                    timeouts += 1
                    continue
                raise CaseTimeout(f"IFEval no pudo generar una respuesta: {exc}") from exc
            elif time.monotonic() < deadline:
                time.sleep(RETRY_DELAY_S)
                continue
            raise RuntimeError(f"IFEval no pudo generar una respuesta: {exc}") from exc
        except TimeoutError as exc:
            # La lectura de la respuesta se agota sin pasar por URLError.
            if timeouts < TIMEOUT_RETRIES:
                timeouts += 1
                continue
            raise CaseTimeout(f"IFEval no pudo generar una respuesta: {exc}") from exc
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"IFEval no pudo generar una respuesta: {exc}") from exc
    elapsed = time.monotonic() - started
    content = payload["choices"][0]["message"].get("content") or ""
    usage = payload.get("usage") or {}
    return (
        str(content),
        elapsed,
        {
            "finish_reason": payload["choices"][0].get("finish_reason"),
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    )


def _accuracy(path: Path) -> tuple[float, float, int, int]:
    prompt_total = prompt_correct = instruction_total = instruction_correct = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            followed = row["follow_instruction_list"]
            prompt_total += 1
            prompt_correct += int(all(followed))
            instruction_total += len(followed)
            instruction_correct += sum(bool(item) for item in followed)
    return (
        prompt_correct / prompt_total,
        instruction_correct / instruction_total,
        prompt_correct,
        instruction_correct,
    )


def _uv_python(uv: str) -> list[str]:
    command = [uv, "run"]
    for dependency in _SCORER_DEPENDENCIES:
        command.extend(("--with", dependency))
    return [*command, "python"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--concurrency", type=int, choices=range(1, 33), default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-done", action="store_true")
    args = parser.parse_args()

    dataset_root = args.source_root / "instruction_following_eval"
    official_input = dataset_root / "data" / "input_data.jsonl"
    if not official_input.is_file():
        raise SystemExit(f"No está el dataset oficial de IFEval: {official_input}")
    all_inputs = [json.loads(line) for line in official_input.read_text().splitlines() if line]
    inputs = all_inputs[: args.limit] if args.limit else all_inputs

    output = dataset_root / f"ocabra_results_{_safe_model(args.models)}"
    output.mkdir(parents=True, exist_ok=True)
    selected_input = output / "input_data.jsonl"
    responses_path = output / "responses.jsonl"
    _write_jsonl(selected_input, inputs)

    completed: dict[str, dict[str, object]] = {}
    if args.skip_done and responses_path.is_file():
        prompts = {item["prompt"] for item in inputs}
        completed = {
            row["prompt"]: row
            for row in (
                json.loads(line) for line in responses_path.read_text().splitlines() if line
            )
            if row["prompt"] in prompts
        }
        _write_jsonl(
            responses_path, [completed[r["prompt"]] for r in inputs if r["prompt"] in completed]
        )
    _write_progress(len(completed), len(inputs), "generating")
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        pending = {
            pool.submit(_request, item["prompt"], args.models): item["prompt"]
            for item in inputs
            if item["prompt"] not in completed
        }
        try:
            for future in as_completed(pending):
                prompt = pending[future]
                try:
                    response, latency, usage = future.result()
                except CaseTimeout:
                    # El caso cuenta como no seguido; la ejecución sigue.
                    response, latency = "", float(REQUEST_TIMEOUT_S * (1 + TIMEOUT_RETRIES))
                    usage = {"finish_reason": "timeout", "input_tokens": 0, "output_tokens": 0}
                completed[prompt] = {
                    "prompt": prompt,
                    "response": response,
                    "latency_s": latency,
                    **usage,
                }
                _write_jsonl(
                    responses_path,
                    [completed[r["prompt"]] for r in inputs if r["prompt"] in completed],
                )
                _write_progress(len(completed), len(inputs), "generating")
                print(f"IFEval {len(completed)}/{len(inputs)}", flush=True)
        finally:
            for future in pending:
                future.cancel()

    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("IFEval necesita uv para instalar el scorer oficial aislado")
    cache_root = Path(os.environ.get("UV_CACHE_DIR", output / ".uv-cache")).parent
    nltk_data = cache_root / "nltk_data"
    nltk_data.mkdir(parents=True, exist_ok=True)
    scorer_env = {**os.environ, "NLTK_DATA": str(nltk_data)}
    _write_progress(len(completed), len(inputs), "scoring")
    subprocess.run(
        [
            *_uv_python(uv),
            "-c",
            (
                "import nltk,sys; "
                "ok=nltk.download('punkt_tab', download_dir=sys.argv[1], quiet=True); "
                "raise SystemExit(0 if ok else 1)"
            ),
            str(nltk_data),
        ],
        cwd=args.source_root,
        env=scorer_env,
        check=True,
    )
    subprocess.run(
        [
            *_uv_python(uv),
            "-m",
            "instruction_following_eval.evaluation_main",
            f"--input_data={selected_input}",
            f"--input_response_data={responses_path}",
            f"--output_dir={output}",
        ],
        cwd=args.source_root,
        env=scorer_env,
        check=True,
    )

    strict = _accuracy(output / "eval_results_strict.jsonl")
    loose = _accuracy(output / "eval_results_loose.jsonl")
    cases = []
    strict_rows = (output / "eval_results_strict.jsonl").read_text().splitlines()
    for item, line in zip(inputs, strict_rows, strict=True):
        followed = json.loads(line)["follow_instruction_list"]
        response = completed[item["prompt"]]
        cases.append(
            {
                "case_id": f"ifeval:{item['key']}",
                "messages": [{"role": "user", "content": item["prompt"]}],
                "tools": None,
                "response": response["response"],
                "finish_reason": response.get("finish_reason"),
                "prompt_tokens": response["input_tokens"],
                "completion_tokens": response["output_tokens"],
                "passed": all(followed),
                "score": sum(followed) / len(followed),
            }
        )
    _write_jsonl(output / "runs.jsonl", cases)
    rows = list(completed.values())
    latencies = [float(row["latency_s"]) for row in rows]
    result = {
        "benchmark": "ifeval",
        "model": args.models,
        "status": "completed",
        "cases": len(inputs),
        "concurrency": args.concurrency,
        "output_limit": MAX_OUTPUT_TOKENS,
        "metrics": {
            "strict_prompt_accuracy": strict[0],
            "strict_instruction_accuracy": strict[1],
            "loose_prompt_accuracy": loose[0],
            "loose_instruction_accuracy": loose[1],
            "latency_s_p50": statistics.median(latencies),
            "input_tokens": sum(int(row["input_tokens"]) for row in rows),
            "output_tokens": sum(int(row["output_tokens"]) for row in rows),
            # Cortadas por el tope o vacías: si son muchas, la nota mide el tope.
            "truncated_rate": statistics.mean(case["finish_reason"] == "length" for case in cases),
            "empty_response_rate": statistics.mean(
                not str(case["response"] or "").strip() for case in cases
            ),
            # Casos sin respuesta del proveedor tras los reintentos.
            "timeout_rate": statistics.mean(case["finish_reason"] == "timeout" for case in cases),
        },
    }
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _write_progress(len(inputs), len(inputs), "completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
