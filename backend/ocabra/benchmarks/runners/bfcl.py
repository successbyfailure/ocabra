#!/usr/bin/env python3
"""Run pinned BFCL code against any oCabra OpenAI-compatible profile."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import shutil
import sys
import threading
from pathlib import Path
from types import SimpleNamespace


def _safe_model(model: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in model)


def _inside_official_environment(source: Path) -> None:
    if os.environ.get("OCABRA_BFCL_ENV") == "1":
        return
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("BFCL necesita uv para crear su entorno oficial aislado")
    env = dict(os.environ)
    env["OCABRA_BFCL_ENV"] = "1"
    os.execvpe(
        uv,
        _official_environment_command(uv, source),
        env,
    )


def _official_environment_command(uv: str, source: Path) -> list[str]:
    """Add dependencies used by BFCL imports but omitted from its project file."""
    return [
        uv,
        "run",
        "--project",
        str(source),
        "--with",
        "soundfile",
        "python",
        str(Path(__file__).resolve()),
        *sys.argv[1:],
    ]


def _number(value: str | None) -> float | None:
    if value is None or not value.strip() or value.strip().lower() == "nan":
        return None
    try:
        normalized = value.strip()
        if normalized.endswith("%"):
            return float(normalized[:-1]) / 100
        return float(normalized)
    except ValueError:
        return None


def _write_progress(completed: int, total: int, stage: str) -> None:
    raw_path = os.environ.get("OCABRA_BENCHMARK_PROGRESS_PATH")
    if not raw_path or total <= 0:
        return
    path = Path(raw_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(
            {
                "completed": min(completed, total),
                "total": total,
                "unit": "casos",
                "stage": stage,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _line_count(path: Path) -> int:
    try:
        with path.open(encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except OSError:
        return 0


def _expanded_categories(
    categories: list[str],
    collection_mapping: dict[str, list[str]],
) -> list[str]:
    expanded: list[str] = []
    for category in categories:
        for item in collection_mapping.get(category, [category]):
            if item not in expanded:
                expanded.append(item)
    return expanded


def _watch_generation_progress(
    project: Path,
    result_root: Path,
    categories: list[str],
    version_prefix: str,
    stop: threading.Event,
    selected_total: int | None = None,
) -> None:
    total = sum(
        _line_count(project / "bfcl_eval" / "data" / f"{version_prefix}_{category}.json")
        for category in categories
    )
    total = selected_total or total
    while True:
        completed = sum(
            _line_count(path)
            for category in categories
            for path in result_root.rglob(f"{version_prefix}_{category}_result.json")
        )
        _write_progress(completed, total, "generating")
        if stop.wait(1):
            return


INFERENCE_ERROR = "Error during inference"


def _is_inference_error(entry: dict) -> bool:
    """Caso que BFCL guardó como error de la llamada (no como respuesta del modelo)."""
    return str(entry.get("result", "")).startswith(INFERENCE_ERROR)


def _drop_errored_results(root: Path) -> int:
    """Quita de los ficheros de resultados los casos que acabaron en error.

    BFCL genera con ``allow_overwrite=False`` y salta todo caso que ya tenga
    línea; sin esto, reanudar una ejecución dejaba los errores del proveedor
    como respuestas malas en vez de repetirlos.
    """
    removed = 0
    if not root.is_dir():
        return 0
    for path in root.rglob("*_result.json"):
        lines = path.read_text(encoding="utf-8").splitlines()
        kept = [line for line in lines if not line or not _is_inference_error(json.loads(line))]
        if len(kept) != len(lines):
            removed += len(lines) - len(kept)
            path.write_text("".join(line + "\n" for line in kept if line), encoding="utf-8")
    return removed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--concurrency", type=int, choices=range(1, 33), default=1)
    parser.add_argument("--limit", type=int, choices=range(1, 401))
    parser.add_argument("--categories", default="simple_python")
    parser.add_argument("--skip-done", action="store_true")
    args = parser.parse_args()
    project = args.source_root / "berkeley-function-call-leaderboard"
    _inside_official_environment(project)
    sys.path.insert(0, str(project))

    base_url = os.environ["OPENAI_COMPATIBLE_URL"].rstrip("/")
    os.environ["OPENAI_BASE_URL"] = base_url if base_url.endswith("/v1") else base_url + "/v1"
    os.environ["OPENAI_API_KEY"] = os.environ["OPENAI_COMPATIBLE_KEY"]

    from bfcl_eval import _llm_response_generation as generation
    from bfcl_eval.constants.category_mapping import (  # noqa: PLC0415
        TEST_COLLECTION_MAPPING,
        VERSION_PREFIX,
    )
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig  # noqa: PLC0415
    from bfcl_eval.eval_checker.eval_runner import main as evaluate  # noqa: PLC0415
    from bfcl_eval.model_handler.api_inference.openai_completion import (  # noqa: PLC0415
        OpenAICompletionsHandler,
    )

    model = args.models
    MODEL_CONFIG_MAPPING[model] = config = ModelConfig(
        model_name=model,
        display_name=model,
        url="",
        org="oCabra",
        license="local",
        model_handler=OpenAICompletionsHandler,
        is_fc_model=True,
        # Las APIs OpenAI no admiten «.» en los nombres de función: BFCL manda
        # math.factorial como math_factorial y solo lo deshace al puntuar con
        # esto. Sin ello, ~380 respuestas correctas por modelo contaban como
        # «nombre de función incorrecto» (simple, java y multiple).
        underscore_to_dot=True,
    )
    # Al puntuar, BFCL saca el nombre del directorio de resultados, donde «/»
    # pasó a «_», y lo deshace cambiando cada «_» por «/»: un backend como
    # llama_cpp/gemma4:26b volvía como «llama/cpp/gemma4:26b» y la evaluación
    # moría con KeyError tras generar los 400 casos (2026-11-27).
    MODEL_CONFIG_MAPPING.setdefault(model.replace("_", "/"), config)
    result_dir = f"ocabra_bfcl_raw_{_safe_model(model)}"
    score_dir = f"ocabra_bfcl_scores_{_safe_model(model)}"
    categories = [item.strip() for item in args.categories.split(",") if item.strip()]
    expanded = _expanded_categories(categories, TEST_COLLECTION_MAPPING)
    total = sum(
        _line_count(project / "bfcl_eval" / "data" / f"{VERSION_PREFIX}_{category}.json")
        for category in expanded
    )
    if args.limit:
        result_dir += f"_first_{args.limit}"

        selected = {}
        for category in expanded:
            path = project / "bfcl_eval" / "data" / f"{VERSION_PREFIX}_{category}.json"
            selected[category] = [
                json.loads(line)["id"] for line in path.read_text().splitlines()[: args.limit]
            ]
        ids_file = project / result_dir / "selected_ids.json"
        ids_file.parent.mkdir(parents=True, exist_ok=True)
        ids_file.write_text(json.dumps(selected))
        generation.TEST_IDS_TO_GENERATE_PATH = ids_file
        total = sum(map(len, selected.values()))
    retried = _drop_errored_results(project / result_dir)
    if retried:
        print(f"BFCL: {retried} casos con error de inferencia se repiten", flush=True)
    stop = threading.Event()
    watcher = threading.Thread(
        target=_watch_generation_progress,
        args=(project, project / result_dir, expanded, VERSION_PREFIX, stop, total),
        daemon=True,
    )
    watcher.start()
    try:
        generation.main(
            SimpleNamespace(
                model=[model],
                test_category=categories,
                temperature=0.001,
                include_input_log=True,
                exclude_state_log=False,
                num_gpus=1,
                num_threads=args.concurrency,
                gpu_memory_utilization=0.9,
                backend="sglang",
                skip_server_setup=True,
                local_model_path=None,
                result_dir=result_dir,
                allow_overwrite=False,
                run_ids=bool(args.limit),
            )
        )
    finally:
        stop.set()
        watcher.join(timeout=2)
    _write_progress(total, total, "scoring")
    evaluate([model], categories, result_dir, score_dir, partial_eval=bool(args.limit))

    score_path = project / score_dir / "data_non_live.csv"
    with score_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    row = next((item for item in rows if item.get("Model") == model), rows[-1])
    metric_columns = {
        "non_live_accuracy": "Non-Live Overall Acc",
        "simple_accuracy": "Python Simple AST",
        "multiple_accuracy": "Multiple AST",
        "parallel_accuracy": "Parallel AST",
        "parallel_multiple_accuracy": "Parallel Multiple AST",
        "irrelevance_accuracy": "Irrelevance Detection",
    }
    metrics = {
        key: number
        for key, column in metric_columns.items()
        if (number := _number(row.get(column))) is not None
    }
    primary = "simple_accuracy" if categories == ["simple_python"] else "non_live_accuracy"
    if categories == ["simple_python"]:
        # La media non-live de BFCL incluye categorías que esta suite no mide:
        # con solo simple_python sale ~0,08 y engaña a quien la mire.
        metrics.pop("non_live_accuracy", None)
    output = project / f"ocabra_results_{_safe_model(model)}"
    output.mkdir(parents=True, exist_ok=True)
    mixed_sample = bool(args.limit and len(expanded) > 1)
    evaluated = set()
    correct = 0
    seen = errored = 0
    with (output / "runs.jsonl").open("w", encoding="utf-8") as handle:
        for category in expanded:
            raw = next((project / result_dir).rglob(f"{VERSION_PREFIX}_{category}_result.json"))
            scores = next((project / score_dir).rglob(f"{VERSION_PREFIX}_{category}_score.json"))
            failures = {
                json.loads(line)["id"] for line in scores.read_text().splitlines()[1:] if line
            }
            for line in raw.read_text().splitlines():
                entry = json.loads(line)
                log = (entry.get("inference_log") or [{}])[0].get("content") or {}
                message = log.get("message") if isinstance(log, dict) else None
                passed = entry["id"] not in failures
                seen += 1
                errored += _is_inference_error(entry)
                if mixed_sample:
                    if entry["id"] not in selected[category] or entry["id"] in evaluated:
                        raise RuntimeError("BFCL devolvió un caso ajeno o duplicado en la muestra")
                    evaluated.add(entry["id"])
                    correct += int(passed)
                case = {
                    "case_id": f"bfcl:{entry['id']}",
                    "messages": ast.literal_eval(message) if message else None,
                    "tools": log.get("tools") if isinstance(log, dict) else None,
                    "response": entry["result"],
                    "finish_reason": entry.get("finish_reason"),
                    "passed": passed,
                    "score": int(passed),
                    "prompt_tokens": entry.get("input_token_count"),
                    "completion_tokens": entry.get("output_token_count"),
                }
                handle.write(json.dumps(case) + "\n")
    if seen:
        # Casos que se quedaron en error de la llamada (el proveedor no
        # contestó ni tras los reintentos del cliente): puntúan como fallo.
        metrics["inference_error_rate"] = errored / seen
    if mixed_sample:
        if len(evaluated) != total or total == 0:
            raise RuntimeError("BFCL no completó todos los casos de la muestra")
        primary = "sample_accuracy"
        metrics = {primary: correct / total}
    result = {
        "benchmark": "bfcl_v4",
        "model": model,
        "status": "completed",
        "categories": categories,
        "primary_metric": primary,
        "cases": total,
        "concurrency": args.concurrency,
        "metrics": metrics,
    }
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _write_progress(total, total, "completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
