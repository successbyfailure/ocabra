"""Eligibility for a final on the same machine, using only this batch's short runs."""

from __future__ import annotations

from statistics import mean

SHORT_SUITES = ("criba", "criba_mixta", "criba_documentos", "criba_fuentes", "criba_capacidades")


def concurrency_limit(snapshot: dict | None, args: list[str]) -> tuple[int, list[str]]:
    requested = 4
    rest = []
    arguments = iter(args)
    for arg in arguments:
        if arg.split("=")[0] == "--concurrency":
            requested = int(arg.partition("=")[2] if "=" in arg else next(arguments, "0"))
            if not 1 <= requested <= 32:
                raise ValueError("La concurrencia debe estar entre 1 y 32")
        else:
            rest.append(arg)
    if snapshot is None:  # El proveedor API gestiona su propia capacidad.
        return requested, rest
    presets = snapshot.get("presets") or []
    slots = [
        p.get("effectiveParallelism") or p.get("parallelism")
        for p in presets
        if p.get("enabled") is not False and p.get("fits") is not False
    ]
    if not slots:
        slots = [
            (snapshot.get("server") or {}).get("ollamaNumParallel")
            or (snapshot.get("config") or {}).get("parallel_slots")
        ]
    known = [n for n in slots if isinstance(n, int) and n > 0]
    return min(requested, min(known, default=1)), rest


def quality(app: str, result: dict) -> float | None:
    metrics = result.get("metrics") or {}
    if app == "ocabra" and result.get("benchmark") == "screen_sources":
        scores = [metrics.get("grounded_accuracy"), metrics.get("abstention_accuracy")]
        if all(isinstance(score, (int, float)) and 0 <= score <= 1 for score in scores):
            return mean(scores)
        return None
    if app == "ocabra" and result.get("benchmark") == "screen_capabilities":
        score = metrics.get("overall_accuracy")
        return score if isinstance(score, (int, float)) and 0 <= score <= 1 else None
    if app == "bfcl" and result.get("primary_metric") == "sample_accuracy":
        return metrics.get("sample_accuracy")
    if app == "corrala":
        rows = [
            r
            for r in metrics
            if isinstance(r, dict)
            and r.get("runs")
            and isinstance(r.get("quality", {}).get("pass_rate"), (float, int))
        ]
        count = sum(r["runs"] for r in rows)
        return sum(r["runs"] * r["quality"]["pass_rate"] for r in rows) / count if count else None
    if app == "escriba":
        scores = []
        for row in result.values():
            for group in (row.get("quality", {}) if isinstance(row, dict) else {}).values():
                c, p = group.get("coverage"), group.get("precision")
                if isinstance(c, (int, float)) and isinstance(p, (int, float)):
                    scores.append(2 * c * p / (c + p) if c + p else 0)
        return mean(scores) if scores else None
    key = {
        "bfcl": "simple_accuracy",
        "ifeval": "strict_prompt_accuracy",
        "fulcrum": "capability_rate",
        "ocabra": "retrieval_accuracy",
    }.get(app)
    return metrics.get(key)


def screening_decision(run, screens) -> str:
    smoke = next((s for s in screens if s.app == "ocabra" and s.suite == "criba"), None)
    if smoke is None:
        return "ready"
    model = run.models[run.current_model_index]
    is_short = run.suite in SHORT_SUITES
    scores = []
    for stage in [smoke] if is_short else screens:
        result = (stage.result or {}).get(model)
        if result is None:
            if (
                stage.status in {"completed", "failed", "cancelled"}
                or model in stage.models[: stage.current_model_index]
            ):
                return f"Sin resultado de criba en {stage.app}/{stage.suite}"
            return "waiting"
        if result.get("status") == "screened_out":
            return result["reason"]
        if stage is not smoke:
            score = quality(stage.app, result)
            if not isinstance(score, (float, int)) or not 0 <= score <= 1:
                return f"Sin puntuación de criba en {stage.app}/{stage.suite}"
            scores.append(score)
    threshold = smoke.result[model]["threshold"]
    if scores and mean(scores) < threshold:
        return f"Media de criba {mean(scores):.1%}, umbral {threshold:.1%}"
    return "ready"
