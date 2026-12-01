"""Repuntúa intentos ya hechos de las suites deterministas de oCabra.

Cada intento guarda en sus artefactos el ``runs.jsonl`` con la respuesta de cada
caso, así que un cambio de criterio de puntuación no obliga a repetir
ejecuciones (en pods, horas y dinero). Solo afecta a las suites cuyo runner es
``deployment.py`` y se puede repuntuar (fuentes, capacidades y documentos).

    python -m ocabra.benchmarks.regrade            # informe, no escribe nada
    python -m ocabra.benchmarks.regrade --apply    # actualiza intentos y ejecuciones

El resultado anterior queda en ``result.metrics_before`` y el criterio aplicado
en ``result.scoring_revision``; un intento ya puntuado con el criterio actual se
salta, así que se puede lanzar las veces que haga falta.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import tarfile
from dataclasses import dataclass
from datetime import UTC, datetime

import sqlalchemy as sa

from ocabra.benchmarks.catalog import APPS
from ocabra.benchmarks.runners import deployment

RUNS_PATH = "source/results_deployment/runs.jsonl"
REGRADABLE_MODES = (
    *deployment.SOURCE_MODES,
    *deployment.CAPABILITY_MODES,
    "documents",
    "screen_documents",
)
DATASET_REVISIONS = {
    **dict.fromkeys(deployment.SOURCE_MODES, deployment.SOURCE_DATASET_REVISION),
    **dict.fromkeys(deployment.CAPABILITY_MODES, deployment.CAPABILITY_DATASET_REVISION),
}


@dataclass
class Change:
    attempt_id: str
    run_id: str
    model: str
    suite: str
    before: dict
    after: dict


def suite_mode(app: str, suite: str, suite_args: list[str] | None) -> str | None:
    """El ``--mode`` con el que corrió la suite (el de la ejecución o el del catálogo)."""
    spec = APPS.get(app)
    if spec is None or suite not in spec.suites:
        return None
    args = [*spec.suites[suite].default_args, *(suite_args or [])]
    mode = None
    for index, value in enumerate(args):
        if value == "--mode" and index + 1 < len(args):
            mode = args[index + 1]
        elif value.startswith("--mode="):
            mode = value.split("=", 1)[1]
    return mode if mode in REGRADABLE_MODES else None


def read_rows(archive: bytes) -> list[dict] | None:
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        try:
            member = tar.extractfile(RUNS_PATH)
        except KeyError:
            return None
        if member is None:
            return None
        return [json.loads(line) for line in member.read().decode().splitlines() if line]


def regraded_result(result: dict, mode: str, rows: list[dict]) -> dict:
    """El ``result`` del intento con métricas y muestras del criterio actual."""
    regraded, metrics = deployment.regrade(mode, rows)
    new = dict(result)
    new["metrics_before"] = result.get("metrics_before") or result.get("metrics")
    new["metrics"] = metrics
    new["samples"] = [
        {key: value for key, value in row.items() if key not in ("messages", "response")}
        for row in regraded
    ]
    new["scoring_revision"] = deployment.SCORING_REVISION
    new["regraded_at"] = datetime.now(UTC).isoformat()
    if mode in DATASET_REVISIONS:
        new["dataset_revision"] = DATASET_REVISIONS[mode]
    return new


async def regrade_all(*, apply: bool) -> list[Change]:
    import ocabra.db.auth  # noqa: F401 — benchmark_runs.created_by → users al escribir
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.benchmarks import BenchmarkArtifact, BenchmarkAttempt, BenchmarkRun

    changes: list[Change] = []
    async with AsyncSessionLocal() as session:
        query = (
            sa.select(BenchmarkAttempt, BenchmarkRun, BenchmarkArtifact.data)
            .join(BenchmarkRun, BenchmarkRun.id == BenchmarkAttempt.run_id)
            .join(BenchmarkArtifact, BenchmarkArtifact.attempt_id == BenchmarkAttempt.id)
            .where(BenchmarkAttempt.status == "completed")
            .order_by(BenchmarkAttempt.finished_at)
        )
        for attempt, run, archive in (await session.execute(query)).all():
            mode = suite_mode(run.app, run.suite, run.suite_args)
            result = attempt.result
            if mode is None or not isinstance(result, dict):
                continue
            if result.get("scoring_revision") == deployment.SCORING_REVISION:
                continue
            rows = read_rows(archive)
            if not rows:
                continue
            new = regraded_result(result, mode, rows)
            changes.append(
                Change(
                    str(attempt.id),
                    str(run.id),
                    attempt.model,
                    f"{run.app}/{run.suite}",
                    result.get("metrics") or {},
                    new["metrics"],
                )
            )
            if not apply:
                continue
            attempt.result = new
            # La ejecución guarda una copia del resultado del modelo: se cambia
            # solo si es la de este intento (no la de un reintento posterior).
            if isinstance(run.result, dict) and run.result.get(attempt.model) == result:
                run.result = {**run.result, attempt.model: new}
        if apply:
            await session.commit()
    return changes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--apply", action="store_true", help="escribir los cambios")
    args = parser.parse_args(argv)
    changes = asyncio.run(regrade_all(apply=args.apply))

    def pct(value: object) -> str:
        return f"{value * 100:.0f} %" if isinstance(value, (int, float)) else "—"

    for change in changes:
        keys = sorted(set(change.before) | set(change.after))
        moved = ", ".join(
            f"{key} {pct(change.before.get(key))}→{pct(change.after.get(key))}"
            for key in keys
            if change.before.get(key) != change.after.get(key)
            and key.endswith(("accuracy", "format_rate"))
        )
        print(
            f"{change.model} · {change.suite} · {change.attempt_id[:8]}: {moved or 'sin cambios'}"
        )
    verb = "Repuntuados" if args.apply else "Se repuntuarían (usa --apply)"
    print(f"{verb}: {len(changes)} intentos")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
