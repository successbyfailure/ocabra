"""Marca los intentos terminados cuya nota no mide el modelo.

No borra nada: borrar un intento se lleva sus capturas, y muchas respuestas de
un intento inválido siguen siendo buen material (las no cortadas de un modelo
grande, por ejemplo). La marca queda en ``result.invalid`` y el API la
publica como ``scoringIssue`` del intento: el ranking lo salta y usa la medida
válida anterior. Las reglas comprueban cada caso con sus propios datos:

- **proveedor**: con un proveedor externo, más del 2 % de las peticiones
  capturadas acabaron en 429/5xx (antes no se reintentaban y el runner las
  puntuaba como respuestas malas).
- **tope**: respuestas cortadas por un tope de salida que ya no se usa (256
  tokens en fuentes/capacidades/documentos antes de la 0.166.0; 4096 en IFEval
  antes de la 0.167.0), en más del 5 % de los casos de IFEval (y al menos dos) o en cualquiera
  de las suites deterministas.
- **ollama-ifeval**: ``ollama/gemma4`` en IFEval con el tope de 4096 (agota el
  razonamiento y deja un 20-24 % de respuestas vacías; sin artefactos que lo
  midan caso a caso).
- **pod-sin-perfil**: medido en un pod antes de la 0.145.6, que no recibía los
  ``request_defaults`` de nuestros perfiles (otro muestreo: no compara).

    python -m ocabra.benchmarks.invalidate            # qué se marcaría
    python -m ocabra.benchmarks.invalidate --apply    # marcar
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

PROVIDER_ERROR_TOLERANCE = 0.02
IFEVAL_CUT_TOLERANCE = 0.05
OLD_IFEVAL_LIMIT = 4096
POD_DEFAULTS_FIXED_AT = datetime(2026, 11, 27, 5, 1, tzinfo=UTC)  # 0.145.6
DETERMINISTIC_SUITES = {
    "fuentes",
    "criba_fuentes",
    "capacidades",
    "criba_capacidades",
    "documentos",
    "criba_documentos",
}


@dataclass
class Mark:
    attempt_id: str
    model: str
    suite: str
    rule: str
    reason: str


def ifeval_cut_rate(archive: bytes | None) -> tuple[float, int] | None:
    """Fracción de respuestas vacías o cortadas en el ``runs.jsonl`` de IFEval."""
    if not archive:
        return None
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        member = next((m for m in tar.getmembers() if m.name.endswith("/runs.jsonl")), None)
        handle = tar.extractfile(member) if member else None
        if handle is None:
            return None
        rows = [json.loads(line) for line in handle.read().decode().splitlines() if line]
    if not rows:
        return None
    cut = sum(
        row.get("finish_reason") == "length" or not str(row.get("response") or "").strip()
        for row in rows
    )
    return cut / len(rows), len(rows)


def classify(
    *,
    app: str,
    suite: str,
    model: str,
    result: dict,
    provider: bool,
    pod: bool,
    finished_at: datetime | None,
    capture_status: list[int | None],
    archive: bytes | None,
) -> tuple[str, str] | None:
    """La regla que invalida el intento y su motivo legible, o None."""
    failed = sum(1 for status in capture_status if status is not None and status >= 400)
    if provider and capture_status and failed >= 2:
        if failed > len(capture_status) * PROVIDER_ERROR_TOLERANCE:
            return (
                "proveedor",
                f"El proveedor devolvió error (429/5xx) en {failed} de {len(capture_status)} "
                "peticiones y el runner las puntuó como respuestas malas: la nota no mide "
                "el modelo. Relánzalo (desde la 0.166.0 se reintentan).",
            )
    metrics = result.get("metrics") if isinstance(result.get("metrics"), dict) else {}
    if app in {"ocabra", "api"} and suite in DETERMINISTIC_SUITES:
        truncated = metrics.get("truncated_rate") or 0
        if result.get("metrics_before") is not None and truncated > 0:
            return (
                "tope",
                f"El {truncated:.0%} de las respuestas se cortó en el tope de 256 tokens "
                "(razonamiento incluido) que se usaba antes de la 0.166.0: no mide el modelo.",
            )
    if app == "ifeval" and (result.get("output_limit") or OLD_IFEVAL_LIMIT) <= OLD_IFEVAL_LIMIT:
        if model.startswith("ollama/gemma4"):
            return (
                "ollama-ifeval",
                "Ollama con gemma4 agota el tope de 4096 tokens razonando y deja un 20-24 % "
                "de respuestas vacías, que IFEval puntúa como instrucciones no seguidas.",
            )
        cut = ifeval_cut_rate(archive)
        # Una sola cortada (1 de 12 en la criba) puede ser un desbocamiento real.
        if cut is not None and cut[0] > IFEVAL_CUT_TOLERANCE and cut[0] * cut[1] >= 2:
            return (
                "tope",
                f"El {cut[0]:.0%} de las {cut[1]} respuestas quedó vacía o cortada en el tope "
                "de 4096 tokens (razonamiento incluido) que IFEval usaba antes de la 0.167.0: "
                "la nota mide el tope, no el modelo.",
            )
    if pod and finished_at is not None and finished_at < POD_DEFAULTS_FIXED_AT:
        return (
            "pod-sin-perfil",
            "Medido en un pod antes de la 0.145.6, que no recibía los ajustes de muestreo "
            "de nuestros perfiles: es otra configuración y no compara con el resto.",
        )
    return None


async def mark_all(*, apply: bool) -> list[Mark]:
    import ocabra.db.auth  # noqa: F401 — benchmark_runs.created_by → users al escribir
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.benchmarks import (
        BenchmarkArtifact,
        BenchmarkAttempt,
        BenchmarkCapture,
        BenchmarkRun,
    )

    marks: list[Mark] = []
    async with AsyncSessionLocal() as session:
        statuses: dict = {}
        for attempt_id, status in (
            await session.execute(
                sa.select(BenchmarkCapture.attempt_id, BenchmarkCapture.status_code)
            )
        ).all():
            statuses.setdefault(attempt_id, []).append(status)
        query = (
            sa.select(BenchmarkAttempt, BenchmarkRun)
            .join(BenchmarkRun, BenchmarkRun.id == BenchmarkAttempt.run_id)
            .where(BenchmarkAttempt.status == "completed")
            .order_by(BenchmarkAttempt.finished_at)
        )
        for attempt, run in (await session.execute(query)).all():
            result = attempt.result
            if not isinstance(result, dict) or isinstance(result.get("invalid"), dict):
                continue
            archive = None
            if run.app == "ifeval":
                archive = await session.scalar(
                    sa.select(BenchmarkArtifact.data).where(
                        BenchmarkArtifact.attempt_id == attempt.id
                    )
                )
            found = classify(
                app=run.app,
                suite=run.suite,
                model=attempt.model,
                result=result,
                provider=run.provider_id is not None,
                pod=run.cloud is not None or str(run.node or "").startswith("ocabra-"),
                finished_at=attempt.finished_at,
                capture_status=statuses.get(attempt.id, []),
                archive=archive,
            )
            if found is None:
                continue
            rule, reason = found
            marks.append(
                Mark(str(attempt.id), attempt.model, f"{run.app}/{run.suite}", rule, reason)
            )
            if not apply:
                continue
            marked = {
                **result,
                "invalid": {
                    "rule": rule,
                    "reason": reason,
                    "marked_at": datetime.now(UTC).isoformat(),
                },
            }
            attempt.result = marked
            if isinstance(run.result, dict) and run.result.get(attempt.model) == result:
                run.result = {**run.result, attempt.model: marked}
        if apply:
            await session.commit()
    return marks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--apply", action="store_true", help="escribir las marcas")
    args = parser.parse_args(argv)
    marks = asyncio.run(mark_all(apply=args.apply))
    by_rule: dict[str, int] = {}
    for mark in marks:
        by_rule[mark.rule] = by_rule.get(mark.rule, 0) + 1
        print(f"[{mark.rule}] {mark.model} · {mark.suite} · {mark.attempt_id[:8]}: {mark.reason}")
    verb = "Marcados" if args.apply else "Se marcarían (usa --apply)"
    summary = ", ".join(f"{rule} {count}" for rule, count in sorted(by_rule.items()))
    print(f"{verb}: {len(marks)} intentos ({summary or 'ninguno'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
