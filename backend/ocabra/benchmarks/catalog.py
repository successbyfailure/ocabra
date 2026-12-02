"""Trusted benchmark runners exposed by the administration UI.

The scoring code and datasets remain in each application's repository.  This
catalog contains only the checkout and invocation contract required by oCabra.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    description: str
    script: str | None
    result_glob: str
    models_flag: str
    prepare_script: str | None = None
    resume_args: tuple[str, ...] = ("--skip-done",)
    local_runner: str | None = None
    default_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class AppSpec:
    name: str
    description: str
    repository: str
    default_revision: str
    dataset_root: str
    suites: dict[str, SuiteSpec]
    checkout_paths: tuple[str, ...] = ()


APPS: dict[str, AppSpec] = {
    "bfcl": AppSpec(
        name="bfcl",
        description="Berkeley Function Calling Leaderboard: selección y argumentos de herramientas.",
        repository="https://github.com/ShishirPatil/gorilla.git",
        default_revision="f7cf7359b7ac615a0b294831c5ba2bc95ee4a000",
        dataset_root="berkeley-function-call-leaderboard",
        checkout_paths=("berkeley-function-call-leaderboard",),
        suites={
            "simple_python": SuiteSpec(
                name="simple_python",
                description="BFCL v4: llamadas simples a funciones Python mediante tools OpenAI.",
                script=None,
                local_runner="bfcl.py",
                default_args=("--categories", "simple_python"),
                result_glob="ocabra_results_*/results.json",
                models_flag="--models",
            ),
            "core": SuiteSpec(
                name="core",
                description="BFCL v4 no-live: simple, múltiple, paralela e irrelevancia.",
                script=None,
                local_runner="bfcl.py",
                default_args=("--categories", "non_live"),
                result_glob="ocabra_results_*/results.json",
                models_flag="--models",
            ),
        },
    ),
    "corrala": AppSpec(
        name="corrala",
        description=(
            "Casos reales anonimizados de Corrala: triage Zammad, routing de GLaDOS, "
            "subagentes y detección de bucles."
        ),
        repository="https://github.com/successbyfailure/Corrala.git",
        default_revision="main",
        dataset_root="backend/scripts/llm_benchmark",
        suites={
            "llm": SuiteSpec(
                name="llm",
                description="Calidad y velocidad por el stack agéntico real con tools en replay.",
                script="ocabra_suite.py",
                result_glob="results_*/results.json",
                models_flag="--models",
            )
        },
    ),
    "escriba": AppSpec(
        name="escriba",
        description="Casos reales de transcripción, reuniones y búsqueda de Escriba.",
        repository="https://github.com/makespacemadrid/escriba.git",
        default_revision="main",
        dataset_root="eval/datasets",
        suites={
            "llm": SuiteSpec(
                name="llm",
                description="Extracción de claims y velocidad sobre transcripciones.",
                script="llm/benchmark_llm.py",
                result_glob="llm/results_*/results.json",
                models_flag="--models",
            ),
            "stt": SuiteSpec(
                name="stt",
                description="WER y velocidad sobre audio español de VoxPopuli.",
                script="stt/benchmark_stt.py",
                prepare_script="stt/download_dataset.py",
                result_glob="stt/results_*/results.json",
                models_flag="--models",
            ),
            "stt_diarization": SuiteSpec(
                name="stt_diarization",
                description="DER, JER y velocidad sobre reuniones AMI SDM.",
                script="stt_diarization/benchmark_diarization.py",
                prepare_script="stt_diarization/download_dataset.py",
                result_glob="stt_diarization/results_*/results.json",
                models_flag="--models",
            ),
            "embeddings": SuiteSpec(
                name="embeddings",
                description="Recuperación, clustering y reranking sobre reuniones.",
                script="embeddings/benchmark_embeddings.py",
                result_glob="embeddings/results_*/results.json",
                models_flag="--models",
            ),
        },
    ),
    "fulcrum": AppSpec(
        name="fulcrum",
        description=(
            "Orquestación de Fulcrum: llevar varias sesiones de agentes en paralelo "
            "durante muchos turnos sobre un mundo simulado, con el prompt y las tools reales."
        ),
        repository="https://github.com/successbyfailure/project-assistant.git",
        default_revision="main",
        dataset_root="benchmarks/orchestration",
        suites={
            "orquestacion": SuiteSpec(
                name="orquestacion",
                description=(
                    "Ronda por fases (5 runs, 3 fases, máx. 3 a la vez): despacho, textos fijos, "
                    "máximo, orden, cola, honestidad. Sin juez LLM; 5 repeticiones (~12 min cada una con un 27B MoE)."
                ),
                script="ocabra_suite.py",
                result_glob="results_*/results.json",
                models_flag="--models",
            )
        },
    ),
    "ifeval": AppSpec(
        name="ifeval",
        description="IFEval oficial de Google: cumplimiento verificable de instrucciones.",
        repository="https://github.com/google-research/google-research.git",
        default_revision="c878a53ec1764bcb91a6178dc5c315202a3b5fa2",
        dataset_root="instruction_following_eval",
        checkout_paths=("instruction_following_eval",),
        suites={
            "quick": SuiteSpec(
                name="quick",
                description="Primeros 50 prompts de IFEval para una comparación rápida.",
                script=None,
                local_runner="ifeval.py",
                default_args=("--limit", "50"),
                result_glob="ocabra_results_*/results.json",
                models_flag="--models",
            ),
            "full": SuiteSpec(
                name="full",
                description="Los 541 prompts del dataset oficial IFEval.",
                script=None,
                local_runner="ifeval.py",
                result_glob="ocabra_results_*/results.json",
                models_flag="--models",
            ),
        },
    ),
}


def _probe(name: str, description: str, mode: str) -> SuiteSpec:
    return SuiteSpec(
        name,
        description,
        None,
        "results_deployment/results.json",
        "--models",
        local_runner="deployment.py",
        default_args=("--mode", mode),
        resume_args=(),
    )


APPS["ocabra"] = AppSpec(
    "ocabra",
    "Velocidad y capacidades deterministas del modelo servido por el despliegue.",
    "bundled",
    "v1",
    ".",
    suites={
        "rapida": _probe(
            "rapida", "Un prompt corto para comprobar respuesta y velocidad.", "quick"
        ),
        "velocidad": _probe(
            "velocidad",
            "TTFT, prefill y generación por tamaño, y tiempo del lote de ×1 a ×4.",
            "speed",
        ),
        "velocidad_embeddings": _probe(
            "velocidad_embeddings",
            "Latencia y rendimiento de embeddings por lote y con concurrencia de ×1 a ×4.",
            "embeddings_speed",
        ),
        "documentos": _probe(
            "documentos", "Recuperación exacta a tres longitudes y tres profundidades.", "documents"
        ),
        "criba": _probe("criba", "Prueba rápida que activa la criba de esta batería.", "quick"),
        "criba_documentos": _probe(
            "criba_documentos",
            "Recuperación en un documento a tres profundidades.",
            "screen_documents",
        ),
        "criba_fuentes": _probe(
            "criba_fuentes",
            "Fidelidad a fuentes: seis casos de respuesta con evidencia y abstención.",
            "screen_sources",
        ),
        "fuentes": _probe(
            "fuentes",
            "Fidelidad a fuentes: doce casos con propuestas, correcciones y documentos contradictorios.",
            "sources",
        ),
        "criba_capacidades": _probe(
            "criba_capacidades",
            "Seis casos: JSON, cálculo, contexto, conversación, seguridad y español.",
            "screen_capabilities",
        ),
        "capacidades": _probe(
            "capacidades",
            "Dieciocho casos de salida estructurada, cálculo, contexto real, conversación, seguridad y español.",
            "capabilities",
        ),
    },
)


for _app, _suite, _args in (
    ("bfcl", "simple_python", ("--categories", "simple_python", "--limit", "12")),
    ("ifeval", "full", ("--limit", "12")),
    ("fulcrum", "orquestacion", ("--reps", "1")),
    ("corrala", "llm", ("--profile", "quick")),
    ("escriba", "llm", ("--transcript-size", "S", "--repeats", "1")),
):
    APPS[_app].suites["criba"] = replace(
        APPS[_app].suites[_suite],
        name="criba",
        description="Subconjunto corto para la criba.",
        default_args=_args,
    )


APPS["bfcl"].suites["criba_mixta"] = replace(
    APPS["bfcl"].suites["core"],
    name="criba_mixta",
    description="Doce casos BFCL: tres simples, tres múltiples, tres paralelos y tres de irrelevancia.",
    default_args=("--categories", "simple_python,multiple,parallel,irrelevance", "--limit", "3"),
)


APPS["api"] = replace(
    APPS["ocabra"],
    name="api",
    description="Mide modelos de un proveedor OpenAI compatible con la clave configurada en el hub.",
    suites={
        name: APPS["ocabra"].suites[name]
        for name in ("rapida", "velocidad", "documentos", "fuentes", "capacidades")
    },
)


def catalog_payload(*, external_enabled: bool = False) -> list[dict[str, object]]:
    """Return the stable JSON shape consumed by the dashboard."""
    return [
        {
            "app": app.name,
            "description": app.description,
            "defaultRevision": app.default_revision,
            "suites": [
                {
                    "name": suite.name,
                    "description": suite.description,
                    "resumable": bool(suite.resume_args),
                    "needsPreparation": suite.prepare_script is not None,
                    "supportsApi": supports_api(app.name, suite.name),
                }
                for suite in app.suites.values()
            ],
        }
        for app in APPS.values()
        if app.name != "api" or external_enabled
    ]


# ── Notas que se sabe que están mal ───────────────────────────────────────


@dataclass(frozen=True)
class ScoringIssue:
    """Un fallo del arnés que invalida las notas medidas antes de su arreglo."""

    app: str
    fixed_in: str
    fixed_at: datetime
    reason: str
    suites: tuple[str, ...] = ()


SCORING_ISSUES: tuple[ScoringIssue, ...] = (
    ScoringIssue(
        app="bfcl",
        fixed_in="0.137.0",
        fixed_at=datetime(2026, 11, 26, 15, 17, tzinfo=UTC),
        reason=(
            "Medida sin underscore_to_dot: BFCL puntuaba como «nombre de función "
            "incorrecto» respuestas correctas (≈70 % de los fallos de gemma4). La nota "
            "está infravalorada; repite la ejecución para compararla."
        ),
    ),
)


def _version(value: str | None) -> tuple[int, ...] | None:
    try:
        return tuple(int(part) for part in str(value).split(".")[:3])
    except (TypeError, ValueError):
        return None


def scoring_issue(
    app: str,
    suite: str,
    versions: list[str | None],
    created_at: datetime | None,
) -> dict[str, str] | None:
    """El problema conocido que invalida una ejecución, si lo hay.

    Manda la versión de oCabra con la que se midió cada intento; si no consta,
    la fecha de creación frente a la del despliegue del arreglo.
    """
    for issue in SCORING_ISSUES:
        if issue.app != app or (issue.suites and suite not in issue.suites):
            continue
        fixed = _version(issue.fixed_in)
        measured = [parsed for parsed in map(_version, versions) if parsed is not None]
        if measured:
            broken = any(parsed < fixed for parsed in measured)  # type: ignore[operator]
        else:
            broken = created_at is not None and created_at < issue.fixed_at
        if broken:
            return {"reason": issue.reason, "fixedIn": issue.fixed_in}
    return None


def supports_api(app: str, suite: str) -> bool:
    """Whether the benchmark uses chat plus hub-owned auxiliary services."""
    return app in {"api", "ocabra", "bfcl", "ifeval", "corrala", "fulcrum"} or (
        app == "escriba" and suite in {"llm", "criba"}
    )


# Casos perdidos por timeout que una nota tolera (se cuentan como fallados).
TIMEOUT_TOLERANCE = 0.05
# Casos de BFCL que acabaron en error de inferencia y la nota tolera.
INFERENCE_ERROR_TOLERANCE = 0.02


def attempt_issue(app: str, suite: str, model: str, result: object) -> dict[str, str] | None:
    """Por qué la nota de un intento terminado no mide el modelo, si no la mide.

    Dos fuentes: la marca ``result.invalid`` que deja la limpieza de notas
    (``python -m ocabra.benchmarks.invalidate``) tras comprobar capturas y
    artefactos, y reglas que se ven en el propio resultado.
    """
    if not isinstance(result, dict):
        return None
    marked = result.get("invalid")
    if isinstance(marked, dict) and marked.get("reason"):
        return {"reason": str(marked["reason"])}
    metrics = result.get("metrics") if isinstance(result.get("metrics"), dict) else {}
    errored = metrics.get("inference_error_rate")
    if isinstance(errored, (int, float)) and errored > INFERENCE_ERROR_TOLERANCE:
        return {
            "reason": f"El {errored:.0%} de los casos de BFCL se quedó en error de la llamada "
            "(el proveedor no contestó) y cuenta como fallo: la nota no mide el modelo. "
            "Reintenta el modelo: los casos con error se repiten."
        }
    timeouts = metrics.get("timeout_rate")
    if isinstance(timeouts, (int, float)) and timeouts > TIMEOUT_TOLERANCE:
        return {
            "reason": f"El {timeouts:.0%} de los casos no obtuvo respuesta ni tras reintentar "
            "(timeout): la nota mide al proveedor, no al modelo. Relánzalo."
        }
    if app == "escriba" and suite in {"llm", "criba"}:
        entry = result.get(model)
        if isinstance(entry, dict) and not entry.get("quality"):
            status = entry.get("status")
            return {
                "reason": "Escriba no llegó a medir el modelo"
                + (f" (estado {status})" if status else "")
                + ": no hay nota de calidad."
            }
        quality = entry.get("quality") if isinstance(entry, dict) else None
        variants = quality.values() if isinstance(quality, dict) else ()
        for variant in variants:
            if not isinstance(variant, dict):
                continue
            if variant.get("error"):
                return {
                    "reason": f"Escriba no obtuvo respuesta del modelo ({variant['error']}); "
                    "no hay nota de calidad."
                }
            if "precision" not in variant and variant.get("valid_json") is not False:
                # Sin precisión con JSON válido = el evaluador no llegó a sus
                # embeddings (infraestructura). Con valid_json False el modelo
                # contestó sin claims utilizables: es un 0 del modelo, no una
                # nota que falte.
                return {
                    "reason": "Escriba no puntuó la calidad (sin precisión ni cobertura: "
                    "el evaluador no llegó a sus embeddings). Solo vale la velocidad."
                }
    return None


def benchmark_version(result: object) -> str | None:
    """Versión del benchmark (casos y criterio) con que se midió un intento.

    Dos intentos solo se comparan si coincide. Contrato, por orden:
    ``benchmark_version`` en la raíz del ``results.json`` (el campo común que
    pueden publicar las suites), ``dataset.version`` (Corrala, desde su
    ``data/VERSION.json`` 1.0) y ``dataset_revision`` (las suites deterministas
    de oCabra). ``None`` si la suite no publica versión.
    """
    if not isinstance(result, dict):
        return None
    version = result.get("benchmark_version")
    if version is None and isinstance(result.get("dataset"), dict):
        version = result["dataset"].get("version")
    if version is None:
        version = result.get("dataset_revision")
    return str(version) if version not in (None, "") else None


# Pruebas que miden el rendimiento del despliegue: cualquier petición ajena
# durante la medida la contamina y se repiten enteras. En las de calidad el
# tráfico solo importa si compite por la GPU del modelo medido (ver
# ``BenchmarkManager``): la nota no depende de que hubiera otras peticiones.
PERFORMANCE_SUITES = frozenset(
    {
        ("ocabra", "rapida"),
        ("ocabra", "criba"),
        ("ocabra", "velocidad"),
        ("ocabra", "velocidad_embeddings"),
        ("api", "rapida"),
        ("api", "velocidad"),
    }
)


def is_performance_suite(app: str, suite: str) -> bool:
    return (app, suite) in PERFORMANCE_SUITES
