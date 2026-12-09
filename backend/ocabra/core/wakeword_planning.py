"""Palabras de activación: lógica pura de la segunda tanda (07/12).

Ver ``docs/tasks/wakeword-training-plan.md`` («Funciones nuevas de palabras de
activación»). Aquí solo hay funciones sin E/S de red ni de base de datos, para
probarlas sueltas; el gestor (:mod:`ocabra.core.wakeword_manager`) las usa:

- **tiempos por etapa**: :func:`track_stage` anota en ``report.stage_seconds``
  cuánto duró cada etapa del entrenador; :func:`estimate` los usa (con un
  factor medido sobre el modelo por defecto) para prever un trabajo nuevo;
- **casi palabras sugeridas** por un LLM: mensajes y lectura robusta de la
  respuesta;
- **reutilizar muestras al iterar**: :func:`reuse_plan` decide qué se puede
  copiar del trabajo anterior;
- **umbral servido**: reescritura del manifiesto de ESPHome;
- **pods** (preparado, sin usar): :func:`write_pod_bundle`.
"""

from __future__ import annotations

import io
import json
import re
import statistics
import tarfile
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# ── Tiempos por etapa ────────────────────────────────────────────────────────

#: Etapas del entrenador (``wakeword_train.py``) en orden.
STAGES = (
    "assets",
    "generating",
    "clones",
    "filtering",
    "features",
    "training",
    "exporting",
    "evaluating",
)
#: Evento sintético que el gestor aplica al acabar cada ejecución del
#: entrenador (``ok`` = salió con código 0): cierra la etapa en curso.
STAGE_END = "_stage_end"


def track_stage(job: Any, event: dict[str, Any], now: float) -> None:
    """Acumula en ``job.report["stage_seconds"]`` la duración de cada etapa.

    Cada evento ``phase`` cierra la etapa anterior y abre la nueva
    (``progress.stage_current`` / ``progress.stage_started_at``, epoch). El
    evento :data:`STAGE_END` cierra la última; si la ejecución falló
    (``ok: False``) esa etapa no se anota, porque quedó a medias y falsearía
    los ritmos. Se acumula (``+=``) porque la ejecución de entrenar repite
    ``assets`` y ``generating`` (en segundos: ya están hechas).

    No incluye la espera entre preparar y entrenar (reserva de GPU).
    """
    kind = event.get("event")
    if kind not in ("phase", STAGE_END):
        return
    progress = dict(job.progress or {})
    current = progress.get("stage_current")
    since = progress.get("stage_started_at")
    finished_ok = kind == "phase" or bool(event.get("ok", True))
    if current in STAGES and isinstance(since, (int, float)) and finished_ok:
        report = dict(job.report or {})
        seconds = dict(report.get("stage_seconds") or {})
        seconds[current] = round(float(seconds.get(current) or 0) + max(0.0, now - since), 1)
        report["stage_seconds"] = seconds
        job.report = report
    if kind == "phase":
        progress["stage_current"] = str(event.get("phase") or "")
        progress["stage_started_at"] = round(now, 3)
    else:
        progress.pop("stage_current", None)
        progress.pop("stage_started_at", None)
    job.progress = progress


# ── Cantidades de trabajo de una configuración ───────────────────────────────

# Locutores por corpus (como ``CORPORA`` del gestor; uno desconocido cuenta 20).
CORPUS_SPEAKERS = {"mls": 40, "voxpopuli": 49, "google-ar": 28, "google-cl": 18, "google-co": 17}
PRESET_STEPS = {"rapido": 10000, "normal": 25000, "a_fondo": 50000}


def _source(sources: dict[str, Any], name: str) -> dict[str, Any] | None:
    value = sources.get(name)
    return value if isinstance(value, dict) else None


def work_amounts(config: dict[str, Any]) -> dict[str, Any]:
    """Cuántos clips, locutores y pasos implica una configuración.

    Replica las reglas de ``wakeword_train.load_job`` (prueba y casi palabras
    proporcionales a Piper, 3000 por defecto si falta la fuente) y de
    ``generate_clones``/``split_speakers`` (los clones de prueba son
    ``max(3, per_speaker // 4)`` por locutor reservado; las casi palabras
    clonadas solo con el primer motor).
    """
    sources = config.get("sources") or {}
    negatives = config.get("negatives") or {}
    piper = _source(sources, "piper")
    if piper is None:
        piper_n, holdout, adversarial = 3000, 400, 1500
    elif piper.get("enabled", True):
        piper_n = int(piper.get("count", 3000))
        holdout = min(400, max(50, piper_n // 7))
        adversarial = min(1500, piper_n // 2)
    else:
        piper_n = holdout = adversarial = 0
    libritts = _source(sources, "libritts")
    libritts_n = (
        3000
        if libritts is None
        else (int(libritts.get("count", 3000)) if libritts.get("enabled", True) else 0)
    )
    clones = _source(sources, "clones") or {}
    engines = list(clones.get("engines") or []) if clones.get("enabled") else []
    clone_clips: dict[str, float] = {}
    speakers = train_speakers = hold_speakers = 0
    adv_per = int(negatives.get("adversarial_per_speaker", 6))
    clones_adversarial = 0
    if engines:
        per = int(clones.get("per_speaker", 20))
        share = float(clones.get("holdout_share", 0.15))
        for corpus in clones.get("corpora") or []:
            n = CORPUS_SPEAKERS.get(str(corpus), 20)
            cut = max(1, round(n * share)) if share > 0 else 0
            hold_speakers += cut
            train_speakers += n - cut
        speakers = train_speakers + hold_speakers
        positive = train_speakers * per + hold_speakers * max(3, per // 4)
        for engine in engines:
            clone_clips[engine] = clone_clips.get(engine, 0) + positive / len(engines)
        clones_adversarial = train_speakers * adv_per
        clone_clips[engines[0]] += clones_adversarial
    positives_clones = sum(clone_clips.values()) - clones_adversarial
    train = config.get("train") or {}
    steps = int(train.get("steps") or PRESET_STEPS.get(str(train.get("preset")), 10000))
    return {
        "piper": piper_n + holdout + adversarial,
        "piper_positive": piper_n + holdout,
        "libritts": libritts_n,
        "clones": clone_clips,
        "clone_speakers": speakers,
        "clones_positive": positives_clones,
        "stt_filter": bool(config.get("stt_filter", False)),
        "speech": bool(negatives.get("speech_language", True)),
        "steps": steps,
    }


# ── Estimación ───────────────────────────────────────────────────────────────

# Ritmos por defecto, medidos el 06–07/12 en el hub (clips/s salvo indicación).
DEFAULT_RATES = {
    "piper": 5.0,
    "libritts": 3.0,
    "clone_chatterbox": 0.2,
    "clone_qwen": 0.8,
    "clone_other": 0.5,
    "stt": 3.0,
    "features_positive": 200.0,  # positivos por segundo
}
#: Segundos fijos: exportar (umbral + manifiesto), evaluar por fuente,
#: características del habla del idioma (MLS) y recursos ya en caché.
DEFAULT_FIXED = {"exporting": 120.0, "evaluating": 60.0, "speech_features": 60.0, "assets": 30.0}
#: Pasos de entrenamiento por minuto según la GPU (por nombre). La 3090 es
#: una suposición (no medida aún); por índice, la 0 del hub es la 3060.
TRAIN_STEPS_PER_MIN = (("3090", 400.0), ("3060", 280.0))
TRAIN_STEPS_PER_MIN_BY_INDEX = {0: 280.0, 1: 400.0}
TRAIN_STEPS_PER_MIN_FALLBACK = 300.0
#: Bajada de recursos que faltan en la caché (bytes/s).
DOWNLOAD_BPS = 20 * 10**6
HISTORY_JOBS = 10


def train_rate(gpu_name: str | None, gpu_index: int | None) -> float:
    name = (gpu_name or "").lower()
    for needle, rate in TRAIN_STEPS_PER_MIN:
        if needle in name:
            return rate
    if gpu_index is not None and not name:
        return TRAIN_STEPS_PER_MIN_BY_INDEX.get(gpu_index, TRAIN_STEPS_PER_MIN_FALLBACK)
    return TRAIN_STEPS_PER_MIN_FALLBACK


def _clone_rate(engine: str) -> float:
    text = engine.lower()
    if "chatterbox" in text:
        return DEFAULT_RATES["clone_chatterbox"]
    if "qwen" in text:
        return DEFAULT_RATES["clone_qwen"]
    return DEFAULT_RATES["clone_other"]


def model_seconds(
    config: dict[str, Any],
    gpu_name: str | None,
    gpu_index: int | None,
    *,
    user_samples: int = 0,
    assets_seconds: float | None = None,
) -> dict[str, float]:
    """Segundos por etapa según los ritmos por defecto (el «modelo»)."""
    work = work_amounts(config)
    generating = (
        work["piper"] / DEFAULT_RATES["piper"] + work["libritts"] / DEFAULT_RATES["libritts"]
    )
    clones = sum(n / _clone_rate(e) for e, n in work["clones"].items())
    if any("chatterbox" not in e.lower() for e in work["clones"]):
        # Qwen necesita el texto de cada referencia: una transcripción por locutor.
        clones += work["clone_speakers"] / DEFAULT_RATES["stt"]
    filtering = 0.0
    if work["stt_filter"]:
        filtered = work["piper_positive"] + work["libritts"] + work["clones_positive"]
        filtering = filtered / DEFAULT_RATES["stt"]
    positives = work["piper_positive"] + work["libritts"] + work["clones_positive"] + user_samples
    features = positives / DEFAULT_RATES["features_positive"]
    if work["speech"]:
        features += DEFAULT_FIXED["speech_features"]
    return {
        "assets": DEFAULT_FIXED["assets"] if assets_seconds is None else assets_seconds,
        "generating": generating,
        "clones": clones,
        "filtering": filtering,
        "features": features,
        "training": work["steps"] / train_rate(gpu_name, gpu_index) * 60,
        "exporting": DEFAULT_FIXED["exporting"],
        "evaluating": DEFAULT_FIXED["evaluating"],
    }


#: Etapas cuyo ritmo depende de la GPU del trabajo (las demás son CPU o API).
GPU_STAGES = ("training",)
#: ``assets`` no se aprende de la historia: el primer trabajo descarga ~20 GB
#: y los demás tardan segundos; se calcula con lo que falta en la caché.
UNLEARNED = ("assets",)


def stage_factors(history: list[dict[str, Any]], gpu_index: int | None) -> dict[str, float]:
    """Factor medido/modelo por etapa (mediana) a partir de trabajos anteriores.

    Cada elemento de ``history``: ``{config, gpu, gpu_name, stage_seconds,
    reuse, user_samples}``. ``training`` solo cuenta trabajos de la misma
    GPU; las demás prefieren la misma GPU y si no hay, cualquiera. Se saltan
    las etapas que el trabajo no hizo de verdad (muestras o características
    reutilizadas de otro trabajo).
    """
    same: dict[str, list[float]] = {}
    other: dict[str, list[float]] = {}
    for item in history[:HISTORY_JOBS]:
        measured = item.get("stage_seconds") or {}
        if not measured:
            continue
        reuse = item.get("reuse") or {}
        skipped: set[str] = set()
        if reuse.get("samples"):
            skipped |= {"generating", "clones", "filtering"}
        if reuse.get("features"):
            skipped.add("features")
        expected = model_seconds(
            item.get("config") or {},
            item.get("gpu_name"),
            item.get("gpu"),
            user_samples=int(item.get("user_samples") or 0),
        )
        bucket = same if item.get("gpu") == gpu_index else other
        for stage in STAGES:
            if stage in UNLEARNED or stage in skipped:
                continue
            value = measured.get(stage)
            if not isinstance(value, (int, float)) or value <= 0 or expected[stage] <= 0:
                continue
            if stage in GPU_STAGES and item.get("gpu") != gpu_index:
                continue
            bucket.setdefault(stage, []).append(float(value) / expected[stage])
    factors: dict[str, float] = {}
    for stage in STAGES:
        values = same.get(stage) or other.get(stage)
        if values:
            factors[stage] = statistics.median(values)
    return factors


def estimate(
    config: dict[str, Any],
    gpu_index: int | None,
    gpu_name: str | None,
    history: list[dict[str, Any]],
    *,
    user_samples: int = 0,
    assets_seconds: float | None = None,
    skip: tuple[str, ...] = (),
) -> dict[str, Any]:
    """``{stages: [{stage, seconds, basis}], total_seconds, basis}``.

    ``basis`` global: ``measured`` si todas las etapas con trabajo salen de
    ritmos medidos, ``defaults`` si ninguna, ``mixed`` si unas sí y otras no
    (``assets`` no cuenta: siempre se calcula por la caché). ``skip``: etapas
    que no harán nada (muestras o características reutilizadas).
    """
    expected = model_seconds(
        config, gpu_name, gpu_index, user_samples=user_samples, assets_seconds=assets_seconds
    )
    factors = stage_factors(history, gpu_index)
    stages = []
    kinds: set[str] = set()
    for stage in STAGES:
        seconds = 0.0 if stage in skip else expected[stage]
        basis = "defaults"
        if stage in factors and seconds > 0:
            seconds *= factors[stage]
            basis = "measured"
        if seconds > 0 and stage not in UNLEARNED:
            kinds.add(basis)
        stages.append({"stage": stage, "seconds": round(seconds), "basis": basis})
    overall = "mixed" if len(kinds) > 1 else (kinds.pop() if kinds else "defaults")
    return {
        "stages": stages,
        "total_seconds": sum(s["seconds"] for s in stages),
        "basis": overall,
    }


# ── Casi palabras sugeridas ──────────────────────────────────────────────────

LANGUAGE_NAMES = {
    "es": "español",
    "en": "inglés",
    "fr": "francés",
    "de": "alemán",
    "it": "italiano",
    "pt": "portugués",
    "ca": "catalán",
    "gl": "gallego",
    "eu": "euskera",
    "nl": "neerlandés",
}
MAX_SUGGESTIONS = 12
MAX_WORDS = 4


def near_miss_messages(phrase: str, language: str, variants: list[str]) -> list[dict[str, str]]:
    """Mensajes de chat para pedir 8–12 casi palabras en JSON."""
    lang = LANGUAGE_NAMES.get(language.split("-")[0].lower(), language)
    avoid = ", ".join(f"«{v}»" for v in [phrase, *variants])
    system = (
        "Eres fonetista y ayudas a entrenar detectores de palabras de activación "
        "(como «Oye Siri»). Respondes solo con JSON válido, sin explicaciones."
    )
    user = (
        f"Palabra de activación: «{phrase}» (idioma: {lang}).\n"
        f"Propón entre 8 y 12 frases cortas en {lang} que SUENEN parecidas pero que "
        "sean distintas, para usarlas como negativos difíciles: pares mínimos "
        "(cambiar una consonante o una vocal), vocales y consonantes parecidas, "
        "palabras comunes que se le acerquen y la misma frase con una palabra "
        f"cambiada. De 1 a {MAX_WORDS} palabras cada una, en minúsculas, sin "
        f"comillas ni numeración. No repitas {avoid} ni otra forma de escribir "
        "o pronunciar lo mismo.\n"
        'Formato exacto: {"suggestions": ["...", "..."]}'
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _strip_accents(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def normalize_phrase(text: str) -> str:
    """Minúsculas, sin tildes ni signos, espacios simples."""
    text = _strip_accents(text.lower())
    text = re.sub(r"[^a-z0-9ñ ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def sound_key(text: str) -> str:
    """Clave aproximada de cómo suena (español): dos escrituras de lo mismo
    («oye cabra», «oyecabra», «olle kabra», «oshe cabra» no; esa es otra
    variante que el usuario da aparte) comparten clave."""
    text = normalize_phrase(text).replace(" ", "")
    for old, new in (
        ("qu", "k"),
        ("c(?=[ei])", "s"),
        ("z", "s"),
        ("c", "k"),
        ("v", "b"),
        ("w", "b"),
        ("ll", "y"),
        ("h", ""),
        ("x", "ks"),
    ):
        text = re.sub(old, new, text)
    return re.sub(r"(.)\1+", r"\1", text)


def _candidates(value: Any) -> list[str]:
    if isinstance(value, dict):
        for key in ("suggestions", "phrases", "near_misses", "items", "sugerencias"):
            if key in value:
                return _candidates(value[key])
        lists = [v for v in value.values() if isinstance(v, list)]
        return _candidates(lists[0]) if lists else []
    if isinstance(value, list):
        out = []
        for item in value:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                text = item.get("phrase") or item.get("text") or item.get("suggestion")
                if isinstance(text, str):
                    out.append(text)
        return out
    return []


def parse_suggestions(text: str) -> list[str]:
    """Lista de frases de la respuesta del LLM, aunque no sea JSON limpio.

    Quita ``<think>…</think>`` y vallas de código; prueba el primer objeto o
    lista JSON que encuentre; si no hay, una frase por línea (sin viñetas,
    números ni comillas).
    """
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"[\[{]", text):
        try:
            value, _end = decoder.raw_decode(text[match.start() :])
        except ValueError:
            continue
        found = _candidates(value)
        if found:
            return found
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•·]|\d+[.)])\s*", "", line).strip()
        if line and not line.endswith(":") and len(line) <= 80:
            lines.append(line)
    return lines


def clean_suggestions(items: list[str], phrase: str, variants: list[str]) -> list[str]:
    """Sin la propia frase ni sus variantes (ni escritas de otra forma), sin
    duplicados, sin vacíos y de 1 a :data:`MAX_WORDS` palabras."""
    banned = {sound_key(p) for p in [phrase, *variants] if p.strip()}
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        text = re.sub(r"\s+", " ", str(raw)).strip().strip("\"'«»“”‘’.,;:¡!¿?").strip()
        norm = normalize_phrase(text)
        if not norm or len(norm.split()) > MAX_WORDS or len(text) > 60:
            continue
        key = sound_key(text)
        if not key or key in banned or key in seen:
            continue
        seen.add(key)
        out.append(text.lower())
        if len(out) >= MAX_SUGGESTIONS:
            break
    return out


# ── Reutilizar muestras al iterar ────────────────────────────────────────────
#
# Qué invalida qué (``samples/`` y ``features/`` de la carpeta del trabajo):
#
# - ``samples/`` (Piper, LibriTTS, clones, prueba, casi palabras y el filtro
#   STT) depende de: idioma, frases (o la palabra si no hay frases), casi
#   palabras escritas, Piper activado y sus voces, LibriTTS activado, clones
#   (activados, motores en orden, corpus, reparto de prueba), casi palabras
#   clonadas por locutor y si se filtra con STT. Si cambia algo de eso no se
#   reutiliza nada.
# - Las cantidades (Piper, LibriTTS, clones por locutor) pueden **subir**: se
#   copian las muestras y se quita ``samples/.ok`` para que el entrenador
#   genere solo lo que falta (los nombres son por índice y salta los que
#   existen; el filtro STT salta lo que ya aprobó, ``.stt_kept``). Si alguna
#   **baja**, no se reutiliza (sobrarían muestras).
# - Si el trabajo anterior no terminó la generación (sin ``.ok``) también se
#   reanuda así, con las mismas reglas.
# - Las grabaciones del usuario no forman parte de lo copiado: el gestor las
#   pone de nuevo (``samples/user``, ``samples/near``) y el marcador
#   ``samples/.replace_user`` hace que el entrenador quite las ``usr-*`` viejas
#   y vuelva a repartirlas en ``user_seen``/``user_holdout`` (entran las nuevas).
# - Desde el entrenador 3 vuestras grabaciones tienen características propias
#   (``features/user_positive``, ``features/user_adversarial``), calculadas al
#   final: «Mejorar» con tomas nuevas solo rehace esas y el entrenamiento.
# - ``features/positive`` y ``features/adversarial``: si las muestras se
#   reutilizan enteras (sin rellenar); con un trabajo anterior al entrenador 3,
#   además, si sus grabaciones (que iban mezcladas) son las mismas.
# - ``features/user_positive``: si las tomas del usuario y su reparto de prueba
#   no cambian; ``features/user_adversarial``: si sus frases parecidas tampoco.
# - ``features/speech_<idioma>``: si las muestras se reutilizan enteras y el
#   habla del idioma sigue activada.
# - ``features/ambient_user``: si el audio de la casa es el mismo.
# - Los parámetros de ``train`` y ``target_faph`` no invalidan nada de lo
#   anterior. ``trained/`` y ``out/`` nunca se copian (el entrenamiento
#   reanudaría el punto de control del otro trabajo).


def _phrases(config: dict[str, Any], wake_word: str) -> list[str]:
    return [str(p) for p in (config.get("phrases") or [wake_word])]


def sample_signature(config: dict[str, Any], wake_word: str, language: str) -> dict[str, Any]:
    """Lo que, si cambia, obliga a generar las muestras de nuevo."""
    sources = config.get("sources") or {}
    negatives = config.get("negatives") or {}
    piper = _source(sources, "piper")
    libritts = _source(sources, "libritts")
    clones = _source(sources, "clones") or {}
    clones_on = bool(clones.get("enabled") and clones.get("engines"))
    return {
        "language": language.split("-")[0].lower(),
        "phrases": _phrases(config, wake_word),
        "adversarial_phrases": sorted({str(p) for p in config.get("adversarial_phrases") or []}),
        "piper": None
        if piper is None
        else {"enabled": bool(piper.get("enabled", True)), "voices": piper.get("voices") or "all"},
        "libritts": True if libritts is None else bool(libritts.get("enabled", True)),
        "clones": None
        if not clones_on
        else {
            "engines": list(clones.get("engines") or []),
            "corpora": sorted(str(c) for c in clones.get("corpora") or []),
            "holdout_share": float(clones.get("holdout_share", 0.15)),
        },
        "adversarial_per_speaker": int(negatives.get("adversarial_per_speaker", 6))
        if clones_on
        else None,
        "stt_filter": bool(config.get("stt_filter", False)),
    }


def sample_counts(config: dict[str, Any]) -> dict[str, int]:
    sources = config.get("sources") or {}
    piper = _source(sources, "piper") or {}
    libritts = _source(sources, "libritts") or {}
    clones = _source(sources, "clones") or {}
    return {
        "piper": int(piper.get("count", 3000)),
        "libritts": int(libritts.get("count", 3000)),
        "clones_per_speaker": int(clones.get("per_speaker", 20)),
    }


def reuse_plan(
    parent: tuple[dict[str, Any], str, str],
    child: tuple[dict[str, Any], str, str],
    *,
    parent_generated: bool = True,
) -> dict[str, Any]:
    """Qué se puede copiar de las muestras de otro trabajo.

    ``parent`` y ``child``: ``(config, wake_word, language)``.
    ``parent_generated``: el otro trabajo terminó la generación (``samples/.ok``).

    Returns:
        ``{samples: "full" | "topup" | None, reason}``. Las comprobaciones de
        ficheros (grabaciones del usuario, audio de la casa) y qué
        características se copian las hace el gestor.
    """
    old = sample_signature(*parent)
    new = sample_signature(*child)
    changed = sorted(k for k in new if new[k] != old.get(k))
    if changed:
        return {"samples": None, "reason": "cambió: " + ", ".join(changed)}
    before, after = sample_counts(parent[0]), sample_counts(child[0])
    lower = sorted(k for k in after if after[k] < before[k])
    if lower:
        return {"samples": None, "reason": "bajaron las cantidades: " + ", ".join(lower)}
    higher = sorted(k for k in after if after[k] > before[k])
    if higher:
        return {
            "samples": "topup",
            "reason": "se generan solo las que faltan: " + ", ".join(higher),
        }
    if not parent_generated:
        return {"samples": "topup", "reason": "el trabajo anterior no terminó la generación"}
    return {"samples": "full", "reason": "misma configuración de muestras"}


# ── Umbral servido ───────────────────────────────────────────────────────────


def nearest_roc(roc: list[dict[str, Any]] | None, cutoff: float) -> dict[str, Any] | None:
    """El punto de la curva con el umbral más cercano (``None`` si no hay curva)."""
    points = [p for p in roc or [] if isinstance(p.get("cutoff"), (int, float))]
    if not points:
        return None
    return min(points, key=lambda p: abs(float(p["cutoff"]) - cutoff))


def rewrite_manifest(path: Path, cutoff: float, window: int | None) -> dict[str, Any]:
    """Cambia ``micro.probability_cutoff`` (y la ventana) del manifiesto de ESPHome."""
    manifest = json.loads(path.read_text())
    micro = dict(manifest.get("micro") or {})
    micro["probability_cutoff"] = round(float(cutoff), 2)
    if window is not None:
        micro["sliding_window_size"] = int(window)
    manifest["micro"] = micro
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    tmp.replace(path)
    return manifest


def served_cutoff_entry(
    cutoff: float, window: int, roc: list[dict[str, Any]] | None
) -> dict[str, Any]:
    point = nearest_roc(roc, cutoff)
    return {
        "probability_cutoff": round(float(cutoff), 2),
        "sliding_window_size": int(window),
        "expected_faph": point.get("faph") if point else None,
        "expected_frr": point.get("frr") if point else None,
        "updated_at": datetime.now(UTC).isoformat(),
    }


# ── Pods (preparado, sin usar) ───────────────────────────────────────────────

#: Lo que necesita el entrenador de la caché compartida (no va en el paquete:
#: en un pod vive en un volumen de red; ver el plan, «Entrenar en pod»).
CACHE_REQUIREMENTS = (
    "negatives/{speech,dinner_party,no_speech,dinner_party_eval}/.ok",
    "rir/.ok",
    "background/{fma_16k,audioset_16k}/.ok",
    "speech/mls_<idioma>_{dev,test}/.ok",
    "generator/en_US-libritts_r-medium.pt",
    "refs/<corpus>/index.json",
    "hf/ (voces de Piper)",
)


def write_pod_bundle(folder: Path, dest: Path) -> dict[str, Any]:
    """Empaqueta un trabajo preparado para ejecutarlo fuera (``.tar.gz``).

    Lleva los scripts del entrenador, ``job.json`` y las muestras del usuario
    (``samples/user`` y ``samples/ambient``); **no** la caché compartida ni
    lo generado. Dentro va ``bundle.json`` con lo que la caché debe tener.
    """
    files: list[str] = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as archive:
        for path in sorted(folder.glob("*.py")):
            archive.add(path, arcname=path.name)
            files.append(path.name)
        archive.add(folder / "job.json", arcname="job.json")
        files.append("job.json")
        for group in ("user", "ambient"):
            base = folder / "samples" / group
            for path in sorted(base.glob("*/*.wav")) if base.is_dir() else []:
                name = str(path.relative_to(folder))
                archive.add(path, arcname=name)
                files.append(name)
        meta = {
            "kind": "wakeword",
            "job": json.loads((folder / "job.json").read_text()).get("id"),
            "created_at": datetime.now(UTC).isoformat(),
            "entrypoint": "python wakeword_train.py --job job.json",
            "cache_env": "WAKEWORD_CACHE",
            "cache_requires": list(CACHE_REQUIREMENTS),
            "files": len(files),
        }
        data = json.dumps(meta, ensure_ascii=False, indent=2).encode()
        info = tarfile.TarInfo("bundle.json")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    return {**meta, "path": str(dest), "bytes": dest.stat().st_size}
