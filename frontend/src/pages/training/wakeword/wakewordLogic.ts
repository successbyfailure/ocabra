// Lógica pura del asistente de palabras de activación (testeable sin DOM).

import { formatSeconds } from "../common/format"
import type {
  WakewordConfig,
  WakewordEstimate,
  WakewordProgress,
  WakewordJob,
  WakewordPreset,
  WakewordResources,
  WakewordRocPoint,
  WakewordSourcesConfig,
  WakewordStage,
} from "@/types/wakeword"

// ── Pasos del asistente ───────────────────────────────────────────────────────

export const WIZARD_STEPS = [
  "Palabra",
  "Voces sintéticas",
  // Vuestras grabaciones al final (antes de entrenar), como en el entrenador:
  // es lo que se va añadiendo después, y lo único que hay que rehacer.
  "Negativos y ruido",
  "Tus muestras",
  "Entrenar",
  "Resultado",
] as const

/** Último paso navegable dentro del asistente; «Resultado» es el detalle del trabajo. */
export const LAST_WIZARD_STEP = WIZARD_STEPS.length - 2

// ── Perfiles de entrenamiento ─────────────────────────────────────────────────

export const PRESETS: { id: WakewordPreset; label: string; steps: number; hint: string }[] = [
  { id: "rapido", label: "Rápido", steps: 10_000, hint: "para probar la palabra" },
  { id: "normal", label: "Normal", steps: 25_000, hint: "lo recomendado" },
  { id: "a_fondo", label: "A fondo", steps: 50_000, hint: "menos falsas activaciones" },
]

/** Pasos por minuto medidos en una RTX 3060 (prueba de concepto). */
export const STEPS_PER_MINUTE = 280
/** Preparación (descargas, generación, clones, filtro, características), en minutos. */
export const PREP_MINUTES: [number, number] = [20, 40]

export function presetSteps(preset: WakewordPreset): number {
  return PRESETS.find((p) => p.id === preset)?.steps ?? 25_000
}

export function presetFromSteps(steps: number | undefined): WakewordPreset {
  return PRESETS.find((p) => p.steps === steps)?.id ?? "normal"
}

/**
 * Minutos estimados sin ritmos medidos: [mínimo, máximo] sumando preparación
 * y entrenamiento. Solo de reserva: el paso «Entrenar» pide al backend la
 * estimación con los ritmos reales de esa GPU (POST estimate).
 */
export function estimateMinutes(steps: number): [number, number] {
  const train = Math.round(steps / STEPS_PER_MINUTE)
  return [train + PREP_MINUTES[0], train + PREP_MINUTES[1]]
}

export { formatMinutes } from "../common/format"

export const TARGET_FAPH = [0.25, 0.5, 1]

// ── Palabra ───────────────────────────────────────────────────────────────────

/** Sílabas aproximadas (español): grupos de vocales seguidas cuentan como una. */
export function countSyllables(phrase: string): number {
  const groups = phrase.toLowerCase().match(/[aeiouáéíóúü]+|y(?![aeiouáéíóú])/g)
  return groups?.length ?? 0
}

const COMMON_WORDS = new Set([
  "hola", "oye", "vale", "si", "sí", "no", "casa", "luz", "bien", "ya", "ok", "okay", "hey", "eh",
  "bueno", "vamos", "mira", "para", "venga", "gracias", "adiós", "adios", "hello", "hi", "yes",
])

/** Avisos sobre la frase: corta, palabra común… */
export function phraseWarnings(phrase: string): string[] {
  const text = phrase.trim()
  if (!text) return []
  const out: string[] = []
  const syllables = countSyllables(text)
  if (syllables < 3) {
    out.push(`Solo ${syllables} sílaba${syllables === 1 ? "" : "s"}: con menos de 3 habrá muchas falsas activaciones.`)
  }
  const words = text.toLowerCase().split(/\s+/)
  if (words.length === 1 && COMMON_WORDS.has(words[0])) {
    out.push("Es una palabra muy común: se dirá a menudo sin querer activar nada.")
  } else if (words.every((w) => COMMON_WORDS.has(w))) {
    out.push("Todas sus palabras son muy comunes: mejor algo menos habitual.")
  }
  return out
}

const VOWEL_SWAP: Record<string, string> = { a: "o", e: "a", i: "e", o: "a", u: "o" }

/** Casi palabras sugeridas: cada palabra suelta y la última con una vocal cambiada. */
export function suggestNearMisses(phrase: string): string[] {
  const words = phrase.toLowerCase().match(/[\p{L}]+/gu) ?? []
  const out = new Set<string>()
  if (words.length > 1) for (const w of words) if (w.length > 2) out.add(w)
  const last = words[words.length - 1]
  if (last) {
    const idx = last.search(/[aeiou]/)
    if (idx >= 0) {
      const swapped = last.slice(0, idx) + VOWEL_SWAP[last[idx]] + last.slice(idx + 1)
      out.add([...words.slice(0, -1), swapped].join(" "))
    }
  }
  out.delete(phrase.toLowerCase().trim())
  return [...out]
}

// ── Estado del asistente y config del trabajo ─────────────────────────────────

export interface WizardState {
  name: string
  wakeWord: string
  language: string
  variants: string[]
  gpu: number | null
  config: WakewordConfig
}

export function defaultConfig(): WakewordConfig {
  return {
    phrases: [],
    adversarial_phrases: [],
    sources: {
      piper: { enabled: true, count: 3000, voices: "all" },
      libritts: { enabled: true, count: 3000 },
      clones: { enabled: true, engines: [], corpora: [], per_speaker: 20, holdout_share: 0.15 },
      user_sets: [],
      user_holdout_share: 0.3,
    },
    negatives: { official: true, speech_language: true, ambient_sets: [], adversarial_per_speaker: 6 },
    stt_filter: true,
    train: { preset: "normal", steps: 25_000, negative_class_weight: 35, adversarial_weight: 10 },
    target_faph: 0.5,
  }
}

export function defaultWizardState(): WizardState {
  return { name: "", wakeWord: "", language: "es", variants: [], gpu: null, config: defaultConfig() }
}

function isObj(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v)
}

/** Mezcla profunda (objetos); las listas y escalares de ``over`` reemplazan. */
export function deepMerge<T>(base: T, over: unknown): T {
  if (!isObj(base) || !isObj(over)) return (over === undefined ? base : (over as T))
  const out: Record<string, unknown> = { ...base }
  for (const [k, v] of Object.entries(over)) {
    if (v === undefined) continue
    out[k] = isObj(out[k]) && isObj(v) ? deepMerge(out[k], v) : v
  }
  return out as T
}

/** Estado del asistente a partir de un trabajo existente («Mejorar»). */
export function wizardFromJob(job: WakewordJob): WizardState {
  const config = deepMerge(defaultConfig(), job.config ?? {})
  const phrases = (config.phrases ?? []).filter(Boolean)
  const wakeWord = job.wakeWord || phrases[0] || ""
  return {
    name: "",
    wakeWord,
    language: job.language || "es",
    variants: phrases.filter((p) => p !== wakeWord),
    gpu: job.gpu,
    config,
  }
}

/** Config que se envía al crear el trabajo. */
export function buildConfig(state: WizardState): WakewordConfig {
  const wake = state.wakeWord.trim()
  const phrases = [wake, ...state.variants.map((v) => v.trim())].filter((p, i, all) => p && all.indexOf(p) === i)
  return {
    ...state.config,
    phrases,
    adversarial_phrases: state.config.adversarial_phrases.map((p) => p.trim()).filter((p) => p && !phrases.includes(p)),
    train: { ...state.config.train, steps: presetSteps(state.config.train.preset) },
  }
}

/** Por qué no se puede pasar del paso ``step``, o null si se puede. */
export function stepBlocker(step: number, state: WizardState): string | null {
  const s = state.config.sources
  if (step === 0 && !state.wakeWord.trim()) return "Escribe la palabra de activación"
  if (step === 1) {
    const any = (s.piper.enabled && s.piper.count > 0) || (s.libritts.enabled && s.libritts.count > 0) ||
      (s.clones.enabled && s.clones.engines.length > 0 && s.clones.corpora.length > 0)
    if (!any && s.user_sets.length === 0) return "Activa al menos una fuente de voces"
    if (s.clones.enabled && (s.clones.engines.length === 0 || s.clones.corpora.length === 0) &&
      !(s.piper.enabled || s.libritts.enabled)) return "Para clonar elige un motor y al menos un corpus"
  }
  return null
}

/** Muestras positivas estimadas por fuente (antes del filtro STT). */
export function estimateSamples(
  config: WakewordConfig,
  resources: Pick<WakewordResources, "corpora"> | null,
  userSamples = 0,
): { piper: number; libritts: number; clones: number; user: number; total: number } {
  const s = config.sources
  const piper = s.piper.enabled ? s.piper.count : 0
  const libritts = s.libritts.enabled ? s.libritts.count : 0
  const speakers = (resources?.corpora ?? [])
    .filter((c) => s.clones.corpora.includes(c.id))
    .reduce((acc, c) => acc + (c.speakers ?? 0), 0)
  const clones = s.clones.enabled && s.clones.engines.length ? speakers * s.clones.per_speaker : 0
  return { piper, libritts, clones, user: userSamples, total: piper + libritts + clones + userSamples }
}

// ── Resultado ─────────────────────────────────────────────────────────────────

export const STAGES: { id: WakewordStage; label: string }[] = [
  { id: "assets", label: "Recursos" },
  { id: "generating", label: "Generación" },
  { id: "clones", label: "Clones" },
  { id: "filtering", label: "Filtro STT" },
  { id: "features", label: "Características" },
  { id: "training", label: "Entrenamiento" },
  { id: "exporting", label: "Exportación" },
  { id: "evaluating", label: "Evaluación" },
]

export function stageIndex(phase: string | null | undefined): number {
  if (!phase) return -1
  return STAGES.findIndex((s) => s.id === phase)
}

/** Etapas con varias subtareas seguidas, de las que el entrenador manda ``task``/``tasks``/``task_label``. */
const SUBTASK_STAGES = new Set(["generating", "clones", "filtering", "features"])

/** Subtarea en curso de la etapa (``task`` empieza en 1), o null si el evento no la trae (entrenadores antiguos). */
export function stageTask(progress: Record<string, unknown> | null | undefined): { task: number; tasks: number; label: string | null } | null {
  if (!progress || !SUBTASK_STAGES.has(String(progress.stage ?? ""))) return null
  const task = progress.task
  const tasks = progress.tasks
  if (typeof task !== "number" || typeof tasks !== "number" || !Number.isFinite(task) || !Number.isFinite(tasks)) return null
  if (tasks < 1 || task < 1 || task > tasks) return null
  const label = typeof progress.task_label === "string" && progress.task_label ? progress.task_label : null
  return { task, tasks, label }
}

/**
 * Fracción hecha (0–1) de toda la etapa: ``((task - 1) + done / total) / tasks``.
 * Null sin subtarea (se usa entonces done/total de la subtarea, como antes).
 */
export function stageFraction(progress: Record<string, unknown> | null | undefined): number | null {
  const t = stageTask(progress)
  if (!t || !progress) return null
  const done = progress.done
  const total = progress.total
  const within = typeof done === "number" && typeof total === "number" && total > 0 ? Math.max(0, Math.min(1, done / total)) : 0
  return (t.task - 1 + within) / t.tasks
}

/** % dentro de la etapa actual (pasos o clips hechos), o null. */
export function stageProgressPct(progress: Record<string, unknown> | null | undefined): number | null {
  if (!progress) return null
  const pct = progress.pct
  if (typeof pct === "number") return Math.max(0, Math.min(100, Math.round(pct)))
  const fraction = stageFraction(progress)
  if (fraction != null) return Math.round(fraction * 100)
  const pairs: [unknown, unknown][] = [[progress.step, progress.total_steps], [progress.done, progress.total]]
  for (const [a, b] of pairs) {
    if (typeof a === "number" && typeof b === "number" && b > 0) return Math.min(100, Math.round((a / b) * 100))
  }
  return null
}

/** FA/h y falsos rechazos esperados en ``cutoff``, interpolando entre los puntos medidos. */
export function interpolateRoc(roc: WakewordRocPoint[], cutoff: number): { faph: number; frr: number } | null {
  const pts = [...roc].sort((a, b) => a.cutoff - b.cutoff)
  if (!pts.length) return null
  if (cutoff <= pts[0].cutoff) return { faph: pts[0].faph, frr: pts[0].frr }
  const last = pts[pts.length - 1]
  if (cutoff >= last.cutoff) return { faph: last.faph, frr: last.frr }
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1]
    const b = pts[i]
    if (cutoff <= b.cutoff) {
      const t = b.cutoff === a.cutoff ? 0 : (cutoff - a.cutoff) / (b.cutoff - a.cutoff)
      return { faph: a.faph + (b.faph - a.faph) * t, frr: a.frr + (b.frr - a.frr) * t }
    }
  }
  return { faph: last.faph, frr: last.frr }
}

/** Rango útil del deslizador: el 1,00 de la curva es «no activarse nunca». */
export function cutoffRange(roc: WakewordRocPoint[]): [number, number] {
  const usable = roc.filter((p) => p.cutoff < 1)
  if (!usable.length) return [0.5, 0.99]
  return [Math.min(...usable.map((p) => p.cutoff)), Math.max(...usable.map((p) => p.cutoff))]
}

export function slugify(text: string): string {
  return text
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
}

/** URL pública del JSON para ESPHome, o null si aún no la hay. */
export function publicJsonUrl(job: WakewordJob, origin: string): string | null {
  if (job.publicUrl) {
    if (/^https?:\/\//.test(job.publicUrl)) return job.publicUrl
    return `${origin}${job.publicUrl.startsWith("/") ? "" : "/"}${job.publicUrl}`
  }
  if (!job.publicToken) return null
  const slug = job.slug ?? (job.wakeWord ? slugify(job.wakeWord) : null)
  if (!slug) return null
  return `${origin}/wakewords/${job.id}/${job.publicToken}/${slug}.json`
}

/** YAML para pegar en ESPHome; el umbral solo si se ha movido respecto al del manifiesto. */
/** Umbral que tiene ahora el manifiesto servido: el guardado a mano o el elegido al entrenar. */
export function manifestCutoff(report: { probability_cutoff: number | null; served_cutoff?: number | null } | null): number | null {
  return report?.served_cutoff ?? report?.probability_cutoff ?? null
}

export function esphomeYaml(url: string, cutoff?: number | null, manifestCutoff?: number | null): string {
  const lines = ["micro_wake_word:", "  models:", `    - model: ${url}`]
  if (cutoff != null && (manifestCutoff == null || Math.abs(cutoff - manifestCutoff) >= 0.005)) {
    lines.push(`      probability_cutoff: ${cutoff.toFixed(2)}`)
  }
  return lines.join("\n") + "\n"
}

// ── Espera de GPU (clase «de fondo») ──────────────────────────────────────────

/** Aviso «Esperando hueco en la GPU…» si el trabajo está esperando, o null. */
export function waitingNotice(progress: WakewordProgress | null | undefined, now = Date.now()): { title: string; detail: string | null; since: string | null } | null {
  const w = progress?.waiting
  if (!w || typeof w !== "object") return null
  const sinceMs = typeof w.since === "number" ? (w.since > 1e12 ? w.since : w.since * 1000) : null
  const minutes = sinceMs != null ? Math.max(0, Math.floor((now - sinceMs) / 60000)) : null
  return {
    title: "Esperando hueco en la GPU: hay tráfico de usuarios o no hay memoria de GPU libre. El trabajo cede el turno y sigue solo en cuanto se libere.",
    detail: typeof w.reason === "string" && w.reason ? w.reason : null,
    since:
      sinceMs == null || minutes == null
        ? null
        : `${atClock("desde", sinceMs, now)} (${minutes < 1 ? "hace menos de un minuto" : `hace ${formatSeconds(minutes * 60)}`})`,
  }
}

// ── Estimación por etapa ──────────────────────────────────────────────────────

const ESTIMATE_STAGE_LABELS: Record<string, string> = {
  assets: "Recursos",
  generating: "Generación",
  piper: "Piper",
  libritts: "LibriTTS",
  clones: "Clones",
  filtering: "Filtro STT",
  stt_filter: "Filtro STT",
  features: "Características",
  training: "Entrenamiento",
  train: "Entrenamiento",
  exporting: "Exportación",
  evaluating: "Evaluación",
}

export function estimateStageLabel(stage: string): string {
  return ESTIMATE_STAGE_LABELS[stage] ?? STAGES.find((s) => s.id === stage)?.label ?? stage
}

/** «medidos en esta GPU» / «valores por defecto»… */
export function estimateBasisText(estimate: WakewordEstimate | null): string {
  const b = (estimate?.basis ?? "").toLowerCase()
  if (!b) return "sin indicar de dónde salen"
  if (/measur|medid|history|hist/.test(b)) return "ritmos medidos en trabajos anteriores en esta GPU"
  if (/default|defecto|fallback/.test(b)) return "valores por defecto (aún no hay trabajos medidos en esta GPU)"
  return estimate?.basis ?? ""
}

// ── Fuentes de la evaluación y comparación ────────────────────────────────────

const SOURCE_LABELS: Record<string, string> = {
  synthetic: "Sintéticas no vistas",
  synthetic_unseen: "Sintéticas no vistas",
  piper: "Piper no vistas",
  holdout: "Sintéticas no vistas",
  clones: "Clones no vistos",
  clones_unseen: "Clones no vistos",
  user: "Tus grabaciones",
  user_recordings: "Tus grabaciones",
  near_misses: "Casi palabras",
  adversarial: "Casi palabras",
  user_near_misses: "Tus frases parecidas",
}

export function sourceLabel(source: string): string {
  return SOURCE_LABELS[source] ?? source
}

const fmtPct = (v: number | null | undefined, digits = 1) =>
  v == null || !Number.isFinite(v) ? "—" : `${(v * 100).toLocaleString(undefined, { maximumFractionDigits: digits })} %`

/** Tabla de comparación: acierto por fuente, FA/h, umbral, pasos… */
export function wakewordCompareRows(jobs: WakewordJob[]): [string, string[]][] {
  const rows: [string, string[]][] = [
    ["Estado", jobs.map((j) => j.status)],
    ["Palabra", jobs.map((j) => `«${j.wakeWord}»`)],
    ["Pasos", jobs.map((j) => (j.config.train?.steps ? j.config.train.steps.toLocaleString() : "—"))],
    ["Umbral servido", jobs.map((j) => manifestCutoff(j.report)?.toFixed(2) ?? "—")],
    ["Falsas activaciones por hora", jobs.map((j) => (j.report?.expected_faph != null ? j.report.expected_faph.toFixed(2) : "—"))],
    ["Rechazos (con ruido y eco)", jobs.map((j) => fmtPct(j.report?.expected_frr))],
    ["Meta de falsas activaciones por hora", jobs.map((j) => (j.config.target_faph != null ? String(j.config.target_faph) : "—"))],
  ]
  // Una fila por fuente (unión de las de todos los trabajos, con la etiqueta común).
  const labels: string[] = []
  for (const j of jobs) for (const r of j.report?.by_source ?? []) {
    const l = sourceLabel(r.source)
    if (!labels.includes(l)) labels.push(l)
  }
  for (const label of labels) {
    const near = label === "Casi palabras"
    rows.push([
      near ? "Casi palabras que se cuelan" : `Acierto · ${label}`,
      jobs.map((j) => {
        const r = (j.report?.by_source ?? []).find((x) => sourceLabel(x.source) === label)
        return r ? fmtPct(near ? (r.false_accept ?? r.recall) : r.recall) : "—"
      }),
    ])
  }
  return rows
}

export interface SttFilterRow {
  source: string
  label: string
  kept: number
  rejected: number
  /** Fracción aceptada (0–1). */
  keptShare: number
  /** La mayoría no se entendió: esa fuente no sabe decir la palabra. */
  warn: boolean
}

const STT_SOURCES: Record<string, { key: string; label: string }> = {
  piper: { key: "piper", label: "Voces Piper" },
  hold: { key: "piper", label: "Voces Piper" },
  gen: { key: "gen", label: "LibriTTS (inglés adaptado)" },
  qw: { key: "qw", label: "Locutores clonados (Qwen3-TTS)" },
  cb: { key: "cb", label: "Locutores clonados (Chatterbox)" },
}

/** Lo que aceptó y descartó el filtro STT por fuente (entrenamiento + prueba).
 *  Avisa cuando una fuente pierde la mayoría: p. ej. Piper no sabe decir
 *  «glados» y suena a «helados» (07/12). */
export function sttFilterRows(raw: Record<string, unknown> | null | undefined): SttFilterRow[] {
  const filter = raw && typeof raw.stt_filter === "object" ? (raw.stt_filter as Record<string, unknown>) : null
  if (!filter) return []
  const acc = new Map<string, { label: string; kept: number; rejected: number }>()
  for (const split of Object.values(filter)) {
    if (!split || typeof split !== "object") continue
    for (const [source, value] of Object.entries(split as Record<string, unknown>)) {
      const v = (value ?? {}) as { kept?: number; rejected?: number }
      const meta = STT_SOURCES[source] ?? { key: source, label: source }
      const row = acc.get(meta.key) ?? { label: meta.label, kept: 0, rejected: 0 }
      row.kept += Number(v.kept) || 0
      row.rejected += Number(v.rejected) || 0
      acc.set(meta.key, row)
    }
  }
  return [...acc.entries()].map(([source, r]) => {
    const total = r.kept + r.rejected
    const keptShare = total ? r.kept / total : 0
    return { source, ...r, keptShare, warn: total >= 20 && keptShare < 0.4 }
  })
}

// ── Fases en lenguaje llano y tiempo restante ─────────────────────────────────

/** Entero con separador de miles español siempre («1.050», también con 4 cifras). */
export function fmtInt(n: number): string {
  const sign = n < 0 ? "-" : ""
  return sign + String(Math.round(Math.abs(n))).replace(/\B(?=(\d{3})+(?!\d))/g, ".")
}

export type PhaseId = "voices" | "prep" | "train" | "check"

export interface PhaseDef {
  id: PhaseId
  label: string
  stages: WakewordStage[]
  /** Una frase: qué pasa en esta fase. */
  explain: string
}

/** Las 8 etapas del entrenador agrupadas en 4 fases que se entienden sin saber de microWakeWord. */
export const PHASES: PhaseDef[] = [
  {
    id: "voices",
    label: "Voces sintéticas",
    stages: ["assets", "generating", "clones", "filtering"],
    explain:
      "Se generan miles de tomas de la palabra con voces sintéticas y con locutores reales clonados, y se descartan las que no se entienden.",
  },
  {
    id: "prep",
    label: "Tus muestras y preparación",
    stages: ["features"],
    explain:
      "Se juntan esas voces con tus tomas, el audio de tu casa y los ejemplos negativos, se les añade ruido y eco, y se convierten en lo que la red aprende.",
  },
  {
    id: "train",
    label: "Entrenamiento",
    stages: ["training"],
    explain: "La red aprende a distinguir la palabra de todo lo demás; cada paso es una tanda de ejemplos.",
  },
  {
    id: "check",
    label: "Comprobación y publicación",
    stages: ["exporting", "evaluating"],
    explain:
      "Se convierte en un modelo pequeño para el ESP32 y se mide con voces que no ha oído nunca y con conversación normal.",
  },
]

export function phaseOfStage(stage: string | null | undefined): number {
  return PHASES.findIndex((p) => (p.stages as string[]).includes(stage ?? ""))
}

export type PhaseState = "pending" | "running" | "waiting" | "done" | "failed" | "cancelled"

export const PHASE_STATE_LABEL: Record<PhaseState, string> = {
  pending: "pendiente",
  running: "en curso",
  waiting: "esperando GPU",
  done: "hecha",
  failed: "fallida",
  cancelled: "cancelada",
}

export interface PhaseRow extends PhaseDef {
  state: PhaseState
  /** Segundos que llevó (hechas) o que lleva (en curso), o null si no se sabe. */
  seconds: number | null
  /** Qué está haciendo ahora, con cifras («Paso 12.000 de 25.000»). Solo la fase en curso. */
  detail: string | null
}

const ACTIVE_STATUSES = ["queued", "preparing", "training"]

export function isActiveJob(job: Pick<WakewordJob, "status">): boolean {
  return ACTIVE_STATUSES.includes(job.status)
}

/** ``report.stage_seconds`` (duración de las etapas terminadas), o {}. */
export function stageSeconds(job: Pick<WakewordJob, "report">): Record<string, number> {
  const raw = job.report?.raw?.stage_seconds
  if (!raw || typeof raw !== "object") return {}
  const out: Record<string, number> = {}
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    if (typeof v === "number" && Number.isFinite(v)) out[k] = v
  }
  return out
}

/** Epoch (s o ms) → ms. */
function toMs(t: unknown): number | null {
  if (typeof t !== "number" || !Number.isFinite(t) || t <= 0) return null
  return t > 1e12 ? t : t * 1000
}

export interface CurrentStage {
  /** Índice en STAGES de la etapa en curso (-1: aún no empezó). */
  index: number
  /** Segundos que lleva la etapa (null si no se sabe: p. ej. entre la preparación y el entrenamiento). */
  elapsed: number | null
  /** ``progress`` habla de esta etapa (done/total, step…). */
  progressMatches: boolean
}

/**
 * Etapa en curso de un trabajo activo. Es monótona: la ejecución de entrenar
 * repasa «assets» y «generating» en segundos tras la preparación, y entre las
 * dos ejecuciones la etapa anterior ya está cerrada; en ambos casos se muestra
 * la siguiente a la última terminada.
 */
export function currentStage(job: Pick<WakewordJob, "status" | "phase" | "progress" | "report">, now = Date.now()): CurrentStage {
  if (job.status === "queued") return { index: -1, elapsed: null, progressMatches: false }
  const seconds = stageSeconds(job)
  const lastDone = STAGES.reduce((acc, s, i) => (s.id in seconds ? i : acc), -1)
  const p = job.progress ?? {}
  const runningId = typeof p.stage_current === "string" && p.stage_current ? p.stage_current : null
  const runningIdx = runningId ? stageIndex(runningId) : -1
  const startedMs = toMs(p.stage_started_at)
  if (runningIdx >= 0 && runningIdx > lastDone) {
    const elapsed = startedMs != null ? Math.max(0, (now - startedMs) / 1000) : null
    return { index: runningIdx, elapsed, progressMatches: p.stage === runningId || (runningId === "training" && typeof p.step === "number") }
  }
  const phaseIdx = stageIndex(job.phase)
  if (runningIdx < 0 && phaseIdx > lastDone) {
    // Sin ``stage_current`` (backend antiguo): la fase del trabajo, sin reloj.
    return { index: phaseIdx, elapsed: null, progressMatches: p.stage === job.phase }
  }
  const next = Math.min(STAGES.length - 1, lastDone + 1)
  return { index: job.status === "preparing" && lastDone < 0 ? 0 : next, elapsed: null, progressMatches: false }
}

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null)

/** Qué hace ahora la etapa, en palabras y con cifras. */
export function stageDetail(stage: WakewordStage, progress: WakewordProgress | null | undefined, matches: boolean, report?: WakewordJob["report"]): string {
  const p = matches ? (progress ?? {}) : {}
  const done = num(p.done)
  const total = num(p.total)
  const t = stageTask(p)
  const counts =
    (t ? taskText(t) : "") + (done != null && total != null && total > 0 ? `: ${fmtInt(done)} de ${fmtInt(total)}` : "")
  switch (stage) {
    case "assets":
      return "Descargando y comprobando recursos (voces, ruido de fondo, ejemplos negativos)"
    case "generating": {
      const src = typeof p.source === "string" ? p.source : ""
      const what =
        src === "libritts" ? "Generando con voces LibriTTS (inglés adaptado)"
          : src === "hold" ? "Generando tomas de prueba con voces reservadas"
            : src === "adv" ? "Generando casi palabras (frases parecidas que no deben activarlo)"
              : "Generando tomas con voces sintéticas (Piper)"
      return what + counts
    }
    case "clones":
      return "Clonando locutores reales" + counts
    case "filtering":
      return "Filtrando lo que no se entiende" + counts
    case "features": {
      const user = report?.raw?.user_samples as { train?: number; holdout?: number } | undefined
      const takes = user ? (num(user.train) ?? 0) + (num(user.holdout) ?? 0) : 0
      return (
        (takes > 0
          ? `Mezclando con tus ${fmtInt(takes)} tomas y el audio de la casa, añadiendo ruido y eco`
          : "Mezclando con tus tomas y el audio de la casa, añadiendo ruido y eco") + (t ? counts : "")
      )
    }
    case "training": {
      const step = num(p.step)
      const totalSteps = num(p.total_steps)
      return step != null && totalSteps ? `Paso ${fmtInt(step)} de ${fmtInt(totalSteps)}` : "Arrancando el entrenamiento"
    }
    case "exporting":
      return "Convirtiendo el modelo para el ESP32 y eligiendo el umbral"
    case "evaluating":
      return "Midiendo el acierto con voces que no ha oído"
  }
}

/** « (2 de 3: clones de prueba)» o « (casi palabras)» si la etapa tiene una sola subtarea. */
function taskText(t: { task: number; tasks: number; label: string | null }): string {
  // Minúscula inicial salvo siglas o nombres («LibriTTS», «Voces Piper» → «voces Piper»).
  const first = t.label?.split(/\s/)[0] ?? ""
  const label = t.label && first.slice(1) === first.slice(1).toLowerCase() ? t.label[0].toLowerCase() + t.label.slice(1) : t.label
  if (t.tasks === 1) return label ? ` (${label})` : ""
  return ` (${t.task} de ${t.tasks}${label ? `: ${label}` : ""})`
}

/** Estado, tiempo y detalle de cada una de las 4 fases. */
export function phaseRows(job: WakewordJob, now = Date.now()): PhaseRow[] {
  const seconds = stageSeconds(job)
  const active = isActiveJob(job)
  const completed = job.status === "completed"
  const cur = active ? currentStage(job, now) : null
  const curPhase = cur && cur.index >= 0 ? phaseOfStage(STAGES[cur.index].id) : -1
  // Trabajos terminados mal: la fase fallida es la de su etapa (o la siguiente a la última hecha).
  const lastDone = STAGES.reduce((acc, s, i) => (s.id in seconds ? i : acc), -1)
  const stoppedIdx = !active && !completed ? (stageIndex(job.phase) >= 0 ? stageIndex(job.phase) : Math.min(STAGES.length - 1, lastDone + 1)) : -1
  const stoppedPhase = stoppedIdx >= 0 ? phaseOfStage(STAGES[stoppedIdx].id) : -1
  return PHASES.map((ph, i) => {
    const finished = ph.stages.filter((s) => s in seconds).reduce((a, s) => a + seconds[s], 0)
    const anyFinished = ph.stages.some((s) => s in seconds)
    let state: PhaseState
    let detail: string | null = null
    let secs: number | null = anyFinished ? finished : null
    if (completed) state = "done"
    else if (active) {
      if (curPhase < 0) state = "pending"
      else if (i < curPhase) state = "done"
      else if (i > curPhase) state = "pending"
      else {
        state = job.progress?.waiting ? "waiting" : "running"
        const stage = STAGES[cur!.index].id
        detail = stageDetail(stage, job.progress, cur!.progressMatches, job.report)
        if (cur!.elapsed != null) secs = finished + cur!.elapsed
      }
      if (job.status === "queued") detail = i === 0 ? "En cola: empieza cuando acabe el trabajo anterior" : null
    } else if (stoppedPhase >= 0) {
      state = i < stoppedPhase ? "done" : i === stoppedPhase ? (job.status === "cancelled" ? "cancelled" : "failed") : "pending"
    } else state = "pending"
    return { ...ph, state, seconds: secs, detail }
  })
}

// ── Tiempo restante ───────────────────────────────────────────────────────────

const ESTIMATE_ALIASES: Record<string, WakewordStage> = { train: "training", stt_filter: "filtering", piper: "generating", libritts: "generating" }

/** Segundos previstos por etapa (sumando alias). */
export function estimateByStage(estimate: WakewordEstimate | null): Partial<Record<WakewordStage, number>> {
  const out: Partial<Record<WakewordStage, number>> = {}
  for (const s of estimate?.stages ?? []) {
    const id = (ESTIMATE_ALIASES[s.stage] ?? s.stage) as WakewordStage
    if (stageIndex(id) < 0) continue
    out[id] = (out[id] ?? 0) + s.seconds
  }
  return out
}

/** Primera observación de una subtarea (done en un instante) para medir el ritmo entre dos lecturas. */
export interface ProgressSample {
  key: string
  done: number
  at: number
}

/** Clave de la subtarea en curso: etapa + fuente/conjunto + total. */
export function progressKey(progress: WakewordProgress | null | undefined): string | null {
  if (!progress) return null
  const done = num(progress.done) ?? num(progress.step)
  if (done == null) return null
  return [progress.stage ?? "", progress.task ?? "", progress.source ?? "", progress.set ?? "", progress.total ?? progress.total_steps ?? ""].join("|")
}

/** Margen mínimo cuando la estimación ya se pasó: «≈ 1 min», nunca 0 ni negativo. */
export const MIN_REMAINING_S = 60

export interface Eta {
  /** El trabajo está cediendo la GPU: no hay cuenta atrás. */
  waiting: { sinceMs: number | null } | null
  /** Segundos que le quedan a la etapa en curso (null: no se sabe). */
  current: number | null
  /** Segundos de las etapas que faltan después (estimación del servidor). */
  future: number | null
  /** Total que queda (null: no se sabe). */
  total: number | null
  /** Hora prevista de fin (ms), o null. */
  finishAt: number | null
  /** El total sale (en parte) de la estimación, no de un ritmo medido: se pinta con «≈». */
  approx: boolean
  /** De dónde sale la etapa en curso. */
  basis: "rate" | "estimate" | null
}

/**
 * Tiempo que falta de un trabajo activo.
 *
 * - Etapa en curso: por ritmo cuando hay done/total (o step/total_steps) y
 *   tiempo transcurrido, con un mínimo de muestra; si no, la estimación de la
 *   etapa menos lo transcurrido (mínimo ``MIN_REMAINING_S``).
 *   El entrenamiento es un único bucle (el ritmo desde que empezó la etapa es
 *   bueno); las demás tienen varias subtareas seguidas (Piper → LibriTTS →
 *   prueba…, clones vistos → reservados → casi palabras) y su done/total es de
 *   la subtarea: el ritmo se mide entre dos lecturas de la misma subtarea
 *   (``sample``) y se toma el mayor entre eso y lo que dice la estimación.
 *   Si el entrenador manda la subtarea (``task``/``tasks``), la fracción de la
 *   etapa es exacta y manda el ritmo medido: lo que falta de la subtarea en
 *   curso más las que quedan al tiempo medio por subtarea.
 * - Etapas siguientes: la estimación del servidor (POST estimate).
 * - Esperando GPU: sin cuenta atrás.
 */
export function remainingTime(
  job: WakewordJob,
  estimate: WakewordEstimate | null,
  now = Date.now(),
  sample: ProgressSample | null = null,
): Eta | null {
  if (!isActiveJob(job)) return null
  const w = job.progress?.waiting
  if (w && typeof w === "object") {
    return { waiting: { sinceMs: toMs(w.since) }, current: null, future: null, total: null, finishAt: null, approx: true, basis: null }
  }
  const est = estimateByStage(estimate)
  const hasEstimate = Object.keys(est).length > 0
  const cur = currentStage(job, now)
  if (cur.index < 0) {
    const total = hasEstimate ? STAGES.reduce((a, s) => a + (est[s.id] ?? 0), 0) : null
    // En cola: no se sabe cuándo empieza, así que no hay hora de fin.
    return { waiting: null, current: null, future: total, total, finishAt: null, approx: true, basis: total != null ? "estimate" : null }
  }
  const stage = STAGES[cur.index].id
  const p = job.progress ?? {}
  const stageEst = est[stage]
  const fromEstimate =
    stageEst != null ? Math.max(MIN_REMAINING_S, stageEst - (cur.elapsed ?? 0)) : null

  let current: number | null = null
  let basis: Eta["basis"] = null
  const fraction = cur.progressMatches ? stageFraction(p) : null
  const task = cur.progressMatches ? stageTask(p) : null
  if (fraction != null && task && cur.elapsed != null && cur.elapsed >= 20 && fraction >= 0.02) {
    // Con la subtarea de la etapa: lo que falta de la subtarea en curso (por su
    // ritmo entre lecturas o, si no hay, por el tiempo medio por subtarea) más
    // las subtareas que quedan al ritmo medio de la etapa.
    const perTask = cur.elapsed / (fraction * task.tasks)
    const done = num(p.done)
    const total = num(p.total)
    const within = done != null && total != null && total > 0 ? Math.min(1, done / total) : 0
    let sub = perTask * (1 - within)
    const key = progressKey(p)
    if (done != null && total != null && total > 0 && sample && key === sample.key && done - sample.done >= 5 && now - sample.at >= 10_000) {
      sub = ((now - sample.at) / 1000 / (done - sample.done)) * Math.max(0, total - done)
    }
    current = sub + (task.tasks - task.task) * perTask
    basis = "rate"
  } else if (cur.progressMatches) {
    const isTraining = stage === "training"
    const done = num(isTraining ? p.step : p.done)
    const total = num(isTraining ? p.total_steps : p.total)
    if (done != null && total != null && total > 0) {
      let rate: number | null = null // segundos por unidad
      const key = progressKey(p)
      if (isTraining && cur.elapsed != null && cur.elapsed >= 20 && done >= Math.max(20, total * 0.01)) {
        rate = cur.elapsed / done
      } else if (sample && key === sample.key && done - sample.done >= 5 && now - sample.at >= 10_000) {
        rate = (now - sample.at) / 1000 / (done - sample.done)
      }
      if (rate != null) {
        const sub = rate * Math.max(0, total - done)
        current = isTraining || fromEstimate == null ? sub : Math.max(sub, fromEstimate)
        basis = "rate"
      }
    }
  }
  if (current == null && fromEstimate != null) {
    current = fromEstimate
    basis = "estimate"
  }
  const after = STAGES.slice(cur.index + 1)
  const future = hasEstimate ? after.reduce((a, s) => a + (est[s.id] ?? 0), 0) : after.length ? null : 0
  const total = current != null && future != null ? current + future : null
  return {
    waiting: null,
    current,
    future,
    total,
    finishAt: total != null ? now + total * 1000 : null,
    approx: basis !== "rate" || (future ?? 0) > 0,
    basis,
  }
}

/** «14:05», «mañana 02:15» o «lun 8 dic 10:00». */
export function clockTime(ms: number, now = Date.now()): string {
  const d = new Date(ms)
  const hhmm = `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`
  const day = (x: Date) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime()
  const diff = Math.round((day(d) - day(new Date(now))) / 86_400_000)
  if (diff === 0) return hhmm
  if (diff === 1) return `mañana ${hhmm}`
  const days = ["dom", "lun", "mar", "mié", "jue", "vie", "sáb"]
  const months = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
  return `${days[d.getDay()]} ${d.getDate()} ${months[d.getMonth()]} ${hhmm}`
}

/** La hora con su preposición, en orden natural: «hacia las 15:40»,
 * «mañana hacia las 02:15», «ayer desde las 23:10», «el lun 8 dic hacia las
 * 10:00». ``clockTime`` va delante de «las» y quedaba «hacia las mañana 03:58». */
export function atClock(prep: "hacia" | "desde", ms: number, now = Date.now()): string {
  const d = new Date(ms)
  const hhmm = `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`
  const day = (x: Date) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime()
  const diff = Math.round((day(d) - day(new Date(now))) / 86_400_000)
  const at = `${prep} las ${hhmm}`
  if (diff === 0) return at
  if (diff === 1) return `mañana ${at}`
  if (diff === -1) return `ayer ${at}`
  const date = clockTime(ms, now).replace(/ \d\d:\d\d$/, "")
  return `el ${date} ${at}`
}

/** «Quedan ≈ 1 h 20 min · acabará hacia las 15:40», o el aviso de espera. */
export function etaText(eta: Eta | null, now = Date.now()): string | null {
  if (!eta) return null
  if (eta.waiting) {
    return `Esperando hueco en la GPU (hay tráfico de usuarios)${eta.waiting.sinceMs != null ? ` ${atClock("desde", eta.waiting.sinceMs, now)}` : ""}`
  }
  if (eta.total == null) return null
  const t = `${eta.approx ? "≈ " : ""}${formatSeconds(eta.total)}`
  if (eta.finishAt == null) return `Tardará ${t} cuando empiece`
  return `Quedan ${t} · acabará ${atClock("hacia", eta.finishAt, now)}`
}

// ── Resumen del resultado en lenguaje llano ───────────────────────────────────

function bySource(report: WakewordJob["report"], ...keys: string[]) {
  return (report?.by_source ?? []).find((r) => keys.includes(r.source)) ?? null
}

const outOf100 = (fraction: number) => Math.round(fraction * 100)

/** «≈1 vez cada 2 h», «≈3 veces por hora»… para unas falsas activaciones por hora. */
export function faphPhrase(faph: number): string {
  if (faph <= 0) return "no se disparó ni una vez por error en las horas de audio medidas"
  if (faph >= 1) {
    const n = Math.round(faph * 10) / 10
    return `se dispara por error ≈${n.toLocaleString("es-ES")} ${n === 1 ? "vez" : "veces"} por hora`
  }
  const hours = 1 / faph
  if (hours > 24) return "se dispara por error menos de una vez al día"
  return `se dispara por error ≈1 vez cada ${Math.round(hours)} h`
}

/**
 * Frases para entender el resultado sin la tabla: acierto con gente que no ha
 * oído, falsas activaciones con conversación normal y fallos con ruido. Solo
 * con lo que traiga el informe (lo que falte no se dice).
 */
export function resultSummary(report: WakewordJob["report"], cutoff: number | null = null): string[] {
  if (!report) return []
  const out: string[] = []
  const clones = bySource(report, "clones_unseen", "clones")
  const synth = bySource(report, "synthetic_unseen", "synthetic", "holdout")
  const people = clones?.recall != null ? clones : synth?.recall != null ? synth : null
  if (people?.recall != null) {
    const who = people === clones ? "personas que no ha oído nunca (clones de locutores reales)" : "voces sintéticas que no ha oído nunca"
    out.push(`Se activa con ${outOf100(people.recall)} de cada 100 ${who}.`)
  }
  const user = bySource(report, "user_recordings", "user")
  if (user?.recall != null) {
    out.push(`Con vuestras grabaciones reservadas para la prueba acierta ${outOf100(user.recall)} de cada 100${user.count ? ` (${fmtInt(user.count)} tomas)` : ""}.`)
  }
  const at = cutoff != null && report.roc.length ? interpolateRoc(report.roc, cutoff) : null
  const faph = at?.faph ?? report.expected_faph
  if (faph != null) out.push(`Con conversación normal ${faphPhrase(faph)}.`)
  const frr = at?.frr ?? report.expected_frr
  if (frr != null) out.push(`Con ruido de fondo fuerte y eco no responde ${outOf100(frr)} de cada 100 veces que se dice la palabra.`)
  const near = bySource(report, "near_misses", "adversarial")
  const nearRate = near?.false_accept ?? null
  if (nearRate != null) {
    out.push(
      nearRate > 0
        ? `Frases parecidas («casi palabras»): se cuelan ${outOf100(nearRate) || "<1"} de cada 100.`
        : "Frases parecidas («casi palabras»): no se cuela ninguna.",
    )
  }
  const mine = bySource(report, "user_near_misses")
  if (mine?.false_accept != null) {
    out.push(
      mine.false_accept > 0
        ? `Con vuestras frases parecidas reservadas para la prueba se activa en ${outOf100(mine.false_accept) || "<1"} de cada 100.`
        : "Con vuestras frases parecidas reservadas para la prueba no se activa ninguna vez.",
    )
  }
  return out
}

// ── «Mejora el modelo con tu voz» ─────────────────────────────────────────────

/** Frase comparable: sin tildes, minúsculas y solo letras/números separados por un espacio. */
export function normalizePhrase(text: string | null | undefined): string {
  return (text ?? "")
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim()
}

type SetLike = { id: string; kind: string; language: string | null; phrase: string | null; sampleCount: number; totalSeconds?: number }

const sameLanguage = (a: string | null, b: string) => !a || a.split("-")[0] === b.split("-")[0]

/**
 * Conjunto de tomas positivas para esta palabra: primero uno que ya use el
 * trabajo, luego el de la misma frase e idioma con más tomas. null si no hay.
 */
export function matchPositiveSet<T extends SetLike>(sets: T[], job: Pick<WakewordJob, "wakeWord" | "language" | "config">): T | null {
  const phrases = new Set([job.wakeWord, ...(job.config.phrases ?? [])].map(normalizePhrase).filter(Boolean))
  const used = job.config.sources?.user_sets ?? []
  const candidates = sets.filter((s) => s.kind === "positive" && sameLanguage(s.language, job.language) && phrases.has(normalizePhrase(s.phrase)))
  const pool = sets.filter((s) => s.kind === "positive" && used.includes(s.id))
  const ranked = [...pool, ...candidates.filter((s) => !used.includes(s.id)).sort((a, b) => b.sampleCount - a.sampleCount)]
  return ranked[0] ?? null
}

/** Frases parecidas de esta palabra: el conjunto que ya usa el trabajo o el de la misma frase con más tomas. */
export function matchNearSet<T extends SetLike>(sets: T[], job: Pick<WakewordJob, "wakeWord" | "language" | "config">): T | null {
  const used = job.config.negatives?.near_miss_sets ?? []
  const near = sets.filter((s) => s.kind === "near_miss")
  const phrase = normalizePhrase(job.wakeWord)
  return near.find((s) => used.includes(s.id)) ??
    near.filter((s) => sameLanguage(s.language, job.language) && normalizePhrase(s.phrase) === phrase).sort((a, b) => b.sampleCount - a.sampleCount)[0] ??
    null
}

/** Audio de la casa: el que ya usa el trabajo o uno del mismo idioma con más clips. */
export function matchAmbientSet<T extends SetLike>(sets: T[], job: Pick<WakewordJob, "language" | "config">): T | null {
  const used = job.config.negatives?.ambient_sets ?? []
  const ambient = sets.filter((s) => s.kind === "ambient")
  return ambient.find((s) => used.includes(s.id)) ??
    ambient.filter((s) => sameLanguage(s.language, job.language)).sort((a, b) => b.sampleCount - a.sampleCount)[0] ??
    null
}

/** «Oye cabra — mis tomas». */
export function defaultPositiveSetName(wakeWord: string): string {
  const w = wakeWord.trim() || "Palabra"
  return `${w.charAt(0).toUpperCase()}${w.slice(1)} — mis tomas`
}

/** Tomas de tus grabaciones que usó el trabajo (entrenamiento + prueba), o null si aún no se sabe. */
export function usedUserTakes(job: Pick<WakewordJob, "report">): number | null {
  const u = job.report?.raw?.user_samples as { train?: unknown; holdout?: unknown } | undefined
  if (!u || typeof u !== "object") return null
  return (num(u.train) ?? 0) + (num(u.holdout) ?? 0)
}

/**
 * Tomas nuevas que el trabajo no usó: todas las del conjunto si no estaba en
 * el trabajo; si estaba, las que haya ahora en sus conjuntos menos las usadas.
 * null si no se puede saber (el trabajo aún no ha repartido las tomas).
 */
export function newTakes(set: SetLike, sets: SetLike[], job: Pick<WakewordJob, "config" | "report">): number | null {
  const usedSets = job.config.sources?.user_sets ?? []
  if (!usedSets.includes(set.id)) return set.sampleCount
  const used = usedUserTakes(job)
  if (used == null) return null
  const now = sets.filter((s) => usedSets.includes(s.id)).reduce((a, s) => a + s.sampleCount, 0)
  return Math.max(0, now - used)
}

/** Cambios para POST jobs/{id}/iterate: añade el conjunto (y el audio de la casa) y reutiliza las muestras de este trabajo. */
export function iteratePayload(
  job: Pick<WakewordJob, "id" | "config">,
  positiveSetId: string | null,
  ambientSetId: string | null = null,
  nearSetId: string | null = null,
): { config: Partial<WakewordConfig> & { sources?: Partial<WakewordSourcesConfig>; negatives?: Partial<WakewordConfig["negatives"]> } } {
  const userSets = job.config.sources?.user_sets ?? []
  const ambientSets = job.config.negatives?.ambient_sets ?? []
  const nearSets = job.config.negatives?.near_miss_sets ?? []
  const add = (list: string[], id: string) => (list.includes(id) ? [...list] : [...list, id])
  const config: Record<string, unknown> = { reuse_samples_from: job.id }
  if (positiveSetId) config.sources = { user_sets: add(userSets, positiveSetId) }
  const negatives: Record<string, string[]> = {}
  if (ambientSetId) negatives.ambient_sets = add(ambientSets, ambientSetId)
  if (nearSetId) negatives.near_miss_sets = add(nearSets, nearSetId)
  if (Object.keys(negatives).length) config.negatives = negatives
  return { config } as ReturnType<typeof iteratePayload>
}

/** Config completa del trabajo nuevo (como la mezcla el backend), para pedir la estimación. */
export function iteratedConfig(job: Pick<WakewordJob, "id" | "config">, payload: ReturnType<typeof iteratePayload>): WakewordConfig {
  return deepMerge(deepMerge(defaultConfig(), job.config ?? {}), payload.config)
}


/** Un motivo para reentrenar una palabra terminada. */
export interface RetrainReason {
  kind: "takes" | "near" | "ambient" | "trainer"
  text: string
}

/**
 * Por qué convendría reentrenar: grabaciones nuevas que el modelo no usó y
 * mejoras del entrenador posteriores que le afectan. Vacío si no hace falta.
 */
export function retrainReasons(
  job: Pick<WakewordJob, "status" | "config" | "report" | "trainerUpdates">,
  sets: { positive: SetLike | null; near: SetLike | null; ambient: SetLike | null; all: SetLike[] },
): RetrainReason[] {
  if (job.status !== "completed") return []
  const out: RetrainReason[] = []
  const fresh = sets.positive ? newTakes(sets.positive, sets.all, job) : null
  if (fresh != null && fresh > 0) out.push({ kind: "takes", text: `${fmtInt(fresh)} toma${fresh === 1 ? "" : "s"} vuestra${fresh === 1 ? "" : "s"} de la palabra que este modelo aún no ha usado.` })
  const nearUsed = job.config.negatives?.near_miss_sets ?? []
  if (sets.near && sets.near.sampleCount > 0 && !nearUsed.includes(sets.near.id)) {
    out.push({ kind: "near", text: `${fmtInt(sets.near.sampleCount)} frase${sets.near.sampleCount === 1 ? "" : "s"} parecida${sets.near.sampleCount === 1 ? "" : "s"} grabadas que este modelo no conoce.` })
  }
  const ambientUsed = job.config.negatives?.ambient_sets ?? []
  if (sets.ambient && sets.ambient.sampleCount > 0 && !ambientUsed.includes(sets.ambient.id)) {
    out.push({ kind: "ambient", text: `${Math.round((sets.ambient.totalSeconds ?? 0) / 60)} min de ruido de la casa que este modelo no ha usado.` })
  }
  const usedTakes = (job.config.sources?.user_sets ?? []).length > 0
  for (const update of job.trainerUpdates ?? []) {
    if (!update.needsUserTakes || usedTakes) out.push({ kind: "trainer", text: update.text })
  }
  return out
}