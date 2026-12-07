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
  WakewordStage,
} from "@/types/wakeword"

// ── Pasos del asistente ───────────────────────────────────────────────────────

export const WIZARD_STEPS = [
  "Palabra",
  "Voces sintéticas",
  "Tus muestras",
  "Negativos y ruido",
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

/** % dentro de la etapa actual (pasos o clips hechos), o null. */
export function stageProgressPct(progress: Record<string, unknown> | null | undefined): number | null {
  if (!progress) return null
  const pct = progress.pct
  if (typeof pct === "number") return Math.max(0, Math.min(100, Math.round(pct)))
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
    title: "Esperando hueco en la GPU: hay tráfico de usuarios o no hay VRAM libre. El trabajo cede el turno y sigue solo en cuanto se libere.",
    detail: typeof w.reason === "string" && w.reason ? w.reason : null,
    since: minutes == null ? null : minutes < 1 ? "desde hace menos de un minuto" : `desde hace ${formatSeconds(minutes * 60)}`,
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
    ["FA/h esperadas", jobs.map((j) => (j.report?.expected_faph != null ? j.report.expected_faph.toFixed(2) : "—"))],
    ["Rechazos esperados", jobs.map((j) => fmtPct(j.report?.expected_frr))],
    ["Meta FA/h", jobs.map((j) => (j.config.target_faph != null ? String(j.config.target_faph) : "—"))],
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
