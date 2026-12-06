// Palabras de activación (microWakeWord → ESPHome), /ocabra/training/wakeword/*.
//
// El cliente (api/wakeword.ts) normaliza las respuestas: acepta snake_case o
// camelCase y rellena con null/[] lo que falte, así que aquí todo es opcional
// solo donde el backend puede no mandarlo de verdad.

export type WakewordJobStatus = "queued" | "preparing" | "training" | "completed" | "failed" | "cancelled"

/** Etapas del trabajo en el orden en que ocurren. */
export type WakewordStage =
  | "assets"
  | "generating"
  | "clones"
  | "filtering"
  | "features"
  | "training"
  | "exporting"
  | "evaluating"

export type WakewordPreset = "rapido" | "normal" | "a_fondo"

export interface WakewordSourcesConfig {
  piper: { enabled: boolean; count: number; voices: "all" | string[] }
  libritts: { enabled: boolean; count: number }
  clones: {
    enabled: boolean
    engines: string[]
    corpora: string[]
    per_speaker: number
    holdout_share: number
  }
  user_sets: string[]
  user_holdout_share: number
}

export interface WakewordConfig {
  phrases: string[]
  adversarial_phrases: string[]
  sources: WakewordSourcesConfig
  negatives: {
    official: boolean
    speech_language: boolean
    ambient_sets: string[]
    adversarial_per_speaker?: number
  }
  stt_filter: boolean
  train: {
    preset: WakewordPreset
    steps: number
    negative_class_weight?: number
    adversarial_weight?: number
  }
  target_faph: number
}

export interface WakewordRocPoint {
  cutoff: number
  /** Falsos rechazos (0–1). */
  frr: number
  /** Falsas activaciones por hora. */
  faph: number
}

export interface WakewordSourceResult {
  source: string
  /** Aciertos (0–1) en clips limpios al umbral elegido. */
  recall: number | null
  count: number | null
  /** Para casi palabras: cuántas se cuelan (0–1). */
  false_accept?: number | null
  extra?: Record<string, unknown>
}

export interface WakewordReport {
  probability_cutoff: number | null
  expected_faph: number | null
  expected_frr: number | null
  target_faph: number | null
  roc: WakewordRocPoint[]
  by_source: WakewordSourceResult[]
  tflite_bytes: number | null
  seconds: number | null
  raw: Record<string, unknown>
}

export interface WakewordProgress {
  stage?: string
  step?: number
  total_steps?: number
  done?: number
  total?: number
  loss?: number
  pct?: number
  [key: string]: unknown
}

export interface WakewordJob {
  id: string
  name: string | null
  wakeWord: string
  slug: string | null
  language: string
  config: Partial<WakewordConfig>
  gpu: number | null
  status: WakewordJobStatus
  phase: string | null
  progress: WakewordProgress | null
  curve: Record<string, [number, number][]> | null
  report: WakewordReport | null
  artifacts: Record<string, unknown> | null
  publicUrl: string | null
  publicToken: string | null
  /** Fragmento YAML de ESPHome tal cual lo genera el servidor (si lo manda). */
  esphomeYaml: string | null
  parentId: string | null
  error: string | null
  createdAt: string | null
  startedAt: string | null
  finishedAt: string | null
}

export interface WakewordPiperVoice {
  id: string
  name: string
  quality: string | null
  speakers: number | null
  license: string | null
}

export interface WakewordCloneEngine {
  modelId: string
  name: string
  loaded: boolean | null
}

export interface WakewordCorpus {
  id: string
  name: string
  accent: string | null
  language: string | null
  speakers: number | null
  license: string | null
  sizeBytes: number | null
  cached: boolean | null
}

export interface WakewordLibraryItem {
  id: string
  name: string
  /** negative | noise | rir | speech… */
  kind: string | null
  language: string | null
  sizeBytes: number | null
  cached: boolean | null
  license: string | null
  nonCommercial: boolean
  description: string | null
}

export interface WakewordResources {
  languages: string[]
  piperVoices: WakewordPiperVoice[]
  libritts: { available: boolean; license: string | null; note: string | null }
  cloneEngines: WakewordCloneEngine[]
  corpora: WakewordCorpus[]
  library: WakewordLibraryItem[]
}

export interface WakewordPreviewRequest {
  phrase: string
  language: string
  source: "piper" | "libritts" | "clone"
  voice?: string
  engine?: string
  corpus?: string
  count: number
}

export interface WakewordPreviewClip {
  /** URL reproducible (data: o blob:). */
  src: string
  label: string
  /** Clip que el backend no pudo generar (sin audio). */
  error?: string
}

export interface WakewordUploadResult {
  added: WakewordSampleFile[]
  rejected: { name: string; reason: string }[]
}

export type WakewordSampleKind = "positive" | "ambient"

export interface WakewordSampleSet {
  id: string
  name: string
  kind: WakewordSampleKind
  language: string | null
  phrase: string | null
  sampleCount: number
  totalSeconds: number
  speakers: string[]
  createdAt: string | null
}

export interface WakewordSampleFile {
  name: string
  size: number | null
  seconds: number | null
  speaker: string | null
  createdAt: string | null
}

export interface WakewordJobCreate {
  name?: string | null
  wake_word: string
  language: string
  config: WakewordConfig
  gpu: number | null
}
