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
    /** Frases parecidas grabadas por el usuario (conjuntos ``near_miss``). */
    near_miss_sets?: string[]
    adversarial_per_speaker?: number
  }
  stt_filter: boolean
  train: {
    preset: WakewordPreset
    steps: number
    negative_class_weight?: number
    adversarial_weight?: number
    /** free_only (defecto): espera VRAM libre sin expulsar; make_room: hace sitio descargando modelos. */
    gpu_policy?: WakewordGpuPolicy
  }
  target_faph: number
  /** Trabajo cuyas muestras generadas se reutilizan («Mejorar» sin regenerar). */
  reuse_samples_from?: string | null
}

export type WakewordGpuPolicy = "free_only" | "make_room"

export interface WakewordRocPoint {
  cutoff: number
  /** Falsos rechazos (0–1). */
  frr: number
  /** Falsas activaciones por hora. */
  faph: number
}

/** Un caso de la evaluación para escucharlo: positivas que fallan o casi palabras que se cuelan. */
export interface WakewordSourceExample {
  /** ``"<carpeta>/<nombre>"`` dentro de ``samples/`` del trabajo (holdout | adversarial). */
  file: string
  /** Puntuación (0–1) del clip: media móvil máxima de la ventana. */
  score: number
}

export interface WakewordSourceResult {
  source: string
  /** Aciertos (0–1) en clips limpios al umbral elegido. */
  recall: number | null
  count: number | null
  /** Para casi palabras: cuántas se cuelan (0–1). */
  false_accept?: number | null
  /** Peores casos (vacío en trabajos antiguos). */
  examples?: WakewordSourceExample[]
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
  /** Umbral guardado en el manifiesto servido (PATCH jobs/{id}/cutoff), si se cambió. */
  served_cutoff: number | null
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
  /** Subtarea en curso de la etapa (desde 1) y cuántas hay; solo generating/clones/filtering/features. */
  task?: number
  tasks?: number
  /** Nombre de la subtarea («Voces Piper», «Clones de prueba»…). */
  task_label?: string
  /** Esperando hueco en la GPU (tráfico de usuarios o VRAM ocupada); se borra al reanudar. */
  waiting?: { reason?: string; since?: number } | null
  [key: string]: unknown
}

/** POST estimate → tiempo por etapa con los ritmos medidos en esa GPU. */
export interface WakewordEstimate {
  stages: { stage: string; seconds: number }[]
  totalSeconds: number | null
  /** «measured» / «default» o texto libre del backend. */
  basis: string | null
}

/** POST jobs/{id}/test → probabilidad en el tiempo para una grabación. */
export interface WakewordTestResult {
  probabilities: [number, number][]
  detections: number[]
  cutoff: number | null
  window: number | null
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
  /** Mejoras del entrenador posteriores a este trabajo (aviso de reentrenar). */
  trainerUpdates: { version: number; text: string; needsUserTakes: boolean }[]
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

export type WakewordSampleKind = "positive" | "ambient" | "near_miss"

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

/** Placa con firmware grabadora que oCabra sabe instalar. */
export interface WakewordBoard {
  id: string
  label: string
  chip: string
  /** El usuario indica los pines del micrófono (INMP441 suelto). */
  pins: boolean
  /** Hay firmware compilado en este servidor. */
  available: boolean
  version: string | null
  /** Probada con una placa de verdad; si no, «en pruebas». */
  tested: boolean
  /** Cómo avisa la placa (pantalla, LEDs, botón). */
  signals: string | null
  /** Pines de partida (solo las que llevan pines configurables). */
  defaults: WakewordBoardPins | null
  /** Lleva su propio firmware (GLaDOS): no se instala desde oCabra, solo recibe URL y token. */
  customFirmware: boolean
}

export interface WakewordBoardPins {
  ws: number
  sck: number
  sd: number
  channel: "left" | "right"
  ledType: "none" | "rgb" | "gpio"
  ledPin: number | null
}

/** Una placa grabadora del usuario. */
export interface WakewordDevice {
  id: string
  name: string
  board: string
  boardLabel: string
  /** Placa con firmware propio: «Nuevo token» en vez de «Reinstalar». */
  customFirmware: boolean
  mac: string | null
  firmware: string | null
  lastSeenAt: string | null
  online: boolean
  monitor: boolean
  recording: boolean
  levelDbfs: number | null
  /** Última pulsación del botón de la placa (segundos epoch). */
  buttonAt: number | null
  /** Ganancia que dice la placa (null hasta que conecta con firmware ≥ 0.2). */
  gain: WakewordDeviceGain | null
}

export interface WakewordDeviceGain {
  /** Analógica en dB (null si la placa no tiene conversor con ganancia). */
  db: number | null
  dbMin: number | null
  dbMax: number | null
  /** Digital (×). */
  factor: number
}

/** Niveles de una medida con la placa (dBFS). */
export interface WakewordLevels {
  seconds: number
  loudestDbfs: number | null
  floorDbfs: number | null
  peakDbfs: number | null
  clipping: number
}

export interface WakewordGainAdvice {
  status: "ok" | "raise" | "lower" | "incomplete"
  message: string
  suggestDb: number | null
  suggestFactor: number | null
  snrDb: number | null
}
