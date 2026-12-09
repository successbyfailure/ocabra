// Entrenamientos LoRA/QLoRA (página Entrenamiento, /ocabra/training/*).

export type TrainingDatasetStatus = "draft" | "building" | "ready" | "failed" | "cancelled"
export type TrainingJobStatus =
  | "queued"
  | "validating"
  | "launching"
  | "running"
  | "uploading"
  | "completed"
  | "failed"
  | "cancelled"

export interface TrainingDataset {
  id: string
  name: string
  description: string | null
  recipe: Record<string, unknown>
  status: TrainingDatasetStatus
  /** Lo que escribe build_mix.py en stats.json (por fuente y categoría). */
  stats: Record<string, unknown> | null
  progress: Record<string, unknown> | null
  trainExamples: number | null
  evalExamples: number | null
  error: string | null
  createdAt: string | null
  builtAt: string | null
}

export interface TrainingLoraParams {
  r?: number
  alpha?: number
  dropout?: number
  mlp?: boolean
  load_in_4bit?: boolean
  /** Recalcular activaciones (ahorra memoria, cuesta tiempo); false en GPUs grandes. */
  gradient_checkpointing?: boolean | "unsloth"
  /** MoE: false = sin LoRA en los expertos (convertible a GGUF). */
  experts?: boolean
}

export interface TrainingTrainParams {
  epochs?: number
  max_steps?: number
  learning_rate?: number
  /** «auto»: el entrenador prueba al empezar el mayor batch por GPU que cabe. */
  batch_size?: number | "auto"
  /** Ejemplos por paso de optimización (con batch automático). */
  effective_batch?: number
  grad_accum?: number
  max_seq_len?: number
  warmup_ratio?: number
  scheduler?: string
  eval_steps?: number
  eval_max_examples?: number
  logging_steps?: number
  /** Cada cuántos pasos se guarda (y se sube al hub) un checkpoint; 0 = nunca. */
  checkpoint_steps?: number
  seed?: number
}

export interface TrainingParams {
  chat_template?: string
  lora?: TrainingLoraParams
  train?: TrainingTrainParams
  gguf?: { convert?: boolean; base_model_id?: string }
}

export interface TrainingTargetSpec {
  gpu?: number
  gpu_type_id?: string
  gpu_count?: number
  cloud?: "SECURE" | "COMMUNITY"
  disk_gb?: number
  max_hours?: number
}

export interface TrainingJob {
  id: string
  name: string
  datasetId: string | null
  baseModel: string
  servedModelId: string | null
  params: TrainingParams
  target: "local" | "pod"
  targetSpec: TrainingTargetSpec
  status: TrainingJobStatus
  phase: string | null
  progress: {
    step?: number
    total_steps?: number
    loss?: number
    eval_loss?: number
    learning_rate?: number
    epoch?: number
    vram_gib?: number
    elapsed_s?: number
    eta_s?: number
  } | null
  curve: { loss?: [number, number][]; eval_loss?: [number, number][] } | null
  report: Record<string, unknown> | null
  artifacts: {
    gguf?: string
    gguf_mb?: number
    adapter?: string
    /** Último checkpoint guardado en el hub (para reanudar si el pod muere). */
    checkpoint?: { step: number; path: string; mb: number; at: string }
  } | null
  profileId: string | null
  podId: string | null
  costPerHr: number | null
  error: string | null
  createdAt: string | null
  startedAt: string | null
  finishedAt: string | null
}

export interface TrainingBaseModel {
  served_model_id: string
  base_model: string
  chat_template: string
  lora?: TrainingLoraParams
  notes?: string
  /** Memoria medida (GiB): fija + por cada 1000 tokens del batch por GPU. */
  memory?: { qlora_gc?: { fixed_gib: number; per_1k_tokens_gib: number } }
}

export interface TrainingOptions {
  gpus: { index: number; name: string; totalVramMb: number; freeVramMb: number }[]
  baseModels: TrainingBaseModel[]
  defaults: TrainingParams
  image: string
  pods: { available: boolean; reason: string | null }
}

export interface TrainingRecipe {
  key: string
  recipe: Record<string, unknown>
}

export interface TrainingJobCreate {
  name: string
  dataset_id: string
  base_model: string
  served_model_id?: string | null
  params: TrainingParams
  target: "local" | "pod"
  target_spec: TrainingTargetSpec
}

/** GET /ocabra/training/storage: el disco y lo que ocupa el entrenamiento. */
export interface TrainingStorage {
  disk: { total: number; used: number; free: number } | null
  groups: TrainingStorageGroup[]
  measured_at: number
}

export interface TrainingStorageGroup {
  id: string
  label: string
  bytes: number
  items: { id: string; label: string; bytes: number; children: { label: string; bytes: number }[]; measured_at?: string }[]
}
