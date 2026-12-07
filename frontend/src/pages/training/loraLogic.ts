// Lógica pura de los entrenamientos LoRA (formulario, «Duplicar con cambios»,
// configuración usada, estimación de duración y comparación).

import type { TrainingBaseModel, TrainingDataset, TrainingJob, TrainingParams } from "@/types"
import type { Metric } from "./common/MetricCards"
import { fmtNumber, formatSeconds } from "./common/format"

export type Cloud = "SECURE" | "COMMUNITY"

export const CLOUD_LABELS: Record<Cloud, { label: string; hint: string }> = {
  SECURE: { label: "Centro de datos (fiable)", hint: "RunPod «Secure Cloud»: centros de datos certificados; más caro, no te quitan la máquina." },
  COMMUNITY: { label: "Comunitaria (más barata)", hint: "RunPod «Community Cloud»: máquinas de particulares; más barata, algo menos fiable." },
}

export interface LoraForm {
  name: string
  datasetId: string
  served: string
  baseModel: string
  target: "local" | "pod"
  gpu: number | null
  podGpu: string
  cloud: Cloud
  maxHours: number
  epochs: number
  /** null = sin límite (manda el número de épocas). */
  maxSteps: number | null
  lr: number
  rank: number
  autoBatch: boolean
  effective: number
  batch: number
  accum: number
  seq: number
  /** 0 = sin checkpoints. */
  ckpt: number
  experts: boolean
  fourBit: boolean
  checkpointing: boolean
}

/** Formulario a partir de los valores por defecto del servidor (o de un trabajo, para duplicarlo). */
export function formFromParams(params: TrainingParams, base?: Partial<LoraForm>): LoraForm {
  const t = params.train ?? {}
  const l = params.lora ?? {}
  return {
    name: "",
    datasetId: "",
    served: "",
    baseModel: "",
    target: "local",
    gpu: null,
    podGpu: "",
    cloud: "SECURE",
    maxHours: 6,
    epochs: t.epochs ?? 1,
    maxSteps: t.max_steps != null && t.max_steps > 0 ? t.max_steps : null,
    lr: t.learning_rate ?? 0.0002,
    rank: l.r ?? 16,
    autoBatch: t.batch_size === "auto" || t.batch_size === undefined,
    effective: t.effective_batch ?? (typeof t.batch_size === "number" ? t.batch_size * (t.grad_accum ?? 1) : 8),
    batch: typeof t.batch_size === "number" ? t.batch_size : 2,
    accum: t.grad_accum ?? 4,
    seq: t.max_seq_len ?? 4096,
    ckpt: t.checkpoint_steps ?? 200,
    experts: l.experts !== false,
    fourBit: l.load_in_4bit !== false,
    checkpointing: l.gradient_checkpointing !== false,
    ...base,
  }
}

/** Formulario prellenado con lo que usó un trabajo («Duplicar con cambios»). */
export function formFromJob(job: TrainingJob, defaults: TrainingParams): LoraForm {
  const merged: TrainingParams = {
    ...defaults,
    ...job.params,
    lora: { ...defaults.lora, ...job.params?.lora },
    train: { ...defaults.train, ...job.params?.train },
  }
  const spec = job.targetSpec ?? {}
  return formFromParams(merged, {
    name: nextName(job.name),
    datasetId: job.datasetId ?? "",
    served: job.servedModelId ?? "",
    baseModel: job.baseModel,
    target: job.target,
    gpu: typeof spec.gpu === "number" ? spec.gpu : null,
    podGpu: spec.gpu_type_id ?? "",
    cloud: spec.cloud === "COMMUNITY" ? "COMMUNITY" : "SECURE",
    maxHours: spec.max_hours ?? 6,
  })
}

/** «gemma-v1» → «gemma-v2»; «x» → «x-2». */
export function nextName(name: string): string {
  const m = name.match(/^(.*?)(\d+)$/)
  if (m) return `${m[1]}${Number(m[2]) + 1}`
  return `${name}-2`
}

/** Parámetros que se envían al crear el trabajo. */
export function paramsFromForm(form: LoraForm, base: TrainingBaseModel | undefined, defaults: TrainingParams): TrainingParams {
  return {
    chat_template: base?.chat_template ?? defaults.chat_template ?? "gemma-4",
    lora: {
      ...defaults.lora,
      r: form.rank,
      alpha: form.rank,
      ...(form.experts ? {} : { experts: false }),
      load_in_4bit: form.fourBit,
      ...(form.checkpointing ? {} : { gradient_checkpointing: false }),
    },
    train: {
      ...defaults.train,
      epochs: form.epochs,
      max_steps: form.maxSteps && form.maxSteps > 0 ? form.maxSteps : -1,
      learning_rate: form.lr,
      ...(form.autoBatch
        ? { batch_size: "auto" as const, effective_batch: form.effective, grad_accum: 1 }
        : { batch_size: form.batch, grad_accum: form.accum, effective_batch: undefined }),
      max_seq_len: form.seq,
      checkpoint_steps: form.ckpt,
    },
    gguf: { convert: true },
  }
}

/** Lo que se usó en un trabajo, legible. */
export function usedConfig(job: TrainingJob, datasets: TrainingDataset[]): Metric[] {
  const t = job.params?.train ?? {}
  const l = job.params?.lora ?? {}
  const ds = datasets.find((d) => d.id === job.datasetId)
  const spec = job.targetSpec ?? {}
  const out: Metric[] = [
    { label: "Dataset", value: ds ? `${ds.name} · ${fmtNumber(ds.trainExamples)} ejemplos` : (job.datasetId ?? "—") },
    { label: "Pesos entrenados", value: job.baseModel },
    {
      label: "Dónde",
      value: job.target === "local"
        ? `GPU ${spec.gpu ?? "?"} de este nodo`
        : `Pod ${spec.gpu_type_id ?? "?"} · ${CLOUD_LABELS[(spec.cloud as Cloud) ?? "SECURE"]?.label ?? spec.cloud ?? ""}${spec.max_hours ? ` · tope ${spec.max_hours} h` : ""}`,
    },
    { label: "Épocas", value: fmtNumber(t.epochs) },
    { label: "Pasos máximos", value: t.max_steps != null && t.max_steps > 0 ? fmtNumber(t.max_steps) : "sin límite (por épocas)" },
    { label: "Ritmo de aprendizaje", value: t.learning_rate != null ? String(t.learning_rate) : "—", hint: "learning rate" },
    { label: "Rango LoRA", value: l.r != null ? `${l.r}${l.alpha != null && l.alpha !== l.r ? ` (alpha ${l.alpha})` : ""}` : "—", hint: "Tamaño del adaptador: más rango aprende más y ocupa más." },
    {
      label: "Batch",
      value: t.batch_size === "auto" ? `automático · ${fmtNumber(t.effective_batch)} por paso` : `${fmtNumber(t.batch_size)} × ${fmtNumber(t.grad_accum)} acumulación`,
    },
    { label: "Longitud máxima", value: t.max_seq_len != null ? `${fmtNumber(t.max_seq_len)} tokens` : "—" },
    { label: "Checkpoint", value: t.checkpoint_steps ? `cada ${fmtNumber(t.checkpoint_steps)} pasos` : "no" },
    { label: "Pesos en 4 bits", value: l.load_in_4bit === false ? "no" : "sí (QLoRA)" },
    { label: "Ahorro de memoria", value: l.gradient_checkpointing === false ? "no" : "sí", hint: "gradient checkpointing" },
    { label: "LoRA en expertos (MoE)", value: l.experts === false ? "no" : "sí" },
    { label: "Plantilla de chat", value: job.params?.chat_template ?? "—" },
  ]
  return out
}

/** Texto de la confirmación al cancelar: si hay checkpoint en el hub, se puede reanudar. */
export function cancelDescription(job: Pick<TrainingJob, "target" | "artifacts">): string {
  const where = job.target === "pod" ? "Se termina el pod" : "Se para el contenedor y se libera la GPU"
  const ck = job.artifacts?.checkpoint
  if (ck) return `${where}. Lo entrenado hasta el paso ${ck.step} se conserva en el hub: podrás reanudar desde ahí.`
  return `${where}; no hay checkpoint guardado todavía, así que se pierde lo entrenado hasta ahora.`
}

/** Texto de la confirmación al reanudar (un pod cuesta dinero desde que arranca). */
export function resumeDescription(job: Pick<TrainingJob, "target" | "targetSpec" | "costPerHr" | "artifacts">): string {
  const step = job.artifacts?.checkpoint?.step
  if (job.target === "pod") {
    const price = job.costPerHr ? `~${job.costPerHr.toFixed(2)} $/h` : "el precio de la GPU elegida"
    const cap = job.targetSpec?.max_hours ? `, con un tope de ${job.targetSpec.max_hours} h` : ""
    return `Se lanza un pod nuevo de RunPod (${price}${cap}) que continúa desde el paso ${step ?? "?"}. Se cobra desde que arranca.`
  }
  return `Se encola un entrenamiento nuevo en la GPU ${job.targetSpec?.gpu ?? ""} que continúa desde el paso ${step ?? "?"}; la GPU queda reservada mientras dure.`
}

/** Enlace a Benchmarks con el perfil ya elegido. */
export function benchmarkUrl(profileId: string): string {
  return `/benchmarks?profile=${encodeURIComponent(profileId)}`
}

// ── Duración estimada ─────────────────────────────────────────────────────────

function effectiveOf(params: TrainingParams | undefined): number | null {
  const t = params?.train ?? {}
  if (typeof t.effective_batch === "number" && t.effective_batch > 0) return t.effective_batch
  if (typeof t.batch_size === "number") return t.batch_size * (t.grad_accum ?? 1)
  return null
}

/**
 * Duración estimada con los trabajos terminados del mismo modelo: segundos
 * por ejemplo (s/paso ÷ batch efectivo) × ejemplos que se verán, más la carga.
 */
export function estimateLoraDuration(
  history: TrainingJob[],
  opts: { served: string; target: "local" | "pod"; gpu: number | null; examples: number | null; epochs: number; maxSteps: number | null; effective: number },
): { seconds: number; basis: number } | null {
  const samples: { perExample: number; load: number; same: boolean }[] = []
  for (const j of history) {
    if (j.status !== "completed" || (j.servedModelId ?? "") !== opts.served) continue
    const report = j.report ?? {}
    const throughput = (report.throughput ?? {}) as Record<string, unknown>
    const eff = effectiveOf(j.params)
    let sPerStep = typeof throughput.s_per_step === "number" ? throughput.s_per_step : null
    if (sPerStep == null && typeof report.train_s === "number" && j.progress?.total_steps) sPerStep = report.train_s / j.progress.total_steps
    if (sPerStep == null || !eff) continue
    const same = j.target === opts.target && (opts.target === "pod" || j.targetSpec?.gpu === opts.gpu)
    samples.push({ perExample: sPerStep / eff, load: typeof report.load_s === "number" ? report.load_s : 0, same })
  }
  const pool = samples.some((s) => s.same) ? samples.filter((s) => s.same) : samples
  if (!pool.length) return null
  const seen = opts.maxSteps && opts.maxSteps > 0 ? opts.maxSteps * opts.effective : opts.examples != null ? opts.examples * opts.epochs : null
  if (seen == null) return null
  const avg = (f: (s: (typeof pool)[number]) => number) => pool.reduce((a, s) => a + f(s), 0) / pool.length
  return { seconds: avg((s) => s.perExample) * seen + avg((s) => s.load), basis: pool.length }
}

export function durationText(est: { seconds: number; basis: number } | null): string {
  if (!est) return "Duración: sin entrenamientos anteriores de este modelo para estimarla."
  return `Duración estimada: ~${formatSeconds(est.seconds)} (según ${est.basis} entrenamiento${est.basis === 1 ? "" : "s"} anterior${est.basis === 1 ? "" : "es"} de este modelo).`
}

// ── Comparar ──────────────────────────────────────────────────────────────────

/** Filas de la tabla de comparación: [dato, valor por trabajo]. */
export function loraCompareRows(jobs: TrainingJob[], datasets: TrainingDataset[]): [string, string[]][] {
  const r = (j: TrainingJob, k: string) => (j.report ?? {})[k]
  const rows: [string, (j: TrainingJob) => string][] = [
    ["Estado", (j) => j.status],
    ["Modelo", (j) => j.servedModelId ?? j.baseModel],
    ["Dataset", (j) => datasets.find((d) => d.id === j.datasetId)?.name ?? "—"],
    ["Loss final", (j) => fmtNumber(r(j, "train_loss"), 4)],
    ["Loss de evaluación", (j) => fmtNumber(r(j, "eval_loss"), 4)],
    ["Épocas", (j) => fmtNumber(j.params?.train?.epochs)],
    ["Ritmo de aprendizaje", (j) => String(j.params?.train?.learning_rate ?? "—")],
    ["Rango LoRA", (j) => fmtNumber(j.params?.lora?.r)],
    ["Longitud máxima", (j) => fmtNumber(j.params?.train?.max_seq_len)],
    ["Pico de VRAM", (j) => (r(j, "peak_vram_gib") != null ? `${fmtNumber(r(j, "peak_vram_gib"), 1)} GiB` : "—")],
    ["Entrenamiento", (j) => (typeof r(j, "train_s") === "number" ? formatSeconds(r(j, "train_s") as number) : "—")],
    ["Coste", (j) => (r(j, "cost_usd") != null ? `${fmtNumber(r(j, "cost_usd"), 2)} $` : "—")],
  ]
  return rows.map(([label, f]) => [label, jobs.map(f)])
}
