import type { TrainingJob, TrainingJobStatus } from "@/types"

export { StatusBadge } from "./common/StatusBadge"
export { elapsed } from "./common/format"

export const ACTIVE_JOB: TrainingJobStatus[] = ["queued", "validating", "launching", "running", "uploading"]

/** % del entrenamiento hecho, o null si aún no se sabe el total de pasos. */
export function jobProgressPct(job: TrainingJob): number | null {
  if (job.status === "completed") return 100
  const step = job.progress?.step
  const total = job.progress?.total_steps
  if (typeof step !== "number" || typeof total !== "number" || total <= 0) return null
  return Math.min(100, Math.round((step / total) * 100))
}

/** Etapas de un LoRA en el orden en que pasan (para la escalera común). */
export const LORA_STAGES = [
  { id: "queued", label: "En cola" },
  { id: "validating", label: "Validación" },
  { id: "launching", label: "Arranque" },
  { id: "running", label: "Entrenamiento" },
  { id: "uploading", label: "Subida" },
]

export function loraStageIndex(job: Pick<TrainingJob, "status">): number {
  return LORA_STAGES.findIndex((s) => s.id === job.status)
}
