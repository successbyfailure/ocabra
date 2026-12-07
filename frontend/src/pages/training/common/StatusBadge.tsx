import type { TrainingDatasetStatus, TrainingJobStatus } from "@/types"
import type { WakewordJobStatus } from "@/types/wakeword"

export type AnyTrainingStatus = TrainingJobStatus | TrainingDatasetStatus | WakewordJobStatus

const BLUE = "bg-blue-500/15 text-blue-300"
const GREEN = "bg-emerald-500/15 text-emerald-300"
const GREY = "bg-muted text-muted-foreground"

/** Texto y color de cada estado (LoRA, datasets y palabras de activación comparten el mismo lenguaje). */
export const STATUS_LABELS: Record<AnyTrainingStatus, [string, string]> = {
  draft: ["Sin construir", GREY],
  building: ["Construyendo", BLUE],
  ready: ["Listo", GREEN],
  queued: ["En cola", GREY],
  validating: ["Validando en el hub", BLUE],
  launching: ["Arrancando", BLUE],
  running: ["Entrenando", BLUE],
  uploading: ["Subiendo", BLUE],
  preparing: ["Preparando", BLUE],
  training: ["Entrenando", BLUE],
  completed: ["Terminado", GREEN],
  failed: ["Fallido", "bg-red-500/15 text-red-300"],
  cancelled: ["Cancelado", "bg-amber-500/15 text-amber-300"],
}

export const ACTIVE_STATUSES: AnyTrainingStatus[] = [
  "queued", "validating", "launching", "running", "uploading", "preparing", "training", "building",
]

export function isActive(status: string): boolean {
  return (ACTIVE_STATUSES as string[]).includes(status)
}

export function statusLabel(status: string): string {
  return STATUS_LABELS[status as AnyTrainingStatus]?.[0] ?? status
}

export function StatusBadge({ status, waiting }: { status: string; waiting?: boolean }) {
  const [text, cls] = STATUS_LABELS[status as AnyTrainingStatus] ?? [status, GREY]
  return (
    <span className={`rounded px-1.5 py-0.5 text-[11px] font-medium ${waiting ? "bg-amber-500/15 text-amber-300" : cls}`}>
      {waiting ? "Esperando GPU" : text}
    </span>
  )
}
