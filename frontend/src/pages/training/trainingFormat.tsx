import type { TrainingDatasetStatus, TrainingJob, TrainingJobStatus } from "@/types"

export const ACTIVE_JOB: TrainingJobStatus[] = ["queued", "validating", "launching", "running", "uploading"]

const LABELS: Record<TrainingJobStatus | TrainingDatasetStatus, [string, string]> = {
  draft: ["Sin construir", "bg-muted text-muted-foreground"],
  building: ["Construyendo", "bg-blue-500/15 text-blue-300"],
  ready: ["Listo", "bg-emerald-500/15 text-emerald-300"],
  queued: ["En cola", "bg-muted text-muted-foreground"],
  validating: ["Validando en el hub", "bg-blue-500/15 text-blue-300"],
  launching: ["Arrancando", "bg-blue-500/15 text-blue-300"],
  running: ["Entrenando", "bg-blue-500/15 text-blue-300"],
  uploading: ["Subiendo", "bg-blue-500/15 text-blue-300"],
  completed: ["Terminado", "bg-emerald-500/15 text-emerald-300"],
  failed: ["Fallido", "bg-red-500/15 text-red-300"],
  cancelled: ["Cancelado", "bg-amber-500/15 text-amber-300"],
}

export function StatusBadge({ status }: { status: TrainingJobStatus | TrainingDatasetStatus }) {
  const [text, cls] = LABELS[status] ?? [status, "bg-muted"]
  return <span className={`rounded px-1.5 py-0.5 text-[11px] font-medium ${cls}`}>{text}</span>
}

/** % del entrenamiento hecho, o null si aún no se sabe el total de pasos. */
export function jobProgressPct(job: TrainingJob): number | null {
  if (job.status === "completed") return 100
  const step = job.progress?.step
  const total = job.progress?.total_steps
  if (typeof step !== "number" || typeof total !== "number" || total <= 0) return null
  return Math.min(100, Math.round((step / total) * 100))
}

export function elapsed(start: string | null, end: string | null, now = Date.now()): string {
  if (!start) return ""
  const ms = (end ? Date.parse(end) : now) - Date.parse(start)
  if (!Number.isFinite(ms) || ms < 0) return ""
  const minutes = Math.floor(ms / 60000)
  if (minutes < 60) return `${minutes} min`
  return `${Math.floor(minutes / 60)} h ${minutes % 60} min`
}
