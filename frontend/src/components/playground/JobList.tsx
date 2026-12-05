import { useEffect, useState, type ReactNode } from "react"
import { Download, Loader2, Trash2 } from "lucide-react"
import { cn } from "@/lib/cn"
import { isPending, since, useJobResult, type MediaJob } from "@/lib/mediaJobs"
import { download } from "@/components/playground/PickImage"

const STATUS: Record<MediaJob["status"], string> = {
  queued: "en cola",
  in_progress: "generando",
  completed: "listo",
  failed: "falló",
  cancelled: "cancelado",
}

/**
 * Historial de trabajos de un tipo: los pendientes con su cronómetro, los
 * fallidos con el motivo y los terminados con ``render(job, url)``.
 * Sigue ahí aunque se recargue la página (24 h).
 */
export function JobList({
  jobs,
  onRemove,
  render,
  fileName,
  empty,
  extraPending,
}: {
  jobs: MediaJob[]
  onRemove: (job: MediaJob) => void
  render: (job: MediaJob, url: string) => ReactNode
  fileName: (job: MediaJob) => string
  empty: ReactNode
  /** Texto extra para un trabajo en curso (p. ej. la fase de TRELLIS.2). */
  extraPending?: (job: MediaJob) => ReactNode
}) {
  const [now, setNow] = useState(() => Date.now())
  const pending = jobs.some(isPending)
  useEffect(() => {
    if (!pending) return
    const t = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(t)
  }, [pending])

  if (jobs.length === 0) {
    return <div className="flex h-full min-h-[12rem] items-center justify-center rounded-md border border-dashed border-border p-4 text-center text-sm text-muted-foreground">{empty}</div>
  }
  return (
    <div className="space-y-2" data-testid="job-list">
      {jobs.map((job) => (
        <JobRow key={job.id} job={job} now={now} onRemove={onRemove} render={render} fileName={fileName} extraPending={extraPending} />
      ))}
    </div>
  )
}

function JobRow({
  job,
  now,
  onRemove,
  render,
  fileName,
  extraPending,
}: {
  job: MediaJob
  now: number
  onRemove: (job: MediaJob) => void
  render: (job: MediaJob, url: string) => ReactNode
  fileName: (job: MediaJob) => string
  extraPending?: (job: MediaJob) => ReactNode
}) {
  const url = useJobResult(job)
  const pending = isPending(job)
  const took = job.meta?.elapsed_s ? `${Math.round(Number(job.meta.elapsed_s))} s` : since(job.startedAt, job.completedAt, now)
  return (
    <div className="space-y-1.5 rounded-md border border-border bg-background/60 p-2" data-job-status={job.status}>
      <div className="flex items-center gap-2 text-xs text-muted-foreground">
        {pending && <Loader2 size={12} className="animate-spin text-primary" />}
        <span className={cn(job.status === "failed" && "text-red-300", job.status === "completed" && "text-emerald-300")}>{STATUS[job.status]}</span>
        {job.status === "queued" && job.queuePosition ? <span>· puesto {job.queuePosition}</span> : null}
        {pending && job.startedAt && <span className="tabular-nums">· {since(job.startedAt, null, now)}</span>}
        {job.status === "completed" && took && <span>· en {took}</span>}
        {job.label && <span className="truncate">· {job.label}</span>}
        <span className="ml-auto shrink-0">{job.createdAt ? new Date(job.createdAt).toLocaleTimeString() : ""}</span>
        {job.status === "completed" && url && (
          <button type="button" onClick={() => download(url, fileName(job))} className="rounded p-1 hover:bg-muted" title="Descargar">
            <Download size={13} />
          </button>
        )}
        <button type="button" onClick={() => onRemove(job)} className="rounded p-1 hover:bg-muted" title={pending ? "Cancelar" : "Borrar"}>
          <Trash2 size={13} />
        </button>
      </div>
      {pending && extraPending?.(job)}
      {job.status === "failed" && job.error && <p className="text-xs text-red-300">{job.error}</p>}
      {job.status === "completed" && url && render(job, url)}
    </div>
  )
}
