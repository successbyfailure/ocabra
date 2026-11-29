import { useCallback, useEffect, useState } from "react"
import { Archive, Download, Trash2 } from "lucide-react"
import { toast } from "sonner"
import { api, type BenchmarkCaptureSummary } from "@/api/client"
import type { BenchmarkRun } from "@/types"

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  const units = ["KB", "MB", "GB", "TB"]
  let value = bytes / 1024
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024
    unit += 1
  }
  return `${value.toFixed(value < 10 ? 1 : 0)} ${units[unit]}`
}

/** Size of what is stored from the benchmark runs; ``reload`` after deleting. */
export function useCaptureSummary(): { summary: BenchmarkCaptureSummary | null; reload: () => void } {
  const [summary, setSummary] = useState<BenchmarkCaptureSummary | null>(null)
  const reload = useCallback(() => {
    Promise.resolve()
      .then(() => api.benchmarks.captures.summary())
      .then(setSummary)
      .catch(() => setSummary(null))
  }, [])
  useEffect(() => { reload() }, [reload])
  return { summary, reload }
}

async function confirmAndDelete(runId: string | undefined, onDone: () => void) {
  const what = runId ? "los datos guardados de esta ejecución" : "TODOS los datos guardados de las pruebas"
  if (!window.confirm(`¿Borrar ${what}? Los resultados y las notas se conservan; se pierden las peticiones y respuestas capturadas y los ficheros de cada intento.`)) return
  try {
    const deleted = await api.benchmarks.captures.remove(runId)
    toast.success(`Borrados ${deleted.captures} intercambios y ${deleted.artifacts} archivos de intentos`)
    onDone()
  } catch {
    toast.error("No se pudieron borrar")
  }
}

/** Global strip: how much is stored and the button that deletes it all. */
export function CaptureStrip({ summary, onChange }: { summary: BenchmarkCaptureSummary | null; onChange: () => void }) {
  if (!summary) return null
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-lg border border-border bg-card px-3 py-2 text-xs">
      <span className="inline-flex items-center gap-1.5 font-medium"><Archive size={13} /> Datos guardados de las pruebas</span>
      <span className="text-muted-foreground">
        {formatBytes(summary.totalBytes)} comprimidos ({formatBytes(summary.rawBytes)} sin comprimir) · {summary.captures.toLocaleString()} peticiones con su respuesta · {summary.artifacts} intentos con sus ficheros
      </span>
      <span className="text-muted-foreground">Se guardan hasta que se borran aquí.</span>
      {summary.totalBytes > 0 && (
        <button type="button" onClick={() => void confirmAndDelete(undefined, onChange)} className="ml-auto inline-flex items-center gap-1 rounded-md border border-destructive/40 px-2 py-1 text-destructive hover:bg-destructive/10">
          <Trash2 size={12} /> Borrar todo
        </button>
      )}
    </div>
  )
}

/** Per run: what was captured, download links and delete. */
export function RunCaptures({ run, summary, onChange }: { run: BenchmarkRun; summary: BenchmarkCaptureSummary | null; onChange: () => void }) {
  const stats = summary?.runs[run.id]
  if (!stats) return null
  const attempts = run.attempts.filter((attempt) => attempt.status !== "running")
  return (
    <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1.5 rounded-lg border border-border bg-muted/20 px-3 py-2 text-xs">
      <span className="inline-flex items-center gap-1.5 text-muted-foreground"><Archive size={13} /> {stats.captures.toLocaleString()} peticiones · {stats.artifacts} con ficheros · {formatBytes(stats.bytes)}</span>
      {stats.captures > 0 && <a href={api.benchmarks.captures.exportUrl(run.id)} className="inline-flex items-center gap-1 text-primary hover:underline" download><Download size={12} /> Peticiones y respuestas (.jsonl.gz)</a>}
      {stats.artifacts > 0 && attempts.map((attempt) => (
        <a key={attempt.id} href={api.benchmarks.captures.artifactsUrl(attempt.id)} className="inline-flex items-center gap-1 text-primary hover:underline" download title={`Ficheros que escribió la suite en el intento #${attempt.attemptNumber} de ${attempt.model}`}>
          <Download size={12} /> Ficheros {attempt.model.length > 24 ? `${attempt.model.slice(0, 22)}…` : attempt.model} #{attempt.attemptNumber}
        </a>
      ))}
      <button type="button" onClick={() => void confirmAndDelete(run.id, onChange)} className="ml-auto inline-flex items-center gap-1 text-destructive hover:underline"><Trash2 size={12} /> Borrar</button>
    </div>
  )
}
