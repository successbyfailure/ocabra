import { useCallback, useEffect, useState } from "react"
import { AudioLines, Plus } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { EmptyState } from "@/components/common/EmptyState"
import type { WakewordJob } from "@/types/wakeword"
import { WakewordJobDetail } from "./WakewordJobDetail"
import { WakewordWizard } from "./WakewordWizard"
import { ACTIVE_WAKEWORD, WakewordStatusBadge, languageLabel } from "./wakewordFormat"
import { STAGES, stageIndex, stageProgressPct } from "./wakewordLogic"

function JobRow({ job, selected, onSelect }: { job: WakewordJob; selected: boolean; onSelect: () => void }) {
  const active = ACTIVE_WAKEWORD.includes(job.status)
  const stage = stageIndex(job.phase)
  const stagePct = stageProgressPct(job.progress)
  // Progreso global aproximado: etapas hechas + parte de la actual.
  const overall = job.status === "completed" ? 100 : stage >= 0 ? Math.round(((stage + (stagePct ?? 0) / 100) / STAGES.length) * 100) : null
  return (
    <button
      type="button"
      onClick={onSelect}
      className={`w-full rounded-lg border p-3 text-left hover:bg-muted/30 ${selected ? "border-primary bg-primary/5" : "border-border bg-card"}`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="truncate font-medium">«{job.wakeWord}»</span>
        <WakewordStatusBadge status={job.status} />
      </div>
      <div className="mt-1 flex items-center gap-2 text-xs text-muted-foreground">
        <span className="truncate">
          {languageLabel(job.language)}
          {job.name ? ` · ${job.name}` : ""}
          {active && stage >= 0 ? ` · ${STAGES[stage].label}` : ""}
        </span>
        <span className="ml-auto shrink-0">{job.createdAt ? new Date(job.createdAt).toLocaleDateString() : ""}</span>
      </div>
      {active && (
        <div className="mt-2 h-1 overflow-hidden rounded-full bg-muted">
          <div className="h-full bg-primary" style={{ width: `${overall ?? 3}%` }} />
        </div>
      )}
    </button>
  )
}

/** El api responde 403 ``zero_data_mode`` en nodos que no guardan nada. */
export function isZeroDataError(e: unknown): boolean {
  const status = (e as { status?: number } | null)?.status
  return status === 403 && e instanceof Error && /zero-data/i.test(e.message)
}

/** Pestaña «Palabras de activación»: lista, detalle y asistente. */
export function WakewordTab({ onCount }: { onCount?: (n: number) => void }) {
  const [jobs, setJobs] = useState<WakewordJob[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [wizard, setWizard] = useState<{ base: WakewordJob | null } | null>(null)
  const [zeroData, setZeroData] = useState(false)

  const refresh = useCallback(async () => {
    try {
      const list = await api.training.wakeword.jobs.list()
      setJobs(list)
      onCount?.(list.length)
    } catch (e) {
      if (isZeroDataError(e)) {
        setZeroData(true)
        onCount?.(0)
        return
      }
      toast.error(e instanceof Error ? e.message : "No se pudieron leer las palabras de activación")
    }
  }, [onCount])

  useEffect(() => {
    void refresh()
  }, [refresh])

  const busy = jobs.some((j) => ACTIVE_WAKEWORD.includes(j.status))
  useEffect(() => {
    if (!busy) return
    const timer = window.setInterval(() => void refresh(), 5000)
    return () => window.clearInterval(timer)
  }, [busy, refresh])

  const current = jobs.find((j) => j.id === selected) ?? jobs[0]

  if (zeroData) {
    return (
      <div className="rounded-md border border-border bg-muted/40 p-4 text-sm">
        <p className="font-medium">No disponible en este nodo</p>
        <p className="mt-1 text-muted-foreground">
          Este nodo funciona en modo «0 data» (Ajustes → Privacidad) y no guarda nada: entrenar una palabra de activación
          necesita conservar tus grabaciones y el modelo resultante. Entrénala en un nodo en modo funcional.
        </p>
      </div>
    )
  }

  if (wizard) {
    return (
      <WakewordWizard
        baseJob={wizard.base}
        onClose={() => setWizard(null)}
        onCreated={(job) => {
          setWizard(null)
          setSelected(job.id)
          void refresh()
        }}
      />
    )
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm text-muted-foreground">
          Modelos microWakeWord para ESPHome: voces sintéticas, locutores clonados y tus grabaciones; el resultado se descarga
          o se enlaza desde el YAML del dispositivo.
        </p>
        <button
          type="button"
          onClick={() => setWizard({ base: null })}
          className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground"
        >
          <Plus size={14} /> Nueva palabra
        </button>
      </div>
      {jobs.length === 0 ? (
        <EmptyState
          icon={<AudioLines size={18} />}
          title="Sin palabras de activación"
          description="Crea la primera con el asistente: palabra, voces, tus grabaciones y entrenamiento."
        />
      ) : (
        <div className="grid gap-3 lg:grid-cols-[minmax(260px,1fr)_2fr]">
          <div className="space-y-2">
            {jobs.map((job) => (
              <JobRow key={job.id} job={job} selected={job.id === current?.id} onSelect={() => setSelected(job.id)} />
            ))}
          </div>
          {current && (
            <WakewordJobDetail job={current} onChanged={() => void refresh()} onImprove={(job) => setWizard({ base: job })} />
          )}
        </div>
      )}
    </div>
  )
}
