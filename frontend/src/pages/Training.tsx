import { useCallback, useEffect, useMemo, useState } from "react"
import * as Tabs from "@radix-ui/react-tabs"
import { Cloud, Cpu, GraduationCap, Plus, RefreshCw } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { EmptyState } from "@/components/common/EmptyState"
import type { TrainingDataset, TrainingJob, TrainingOptions } from "@/types"
import { TrainingDatasets } from "./training/TrainingDatasets"
import { TrainingJobDetail } from "./training/TrainingJobDetail"
import { TrainingJobDialog } from "./training/TrainingJobDialog"
import { WakewordTab } from "./training/wakeword/WakewordTab"
import { ACTIVE_JOB, StatusBadge, elapsed, jobProgressPct } from "./training/trainingFormat"

function JobRow({ job, selected, onSelect }: { job: TrainingJob; selected: boolean; onSelect: () => void }) {
  const pct = jobProgressPct(job)
  return (
    <button
      type="button"
      onClick={onSelect}
      className={`w-full rounded-lg border p-3 text-left hover:bg-muted/30 ${selected ? "border-primary bg-primary/5" : "border-border bg-card"}`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="truncate font-medium">{job.name}</span>
        <StatusBadge status={job.status} />
      </div>
      <div className="mt-1 flex items-center gap-2 text-xs text-muted-foreground">
        {job.target === "local" ? <Cpu size={12} /> : <Cloud size={12} />}
        <span className="truncate">
          {job.target === "local" ? `GPU ${job.targetSpec.gpu}` : job.targetSpec.gpu_type_id} · {job.servedModelId ?? job.baseModel}
        </span>
        <span className="ml-auto shrink-0">{elapsed(job.startedAt, job.finishedAt)}</span>
      </div>
      {ACTIVE_JOB.includes(job.status) && (
        <div className="mt-2 h-1 overflow-hidden rounded-full bg-muted">
          <div className="h-full bg-primary" style={{ width: `${pct ?? 3}%` }} />
        </div>
      )}
    </button>
  )
}

export function Training() {
  const [options, setOptions] = useState<TrainingOptions | null>(null)
  const [datasets, setDatasets] = useState<TrainingDataset[]>([])
  const [jobs, setJobs] = useState<TrainingJob[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [dialog, setDialog] = useState(false)
  const [wakewordCount, setWakewordCount] = useState<number | null>(null)

  const refresh = useCallback(async () => {
    try {
      const [d, j] = await Promise.all([api.training.datasets.list(), api.training.jobs.list()])
      setDatasets(d)
      setJobs(j)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudieron leer los entrenamientos")
    }
  }, [])

  useEffect(() => {
    void refresh()
    api.training.options().then(setOptions).catch(() => setOptions(null))
    api.training.wakeword.jobs
      .list()
      .then((list) => setWakewordCount(list.length))
      .catch(() => setWakewordCount(null))
  }, [refresh])

  const busy = useMemo(
    () => jobs.some((j) => ACTIVE_JOB.includes(j.status)) || datasets.some((d) => d.status === "building"),
    [jobs, datasets],
  )
  useEffect(() => {
    if (!busy) return
    const timer = window.setInterval(() => void refresh(), 5000)
    return () => window.clearInterval(timer)
  }, [busy, refresh])

  const current = jobs.find((j) => j.id === selected) ?? jobs[0]

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-semibold"><GraduationCap size={22} /> Entrenamiento</h1>
          <p className="text-sm text-muted-foreground">
            LoRA/QLoRA con Unsloth en una GPU de este nodo o en un pod de RunPod; el resultado se sirve como perfil y
            se mide en Benchmarks. También palabras de activación para ESPHome.
          </p>
        </div>
        <button type="button" onClick={() => void refresh()} className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted">
          <RefreshCw size={12} /> Actualizar
        </button>
      </div>

      <Tabs.Root defaultValue="jobs">
        <Tabs.List className="mb-3 flex gap-1 border-b border-border">
          {[
            ["jobs", `Entrenamientos (${jobs.length})`],
            ["datasets", `Datasets (${datasets.length})`],
            ["wakeword", `Palabras de activación${wakewordCount === null ? "" : ` (${wakewordCount})`}`],
          ].map(([value, text]) => (
            <Tabs.Trigger key={value} value={value} className="border-b-2 border-transparent px-3 py-1.5 text-sm text-muted-foreground data-[state=active]:border-primary data-[state=active]:text-foreground">
              {text}
            </Tabs.Trigger>
          ))}
        </Tabs.List>

        <Tabs.Content value="jobs" className="space-y-3">
          <div className="flex justify-end">
            <button
              type="button"
              onClick={() => setDialog(true)}
              disabled={!datasets.some((d) => d.status === "ready")}
              title={datasets.some((d) => d.status === "ready") ? undefined : "Construye antes un dataset"}
              className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:opacity-50"
            >
              <Plus size={14} /> Nuevo entrenamiento
            </button>
          </div>
          {jobs.length === 0 ? (
            <EmptyState icon={<GraduationCap size={18} />} title="Sin entrenamientos" description="Construye un dataset y lanza el primero en una GPU local o en un pod." />
          ) : (
            <div className="grid gap-3 lg:grid-cols-[minmax(260px,1fr)_2fr]">
              <div className="space-y-2">
                {jobs.map((job) => (
                  <JobRow key={job.id} job={job} selected={job.id === current?.id} onSelect={() => setSelected(job.id)} />
                ))}
              </div>
              {current && <TrainingJobDetail job={current} onChanged={() => void refresh()} />}
            </div>
          )}
        </Tabs.Content>

        <Tabs.Content value="datasets">
          <TrainingDatasets datasets={datasets} onChanged={() => void refresh()} />
        </Tabs.Content>

        <Tabs.Content value="wakeword">
          <WakewordTab onCount={setWakewordCount} />
        </Tabs.Content>
      </Tabs.Root>

      <TrainingJobDialog
        open={dialog}
        onOpenChange={setDialog}
        options={options}
        datasets={datasets}
        onCreated={(job) => {
          setSelected(job.id)
          void refresh()
        }}
      />
    </div>
  )
}
