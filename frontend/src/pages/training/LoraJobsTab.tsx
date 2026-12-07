import { useMemo, useState } from "react"
import { Cloud, Cpu, GitCompare, GraduationCap, Plus } from "lucide-react"
import { EmptyState } from "@/components/common/EmptyState"
import type { TrainingDataset, TrainingJob } from "@/types"
import { ComparePanel } from "./common/ComparePanel"
import { overlaySeries } from "./common/CurveChart"
import { EMPTY_FILTER, JobFilters, JobRow, filterJobs, type JobFilterState } from "./common/JobList"
import { MAX_COMPARE, toggleCompare } from "./common/urlState"
import { loraCompareRows } from "./loraLogic"
import { TrainingJobDetail } from "./TrainingJobDetail"
import { elapsed, jobProgressPct } from "./trainingFormat"

/** Pestaña «Entrenamientos» (LoRA): filtros, lista, detalle o comparación. */
export function LoraJobsTab({
  jobs,
  datasets,
  selected,
  compare,
  onSelect,
  onCompare,
  onNew,
  onDuplicate,
  onChanged,
}: {
  jobs: TrainingJob[]
  datasets: TrainingDataset[]
  selected: string | null
  compare: string[]
  onSelect: (id: string) => void
  onCompare: (ids: string[]) => void
  onNew: () => void
  onDuplicate: (job: TrainingJob) => void
  onChanged: () => void
}) {
  const [filter, setFilter] = useState<JobFilterState>(EMPTY_FILTER)
  const [compareMode, setCompareMode] = useState(compare.length > 0)
  const canCreate = datasets.some((d) => d.status === "ready")

  const kinds = useMemo(
    () => [...new Set(jobs.map((j) => j.servedModelId ?? j.baseModel))].sort().map((k) => ({ value: k, label: k })),
    [jobs],
  )
  const visible = filterJobs(jobs, filter, (j) => ({
    status: j.status,
    kind: j.servedModelId ?? j.baseModel,
    text: `${j.name} ${j.baseModel} ${j.servedModelId ?? ""} ${j.profileId ?? ""}`,
  }))
  const current = jobs.find((j) => j.id === selected) ?? visible[0]
  const compared = compare.map((id) => jobs.find((j) => j.id === id)).filter((j): j is TrainingJob => !!j)

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-end gap-2">
        {jobs.length > 1 && (
          <button
            type="button"
            aria-pressed={compareMode}
            onClick={() => {
              if (compareMode) onCompare([])
              setCompareMode(!compareMode)
            }}
            className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-sm ${compareMode ? "border-primary bg-primary/10" : "border-border hover:bg-muted"}`}
          >
            <GitCompare size={14} /> Comparar
          </button>
        )}
        <button
          type="button"
          onClick={onNew}
          disabled={!canCreate}
          title={canCreate ? undefined : "Construye antes un dataset"}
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
            <JobFilters value={filter} onChange={setFilter} kinds={kinds} kindLabel="Todos los modelos" placeholder="Buscar por nombre, modelo o perfil" />
            {compareMode && (
              <p className="text-xs text-muted-foreground">Marca hasta {MAX_COMPARE} entrenamientos para compararlos.</p>
            )}
            {visible.length === 0 && <p className="py-4 text-center text-sm text-muted-foreground">Ningún entrenamiento coincide con el filtro.</p>}
            {visible.map((job) => (
              <JobRow
                key={job.id}
                row={{
                  id: job.id,
                  title: job.name,
                  status: job.status,
                  icon: job.target === "local" ? <Cpu size={12} /> : <Cloud size={12} />,
                  subtitle: `${job.target === "local" ? `GPU ${job.targetSpec.gpu}` : (job.targetSpec.gpu_type_id ?? "pod")} · ${job.servedModelId ?? job.baseModel}`,
                  meta: elapsed(job.startedAt, job.finishedAt),
                  progress: jobProgressPct(job),
                }}
                selected={!compareMode && job.id === current?.id}
                onSelect={() => (compareMode ? onCompare(toggleCompare(compare, job.id)) : onSelect(job.id))}
                compareMode={compareMode}
                compared={compare.includes(job.id)}
                compareDisabled={compare.length >= MAX_COMPARE}
                onToggleCompare={() => onCompare(toggleCompare(compare, job.id))}
              />
            ))}
          </div>
          {compareMode ? (
            <ComparePanel
              names={compared.map((j) => j.name)}
              series={overlaySeries(compared.map((j) => ({ name: j.name, curve: j.curve as Record<string, unknown> | null })), ["loss", "eval_loss"])}
              rows={loraCompareRows(compared, datasets)}
              note="Línea continua: loss de entrenamiento; discontinua: loss de evaluación."
              onClose={() => {
                onCompare([])
                setCompareMode(false)
              }}
            />
          ) : (
            current && <TrainingJobDetail job={current} datasets={datasets} onChanged={onChanged} onDuplicate={onDuplicate} />
          )}
        </div>
      )}
    </div>
  )
}
