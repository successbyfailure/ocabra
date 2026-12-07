import { useCallback, useEffect, useMemo, useState } from "react"
import * as Tabs from "@radix-ui/react-tabs"
import { GraduationCap, RefreshCw } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import type { TrainingDataset, TrainingJob, TrainingOptions } from "@/types"
import type { WakewordJob } from "@/types/wakeword"
import { isActive } from "./training/common/StatusBadge"
import { useTrainingUrlState, type TrainingTab } from "./training/common/urlState"
import { LoraJobsTab } from "./training/LoraJobsTab"
import { TrainingDatasets } from "./training/TrainingDatasets"
import { TrainingJobDialog } from "./training/TrainingJobDialog"
import { WakewordTab, isZeroDataError } from "./training/wakeword/WakewordTab"

export function Training() {
  const [url, setUrl] = useTrainingUrlState()
  const [options, setOptions] = useState<TrainingOptions | null>(null)
  const [datasets, setDatasets] = useState<TrainingDataset[]>([])
  const [jobs, setJobs] = useState<TrainingJob[]>([])
  const [wakeword, setWakeword] = useState<{ jobs: WakewordJob[]; zeroData: boolean; loaded: boolean }>({ jobs: [], zeroData: false, loaded: false })
  const [dialog, setDialog] = useState<{ initial: TrainingJob | null } | null>(null)
  const [refreshing, setRefreshing] = useState(false)

  const refreshLora = useCallback(async () => {
    try {
      const [d, j] = await Promise.all([api.training.datasets.list(), api.training.jobs.list()])
      setDatasets(d)
      setJobs(j)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudieron leer los entrenamientos")
    }
  }, [])

  // Una sola lectura de la lista de palabras de activación: la pestaña la recibe de aquí.
  const refreshWakeword = useCallback(async () => {
    try {
      const list = await api.training.wakeword.jobs.list()
      setWakeword({ jobs: list, zeroData: false, loaded: true })
    } catch (e) {
      if (isZeroDataError(e)) {
        setWakeword({ jobs: [], zeroData: true, loaded: true })
        return
      }
      setWakeword((w) => ({ ...w, loaded: true }))
      toast.error(e instanceof Error ? e.message : "No se pudieron leer las palabras de activación")
    }
  }, [])

  const loadOptions = useCallback(() => {
    api.training.options().then(setOptions).catch(() => setOptions(null))
  }, [])

  useEffect(() => {
    void refreshLora()
    void refreshWakeword()
    loadOptions()
  }, [refreshLora, refreshWakeword, loadOptions])

  /** «Actualizar»: la pestaña activa (y las GPUs, que cambian con el uso). */
  const refreshActive = async () => {
    setRefreshing(true)
    loadOptions()
    try {
      await (url.tab === "wakeword" ? refreshWakeword() : refreshLora())
    } finally {
      setRefreshing(false)
    }
  }

  const loraBusy = useMemo(() => jobs.some((j) => isActive(j.status)) || datasets.some((d) => d.status === "building"), [jobs, datasets])
  const wakewordBusy = wakeword.jobs.some((j) => isActive(j.status))
  useEffect(() => {
    if (!loraBusy) return
    const timer = window.setInterval(() => void refreshLora(), 5000)
    return () => window.clearInterval(timer)
  }, [loraBusy, refreshLora])
  useEffect(() => {
    if (!wakewordBusy) return
    const timer = window.setInterval(() => void refreshWakeword(), 5000)
    return () => window.clearInterval(timer)
  }, [wakewordBusy, refreshWakeword])

  const tabs: [TrainingTab, string][] = [
    ["jobs", `LoRA · Unsloth (${jobs.length})`],
    ["wakeword", `Palabras de activación · microWakeWord${wakeword.loaded && !wakeword.zeroData ? ` (${wakeword.jobs.length})` : ""}`],
  ]

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-semibold"><GraduationCap size={22} /> Entrenamiento</h1>
          <p className="text-sm text-muted-foreground">
            <strong className="font-medium text-foreground">LoRA · Unsloth</strong>: ajusta un modelo de lenguaje (en
            una GPU de este nodo o en un pod de RunPod) con un dataset; el resultado se sirve como perfil y se mide en
            Benchmarks. <strong className="font-medium text-foreground">Palabras de activación · microWakeWord</strong>:
            entrena la palabra que despierta a un dispositivo ESPHome, con voces sintéticas y tus grabaciones.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void refreshActive()}
          disabled={refreshing}
          className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted disabled:opacity-50"
        >
          <RefreshCw size={12} className={refreshing ? "animate-spin" : undefined} /> Actualizar
        </button>
      </div>

      {/* Los datasets son solo de los LoRA: van como subpestaña de «LoRA · Unsloth»
          (?tab=datasets sigue funcionando y abre esa subpestaña). */}
      <Tabs.Root value={url.tab === "datasets" ? "jobs" : url.tab} onValueChange={(v) => setUrl({ tab: v as TrainingTab })}>
        <Tabs.List className="mb-3 flex gap-1 border-b border-border">
          {tabs.map(([value, text]) => (
            <Tabs.Trigger key={value} value={value} className="border-b-2 border-transparent px-3 py-1.5 text-sm text-muted-foreground data-[state=active]:border-primary data-[state=active]:text-foreground">
              {text}
            </Tabs.Trigger>
          ))}
        </Tabs.List>

        <Tabs.Content value="jobs" className="space-y-3">
          <div role="tablist" aria-label="LoRA" className="inline-flex rounded-md border border-border p-0.5 text-xs">
            {([["jobs", `Entrenamientos (${jobs.length})`], ["datasets", `Datasets (${datasets.length})`]] as const).map(([value, text]) => (
              <button
                key={value}
                type="button"
                role="tab"
                aria-selected={(url.tab === "datasets") === (value === "datasets")}
                onClick={() => setUrl({ tab: value })}
                className={`rounded px-3 py-1 ${(url.tab === "datasets") === (value === "datasets") ? "bg-muted text-foreground" : "text-muted-foreground hover:text-foreground"}`}
              >
                {text}
              </button>
            ))}
          </div>
          {url.tab === "datasets" ? (
            <div className="space-y-3">
              <p className="text-xs text-muted-foreground">
                Mezclas de ejemplos con las que se entrenan los LoRA, construidas a partir de recetas. Las palabras de
                activación no las usan: sus grabaciones se gestionan en su propia pestaña.
              </p>
              <TrainingDatasets datasets={datasets} onChanged={() => void refreshLora()} />
            </div>
          ) : (
            <>
              <LoraJobsTab
                jobs={jobs}
                datasets={datasets}
                selected={url.job}
                compare={url.compare}
                onSelect={(job) => setUrl({ job })}
                onCompare={(compare) => setUrl({ compare }, true)}
                onNew={() => setDialog({ initial: null })}
                onDuplicate={(job) => setDialog({ initial: job })}
                onChanged={() => void refreshLora()}
              />
            </>
          )}
        </Tabs.Content>

        <Tabs.Content value="wakeword">
          <WakewordTab
            jobs={wakeword.jobs}
            zeroData={wakeword.zeroData}
            onRefresh={refreshWakeword}
            selected={url.job}
            compare={url.compare}
            wizard={url.wizard}
            onSelect={(job) => setUrl({ job })}
            onCompare={(compare) => setUrl({ compare }, true)}
            onWizard={(wizard, job) => setUrl(job === undefined ? { wizard } : { wizard, job })}
          />
        </Tabs.Content>
      </Tabs.Root>

      <TrainingJobDialog
        open={dialog !== null}
        onOpenChange={(open) => !open && setDialog(null)}
        options={options}
        datasets={datasets}
        initial={dialog?.initial ?? null}
        history={jobs}
        onCreated={(job) => {
          setUrl({ job: job.id, compare: [] })
          void refreshLora()
        }}
      />
    </div>
  )
}
