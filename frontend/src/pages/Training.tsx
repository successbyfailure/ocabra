import { useCallback, useEffect, useMemo, useState } from "react"
import * as Tabs from "@radix-ui/react-tabs"
import { AudioLines, Brain, GraduationCap, RefreshCw } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import type { TrainingDataset, TrainingJob, TrainingOptions } from "@/types"
import type { WakewordJob } from "@/types/wakeword"
import { isActive } from "./training/common/StatusBadge"
import { useTrainingUrlState, type TrainingTab } from "./training/common/urlState"
import { LoraJobsTab } from "./training/LoraJobsTab"
import { TrainingDatasets } from "./training/TrainingDatasets"
import { TrainingJobDialog } from "./training/TrainingJobDialog"
import { StorageCard } from "./training/StorageCard"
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

  const tabs: { value: TrainingTab; label: string; sub: string; count: number | null; icon: typeof Brain }[] = [
    { value: "jobs", label: "LoRA", sub: "Unsloth · ajustar un modelo de lenguaje", count: jobs.length, icon: Brain },
    {
      value: "wakeword",
      label: "Palabras de activación",
      sub: "microWakeWord · para ESPHome",
      count: wakeword.loaded && !wakeword.zeroData ? wakeword.jobs.length : null,
      icon: AudioLines,
    },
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

      <StorageCard />

      {/* Los datasets son solo de los LoRA: van como subpestaña de «LoRA · Unsloth»
          (?tab=datasets sigue funcionando y abre esa subpestaña). */}
      <Tabs.Root value={url.tab === "datasets" ? "jobs" : url.tab} onValueChange={(v) => setUrl({ tab: v as TrainingTab })}>
        <Tabs.List className="mb-4 flex flex-wrap gap-1 border-b border-border">
          {tabs.map(({ value, label, sub, count, icon: Icon }) => (
            <Tabs.Trigger
              key={value}
              value={value}
              className="group -mb-px flex items-center gap-2.5 border-b-2 border-transparent px-4 py-2.5 text-left text-muted-foreground hover:text-foreground data-[state=active]:border-primary data-[state=active]:text-foreground"
            >
              <Icon size={20} className="shrink-0 group-data-[state=active]:text-primary" />
              <span>
                <span className="flex items-center gap-1.5 text-base font-semibold">
                  {label}
                  {count != null && <span className="rounded-full bg-muted px-1.5 text-xs font-medium text-muted-foreground">{count}</span>}
                </span>
                <span className="block text-xs font-normal text-muted-foreground">{sub}</span>
              </span>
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
            section={url.section}
            onSection={(section) => setUrl({ section })}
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
