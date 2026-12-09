import { useEffect, useMemo, useState } from "react"
import { api } from "@/api/client"
import { AudioLines, Cpu, GitCompare, Mic, Plus } from "lucide-react"
import { EmptyState } from "@/components/common/EmptyState"
import type { WakewordJob } from "@/types/wakeword"
import { ComparePanel } from "../common/ComparePanel"
import { overlaySeries } from "../common/CurveChart"
import { EMPTY_FILTER, JobFilters, JobRow, filterJobs, type JobFilterState } from "../common/JobList"
import { isActive } from "../common/StatusBadge"
import { MAX_COMPARE, toggleCompare, type WakewordSection } from "../common/urlState"
import { DevicesTab } from "./devices/DevicesTab"
import { RecordingsTab } from "./RecordingsTab"
import { WakewordJobDetail } from "./WakewordJobDetail"
import { WIZARD_DRAFT_KEY, WakewordWizard, readWizardDraft } from "./WakewordWizard"
import { ConfirmAction } from "../common/ConfirmAction"
import { clearDraft } from "../common/draft"
import { WIZARD_STEPS } from "./wakewordLogic"
import { languageLabel } from "./wakewordFormat"
import { PHASES, STAGES, phaseOfStage, stageIndex, stageProgressPct, wakewordCompareRows } from "./wakewordLogic"

/** El api responde 403 ``zero_data_mode`` en nodos que no guardan nada. */
export function isZeroDataError(e: unknown): boolean {
  const status = (e as { status?: number } | null)?.status
  return status === 403 && e instanceof Error && /zero-data/i.test(e.message)
}

/** Progreso global aproximado: etapas hechas + parte de la actual. */
export function overallProgress(job: WakewordJob): number | null {
  if (job.status === "completed") return 100
  const stage = stageIndex(job.phase)
  if (stage < 0) return null
  return Math.round(((stage + (stageProgressPct(job.progress) ?? 0) / 100) / STAGES.length) * 100)
}

/** Pestaña «Palabras de activación»: lista, detalle, comparación y asistente. */
export function WakewordTab({
  jobs,
  zeroData,
  onRefresh,
  selected,
  compare,
  wizard,
  onSelect,
  onCompare,
  onWizard,
  section = "words",
  onSection = () => undefined,
}: {
  jobs: WakewordJob[]
  zeroData: boolean
  onRefresh: () => Promise<void> | void
  selected: string | null
  compare: string[]
  /** «new», el id del trabajo que se mejora, o null (cerrado). */
  wizard: string | null
  onSelect: (id: string) => void
  onCompare: (ids: string[]) => void
  onWizard: (wizard: string | null, job?: string) => void
  /** Apartado: las palabras, las placas o las grabaciones. */
  section?: WakewordSection
  onSection?: (section: WakewordSection) => void
}) {
  const [filter, setFilter] = useState<JobFilterState>(EMPTY_FILTER)
  const [compareMode, setCompareMode] = useState(compare.length > 0)
  const [draft, setDraft] = useState(() => readWizardDraft())
  // Al volver del asistente puede haber (o no) un borrador nuevo.
  useEffect(() => {
    if (!wizard) setDraft(readWizardDraft())
  }, [wizard])

  const kinds = useMemo(
    () => [...new Set(jobs.map((j) => j.language))].sort().map((code) => ({ value: code, label: languageLabel(code) })),
    [jobs],
  )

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
    const base = wizard === "new" ? null : (jobs.find((j) => j.id === wizard) ?? null)
    if (wizard !== "new" && !base) {
      return <p className="py-6 text-center text-sm text-muted-foreground">Cargando el trabajo de partida…</p>
    }
    return (
      <WakewordWizard
        key={wizard}
        baseJob={base}
        onClose={() => onWizard(null)}
        onCreated={(job) => {
          onWizard(null, job.id)
          void onRefresh()
        }}
      />
    )
  }

  const visible = filterJobs(jobs, filter, (j) => ({
    status: j.status,
    kind: j.language,
    text: `${j.wakeWord} ${j.name ?? ""} ${(j.config.phrases ?? []).join(" ")}`,
  }))
  const current = jobs.find((j) => j.id === selected) ?? visible[0]
  const compared = compare.map((id) => jobs.find((j) => j.id === id)).filter((j): j is WakewordJob => !!j)
  const label = (j: WakewordJob) => `«${j.wakeWord}»${j.name ? ` ${j.name}` : ""}`

  const nav = <SectionNav section={section} onSection={onSection} devicesHint={jobs.some((j) => j.status === "completed")} />
  if (section === "devices") {
    return (
      <div className="space-y-4">
        {nav}
        <DevicesTab jobs={jobs} />
      </div>
    )
  }
  if (section === "recordings") {
    return (
      <div className="space-y-4">
        {nav}
        <RecordingsTab />
      </div>
    )
  }

  return (
    <div className="space-y-4">
      {nav}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-border bg-card px-4 py-3">
        <div className="flex min-w-0 flex-1 items-start gap-3">
          <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-primary/15 text-primary"><AudioLines size={18} /></span>
          <div>
            <h2 className="text-base font-semibold leading-tight">Tus palabras de activación</h2>
            <p className="mt-0.5 text-sm text-muted-foreground">
              Modelos microWakeWord para ESPHome: voces sintéticas, locutores clonados y tus grabaciones; el resultado se descarga o se enlaza
              desde el YAML del dispositivo.
            </p>
          </div>
        </div>
        <div className="flex gap-2">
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
            onClick={() => onWizard("new")}
            className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground"
          >
            <Plus size={14} /> Nueva palabra
          </button>
        </div>
      </div>
      {draft && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-primary/40 bg-primary/5 px-3 py-2 text-sm" data-testid="ww-draft">
          <span>
            Tienes un borrador sin lanzar{draft.state.wakeWord ? ` de «${draft.state.wakeWord}»` : ""}
            {draft.base !== "new" ? " (mejora de otro trabajo)" : ""} en el paso «{WIZARD_STEPS[draft.step] ?? ""}».
          </span>
          <span className="flex gap-2">
            <button type="button" onClick={() => onWizard(draft.base)} className="rounded-md bg-primary px-2 py-1 text-xs text-primary-foreground">
              Continuar
            </button>
            <ConfirmAction
              title="Descartar el borrador"
              description="Se pierde la configuración del asistente que no llegaste a lanzar. Tus grabaciones subidas no se borran."
              confirmLabel="Descartar"
              onConfirm={() => {
                clearDraft(WIZARD_DRAFT_KEY)
                setDraft(null)
              }}
            >
              Descartar
            </ConfirmAction>
          </span>
        </div>
      )}
      {jobs.length === 0 ? (
        <EmptyState
          icon={<AudioLines size={18} />}
          title="Sin palabras de activación"
          description="Crea la primera con el asistente: palabra, voces, tus grabaciones y entrenamiento."
        />
      ) : (
        <div className="grid gap-3 lg:grid-cols-[minmax(260px,1fr)_2fr]">
          <div className="space-y-2">
            <JobFilters value={filter} onChange={setFilter} kinds={kinds} kindLabel="Todos los idiomas" placeholder="Buscar por palabra o nombre" />
            {compareMode && <p className="text-xs text-muted-foreground">Marca hasta {MAX_COMPARE} trabajos para compararlos.</p>}
            {visible.length === 0 && <p className="py-4 text-center text-sm text-muted-foreground">Ningún trabajo coincide con el filtro.</p>}
            {visible.map((job) => {
              const stage = stageIndex(job.phase)
              return (
                <JobRow
                  key={job.id}
                  row={{
                    id: job.id,
                    title: `«${job.wakeWord}»`,
                    status: job.status,
                    waiting: isActive(job.status) && !!job.progress?.waiting,
                    subtitle: `${languageLabel(job.language)}${shownName(job) ? ` · ${shownName(job)}` : ""}${isActive(job.status) && stage >= 0 ? ` · ${PHASES[phaseOfStage(STAGES[stage].id)]?.label ?? STAGES[stage].label}` : ""}`,
                    meta: job.createdAt ? new Date(job.createdAt).toLocaleDateString() : "",
                    progress: overallProgress(job),
                  }}
                  selected={!compareMode && job.id === current?.id}
                  onSelect={() => {
                    if (compareMode) return onCompare(toggleCompare(compare, job.id))
                    onSelect(job.id)
                    revealDetail()
                  }}
                  compareMode={compareMode}
                  compared={compare.includes(job.id)}
                  compareDisabled={compare.length >= MAX_COMPARE}
                  onToggleCompare={() => onCompare(toggleCompare(compare, job.id))}
                />
              )
            })}
          </div>
          {compareMode ? (
            <WakewordCompare
              jobs={compared}
              label={label}
              onClose={() => {
                onCompare([])
                setCompareMode(false)
              }}
            />
          ) : (
            current && (
              <div id="ww-detail" className="scroll-mt-4 space-y-1">
                {/* En el móvil la ficha va debajo de la lista y parecía otro trabajo con el mismo nombre */}
                <p className="border-t border-border pt-3 text-xs uppercase tracking-wide text-muted-foreground lg:hidden">Detalle del trabajo seleccionado</p>
              <WakewordJobDetail
                job={current}
                onChanged={() => void onRefresh()}
                onImprove={(job) => onWizard(job.id)}
                onOpenJob={(id) => {
                  onSelect(id)
                  void onRefresh()
                }}
              />
              </div>
            )
          )}
        </div>
      )}
    </div>
  )
}

/** Comparación: pide el detalle de cada trabajo (la lista no siempre trae el informe completo). */
function WakewordCompare({ jobs, label, onClose }: { jobs: WakewordJob[]; label: (j: WakewordJob) => string; onClose: () => void }) {
  const [details, setDetails] = useState<Record<string, WakewordJob>>({})
  const ids = jobs.map((j) => j.id).join(",")
  useEffect(() => {
    let alive = true
    for (const id of ids.split(",").filter(Boolean)) {
      api.training.wakeword.jobs
        .get(id)
        .then((d) => alive && setDetails((prev) => ({ ...prev, [id]: d })))
        .catch(() => undefined)
    }
    return () => {
      alive = false
    }
  }, [ids])
  const full = jobs.map((j) => {
    const d = details[j.id]
    return d ? { ...j, report: d.report ?? j.report, curve: d.curve ?? j.curve, config: { ...j.config, ...d.config } } : j
  })
  return (
    <ComparePanel
      names={full.map(label)}
      series={overlaySeries(full.map((j) => ({ name: label(j), curve: j.curve })), ["recall", "ambient_faph"])}
      rows={wakewordCompareRows(full)}
      note="Línea continua: acierto durante el entrenamiento; discontinua: falsas activaciones por hora. El acierto por fuente es en clips limpios no vistos."
      onClose={onClose}
    />
  )
}

/** El nombre del trabajo, salvo que solo repita la palabra («Oye Pepe · Oye Pepe»). */
export function shownName(job: Pick<WakewordJob, "name" | "wakeWord">): string {
  const name = (job.name ?? "").trim()
  return name && name.toLocaleLowerCase("es") !== job.wakeWord.trim().toLocaleLowerCase("es") ? name : ""
}

/** En pantallas estrechas la ficha queda debajo de la lista: la acerca al elegir. */
function revealDetail(): void {
  if (typeof window === "undefined" || !window.matchMedia?.("(max-width: 1023px)").matches) return
  window.setTimeout(() => document.getElementById("ww-detail")?.scrollIntoView({ behavior: "smooth", block: "start" }), 50)
}

const SECTIONS: { id: WakewordSection; label: string; hint: string; icon: typeof AudioLines }[] = [
  { id: "words", label: "Palabras", hint: "Entrenar, ver resultados y descargar", icon: AudioLines },
  { id: "devices", label: "Placas", hint: "Grabar y probar con una placa ESP", icon: Cpu },
  { id: "recordings", label: "Grabaciones", hint: "Vuestras tomas y el ruido de casa", icon: Mic },
]

/** Los tres apartados de «Palabras de activación», grandes y con icono. */
function SectionNav({ section, onSection, devicesHint }: { section: WakewordSection; onSection: (s: WakewordSection) => void; devicesHint: boolean }) {
  return (
    <nav className="grid gap-2 sm:grid-cols-3" aria-label="Apartados de palabras de activación">
      {SECTIONS.map(({ id, label, hint, icon: Icon }) => {
        const active = id === section
        return (
          <button
            key={id}
            type="button"
            onClick={() => onSection(id)}
            aria-current={active ? "page" : undefined}
            className={`flex items-center gap-3 rounded-xl border px-4 py-3 text-left transition-colors ${active ? "border-primary bg-primary/10" : "border-border bg-card hover:bg-muted/50"}`}
          >
            <span className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${active ? "bg-primary text-primary-foreground" : "bg-muted text-muted-foreground"}`}>
              <Icon size={18} />
            </span>
            <span className="min-w-0">
              <span className="block font-semibold">{label}</span>
              <span className="block truncate text-xs text-muted-foreground">{id === "devices" && devicesHint ? "Grabar, y probar tus palabras en directo" : hint}</span>
            </span>
          </button>
        )
      })}
    </nav>
  )
}
