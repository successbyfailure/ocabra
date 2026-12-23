import { useCallback, useEffect, useRef, useState } from "react"
import { Link } from "react-router"
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronRight, Circle, Loader2, Sparkles, XCircle } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { SectionCard } from "@/components/common/SectionCard"
import { backendLabel } from "@/components/models/BackendIcons"
import { ModelAccessNotice } from "@/components/models/ModelAccessNotice"
import type {
  BackendType,
  Recommendation,
  RecommendationBackendNeed,
  RecommendationExpected,
  RecommendationHardware,
  RecommendationInstallRun,
  RecommendationInstallStep,
  RecommendationRange,
  RecommendationsResponse,
} from "@/types"

const POLL_MS = 2_000

const fmtNumber = (value: number) => value.toLocaleString("es-ES", { maximumFractionDigits: 1 })

export function fmtRange(range: RecommendationRange): string {
  return range.min === range.max ? fmtNumber(range.min) : `${fmtNumber(range.min)}–${fmtNumber(range.max)}`
}

const gb = (mb: number) => `${fmtNumber(mb / 1024)} GB`

/** «35,5 t/s escribiendo · 429–520 leyendo — medido en Radeon RX 6650 XT 8 GB (…)», or «Sin medir». */
export function expectedText(expected: RecommendationExpected | null, note?: string | null): string {
  if (!expected) return note ? "Sin medir en una tarjeta como la tuya" : "Sin medir"
  const read = expected.promptTps ? ` · ${fmtRange(expected.promptTps)} leyendo` : ""
  return `${fmtRange(expected.generationTps)} t/s escribiendo${read}`
}

function backendText(need: RecommendationBackendNeed): string {
  const flavor = need.flavor && need.flavor !== "auto" ? ` ${need.flavor}` : ""
  return `${backendLabel(need.type as BackendType)}${flavor}`
}

function hardwareText(hw: RecommendationHardware): string {
  const gpus = hw.gpus.length
    ? hw.gpus.map((g) => `${g.name.replace(/^(NVIDIA|AMD) (GeForce )?/, "")} ${gb(g.totalMb)}`).join(" + ")
    : "sin GPU"
  const parts = [gpus, `${gb(hw.ramTotalMb)} de RAM`]
  if (hw.cpuCores) parts.push(`${hw.cpuCores} núcleos`)
  if (hw.diskFreeMb != null) parts.push(`${gb(hw.diskFreeMb)} libres en disco`)
  return parts.join(" · ")
}

function StepIcon({ step }: { step: RecommendationInstallStep }) {
  if (step.status === "running") return <Loader2 size={14} className="animate-spin text-primary" />
  if (step.status === "done" || step.status === "skipped")
    return <CheckCircle2 size={14} className="text-emerald-400" />
  if (step.status === "failed") return <XCircle size={14} className="text-red-400" />
  return <Circle size={14} className="text-muted-foreground" />
}

function InstallProgress({ run }: { run: RecommendationInstallRun }) {
  return (
    <div className="space-y-1.5 rounded-md border border-border bg-background/60 p-2" data-testid="recommendation-run">
      {run.steps.map((step) => {
        const isDownload = step.key === "download"
        const pct = isDownload && run.download ? run.download.progressPct : step.progress
        return (
          <div key={step.key} className="text-xs">
            <div className="flex items-center gap-1.5">
              <StepIcon step={step} />
              <span className={step.status === "pending" ? "text-muted-foreground" : "text-foreground"}>
                {step.label}
              </span>
              {step.detail && step.status !== "failed" && (
                <span className="text-muted-foreground">· {step.detail}</span>
              )}
            </div>
            {step.status === "running" && pct != null && (
              <div className="ml-5 mt-1">
                <div className="h-1.5 w-full overflow-hidden rounded bg-muted">
                  <div className="h-full bg-primary transition-all" style={{ width: `${Math.min(100, Math.max(0, pct))}%` }} />
                </div>
                <div className="mt-0.5 text-[11px] text-muted-foreground">
                  {Math.round(pct)}%
                  {isDownload && run.download?.speedMbS ? ` · ${run.download.speedMbS.toFixed(1)} MB/s` : ""}
                </div>
              </div>
            )}
            {step.error && <p className="ml-5 mt-0.5 text-red-300">{step.error}</p>}
          </div>
        )
      })}
      {run.warnings.map((warning) => (
        <p key={warning} className="text-xs text-amber-300">
          {warning}
        </p>
      ))}
    </div>
  )
}

function RecommendationCard({
  rec,
  run,
  onInstall,
  starting,
}: {
  rec: Recommendation
  run: RecommendationInstallRun | undefined
  onInstall: (rec: Recommendation) => void
  starting: boolean
}) {
  const running = run?.status === "running" || starting
  const failed = run?.status === "failed"
  const done = run?.status === "done" || (!run && rec.registered)
  const needs = [...rec.alsoNeeds, rec.backend]
  const missing = needs.filter((n) => !n.installed)
  return (
    <div className="flex flex-col gap-2 rounded-lg border border-border bg-background/40 p-3" data-testid="recommendation-card">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <h3 className="text-sm font-semibold leading-tight">{rec.title}</h3>
          <p className="mt-0.5 text-xs text-muted-foreground">
            {backendText(rec.backend)} · {gb(rec.sizeMb)} ·{" "}
            {rec.source === "ollama" ? "biblioteca de Ollama " : ""}
            <span className="font-mono">{rec.repo}</span>
          </p>
        </div>
        <span className="shrink-0 rounded-full bg-muted px-2 py-0.5 text-[11px] text-muted-foreground">
          {missing.length === 0 ? "backend instalado" : `instala ${missing.map(backendText).join(" + ")}`}
        </span>
      </div>
      <div className="text-sm">
        <span className={rec.expected ? "font-medium text-emerald-300" : "text-muted-foreground"}>
          {expectedText(rec.expected, rec.expectedNote)}
        </span>
        {rec.expected && (
          <span className="text-xs text-muted-foreground">
            {" "}
            — medido en {rec.expected.machineGpu} ({rec.expected.machine})
            {rec.expected.placement === "gpu+ram" ? ", con parte en la RAM" : ", entero en la GPU"}
            {rec.expected.otherHardware && <span className="text-amber-300"> · otra tarjeta que la tuya</span>}
          </span>
        )}
      </div>
      {rec.expected?.notes && (
        <p className="text-[11px] leading-snug text-muted-foreground" data-testid="recommendation-notes">
          {rec.expected.notes}
        </p>
      )}
      {!rec.expected && rec.expectedNote && (
        <p className="text-[11px] leading-snug text-amber-300/90">{rec.expectedNote}</p>
      )}
      <p className="text-xs text-muted-foreground">{rec.summary}</p>
      <p className="text-xs text-foreground/80">{rec.reason}</p>
      {rec.warnings.map((warning) => (
        <p key={warning} className="flex gap-1 text-xs text-amber-300">
          <AlertTriangle size={12} className="mt-0.5 shrink-0" />
          {warning}
        </p>
      ))}
      {run && <InstallProgress run={run} />}
      {run?.status === "done" && (
        <div className="space-y-2">
          <p className="text-xs text-emerald-300">
            Listo para cargar: <Link to="/models" className="underline">{rec.modelKey}</Link> está en Modelos.
          </p>
          <ModelAccessNotice modelKey={rec.modelKey} />
        </div>
      )}
      <div className="mt-auto flex justify-end">
        <button
          type="button"
          disabled={running || (done && !failed)}
          onClick={() => onInstall(rec)}
          className="rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:bg-primary/90 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {running ? "Instalando…" : failed ? "Reintentar" : done ? "Instalado" : "Instalar con un clic"}
        </button>
      </div>
    </div>
  )
}

/**
 * «Recomendado para este servidor» en Get models: parejas modelo + backend que
 * caben en este hardware, con la cifra medida (y en qué máquina) o «sin
 * medir». El clic instala el backend si falta, descarga y da de alta con la
 * configuración automática; un fallo se reintenta sin repetir lo ya hecho.
 */
export function RecommendationsSection() {
  const [data, setData] = useState<RecommendationsResponse | null>(null)
  const [unavailable, setUnavailable] = useState(false)
  const [runs, setRuns] = useState<Record<string, RecommendationInstallRun>>({})
  const [starting, setStarting] = useState<string | null>(null)
  const [showExcluded, setShowExcluded] = useState(false)
  const finished = useRef<Set<string>>(new Set())

  const load = useCallback(async () => {
    try {
      setData(await api.recommendations.list())
    } catch {
      setUnavailable(true) // older server or no permission: the section stays hidden
    }
  }, [])

  const refreshRuns = useCallback(async () => {
    try {
      const list = await api.recommendations.installs()
      setRuns(Object.fromEntries(list.map((r) => [r.recommendationId, r])))
      // A run that just ended changes what is installed and registered.
      const endKey = (r: RecommendationInstallRun) => `${r.recommendationId}:${r.startedAt}:${r.status}`
      const ended = list.filter((r) => r.status !== "running" && !finished.current.has(endKey(r)))
      if (ended.length > 0) {
        ended.forEach((r) => finished.current.add(endKey(r)))
        if (ended.some((r) => r.status === "done")) void load()
      }
    } catch {
      // keep the last known state
    }
  }, [load])

  useEffect(() => {
    void load()
    void refreshRuns()
  }, [load, refreshRuns])

  const anyRunning = Object.values(runs).some((r) => r.status === "running")
  useEffect(() => {
    if (!anyRunning) return
    const timer = window.setInterval(() => void refreshRuns(), POLL_MS)
    return () => window.clearInterval(timer)
  }, [anyRunning, refreshRuns])

  const install = async (rec: Recommendation) => {
    setStarting(rec.id)
    try {
      const run = await api.recommendations.install(rec.id)
      setRuns((prev) => ({ ...prev, [rec.id]: run }))
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo empezar la instalación")
    } finally {
      setStarting(null)
    }
  }

  if (unavailable || !data) return null
  return (
    <SectionCard
      icon={Sparkles}
      tone="emerald"
      title="Recomendado para este servidor"
      description={
        <>
          {hardwareText(data.hardware)}. Cifras medidas en las máquinas que se indican (tabla revisada el{" "}
          {new Date(data.reviewed).toLocaleDateString("es-ES")}).
        </>
      }
      testId="recommendations-section"
    >
      {data.recommendations.length === 0 ? (
        <p className="text-sm text-muted-foreground">Ninguna pareja de la tabla cabe en este servidor.</p>
      ) : (
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          {data.recommendations.map((rec) => (
            <RecommendationCard
              key={rec.id}
              rec={rec}
              run={runs[rec.id]}
              onInstall={(r) => void install(r)}
              starting={starting === rec.id}
            />
          ))}
        </div>
      )}
      {data.excluded.length > 0 && (
        <div>
          <button
            type="button"
            onClick={() => setShowExcluded((v) => !v)}
            className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground"
            aria-expanded={showExcluded}
          >
            {showExcluded ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
            No caben aquí ({data.excluded.length})
          </button>
          {showExcluded && (
            <ul className="mt-1 space-y-1 text-xs text-muted-foreground" data-testid="recommendations-excluded">
              {data.excluded.map((rec) => (
                <li key={rec.id}>
                  <span className="text-foreground">{rec.title}</span> · {backendText(rec.backend)}: {rec.reason}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </SectionCard>
  )
}
