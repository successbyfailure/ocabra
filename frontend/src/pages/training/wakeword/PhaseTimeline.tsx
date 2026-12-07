import { useEffect, useRef, useState } from "react"
import { AlertTriangle, Ban, CheckCircle2, ChevronDown, ChevronRight, Circle, Clock, Loader2 } from "lucide-react"
import { api } from "@/api/client"
import type { WakewordEstimate, WakewordJob } from "@/types/wakeword"
import { formatSeconds } from "../common/format"
import { Hint } from "../common/fields"
import { StageLadder } from "../common/StageLadder"
import {
  PHASE_STATE_LABEL,
  STAGES,
  estimateBasisText,
  etaText,
  isActiveJob,
  phaseRows,
  progressKey,
  remainingTime,
  stageIndex,
  stageProgressPct,
  type PhaseState,
  type ProgressSample,
} from "./wakewordLogic"

// Una estimación por trabajo: la configuración de un trabajo no cambia.
const estimateCache = new Map<string, Promise<WakewordEstimate | null>>()

/** POST estimate con la config y la GPU del trabajo, una vez por trabajo y solo si está activo. */
export function useJobEstimate(job: WakewordJob): WakewordEstimate | null {
  const [estimate, setEstimate] = useState<WakewordEstimate | null>(null)
  const active = isActiveJob(job)
  useEffect(() => {
    if (!active) return
    let alive = true
    let pending = estimateCache.get(job.id)
    if (!pending) {
      pending = api.training.wakeword
        .estimate({ config: job.config, gpu: job.gpu, language: job.language })
        .catch(() => {
          estimateCache.delete(job.id)
          return null
        })
      estimateCache.set(job.id, pending)
    }
    void pending.then((e) => alive && setEstimate(e))
    return () => {
      alive = false
    }
    // La config de un trabajo no cambia: basta con su id.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job.id, active])
  return active ? estimate : null
}

/** Reloj que avanza cada ``ms`` mientras ``on``. */
export function useNow(on: boolean, ms = 5000): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!on) return
    setNow(Date.now())
    const id = window.setInterval(() => setNow(Date.now()), ms)
    return () => window.clearInterval(id)
  }, [on, ms])
  return now
}

/** Primera lectura de la subtarea en curso, para medir su ritmo entre sondeos. */
function useProgressSample(job: WakewordJob): ProgressSample | null {
  const ref = useRef<ProgressSample | null>(null)
  const key = progressKey(job.progress)
  const done = typeof job.progress?.done === "number" ? job.progress.done : typeof job.progress?.step === "number" ? job.progress.step : null
  if (key == null || done == null) ref.current = null
  else if (ref.current?.key !== key || done < ref.current.done) ref.current = { key, done, at: Date.now() }
  return ref.current
}

const ICONS: Record<PhaseState, JSX.Element> = {
  pending: <Circle size={16} className="text-muted-foreground" />,
  running: <Loader2 size={16} className="animate-spin text-blue-300" />,
  waiting: <Clock size={16} className="text-amber-300" />,
  done: <CheckCircle2 size={16} className="text-emerald-400" />,
  failed: <AlertTriangle size={16} className="text-red-300" />,
  cancelled: <Ban size={16} className="text-muted-foreground" />,
}

const STATE_CLS: Record<PhaseState, string> = {
  pending: "text-muted-foreground",
  running: "text-blue-200",
  waiting: "text-amber-300",
  done: "text-emerald-300",
  failed: "text-red-300",
  cancelled: "text-muted-foreground",
}

/**
 * Las 4 fases del trabajo en lenguaje llano: estado, qué pasa, qué hace ahora
 * con cifras y cuánto tardó; arriba, cuánto queda y a qué hora acabará. La
 * escalera de las 8 etapas del entrenador queda en «Ver detalle técnico».
 */
export function PhaseTimeline({ job }: { job: WakewordJob }) {
  const active = isActiveJob(job)
  const now = useNow(active)
  const estimate = useJobEstimate(job)
  const sample = useProgressSample(job)
  const [technical, setTechnical] = useState(false)
  const rows = phaseRows(job, now)
  const eta = remainingTime(job, estimate, now, sample)
  const eText = etaText(eta, now)
  const stagePct = stageProgressPct(job.progress)

  return (
    <section className="space-y-3 rounded-md border border-border p-3" aria-label="Progreso del entrenamiento" data-testid="ww-phases">
      {active && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm" data-testid="ww-eta">
          {eta?.waiting ? (
            <span className="inline-flex items-center gap-1.5 text-amber-300">
              <Clock size={14} /> {eText}
            </span>
          ) : eText ? (
            <>
              <span className="font-medium">{eText}</span>
              <Hint
                text={`Lo que queda de la etapa actual sale ${eta?.basis === "rate" ? "del ritmo que lleva" : "de la estimación"}; las siguientes, de ${estimate ? estimateBasisText(estimate) : "la estimación"}. Puede alargarse si la GPU tiene tráfico de usuarios.`}
              />
            </>
          ) : (
            <span className="text-muted-foreground">Calculando cuánto queda…</span>
          )}
        </div>
      )}

      <ol className="space-y-0">
        {rows.map((r, i) => (
          <li key={r.id} className="relative flex gap-3 pb-3 last:pb-0" aria-current={r.state === "running" || r.state === "waiting" ? "step" : undefined}>
            {i < rows.length - 1 && <span className="absolute left-[7px] top-5 h-[calc(100%-1rem)] w-px bg-border" aria-hidden />}
            <span className="relative z-10 mt-0.5 shrink-0 bg-card">{ICONS[r.state]}</span>
            <div className="min-w-0 flex-1">
              <p className="flex flex-wrap items-baseline gap-x-2 text-sm">
                <span className={r.state === "pending" ? "text-muted-foreground" : "font-medium"}>
                  {i + 1}. {r.label}
                </span>
                <span className={`text-xs ${STATE_CLS[r.state]}`}>{PHASE_STATE_LABEL[r.state]}</span>
                {r.seconds != null && (
                  <span className="text-xs text-muted-foreground">
                    {r.state === "running" || r.state === "waiting" ? `lleva ${formatSeconds(r.seconds)}` : formatSeconds(r.seconds)}
                  </span>
                )}
              </p>
              <p className="text-xs text-muted-foreground">{r.explain}</p>
              {r.detail && <p className={`mt-0.5 text-xs ${r.state === "waiting" ? "text-amber-200" : "text-blue-200"}`}>{r.detail}</p>}
            </div>
          </li>
        ))}
      </ol>

      <button
        type="button"
        onClick={() => setTechnical(!technical)}
        aria-expanded={technical}
        className="inline-flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground"
      >
        {technical ? <ChevronDown size={12} /> : <ChevronRight size={12} />} Ver detalle técnico
      </button>
      {technical && (
        <div className="space-y-2">
          <StageLadder
            stages={STAGES}
            current={stageIndex(job.phase)}
            completed={job.status === "completed"}
            active={active}
            currentPct={stagePct}
            failed={job.status === "failed"}
          />
          {active && stagePct != null && (
            <div className="h-1.5 overflow-hidden rounded-full bg-muted" aria-label={`Etapa actual al ${stagePct} %`}>
              <div className={`h-full transition-all ${job.progress?.waiting ? "bg-amber-400" : "bg-primary"}`} style={{ width: `${stagePct}%` }} />
            </div>
          )}
          <p className="text-[11px] text-muted-foreground">
            Las 8 etapas del entrenador (microWakeWord): recursos, generación con voces sintéticas, clones de locutores, filtro
            de inteligibilidad (STT), características (espectrogramas con ruido y eco), entrenamiento, exportación a TFLite y
            evaluación por fuente.
          </p>
        </div>
      )}
    </section>
  )
}
