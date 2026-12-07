import { useEffect, useMemo, useState } from "react"
import { AlertTriangle, Ban, Clock, Download, Loader2, Save, Sparkles, Trash2 } from "lucide-react"
import { CartesianGrid, Line, LineChart, ReferenceDot, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"
import { toast } from "sonner"
import { api } from "@/api/client"
import type { WakewordJob, WakewordSourceResult } from "@/types/wakeword"
import { ConfirmAction } from "../common/ConfirmAction"
import { CurveChart, seriesFromCurve } from "../common/CurveChart"
import { CopyButton, Hint } from "../common/fields"
import { elapsed, formatBytes, pct } from "../common/format"
import { LogViewer } from "../common/LogViewer"
import { MetricCards } from "../common/MetricCards"
import { StageLadder } from "../common/StageLadder"
import { StatusBadge } from "../common/StatusBadge"
import { VoiceTestPanel } from "./VoiceTestPanel"
import { languageLabel } from "./wakewordFormat"
import {
  STAGES,
  cutoffRange,
  esphomeYaml,
  interpolateRoc,
  manifestCutoff,
  publicJsonUrl,
  sourceLabel,
  stageIndex,
  stageProgressPct,
  waitingNotice,
  sttFilterRows,
} from "./wakewordLogic"

export { sourceLabel }

/** Filas de la curva por paso: todas las series que mande el backend. */
export function curveRows(curve: WakewordJob["curve"]): { rows: Record<string, number>[]; keys: string[] } {
  const rows = new Map<number, Record<string, number>>()
  const keys: string[] = []
  for (const [key, points] of Object.entries(curve ?? {})) {
    if (!Array.isArray(points) || !points.length) continue
    keys.push(key)
    for (const p of points) {
      if (!Array.isArray(p) || p.length < 2) continue
      const [step, value] = p
      rows.set(step, { ...rows.get(step), step, [key]: value })
    }
  }
  return { rows: [...rows.values()].sort((a, b) => a.step - b.step), keys }
}

/** Aviso de espera de GPU (clase «de fondo»): el trabajo cede el turno al tráfico de usuarios. */
export function WaitingNotice({ job, now }: { job: WakewordJob; now?: number }) {
  const w = waitingNotice(job.progress, now)
  if (!w) return null
  return (
    <div className="flex items-start gap-2 rounded-md border border-amber-500/30 bg-amber-500/10 p-2 text-xs text-amber-200" role="status" data-testid="ww-waiting">
      <Clock size={14} className="mt-0.5 shrink-0" />
      <div>
        <p>{w.title}</p>
        {(w.detail || w.since) && <p className="mt-0.5 text-amber-300/80">{[w.detail, w.since].filter(Boolean).join(" · ")}</p>}
      </div>
    </div>
  )
}

export function WakewordJobDetail({
  job: summary,
  onChanged,
  onImprove,
}: {
  job: WakewordJob
  onChanged: () => void
  onImprove: (job: WakewordJob) => void
}) {
  // La lista no trae la curva ROC: se pide el detalle.
  const [detail, setDetail] = useState<WakewordJob | null>(null)
  const [saving, setSaving] = useState(false)
  const job: WakewordJob =
    detail?.id === summary.id
      ? { ...summary, report: detail.report ?? summary.report, curve: detail.curve ?? summary.curve, publicUrl: detail.publicUrl ?? summary.publicUrl, esphomeYaml: detail.esphomeYaml ?? summary.esphomeYaml }
      : summary
  const active = ["queued", "preparing", "training"].includes(job.status)

  useEffect(() => {
    let alive = true
    api.training.wakeword.jobs
      .get(summary.id)
      .then((j) => alive && setDetail(j))
      .catch(() => undefined)
    return () => {
      alive = false
    }
  }, [summary.id, summary.status])

  const report = job.report
  const sttRows = useMemo(() => sttFilterRows(report?.raw), [report])
  const roc = useMemo(() => report?.roc ?? [], [report])
  const [lo, hi] = cutoffRange(roc)
  const served = manifestCutoff(report)
  const [cutoff, setCutoff] = useState<number | null>(null)
  useEffect(() => setCutoff(null), [job.id])
  const current = cutoff ?? served ?? hi
  const at = interpolateRoc(roc, current)
  const stage = stageIndex(job.phase)
  const stagePct = stageProgressPct(job.progress)
  const url = publicJsonUrl(job, window.location.origin)
  const moved = cutoff != null && served != null && Math.abs(cutoff - served) >= 0.005
  const yaml = url ? (moved || !job.esphomeYaml ? esphomeYaml(url, cutoff, served) : job.esphomeYaml) : null
  const rocRows = roc.filter((p) => p.cutoff < 1).map((p) => ({ faph: p.faph, frr: p.frr * 100, cutoff: p.cutoff }))

  const act = async (what: "cancel" | "delete") => {
    try {
      if (what === "cancel") await api.training.wakeword.jobs.cancel(job.id)
      else await api.training.wakeword.jobs.remove(job.id)
      onChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "Error")
    }
  }

  const saveCutoff = async () => {
    if (cutoff == null) return
    setSaving(true)
    try {
      const updated = await api.training.wakeword.jobs.setCutoff(job.id, { probability_cutoff: Math.round(cutoff * 100) / 100 })
      // El backend anota report.served_cutoff; si no lo devuelve, se refleja igualmente.
      const report = updated.report ?? job.report
      setDetail({ ...updated, report: report ? { ...report, served_cutoff: report.served_cutoff ?? Math.round(cutoff * 100) / 100 } : report })
      setCutoff(null)
      toast.success("Umbral guardado: ESPHome lo cogerá al volver a compilar")
      onChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo guardar el umbral")
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="space-y-4 rounded-lg border border-border bg-card p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="font-semibold">«{job.wakeWord}»{job.name ? <span className="ml-2 text-sm font-normal text-muted-foreground">{job.name}</span> : null}</h3>
          <p className="text-xs text-muted-foreground">
            {languageLabel(job.language)}
            {job.gpu != null ? ` · GPU ${job.gpu}` : ""}
            {job.config.train?.steps ? ` · ${job.config.train.steps.toLocaleString()} pasos` : ""}
            {job.config.target_faph != null ? ` · meta ${job.config.target_faph} falsas activaciones/h` : ""}
            {job.startedAt ? ` · ${elapsed(job.startedAt, job.finishedAt)}` : ""}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge status={job.status} waiting={active && !!job.progress?.waiting} />
          {!active && (
            <button type="button" onClick={() => onImprove(job)} className="inline-flex items-center gap-1 rounded-md bg-primary px-2 py-1 text-xs text-primary-foreground"
              title="Crea un trabajo nuevo a partir de este (más muestras, más pasos…), reutilizando las muestras generadas">
              <Sparkles size={12} /> Mejorar
            </button>
          )}
          {active ? (
            <ConfirmAction
              title="Cancelar el entrenamiento"
              description="Se para el contenedor y se libera la GPU. Las etapas terminadas se conservan: «Mejorar» puede reutilizar las muestras ya generadas."
              confirmLabel="Cancelar entrenamiento"
              onConfirm={() => act("cancel")}
              className="inline-flex items-center gap-1 rounded-md border border-red-500/40 px-2 py-1 text-xs text-red-200 hover:bg-red-500/20"
            >
              <Ban size={12} /> Cancelar
            </ConfirmAction>
          ) : (
            <ConfirmAction
              title="Borrar la palabra de activación"
              description="Se borran la carpeta del trabajo y sus ficheros; la URL de ESPHome dejará de funcionar. Tus grabaciones no se borran."
              confirmLabel="Borrar"
              onConfirm={() => act("delete")}
            >
              <Trash2 size={12} /> Borrar
            </ConfirmAction>
          )}
        </div>
      </div>

      {active && <WaitingNotice job={job} />}

      <StageLadder stages={STAGES} current={stage} completed={job.status === "completed"} active={active} currentPct={stagePct} failed={job.status === "failed"} />
      {active && stagePct != null && (
        <div className="h-1.5 overflow-hidden rounded-full bg-muted">
          <div className={`h-full transition-all ${job.progress?.waiting ? "bg-amber-400" : "bg-primary"}`} style={{ width: `${stagePct}%` }} />
        </div>
      )}

      {job.error && <pre className="whitespace-pre-wrap rounded-md bg-red-500/10 p-2 text-xs text-red-200">{job.error}</pre>}

      {seriesFromCurve(job.curve).length > 0 && (
        <div>
          <p className="mb-1 text-xs font-medium text-muted-foreground">Entrenamiento</p>
          <CurveChart series={seriesFromCurve(job.curve)} height={208} />
        </div>
      )}

      {report && (
        <MetricCards
          columns={4}
          items={[
            { label: "Umbral servido", value: served != null ? served.toFixed(2) : "—", hint: "Probabilidad a partir de la cual se activa. Más alto = menos falsas activaciones y más rechazos." },
            { label: "Falsas activaciones/h", value: report.expected_faph != null ? report.expected_faph.toFixed(2) : "—", hint: "Veces por hora que se activaría sin que nadie diga la palabra (medido con habla y ruido)." },
            { label: "Rechazos esperados", value: pct(report.expected_frr, 1), hint: "Veces que dices la palabra y no se activa (en clips limpios)." },
            { label: "Tamaño", value: formatBytes(report.tflite_bytes) },
          ]}
        />
      )}

      {rocRows.length > 1 && (
        <div className="space-y-2 rounded-md border border-border p-3">
          <p className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
            Falsas activaciones por hora ↔ rechazos
            <Hint text="Cada punto es un umbral: hacia la izquierda se activa menos sin querer pero te ignora más veces." />
          </p>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocRows} margin={{ top: 5, right: 10, bottom: 15, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis dataKey="faph" type="number" fontSize={11} domain={[0, "auto"]} label={{ value: "falsas activaciones/h", position: "insideBottom", offset: -8, fontSize: 11 }} />
                <YAxis dataKey="frr" type="number" fontSize={11} unit=" %" domain={[0, "auto"]} />
                <Tooltip formatter={(v: number, n: string) => (n === "rechazos" ? `${v.toFixed(1)} %` : v)} labelFormatter={(v: number) => `${v} FA/h`} />
                <Line type="monotone" dataKey="frr" name="rechazos" stroke="#60a5fa" dot={{ r: 2 }} isAnimationActive={false} />
                {at && <ReferenceDot x={at.faph} y={at.frr * 100} r={5} fill="#f59e0b" stroke="none" />}
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <label className="text-xs text-muted-foreground" htmlFor={`ww-cutoff-${job.id}`}>Umbral</label>
            <input id={`ww-cutoff-${job.id}`} type="range" min={lo} max={hi} step={0.01} value={current} onChange={(e) => setCutoff(Number(e.target.value))} className="flex-1" />
            <span className="font-mono text-sm">{current.toFixed(2)}</span>
            {moved && (
              <>
                <button type="button" onClick={() => setCutoff(null)} className="text-xs text-muted-foreground underline">
                  volver a {served?.toFixed(2)}
                </button>
                {job.status === "completed" && (
                  <ConfirmAction
                    title="Guardar el umbral"
                    description={`El manifiesto servido pasará a usar ${current.toFixed(2)} en lugar de ${served?.toFixed(2)}. Los dispositivos lo cogen al volver a compilar el YAML de ESPHome.`}
                    confirmLabel="Guardar"
                    variant="default"
                    disabled={saving}
                    onConfirm={saveCutoff}
                    className="inline-flex items-center gap-1 rounded-md bg-primary px-2 py-1 text-xs text-primary-foreground disabled:opacity-50"
                  >
                    {saving ? <Loader2 size={12} className="animate-spin" /> : <Save size={12} />} Guardar umbral
                  </ConfirmAction>
                )}
              </>
            )}
          </div>
          {at && (
            <p className="text-sm" data-testid="ww-at-cutoff">
              Con {current.toFixed(2)}: ~<strong>{at.faph.toFixed(2)}</strong> falsas activaciones por hora y{" "}
              <strong>{pct(at.frr, 1)}</strong> de rechazos (clips limpios).
            </p>
          )}
        </div>
      )}

      {report && report.by_source.length > 0 && (
        <table className="w-full text-xs">
          <thead className="text-left text-muted-foreground">
            <tr>
              <th className="py-1">Fuente</th>
              <th className="py-1">Clips</th>
              <th className="py-1">Acierto</th>
              <th className="py-1">Se cuelan</th>
            </tr>
          </thead>
          <tbody>
            {report.by_source.map((r: WakewordSourceResult) => (
              <tr key={r.source} className="border-t border-border">
                <td className="py-1">{sourceLabel(r.source)}</td>
                <td className="py-1">{r.count ?? "—"}</td>
                <td className="py-1">{pct(r.recall, 1)}</td>
                <td className="py-1">{pct(r.false_accept, 1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {sttRows.length > 0 && (
        <details className="rounded-md border border-border p-3 text-xs">
          <summary className="cursor-pointer text-muted-foreground">
            Filtro de inteligibilidad (STT): qué muestras se entendieron
            {sttRows.some((r) => r.warn) && <span className="ml-2 text-amber-300">· una fuente perdió la mayoría</span>}
          </summary>
          <table className="mt-2 w-full">
            <thead className="text-left text-muted-foreground">
              <tr>
                <th className="py-1">Fuente</th>
                <th className="py-1">Aceptadas</th>
                <th className="py-1">Descartadas</th>
                <th className="py-1">Aceptado</th>
              </tr>
            </thead>
            <tbody>
              {sttRows.map((r) => (
                <tr key={r.source} className="border-t border-border">
                  <td className="py-1">{r.label}</td>
                  <td className="py-1">{r.kept}</td>
                  <td className="py-1">{r.rejected}</td>
                  <td className={`py-1 ${r.warn ? "text-amber-300" : ""}`}>{pct(r.keptShare, 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {sttRows.some((r) => r.warn) && (
            <p className="mt-2 flex items-start gap-1.5 text-amber-300">
              <AlertTriangle size={13} className="mt-0.5 shrink-0" />
              Esa fuente no sabe pronunciar bien la palabra (el STT oía otra cosa): se descartaron esas muestras para
              no enseñar al modelo una palabra equivocada. Si son la mayoría, desactívala o añade una variante escrita
              como se pronuncia.
            </p>
          )}
        </details>
      )}

      {job.status === "completed" && (
        <div className="space-y-3 rounded-md border border-border p-3">
          <div className="flex flex-wrap gap-2">
            {(["tflite", "json", "zip"] as const).map((kind) => (
              <a
                key={kind}
                href={api.training.wakeword.jobs.downloadUrl(job.id, kind)}
                className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted"
                download
              >
                <Download size={12} /> .{kind}
              </a>
            ))}
          </div>
          {url ? (
            <>
              <div className="flex flex-wrap items-center gap-2">
                <code className="min-w-0 flex-1 truncate rounded bg-black/40 px-2 py-1 text-xs">{url}</code>
                <CopyButton text={url} label="Copiar URL" />
              </div>
              <div className="relative">
                <pre className="rounded-md bg-black/40 p-2 text-xs" data-testid="ww-yaml">{yaml}</pre>
                <div className="absolute right-2 top-2">
                  <CopyButton text={yaml ?? ""} label="Copiar YAML" />
                </div>
              </div>
              <p className="text-[11px] text-muted-foreground">
                ESPHome descarga el modelo de esa URL al compilar (no lleva autenticación: el token de la ruta la hace no
                adivinable). El manifiesto lleva el umbral {served?.toFixed(2) ?? ""}
                {report?.served_cutoff != null ? " que guardaste" : " elegido al entrenar"}.
                {moved ? " El YAML añade el umbral del deslizador; guárdalo para no tener que ponerlo en el YAML." : ""}
              </p>
            </>
          ) : (
            <p className="flex items-center gap-1 text-xs text-muted-foreground">
              <AlertTriangle size={12} /> El servidor no ha devuelto la URL pública todavía.
            </p>
          )}
        </div>
      )}

      {job.status === "completed" && <VoiceTestPanel jobId={job.id} cutoff={served} />}

      <LogViewer load={() => api.training.wakeword.jobs.log(job.id, 300)} active={active} sourceKey={job.id} />
    </div>
  )
}
