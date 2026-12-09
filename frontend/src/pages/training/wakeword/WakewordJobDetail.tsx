import { Fragment, useEffect, useMemo, useState } from "react"
import { AlertTriangle, AudioLines, Ban, CheckCircle2, ChevronDown, ChevronRight, Clock, Cpu, Download, Headphones, ListChecks, Loader2, Save, Settings2, Trash2, Trophy } from "lucide-react"
import { SectionCard } from "@/components/common/SectionCard"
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
import { StatusBadge } from "../common/StatusBadge"
import { ImproveWithVoice, RetrainNotice, useImproveSets } from "./ImproveWithVoice"
import { InlineName } from "./InlineName"
import { PhaseTimeline } from "./PhaseTimeline"
import { SourceExamples } from "./SourceExamples"
import { TestCard } from "./TestCard"
import { languageLabel } from "./wakewordFormat"
import {
  clockTime,
  cutoffRange,
  esphomeYaml,
  interpolateRoc,
  manifestCutoff,
  publicJsonUrl,
  resultSummary,
  sourceLabel,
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
        <p className="mt-0.5 text-amber-300/80">No hay cuenta atrás mientras espera: el tiempo restante vuelve a calcularse cuando siga.</p>
      </div>
    </div>
  )
}

/** Lleva la vista a una sección del detalle («Qué hacer ahora»). */
function scrollToSection(id: string) {
  document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" })
}

/** Resultado en lenguaje llano y lista de siguientes pasos (trabajos terminados). */
export function ResultSummary({ job, cutoff }: { job: WakewordJob; cutoff: number | null }) {
  const lines = resultSummary(job.report, cutoff)
  const trainCutoff = job.report?.probability_cutoff ?? null
  const warning = typeof job.report?.raw?.warning === "string" ? job.report.raw.warning : null
  const steps: { id: string; label: string; detail: string }[] = [
    { id: `ww-esphome-${job.id}`, label: "Copiar el YAML a ESPHome", detail: "pégalo en el dispositivo y vuelve a compilar: descarga el modelo de la URL." },
    { id: `ww-voice-test-${job.id}`, label: "Probar con tu voz", detail: "di la palabra y frases parecidas y mira cuándo se activa." },
    { id: `ww-improve`, label: "Grabar tomas y reentrenar", detail: "las tomas que el modelo falla son las que más le enseñan." },
    {
      id: `ww-threshold-${job.id}`,
      label: "Ajustar el umbral",
      detail: "más alto = menos falsas activaciones pero te ignora más veces; más bajo = responde más pero se dispara más sin querer.",
    },
    { id: `ww-by-source-${job.id}`, label: "Ver falsas activaciones", detail: "cuántas veces por hora se dispararía solo y qué frases parecidas se cuelan." },
  ]
  return (
    <section className="space-y-3 rounded-md border border-emerald-500/30 bg-emerald-500/5 p-3" data-testid="ww-result-summary">
      {lines.length > 0 && (
        <div className="space-y-1">
          <h4 className="flex items-center gap-1.5 text-sm font-medium">
            <CheckCircle2 size={14} className="text-emerald-400" /> Cómo ha quedado
            {cutoff != null && <span className="text-xs font-normal text-muted-foreground">(con el umbral {cutoff.toFixed(2)})</span>}
          </h4>
          <ul className="list-disc space-y-0.5 pl-5 text-sm">
            {lines.map((l) => (
              <li key={l}>{l}</li>
            ))}
          </ul>
          <p className="text-[11px] text-muted-foreground">
            Medido con tomas que el modelo no vio al entrenar; en tu casa puede variar: pruébalo con tu voz.
            {trainCutoff != null && cutoff != null && Math.abs(trainCutoff - cutoff) >= 0.005
              ? ` El acierto por tipo de voz se midió con el umbral de entrenamiento (${trainCutoff.toFixed(2)}).`
              : ""}
          </p>
        </div>
      )}
      {warning && (
        <p className="flex items-start gap-1.5 text-xs text-amber-300">
          <AlertTriangle size={13} className="mt-0.5 shrink-0" /> {warning}
        </p>
      )}
      <div>
        <h4 className="mb-1 flex items-center gap-1.5 text-sm font-medium">
          <ListChecks size={14} /> Qué hacer ahora
        </h4>
        <ol className="list-decimal space-y-0.5 pl-5 text-sm">
          {steps.map((st) => (
            <li key={st.id}>
              <button type="button" onClick={() => scrollToSection(st.id)} className="text-primary underline-offset-2 hover:underline">
                {st.label}
              </button>
              <span className="text-xs text-muted-foreground">: {st.detail}</span>
            </li>
          ))}
        </ol>
      </div>
    </section>
  )
}

export function WakewordJobDetail({
  job: summary,
  onChanged,
  onImprove,
  onOpenJob,
  onOpenDevices,
}: {
  job: WakewordJob
  onChanged: () => void
  /** Abre el asistente con la configuración de este trabajo para cambiarla. */
  onImprove: (job: WakewordJob) => void
  /** Muestra otro trabajo (el nuevo tras «Reentrenar con mis tomas»). */
  onOpenJob?: (id: string) => void
  /** Ir a «Dispositivos remotos» (para probar con uno). */
  onOpenDevices?: () => void
}) {
  // La lista no trae la curva ROC: se pide el detalle.
  const [detail, setDetail] = useState<WakewordJob | null>(null)
  const [saving, setSaving] = useState(false)
  const [openExamples, setOpenExamples] = useState<string | null>(null)
  const job: WakewordJob =
    detail?.id === summary.id
      ? { ...summary, name: detail.name, report: detail.report ?? summary.report, curve: detail.curve ?? summary.curve, publicUrl: detail.publicUrl ?? summary.publicUrl, esphomeYaml: detail.esphomeYaml ?? summary.esphomeYaml }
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
  const improve = useImproveSets(job)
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

  const rename = async (name: string) => {
    const updated = await api.training.wakeword.jobs.rename(job.id, name)
    setDetail((d) => ({ ...(d?.id === job.id ? d : job), ...updated, report: updated.report ?? d?.report ?? job.report, curve: updated.curve ?? d?.curve ?? job.curve }))
    onChanged()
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


  const curveBlock = seriesFromCurve(job.curve).length > 0 ? (
    <div>
          <h4 className="mb-1 flex items-center gap-1 text-sm font-semibold">
            Curva del entrenamiento
            <Hint text="Acierto (recall) y falsas activaciones por hora medidos cada pocos miles de pasos con el conjunto de validación. Lo normal es que el acierto suba y las falsas activaciones bajen." />
          </h4>
          <CurveChart series={seriesFromCurve(job.curve)} height={208} />
        </div>
  ) : null

  const resultBlocks = (
    <>
      {report && (
        <MetricCards
          columns={4}
          items={[
            { label: "Umbral servido", value: served != null ? served.toFixed(2) : "—", hint: "Probabilidad (0–1) a partir de la cual se activa. Más alto = menos falsas activaciones y más rechazos." },
            { label: "Falsas activaciones por hora", value: report.expected_faph != null ? report.expected_faph.toFixed(2) : "—", hint: "Veces por hora que se activaría sin que nadie diga la palabra (medido con horas de conversación y ruido), con el umbral elegido al entrenar." },
            { label: "Rechazos", value: pct(report.expected_frr, 1), hint: "Veces que se dice la palabra y no se activa, medido con tomas no vistas a las que se añade ruido de fondo fuerte y eco." },
            { label: "Tamaño del modelo", value: formatBytes(report.tflite_bytes), hint: "Lo que ocupa el .tflite en el ESP32." },
          ]}
        />
      )}

      {rocRows.length > 1 && (
        <div id={`ww-threshold-${job.id}`} className="space-y-2 rounded-md border border-border p-3">
          <h4 className="flex items-center gap-1 text-sm font-semibold">
            Umbral: falsas activaciones por hora ↔ rechazos
            <Hint text="Cada punto es un umbral: hacia la izquierda se activa menos sin querer pero te ignora más veces. Mueve el deslizador y guárdalo para que ESPHome lo use." />
          </h4>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocRows} margin={{ top: 5, right: 10, bottom: 15, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis dataKey="faph" type="number" fontSize={11} domain={[0, "auto"]} label={{ value: "falsas activaciones por hora", position: "insideBottom", offset: -8, fontSize: 11 }} />
                <YAxis dataKey="frr" type="number" fontSize={11} unit=" %" domain={[0, "auto"]} />
                <Tooltip formatter={(v: number, n: string) => (n === "rechazos" ? `${v.toFixed(1)} %` : v)} labelFormatter={(v: number) => `${v} falsas activaciones por hora`} />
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
              <strong>{pct(at.frr, 1)}</strong> de rechazos (con ruido y eco).
            </p>
          )}
        </div>
      )}

      {report && report.by_source.length > 0 && (
        <div id={`ww-by-source-${job.id}`} className="space-y-1">
        <h4 className="flex items-center gap-1 text-sm font-semibold">
          Acierto por tipo de voz
          <Hint text="Tomas limpias que el modelo no vio al entrenar, con el umbral elegido al entrenar. «Casi palabras» son frases parecidas que NO deben activarlo: cuantas menos se cuelen, mejor." />
        </h4>
        <table className="w-full text-sm">
          <thead className="text-left text-muted-foreground">
            <tr>
              <th className="py-1">Voces</th>
              <th className="py-1">Tomas medidas</th>
              <th className="py-1" title="De cada 100 veces que se dice la palabra, cuántas se activa">Se activa</th>
              <th className="py-1" title="Casi palabras que lo activan por error">Se cuelan</th>
              <th className="py-1" />
            </tr>
          </thead>
          <tbody>
            {report.by_source.map((r: WakewordSourceResult) => {
              const open = openExamples === r.source
              const hasExamples = (r.examples?.length ?? 0) > 0
              return (
                <Fragment key={r.source}>
                  <tr className="border-t border-border">
                    <td className="py-1">{sourceLabel(r.source)}</td>
                    <td className="py-1">{r.count ?? "—"}</td>
                    <td className="py-1">{pct(r.recall, 1)}</td>
                    <td className="py-1">{pct(r.false_accept, 1)}</td>
                    <td className="py-1 text-right">
                      {hasExamples && (
                        <button
                          type="button"
                          onClick={() => setOpenExamples(open ? null : r.source)}
                          aria-expanded={open}
                          className="inline-flex items-center gap-1 text-primary underline-offset-2 hover:underline"
                        >
                          {open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                          <Headphones size={12} /> Escuchar los fallos
                        </button>
                      )}
                    </td>
                  </tr>
                  {open && hasExamples && (
                    <tr>
                      <td colSpan={5} className="pb-2">
                        <SourceExamples jobId={job.id} result={r} cutoff={report.probability_cutoff} />
                      </td>
                    </tr>
                  )}
                </Fragment>
              )
            })}
          </tbody>
        </table>
        </div>
      )}

      {sttRows.length > 0 && (
        <details className="rounded-md border border-border p-3 text-xs">
          <summary className="cursor-pointer text-muted-foreground">
            Filtro de inteligibilidad: qué tomas sintéticas se entendieron
            <Hint text="Cada toma generada se pasa por el reconocedor de voz (STT) de oCabra; las que no dicen la palabra se descartan para no enseñarle una palabra equivocada." />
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


    </>
  )

  const esphomeBlock = (
    <div id={`ww-esphome-${job.id}`}>
        <SectionCard icon={Cpu} tone="violet" title="Usarlo en ESPHome" description="Descarga el modelo o enlázalo desde el YAML del dispositivo.">
          <div className="flex flex-wrap gap-2">
            {(["tflite", "json", "zip"] as const).map((kind) => (
              <a
                key={kind}
                href={api.training.wakeword.jobs.downloadUrl(job.id, kind)}
                className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted"
                download
              >
                <Download size={12} /> {kind === "tflite" ? "Modelo (.tflite)" : kind === "json" ? "Manifiesto (.json)" : "Todo (.zip)"}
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
        </SectionCard>
        </div>
  )

  return (
    <div className="space-y-4">
      <section className="flex flex-wrap items-start justify-between gap-3 rounded-xl border border-border bg-card p-4 shadow-sm">
        <div className="flex min-w-0 items-start gap-3">
          <span className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg bg-primary/15 text-primary"><AudioLines size={22} /></span>
          <div className="min-w-0">
          <h3 className="flex flex-wrap items-baseline gap-x-2 text-xl font-semibold">
            «{job.wakeWord}»
            <InlineName value={job.name ?? ""} placeholder="Nombre del trabajo" ariaLabel="Cambiar el nombre del trabajo" onSave={rename} className="text-sm font-normal text-muted-foreground">
              {job.name ? <span className="truncate">{job.name}</span> : <span className="italic">sin nombre</span>}
            </InlineName>
          </h3>
          <p className="text-sm text-muted-foreground">
            {languageLabel(job.language)}
            {job.gpu != null ? ` · GPU ${job.gpu}` : ""}
            {job.config.train?.steps ? ` · ${job.config.train.steps.toLocaleString()} pasos` : ""}
            {job.config.target_faph != null ? ` · meta: ${job.config.target_faph} falsas activaciones por hora` : ""}
            {job.startedAt ? ` · ${job.finishedAt ? "duró" : "lleva"} ${elapsed(job.startedAt, job.finishedAt)}` : ""}
            {job.finishedAt ? ` · terminó ${clockTime(Date.parse(job.finishedAt))}` : ""}
          </p>
          {job.parentId && onOpenJob && (
            <button type="button" onClick={() => onOpenJob(job.parentId!)} className="text-xs text-primary underline-offset-2 hover:underline">
              Reentrenado a partir de otro trabajo: ver el anterior
            </button>
          )}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge status={job.status} waiting={active && !!job.progress?.waiting} />
          {!active && (
            <button type="button" onClick={() => onImprove(job)} className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted"
              title="Abre el asistente con la configuración de este trabajo para cambiar voces, pasos o negativos; crea un trabajo nuevo y reutiliza lo que no cambie">
              <Settings2 size={12} /> Cambiar ajustes y reentrenar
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
      </section>

      <RetrainNotice job={job} improve={improve} />

      {job.status !== "completed" && (
        <SectionCard icon={ListChecks} tone="sky" title="Progreso" description="Cada fase del entrenamiento, cuánto lleva y cuánto queda.">
          {active && <WaitingNotice job={job} />}
          <PhaseTimeline job={job} />
          {job.error && <pre className="whitespace-pre-wrap rounded-md bg-red-500/10 p-2 text-xs text-red-200">{job.error}</pre>}
          {curveBlock}
        </SectionCard>
      )}

      {job.status === "completed" && (
        <SectionCard icon={Trophy} tone="emerald" title="Resultado" description="Cómo funciona el modelo: en llano, con cifras y por tipo de voz.">
          <ResultSummary job={job} cutoff={served} />
          {resultBlocks}
        </SectionCard>
      )}

      {job.status === "completed" && esphomeBlock}

      {(active || job.status === "completed") && <ImproveWithVoice job={job} improve={improve} onOpenJob={onOpenJob} />}

      {job.status === "completed" && (
        <TestCard
          job={job}
          cutoff={served}
          onAddPositive={(blob, filename) => improve.addTake("positive", blob, filename)}
          onAddAmbient={(blob, filename) => improve.addTake("ambient", blob, filename)}
          onOpenDevices={onOpenDevices}
        />
      )}

      <section className="rounded-xl border border-border bg-card p-4 shadow-sm">
        <LogViewer load={() => api.training.wakeword.jobs.log(job.id, 300)} active={active} sourceKey={job.id} />
      </section>
    </div>
  )
}
