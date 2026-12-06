import { useEffect, useMemo, useState } from "react"
import { Ban, Check, Copy, Download, Sparkles, Trash2 } from "lucide-react"
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceDot,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"
import { toast } from "sonner"
import { api } from "@/api/client"
import { ConfirmDialog } from "@/components/common/ConfirmDialog"
import type { WakewordJob, WakewordSourceResult } from "@/types/wakeword"
import { elapsed } from "../trainingFormat"
import { ACTIVE_WAKEWORD, WakewordStatusBadge, formatBytes, languageLabel, pct } from "./wakewordFormat"
import { STAGES, cutoffRange, esphomeYaml, interpolateRoc, publicJsonUrl, stageIndex, stageProgressPct } from "./wakewordLogic"

const SOURCE_LABELS: Record<string, string> = {
  synthetic: "Sintéticas no vistas",
  synthetic_unseen: "Sintéticas no vistas",
  piper: "Piper no vistas",
  holdout: "Sintéticas no vistas",
  clones: "Clones no vistos",
  clones_unseen: "Clones no vistos",
  user: "Tus grabaciones",
  user_recordings: "Tus grabaciones",
  near_misses: "Casi palabras",
  adversarial: "Casi palabras",
}

export function sourceLabel(source: string): string {
  return SOURCE_LABELS[source] ?? source
}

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

const SERIES: Record<string, { name: string; color: string; axis: "left" | "right" }> = {
  loss: { name: "loss", color: "#60a5fa", axis: "left" },
  eval_loss: { name: "loss (eval)", color: "#f59e0b", axis: "left" },
  recall: { name: "acierto", color: "#34d399", axis: "right" },
  ambient_faph: { name: "FA/h", color: "#f87171", axis: "right" },
}

function CopyButton({ text, label }: { text: string; label: string }) {
  const [done, setDone] = useState(false)
  return (
    <button
      type="button"
      onClick={() =>
        void navigator.clipboard
          .writeText(text)
          .then(() => {
            setDone(true)
            window.setTimeout(() => setDone(false), 1500)
          })
          .catch(() => toast.error("No se pudo copiar"))
      }
      className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted"
    >
      {done ? <Check size={12} /> : <Copy size={12} />} {label}
    </button>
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
  const [lines, setLines] = useState<string[]>([])
  const [confirm, setConfirm] = useState<"cancel" | "delete" | null>(null)
  const job = detail?.id === summary.id ? { ...summary, report: detail.report ?? summary.report, publicUrl: detail.publicUrl ?? summary.publicUrl, esphomeYaml: detail.esphomeYaml ?? summary.esphomeYaml } : summary
  const active = ACTIVE_WAKEWORD.includes(job.status)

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

  useEffect(() => {
    let alive = true
    const load = () =>
      api.training.wakeword.jobs
        .log(summary.id, 200)
        .then((l) => alive && setLines(l))
        .catch(() => undefined)
    void load()
    const timer = active ? window.setInterval(load, 5000) : undefined
    return () => {
      alive = false
      if (timer) window.clearInterval(timer)
    }
  }, [summary.id, active])

  const report = job.report
  const roc = useMemo(() => report?.roc ?? [], [report])
  const [lo, hi] = cutoffRange(roc)
  const chosen = report?.probability_cutoff ?? null
  const [cutoff, setCutoff] = useState<number | null>(null)
  useEffect(() => setCutoff(null), [job.id])
  const current = cutoff ?? chosen ?? hi
  const at = interpolateRoc(roc, current)
  const curve = curveRows(job.curve)
  const stage = stageIndex(job.phase)
  const stagePct = stageProgressPct(job.progress)
  const url = publicJsonUrl(job, window.location.origin)
  const moved = cutoff != null && chosen != null && Math.abs(cutoff - chosen) >= 0.005
  const yaml = url ? (moved || !job.esphomeYaml ? esphomeYaml(url, cutoff, chosen) : job.esphomeYaml) : null
  const rocRows = roc.filter((p) => p.cutoff < 1).map((p) => ({ faph: p.faph, frr: p.frr * 100, cutoff: p.cutoff }))

  const run = async (what: "cancel" | "delete") => {
    try {
      if (what === "cancel") await api.training.wakeword.jobs.cancel(job.id)
      else await api.training.wakeword.jobs.remove(job.id)
      onChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "Error")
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
            {job.config.target_faph != null ? ` · meta ${job.config.target_faph} FA/h` : ""}
            {job.startedAt ? ` · ${elapsed(job.startedAt, job.finishedAt)}` : ""}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <WakewordStatusBadge status={job.status} />
          {!active && (
            <button type="button" onClick={() => onImprove(job)} className="inline-flex items-center gap-1 rounded-md bg-primary px-2 py-1 text-xs text-primary-foreground">
              <Sparkles size={12} /> Mejorar
            </button>
          )}
          {active ? (
            <button type="button" onClick={() => setConfirm("cancel")} className="inline-flex items-center gap-1 rounded-md border border-red-500/40 px-2 py-1 text-xs text-red-200 hover:bg-red-500/20">
              <Ban size={12} /> Cancelar
            </button>
          ) : (
            <button type="button" onClick={() => setConfirm("delete")} className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted">
              <Trash2 size={12} /> Borrar
            </button>
          )}
        </div>
      </div>

      {/* Etapas */}
      <ol className="grid grid-cols-4 gap-1 text-[11px] lg:grid-cols-8" aria-label="Etapas">
        {STAGES.map((s, i) => {
          const done = job.status === "completed" || (stage >= 0 && i < stage)
          const now = active && i === stage
          return (
            <li key={s.id} className={`rounded px-1.5 py-1 text-center ${done ? "bg-emerald-500/15 text-emerald-300" : now ? "bg-blue-500/20 text-blue-200" : "bg-muted text-muted-foreground"}`}>
              {s.label}
              {now && stagePct != null ? ` ${stagePct} %` : ""}
            </li>
          )
        })}
      </ol>
      {active && stagePct != null && (
        <div className="h-1.5 overflow-hidden rounded-full bg-muted">
          <div className="h-full bg-primary transition-all" style={{ width: `${stagePct}%` }} />
        </div>
      )}

      {job.error && <pre className="whitespace-pre-wrap rounded-md bg-red-500/10 p-2 text-xs text-red-200">{job.error}</pre>}

      {curve.rows.length > 1 && (
        <div>
          <p className="mb-1 text-xs font-medium text-muted-foreground">Entrenamiento</p>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={curve.rows} margin={{ top: 5, right: 10, bottom: 5, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis dataKey="step" fontSize={11} />
                <YAxis yAxisId="left" fontSize={11} domain={["auto", "auto"]} />
                <YAxis yAxisId="right" orientation="right" fontSize={11} domain={["auto", "auto"]} />
                <Tooltip />
                <Legend />
                {curve.keys.map((key, i) => {
                  const s = SERIES[key] ?? { name: key, color: ["#a78bfa", "#2dd4bf", "#fb923c"][i % 3], axis: "right" as const }
                  return (
                    <Line key={key} yAxisId={s.axis} type="monotone" dataKey={key} name={s.name} stroke={s.color} dot={false} connectNulls isAnimationActive={false} />
                  )
                })}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {report && (
        <div className="grid gap-2 text-xs sm:grid-cols-4">
          {[
            ["Umbral elegido", chosen != null ? chosen.toFixed(2) : "—"],
            ["FA/h esperadas", report.expected_faph != null ? report.expected_faph.toFixed(2) : "—"],
            ["Rechazos esperados", pct(report.expected_frr, 1)],
            ["Tamaño", formatBytes(report.tflite_bytes)],
          ].map(([k, v]) => (
            <div key={k} className="rounded-md bg-muted/30 px-2 py-1.5">
              <p className="text-muted-foreground">{k}</p>
              <p className="font-mono">{v}</p>
            </div>
          ))}
        </div>
      )}

      {rocRows.length > 1 && (
        <div className="space-y-2 rounded-md border border-border p-3">
          <p className="text-xs font-medium text-muted-foreground">Falsas activaciones por hora ↔ rechazos</p>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocRows} margin={{ top: 5, right: 10, bottom: 15, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis dataKey="faph" type="number" fontSize={11} domain={[0, "auto"]} label={{ value: "FA/h", position: "insideBottom", offset: -8, fontSize: 11 }} />
                <YAxis dataKey="frr" type="number" fontSize={11} unit=" %" domain={[0, "auto"]} />
                <Tooltip formatter={(v: number, n: string) => (n === "frr" ? `${v.toFixed(1)} %` : v)} labelFormatter={(v: number) => `${v} FA/h`} />
                <Line type="monotone" dataKey="frr" name="rechazos" stroke="#60a5fa" dot={{ r: 2 }} isAnimationActive={false} />
                {at && <ReferenceDot x={at.faph} y={at.frr * 100} r={5} fill="#f59e0b" stroke="none" />}
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <label className="text-xs text-muted-foreground" htmlFor="ww-cutoff">Umbral</label>
            <input
              id="ww-cutoff"
              type="range"
              min={lo}
              max={hi}
              step={0.01}
              value={current}
              onChange={(e) => setCutoff(Number(e.target.value))}
              className="flex-1"
            />
            <span className="font-mono text-sm">{current.toFixed(2)}</span>
            {moved && (
              <button type="button" onClick={() => setCutoff(null)} className="text-xs text-muted-foreground underline">
                volver a {chosen?.toFixed(2)}
              </button>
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
                adivinable). {moved ? "El YAML incluye el umbral que has elegido con el deslizador." : ""}
              </p>
            </>
          ) : (
            <p className="text-xs text-muted-foreground">El servidor no ha devuelto la URL pública todavía.</p>
          )}
        </div>
      )}

      <details>
        <summary className="cursor-pointer text-xs text-muted-foreground">Log ({lines.length} líneas)</summary>
        <pre className="mt-2 max-h-80 overflow-auto rounded-md bg-black/40 p-2 text-[11px] leading-tight">{lines.join("\n")}</pre>
      </details>

      <ConfirmDialog
        open={confirm !== null}
        onOpenChange={(open) => !open && setConfirm(null)}
        title={confirm === "cancel" ? "Cancelar el entrenamiento" : "Borrar la palabra de activación"}
        description={
          confirm === "cancel"
            ? "Se para el contenedor y se libera la GPU."
            : "Se borran la carpeta del trabajo y sus ficheros; la URL de ESPHome dejará de funcionar. Tus grabaciones no se borran."
        }
        variant="danger"
        confirmLabel={confirm === "cancel" ? "Cancelar entrenamiento" : "Borrar"}
        onConfirm={() => confirm && void run(confirm)}
      />
    </div>
  )
}
