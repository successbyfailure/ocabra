import { useEffect, useState } from "react"
import { Link } from "react-router"
import { Ban, BarChart3, Loader2, RotateCcw, Sparkles, Trash2 } from "lucide-react"
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"
import { toast } from "sonner"
import { api } from "@/api/client"
import { ConfirmDialog } from "@/components/common/ConfirmDialog"
import type { TrainingJob } from "@/types"
import { ACTIVE_JOB, StatusBadge, elapsed, jobProgressPct } from "./trainingFormat"

/** Puntos de la gráfica: loss de entrenamiento y de evaluación por paso. */
export function curveRows(curve: TrainingJob["curve"]): { step: number; loss?: number; eval_loss?: number }[] {
  const rows = new Map<number, { step: number; loss?: number; eval_loss?: number }>()
  for (const [step, value] of curve?.loss ?? []) rows.set(step, { ...rows.get(step), step, loss: value })
  for (const [step, value] of curve?.eval_loss ?? []) rows.set(step, { ...rows.get(step), step, eval_loss: value })
  return [...rows.values()].sort((a, b) => a.step - b.step)
}

const num = (v: unknown, digits = 0) => (typeof v === "number" ? v.toLocaleString(undefined, { maximumFractionDigits: digits }) : "—")

/** Lo que sirve para estimar el siguiente entrenamiento: velocidad, tokens y coste. */
export function reportFacts(report: Record<string, unknown>): [string, string][] {
  const t = (report.throughput ?? {}) as Record<string, unknown>
  const tokens = (report.tokens ?? {}) as Record<string, unknown>
  const versions = (report.versions ?? {}) as Record<string, string>
  const out: [string, string][] = []
  if (t.tokens_per_s != null) out.push(["Velocidad", `${num(t.tokens_per_s)} tokens/s`])
  if (t.s_per_step != null) out.push(["Por paso", `${num(t.s_per_step, 2)} s`])
  if (tokens.input_tokens != null) out.push(["Tokens del dataset", num(tokens.input_tokens)])
  if (tokens.trained_tokens != null) out.push(["Tokens que se entrenan", num(tokens.trained_tokens)])
  if (report.cost_usd != null) out.push(["Coste del pod", `${num(report.cost_usd, 2)} $ (${num(report.pod_hours, 2)} h)`])
  const smoke = report.smoke as { ok?: boolean | null; error?: string; modes?: Record<string, { ok: number; total: number }>; cases?: { case: string; thinking: boolean; problems: string[] }[] } | undefined
  if (smoke) out.push(["Prueba tras entrenar", smokeText(smoke)])
  const v = ["torch", "transformers", "trl", "unsloth"].filter((k) => versions[k]).map((k) => `${k} ${versions[k]}`)
  if (v.length) out.push(["Versiones", v.join(" · ")])
  return out
}

/** «sin pensar 4/4 · pensando 2/4 (parallel: empty_thought…)» — la prueba de train.py. */
export function smokeText(smoke: { ok?: boolean | null; error?: string; modes?: Record<string, { ok: number; total: number }>; cases?: { case: string; thinking: boolean; problems: string[] }[] }): string {
  if (smoke.error) return `no se pudo hacer: ${smoke.error}`
  const names: Record<string, string> = { plain: "sin pensar", thinking: "pensando" }
  const modes = Object.entries(smoke.modes ?? {}).map(([k, m]) => `${names[k] ?? k} ${m.ok}/${m.total}`)
  const failed = (smoke.cases ?? []).filter((c) => c.problems.length).map((c) => `${c.case}${c.thinking ? " (pensando)" : ""}: ${c.problems.join(", ")}`)
  return [modes.join(" · "), ...failed].filter(Boolean).join(" — ")
}

/** «faltan 3 h 10 min · ~0,85 $ hasta ahora» mientras entrena. */
export function liveEstimate(job: TrainingJob, now = Date.now()): string | null {
  const parts: string[] = []
  const eta = job.progress?.eta_s
  if (typeof eta === "number" && job.status === "running") {
    const minutes = Math.round(eta / 60)
    parts.push(`faltan ${minutes >= 60 ? `${Math.floor(minutes / 60)} h ${minutes % 60} min` : `${minutes} min`}`)
  }
  if (job.target === "pod" && job.costPerHr && job.startedAt) {
    const hours = ((job.finishedAt ? Date.parse(job.finishedAt) : now) - Date.parse(job.startedAt)) / 3_600_000
    if (hours > 0) parts.push(`~${(hours * job.costPerHr).toFixed(2)} $ hasta ahora`)
  }
  return parts.length ? parts.join(" · ") : null
}

const REPORT_KEYS: [string, string, (v: unknown) => string][] = [
  ["train_loss", "Loss final", (v) => String(v)],
  ["eval_loss", "Loss de evaluación", (v) => String(v)],
  ["peak_vram_gib", "Pico de VRAM", (v) => `${v} GiB`],
  ["train_s", "Entrenamiento", (v) => `${(Number(v) / 60).toFixed(1)} min`],
  ["load_s", "Carga del modelo", (v) => `${v} s`],
  ["gguf_mb", "LoRA GGUF", (v) => `${v} MiB`],
]

export function TrainingJobDetail({ job, onChanged }: { job: TrainingJob; onChanged: () => void }) {
  const [lines, setLines] = useState<string[]>([])
  const [profileId, setProfileId] = useState("")
  const [busy, setBusy] = useState(false)
  const [confirm, setConfirm] = useState<"cancel" | "delete" | null>(null)
  const active = ACTIVE_JOB.includes(job.status)

  useEffect(() => {
    let alive = true
    const load = () =>
      api.training.jobs
        .log(job.id, 200)
        .then((r) => alive && setLines(r.lines))
        .catch(() => undefined)
    void load()
    const timer = active ? window.setInterval(load, 5000) : undefined
    return () => {
      alive = false
      if (timer) window.clearInterval(timer)
    }
  }, [job.id, active])

  useEffect(() => {
    const model = (job.servedModelId ?? "").split("/").pop() ?? ""
    setProfileId(`${model}-${job.name}`.toLowerCase().replace(/[^a-z0-9._:-]+/g, "-").slice(0, 100))
  }, [job.id, job.name, job.servedModelId])

  const rows = curveRows(job.curve)
  const pct = jobProgressPct(job)
  const report = job.report ?? {}

  const createProfile = async () => {
    setBusy(true)
    try {
      const r = await api.training.jobs.createProfile(job.id, { profile_id: profileId })
      toast.success(`Perfil ${r.profileId} creado: dale acceso en Grupos para usarlo sin ser admin`)
      onChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo crear el perfil")
    } finally {
      setBusy(false)
    }
  }

  const run = async (what: "cancel" | "delete") => {
    try {
      if (what === "cancel") await api.training.jobs.cancel(job.id)
      else await api.training.jobs.remove(job.id)
      onChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "Error")
    }
  }

  return (
    <div className="space-y-4 rounded-lg border border-border bg-card p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="font-semibold">{job.name}</h3>
          <p className="text-xs text-muted-foreground">
            {job.baseModel} → {job.servedModelId ?? "sin modelo servido"} ·{" "}
            {job.target === "local" ? `GPU ${job.targetSpec.gpu}` : `Pod ${job.targetSpec.gpu_type_id ?? ""} (${job.targetSpec.cloud ?? ""})`}
            {job.costPerHr ? ` · ${job.costPerHr.toFixed(2)} $/h` : ""}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <StatusBadge status={job.status} />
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

      {(active || pct !== null) && (
        <div>
          <div className="mb-1 flex justify-between text-xs text-muted-foreground">
            <span>
              {job.phase ?? job.status}
              {job.progress?.step != null && job.progress?.total_steps ? ` · paso ${job.progress.step}/${job.progress.total_steps}` : ""}
              {job.progress?.loss != null ? ` · loss ${job.progress.loss.toFixed(4)}` : ""}
              {job.progress?.vram_gib != null ? ` · ${job.progress.vram_gib} GiB` : ""}
            </span>
            <span>{[liveEstimate(job), elapsed(job.startedAt, job.finishedAt)].filter(Boolean).join(" · ")}</span>
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-muted">
            <div className="h-full bg-primary transition-all" style={{ width: `${pct ?? 0}%` }} />
          </div>
        </div>
      )}

      {rows.length > 1 && (
        <div className="h-56">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={rows} margin={{ top: 5, right: 10, bottom: 5, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
              <XAxis dataKey="step" fontSize={11} />
              <YAxis fontSize={11} domain={["auto", "auto"]} />
              <Tooltip />
              <Legend />
              <Line type="monotone" dataKey="loss" name="loss" stroke="#60a5fa" dot={false} isAnimationActive={false} />
              <Line type="monotone" dataKey="eval_loss" name="eval" stroke="#f59e0b" connectNulls isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {job.artifacts?.checkpoint && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border px-3 py-2 text-xs">
          <span className="text-muted-foreground">
            Checkpoint en el hub: paso {job.artifacts.checkpoint.step} · {job.artifacts.checkpoint.mb} MiB ·{" "}
            {new Date(job.artifacts.checkpoint.at).toLocaleString()}
          </span>
          {(job.status === "failed" || job.status === "cancelled") && (
            <button
              type="button"
              onClick={() =>
                void api.training.jobs
                  .resume(job.id)
                  .then(() => {
                    toast.success("Reanudando desde el checkpoint")
                    onChanged()
                  })
                  .catch((e: unknown) => toast.error(e instanceof Error ? e.message : "No se pudo reanudar"))
              }
              className="inline-flex items-center gap-1 rounded-md bg-primary px-2 py-1 text-primary-foreground"
            >
              <RotateCcw size={12} /> Reanudar desde el paso {job.artifacts.checkpoint.step}
            </button>
          )}
        </div>
      )}

      {job.error && <pre className="whitespace-pre-wrap rounded-md bg-red-500/10 p-2 text-xs text-red-200">{job.error}</pre>}

      <div className="grid gap-2 text-xs sm:grid-cols-3">
        {REPORT_KEYS.filter(([key]) => report[key] != null || (key === "gguf_mb" && job.artifacts?.gguf_mb)).map(([key, text, fmt]) => (
          <div key={key} className="rounded-md bg-muted/30 px-2 py-1.5">
            <p className="text-muted-foreground">{text}</p>
            <p className="font-mono">{fmt(key === "gguf_mb" ? job.artifacts?.gguf_mb : report[key])}</p>
          </div>
        ))}
      </div>

      {reportFacts(report).length > 0 && (
        <div className="grid gap-2 text-xs sm:grid-cols-3">
          {reportFacts(report).map(([text, value]) => (
            <div key={text} className="rounded-md bg-muted/30 px-2 py-1.5">
              <p className="text-muted-foreground">{text}</p>
              <p className="font-mono">{value}</p>
            </div>
          ))}
        </div>
      )}

      {job.status === "completed" && job.artifacts?.gguf && (
        <div className="space-y-2 rounded-md border border-border p-3">
          <p className="text-xs text-muted-foreground">LoRA: <span className="font-mono">{job.artifacts.gguf}</span></p>
          {job.profileId ? (
            <div className="flex flex-wrap items-center gap-2 text-sm">
              <span>Servido como perfil <span className="font-mono">{job.profileId}</span>.</span>
              <Link to="/benchmarks" className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted">
                <BarChart3 size={12} /> Medirlo en Benchmarks
              </Link>
            </div>
          ) : (
            <div className="flex flex-wrap items-center gap-2">
              <input className="min-w-64 flex-1 rounded-md border border-border bg-background px-2 py-1 text-sm" value={profileId} onChange={(e) => setProfileId(e.target.value)} />
              <button type="button" disabled={busy || !profileId} onClick={() => void createProfile()} className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:opacity-50">
                {busy ? <Loader2 size={14} className="animate-spin" /> : <Sparkles size={14} />} Crear perfil con el LoRA
              </button>
            </div>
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
        title={confirm === "cancel" ? "Cancelar el entrenamiento" : "Borrar el entrenamiento"}
        description={
          confirm === "cancel"
            ? job.target === "pod"
              ? "Se termina el pod y se pierde lo entrenado hasta ahora."
              : "Se para el contenedor y se libera la GPU; se pierde lo entrenado hasta ahora."
            : "Se borra la carpeta del trabajo. El LoRA copiado a models/loras y el perfil, si lo creaste, se quedan."
        }
        variant="danger"
        confirmLabel={confirm === "cancel" ? "Cancelar entrenamiento" : "Borrar"}
        onConfirm={() => confirm && void run(confirm)}
      />
    </div>
  )
}
