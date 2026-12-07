import { useEffect, useState } from "react"
import { Link } from "react-router"
import { Ban, BarChart3, Copy as CopyIcon, Info, Loader2, RotateCcw, Sparkles, Trash2 } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import type { TrainingDataset, TrainingJob } from "@/types"
import { ConfirmAction } from "./common/ConfirmAction"
import { CurveChart, seriesFromCurve } from "./common/CurveChart"
import { CopyButton } from "./common/fields"
import { LogViewer } from "./common/LogViewer"
import { MetricCards, type Metric } from "./common/MetricCards"
import { StageLadder } from "./common/StageLadder"
import { StatusBadge } from "./common/StatusBadge"
import { benchmarkUrl, cancelDescription, resumeDescription, usedConfig } from "./loraLogic"
import { ACTIVE_JOB, LORA_STAGES, elapsed, jobProgressPct, loraStageIndex } from "./trainingFormat"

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

const REPORT_KEYS: [string, string, (v: unknown) => string, string?][] = [
  ["train_loss", "Loss final", (v) => String(v), "Error medio en los datos de entrenamiento al acabar: más bajo = se ajusta más."],
  ["eval_loss", "Loss de evaluación", (v) => String(v), "Lo mismo en ejemplos reservados que no se entrenaron: si sube mientras la otra baja, se está sobreajustando."],
  ["peak_vram_gib", "Pico de VRAM", (v) => `${v} GiB`],
  ["train_s", "Entrenamiento", (v) => `${(Number(v) / 60).toFixed(1)} min`],
  ["load_s", "Carga del modelo", (v) => `${v} s`],
  ["gguf_mb", "LoRA GGUF", (v) => `${v} MiB`],
]

export function reportMetrics(job: TrainingJob): Metric[] {
  const report = job.report ?? {}
  const out: Metric[] = REPORT_KEYS.filter(([key]) => report[key] != null || (key === "gguf_mb" && job.artifacts?.gguf_mb)).map(
    ([key, label, fmt, hint]) => ({ label, value: fmt(key === "gguf_mb" ? job.artifacts?.gguf_mb : report[key]), hint }),
  )
  return [...out, ...reportFacts(report).map(([label, value]) => ({ label, value }))]
}

export function TrainingJobDetail({
  job,
  datasets = [],
  onChanged,
  onDuplicate,
}: {
  job: TrainingJob
  datasets?: TrainingDataset[]
  onChanged: () => void
  onDuplicate?: (job: TrainingJob) => void
}) {
  const [profileId, setProfileId] = useState("")
  const [busy, setBusy] = useState(false)
  const active = ACTIVE_JOB.includes(job.status)

  useEffect(() => {
    const model = (job.servedModelId ?? "").split("/").pop() ?? ""
    setProfileId(`${model}-${job.name}`.toLowerCase().replace(/[^a-z0-9._:-]+/g, "-").slice(0, 100))
  }, [job.id, job.name, job.servedModelId])

  const series = seriesFromCurve(job.curve)
  const pct = jobProgressPct(job)

  const createProfile = async () => {
    setBusy(true)
    try {
      const r = await api.training.jobs.createProfile(job.id, { profile_id: profileId })
      toast.success(`Perfil ${r.profileId} creado`)
      onChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo crear el perfil")
    } finally {
      setBusy(false)
    }
  }

  const act = async (what: "cancel" | "delete" | "resume") => {
    try {
      if (what === "cancel") await api.training.jobs.cancel(job.id)
      else if (what === "resume") {
        await api.training.jobs.resume(job.id)
        toast.success("Reanudando desde el checkpoint")
      } else await api.training.jobs.remove(job.id)
      onChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "Error")
    }
  }

  const artifacts = [
    ["LoRA GGUF", job.artifacts?.gguf],
    ["Adaptador (safetensors)", job.artifacts?.adapter],
  ].filter((a): a is [string, string] => typeof a[1] === "string" && !!a[1])

  return (
    <div className="space-y-4 rounded-lg border border-border bg-card p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="font-semibold">{job.name}</h3>
          <p className="text-xs text-muted-foreground">
            {job.baseModel} → {job.servedModelId ?? "sin modelo servido"} ·{" "}
            {job.target === "local" ? `GPU ${job.targetSpec.gpu}` : `Pod ${job.targetSpec.gpu_type_id ?? ""}`}
            {job.costPerHr ? ` · ${job.costPerHr.toFixed(2)} $/h` : ""}
            {job.createdAt ? ` · ${new Date(job.createdAt).toLocaleString()}` : ""}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge status={job.status} />
          {onDuplicate && (
            <button type="button" onClick={() => onDuplicate(job)} className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted">
              <CopyIcon size={12} /> Duplicar con cambios
            </button>
          )}
          {active ? (
            <ConfirmAction
              title="Cancelar el entrenamiento"
              description={cancelDescription(job)}
              confirmLabel="Cancelar entrenamiento"
              onConfirm={() => act("cancel")}
              className="inline-flex items-center gap-1 rounded-md border border-red-500/40 px-2 py-1 text-xs text-red-200 hover:bg-red-500/20"
            >
              <Ban size={12} /> Cancelar
            </ConfirmAction>
          ) : (
            <ConfirmAction
              title="Borrar el entrenamiento"
              description="Se borra la carpeta del trabajo. El LoRA copiado a models/loras y el perfil, si lo creaste, se quedan."
              confirmLabel="Borrar"
              onConfirm={() => act("delete")}
            >
              <Trash2 size={12} /> Borrar
            </ConfirmAction>
          )}
        </div>
      </div>

      {active && (
        <StageLadder stages={LORA_STAGES} current={loraStageIndex(job)} completed={false} active currentPct={job.status === "running" ? pct : null} />
      )}

      {(active || pct !== null) && (
        <div>
          <div className="mb-1 flex justify-between text-xs text-muted-foreground">
            <span>
              {job.phase ?? ""}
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

      <CurveChart series={series} height={224} />

      {job.artifacts?.checkpoint && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border px-3 py-2 text-xs">
          <span className="text-muted-foreground">
            Checkpoint en el hub: paso {job.artifacts.checkpoint.step} · {job.artifacts.checkpoint.mb} MiB ·{" "}
            {new Date(job.artifacts.checkpoint.at).toLocaleString()}
          </span>
          {(job.status === "failed" || job.status === "cancelled") && (
            <ConfirmAction
              title={job.target === "pod" ? "Reanudar en un pod nuevo" : "Reanudar el entrenamiento"}
              description={resumeDescription(job)}
              confirmLabel={job.target === "pod" ? "Lanzar el pod" : "Reanudar"}
              variant="default"
              onConfirm={() => act("resume")}
              className="inline-flex items-center gap-1 rounded-md bg-primary px-2 py-1 text-primary-foreground"
            >
              <RotateCcw size={12} /> Reanudar desde el paso {job.artifacts.checkpoint.step}
            </ConfirmAction>
          )}
        </div>
      )}

      {job.error && <pre className="whitespace-pre-wrap rounded-md bg-red-500/10 p-2 text-xs text-red-200">{job.error}</pre>}

      <MetricCards items={reportMetrics(job)} />

      {job.status === "completed" && (artifacts.length > 0 || job.artifacts?.gguf) && (
        <div className="space-y-2 rounded-md border border-border p-3">
          {artifacts.map(([label, path]) => (
            <div key={label} className="flex flex-wrap items-center gap-2 text-xs">
              <span className="text-muted-foreground">{label}:</span>
              <code className="min-w-0 flex-1 truncate rounded bg-black/40 px-2 py-1">{path}</code>
              <CopyButton text={path} label="Copiar ruta" />
            </div>
          ))}
          <p className="text-[11px] text-muted-foreground">
            Los ficheros están en el servidor (carpeta de entrenamientos); el servidor aún no ofrece descargarlos desde aquí.
          </p>
          {job.profileId ? (
            <div className="space-y-2 text-sm">
              <div className="flex flex-wrap items-center gap-2">
                <span>Servido como perfil <span className="font-mono">{job.profileId}</span>.</span>
                <Link to={benchmarkUrl(job.profileId)} className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted">
                  <BarChart3 size={12} /> Medir en Benchmarks
                </Link>
              </div>
              <p className="flex items-start gap-1.5 text-xs text-muted-foreground">
                <Info size={13} className="mt-0.5 shrink-0" />
                Solo los administradores lo ven hasta que le des acceso a un grupo en{" "}
                <Link to="/groups" className="underline">Grupos</Link>.
              </p>
            </div>
          ) : job.artifacts?.gguf ? (
            <div className="flex flex-wrap items-center gap-2">
              <label className="sr-only" htmlFor={`profile-${job.id}`}>Id del perfil</label>
              <input id={`profile-${job.id}`} className="min-w-64 flex-1 rounded-md border border-border bg-background px-2 py-1 text-sm" value={profileId} onChange={(e) => setProfileId(e.target.value)} />
              <button type="button" disabled={busy || !profileId} onClick={() => void createProfile()} className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:opacity-50">
                {busy ? <Loader2 size={14} className="animate-spin" /> : <Sparkles size={14} />} Crear perfil con el LoRA
              </button>
            </div>
          ) : null}
        </div>
      )}

      <details>
        <summary className="cursor-pointer text-xs text-muted-foreground">Configuración usada</summary>
        <div className="mt-2">
          <MetricCards items={usedConfig(job, datasets)} />
        </div>
      </details>

      <LogViewer load={() => api.training.jobs.log(job.id, 300).then((r) => r.lines)} active={active} sourceKey={job.id} />
    </div>
  )
}
