import { useState, type ReactNode } from "react"
import { Activity, ChevronDown, ChevronRight, Cloud, Layers3, Server } from "lucide-react"
import type { BenchmarkRun, BenchmarkRunStatus } from "@/types"
import { estimateBenchmarkRemaining, formatEstimatedDuration } from "./benchmarkEstimate"
import { formatMetric, parseBenchmarkResults } from "./resultAdapters"
import { preferredMetric } from "./BenchmarkResultsDashboard"
import { benchmarkSuiteLabel } from "./benchmarkLabels"

const ACTIVE: BenchmarkRunStatus[] = ["queued", "running", "pausing", "paused", "cancelling"]

const STATUS_DOT: Record<string, string> = {
  completed: "bg-emerald-400",
  failed: "bg-red-400",
  cancelled: "bg-muted-foreground",
  running: "bg-sky-400 animate-pulse",
  queued: "bg-sky-400/60",
  paused: "bg-amber-400",
  pausing: "bg-amber-400",
  cancelling: "bg-amber-400",
}
const STATUS_TEXT: Record<string, string> = {
  completed: "completada",
  failed: "fallida",
  cancelled: "cancelada",
  running: "en curso",
  queued: "en cola",
  paused: "pausada",
  pausing: "pausando",
  cancelling: "cancelando",
}

export interface RunGroup {
  id: string
  runs: BenchmarkRun[]
  createdAt: string
  active: boolean
}

export interface RunGroupSummary {
  status: BenchmarkRunStatus | "mixed"
  statusLabel: string
  completedRuns: number
  totalRuns: number
  completedUnits: number
  totalUnits: number
  percent: number
  remainingSeconds: number | null
}

/** Runs of the same battery together (one machine, several tests), newest first. */
export function groupRuns(runs: BenchmarkRun[]): RunGroup[] {
  const groups = new Map<string, BenchmarkRun[]>()
  runs.forEach((run) => {
    const key = run.batchId ?? run.id
    groups.set(key, [...(groups.get(key) ?? []), run])
  })
  return [...groups.entries()].map(([id, items]) => {
    const ordered = [...items].sort((left, right) => left.createdAt.localeCompare(right.createdAt) || left.app.localeCompare(right.app))
    return {
      id,
      runs: ordered,
      createdAt: ordered[0].createdAt,
      active: ordered.some((run) => ACTIVE.includes(run.status)),
    }
  }).sort((left, right) => Number(right.active) - Number(left.active) || right.createdAt.localeCompare(left.createdAt))
}

/** The result worth showing in the row: the test's main metric when it measured one model. */
/** Main metric of each test, the one the comparison uses. */
const HEADLINE_KEYS: Record<string, string[]> = {
  ifeval: ["strict_prompt_accuracy"],
  bfcl: ["simple_accuracy", "non_live_accuracy"],
  corrala: ["pass_rate", "primary_rate"],
  fulcrum: ["capability_rate", "perfect_rate"],
  escriba: ["coverage"],
}

export function headline(run: BenchmarkRun): string | null {
  const profiles = Object.keys(run.result)
  if (profiles.length === 0) return null
  if (profiles.length > 1) return `${profiles.length} modelos`
  const rows = parseBenchmarkResults(run.result)
  const scoped = run.app === "corrala" ? rows.filter((row) => row.scope.startsWith("Global")).concat(rows) : rows
  const metrics = scoped.flatMap((row) => row.metrics)
  const keys = HEADLINE_KEYS[run.app]
  if (keys) {
    const found = keys.map((key) => metrics.find((item) => item.key === key && typeof item.value === "number")).find(Boolean)
    if (found) return formatMetric(found)
    if (run.app === "escriba") return "sin nota"
  }
  const key = preferredMetric(metrics)
  const metric = metrics.find((item) => item.key === key)
  return metric ? formatMetric(metric) : null
}

function span(group: RunGroup): string {
  const starts = group.runs.flatMap((run) => run.startedAt ? [new Date(run.startedAt).getTime()] : [])
  const ends = group.runs.flatMap((run) => run.finishedAt ? [new Date(run.finishedAt).getTime()] : [])
  if (starts.length === 0) return "—"
  const end = ends.length === group.runs.length ? Math.max(...ends) : Date.now()
  const minutes = Math.max(0, Math.round((end - Math.min(...starts)) / 60_000))
  return minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`
}

function machine(group: RunGroup): { label: string; pod: boolean; cloud: string | null } {
  const run = group.runs[0]
  const attempt = group.runs.flatMap((item) => item.attempts).reverse().find((item) => item.environment?.node || item.environment?.hardware)
  const cloud = attempt?.environment?.node?.cloud
  const gpus = attempt?.environment?.hardware?.gpus ?? []
  const gpu = cloud?.gpuTypeId ?? (gpus.length ? gpus.map((item) => item.name).filter(Boolean).join(" + ") : null)
  // Una ejecución restaurada o reanudada puede no llevar el nodo; su intento sí.
  const node = run.node ?? attempt?.environment?.node?.name ?? null
  return { label: run.app === "api" || run.providerId ? attempt?.environment.provider?.name ?? "API externa" : node ?? (run.cloud ? "pod" : "hub"), pod: Boolean(cloud || run.cloud), cloud: gpu ? `${gpu}${cloud?.cloudType ? ` · ${cloud.cloudType === "SECURE" ? "Secure" : "Community"}` : ""}` : null }
}

function models(group: RunGroup): string[] {
  return Array.from(new Set(group.runs.flatMap((run) => run.models)))
}

/** Aggregate progress of a battery in comparable test × model work units. */
export function groupSummary(group: RunGroup, history: BenchmarkRun[]): RunGroupSummary {
  const totalUnits = group.runs.reduce((sum, run) => sum + run.models.length, 0)
  const completedUnits = group.runs.reduce((sum, run) => {
    if (run.status === "completed") return sum + run.models.length
    const completed = Math.min(run.currentModelIndex, run.models.length)
    const partial = run.currentModel && run.testProgress?.total
      ? Math.min(1, run.testProgress.completed / run.testProgress.total)
      : 0
    return sum + Math.min(run.models.length, completed + partial)
  }, 0)
  const completedRuns = group.runs.filter((run) => run.status === "completed").length
  const remaining = group.runs.flatMap((run) => {
    const estimate = estimateBenchmarkRemaining(history, run)
    return estimate ? [estimate.totalSeconds] : []
  })
  const statuses = new Set(group.runs.map((run) => run.status))
  let status: RunGroupSummary["status"] = "mixed"
  if (group.runs.every((run) => run.status === "completed")) status = "completed"
  else if (statuses.has("cancelling")) status = "cancelling"
  else if (statuses.has("running")) status = "running"
  else if (statuses.has("pausing")) status = "pausing"
  else if (statuses.has("paused")) status = "paused"
  else if (statuses.has("queued")) status = "queued"
  else if (statuses.has("failed")) status = "failed"
  else if (statuses.has("cancelled")) status = "cancelled"
  return {
    status,
    statusLabel: status === "mixed" ? "Finalizada con incidencias" : STATUS_TEXT[status] ?? status,
    completedRuns,
    totalRuns: group.runs.length,
    completedUnits,
    totalUnits,
    percent: totalUnits ? Math.round((completedUnits / totalUnits) * 100) : 0,
    remainingSeconds: remaining.length ? remaining.reduce((sum, seconds) => sum + seconds, 0) : null,
  }
}

function usage(group: RunGroup): string[] {
  const done = group.runs.flatMap(run => run.attempts).filter(attempt => attempt.finishedAt)
  const rows = done.map(attempt => attempt.environment.requests)
  const fields = [
    ["elapsedMs", "s de ejecución", 1000],
    ["requestTimeMs", "s acumulados de petición", 1000],
    ["computeTimeMs", "s de prefill + generación", 1000],
    ["gpuEnergyWh", "Wh estimados de GPU", 1],
    ["inputTokens", "tokens entrada", 1],
    ["outputTokens", "tokens salida", 1],
  ] as const
  return fields.flatMap(([key, label, divisor]) => {
    const reported = rows.flatMap(row => row?.[key] != null && (key === "elapsedMs" || key === "gpuEnergyWh" || row.count !== 0) ? [row[key]] : [])
    if (!reported.length) return []
    const partial = reported.length < rows.length
      || ((key === "inputTokens" || key === "outputTokens") && rows.some(row => (row?.tokenCoverage ?? 0) < (row?.count ?? 0) && row?.tokenCoverage != null))
    const amount = (reported.reduce((sum, value) => sum + value, 0) / divisor).toLocaleString(undefined, { maximumFractionDigits: divisor === 1000 || key === "gpuEnergyWh" ? 1 : 0 })
    return [`${amount} ${label}${partial ? " (parcial)" : ""}`]
  })
}

function statusTone(status: RunGroupSummary["status"]): string {
  if (status === "completed") return "border-emerald-500/40 bg-emerald-500/10 text-emerald-400"
  if (status === "failed") return "border-red-500/40 bg-red-500/10 text-red-400"
  if (["paused", "pausing", "cancelling"].includes(status)) return "border-amber-500/40 bg-amber-500/10 text-amber-300"
  if (status === "cancelled" || status === "mixed") return "border-border bg-muted text-muted-foreground"
  return "border-sky-500/40 bg-sky-500/10 text-sky-300"
}

export function BenchmarkRunsList({ runs, history = runs, renderRun }: { runs: BenchmarkRun[]; history?: BenchmarkRun[]; renderRun: (run: BenchmarkRun) => ReactNode }) {
  const groups = groupRuns(runs)
  const [open, setOpen] = useState<Set<string>>(() => new Set())
  const toggle = (id: string) => setOpen((current) => {
    const next = new Set(current)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    return next
  })

  return (
    <div className="space-y-3">
      {groups.map((group) => {
        const isOpen = open.has(group.id)
        const where = machine(group)
        const names = models(group)
        const totals = usage(group)
        const summary = groupSummary(group, history)
        return (
          <article key={group.id} className={`overflow-hidden rounded-xl border bg-card shadow-sm ${group.active ? "border-sky-500/30" : "border-border"}`}>
            <button
              type="button"
              onClick={() => toggle(group.id)}
              aria-expanded={isOpen}
              className={`w-full space-y-3 p-4 text-left hover:bg-muted/20 ${group.active ? "bg-sky-500/[0.04]" : ""}`}
            >
              <span className="flex flex-wrap items-start justify-between gap-3">
                <span className="flex min-w-0 items-start gap-2">
                  <span className="mt-1 text-muted-foreground">{isOpen ? <ChevronDown size={16} /> : <ChevronRight size={16} />}</span>
                  <span className="min-w-0">
                    <span className="flex flex-wrap items-center gap-2">
                      <span className={`rounded-full border px-2 py-0.5 text-xs font-medium ${statusTone(summary.status)}`}><span className={`mr-1.5 inline-block h-1.5 w-1.5 rounded-full ${STATUS_DOT[summary.status] ?? "bg-muted-foreground"}`} />{summary.statusLabel}</span>
                      <span className="text-xs text-muted-foreground">{new Date(group.createdAt).toLocaleString("es-ES", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" })}</span>
                    </span>
                    <span className="mt-1.5 flex items-center gap-1.5 text-sm font-medium" title={where.label}>{where.pod ? <Cloud size={14} /> : <Server size={14} />}{where.label}{where.cloud && <span className="font-normal text-muted-foreground">· {where.cloud}</span>}</span>
                  </span>
                </span>
                <span className="grid grid-cols-2 gap-x-5 gap-y-1 text-right text-xs sm:grid-cols-4">
                  <span><span className="block font-semibold text-foreground">{summary.completedRuns}/{summary.totalRuns}</span><span className="text-muted-foreground">pruebas</span></span>
                  <span><span className="block font-semibold text-foreground">{Math.floor(summary.completedUnits)}/{summary.totalUnits}</span><span className="text-muted-foreground">trabajos</span></span>
                  <span><span className="block font-semibold text-foreground">{span(group)}</span><span className="text-muted-foreground">transcurrido</span></span>
                  <span><span className="block font-semibold text-foreground">{summary.remainingSeconds === null ? "—" : `≈ ${formatEstimatedDuration(summary.remainingSeconds)}`}</span><span className="text-muted-foreground">restante</span></span>
                </span>
              </span>

              <span className="block">
                <span className="mb-1.5 flex items-center justify-between text-xs"><span className="flex items-center gap-1.5 font-medium"><Activity size={13} />Progreso total</span><span className="font-mono tabular-nums text-muted-foreground">{summary.percent} %</span></span>
                <span className="block h-2 overflow-hidden rounded-full bg-muted"><span className={`block h-full rounded-full transition-[width] ${summary.status === "failed" ? "bg-red-500" : summary.status === "completed" ? "bg-emerald-500" : "bg-sky-500"}`} style={{ width: `${summary.percent}%` }} /></span>
              </span>

              <span className="flex flex-wrap items-center gap-1.5">
                {group.runs.map((run) => {
                  const value = run.status === "completed" ? headline(run) : null
                  return (
                    <span key={run.id} className="inline-flex items-center gap-1.5 rounded border border-border bg-background px-1.5 py-0.5" title={`${run.app} · ${run.suite} · ${STATUS_TEXT[run.status] ?? run.status}${run.error ? `\n${run.error}` : ""}`}>
                      <span className={`h-1.5 w-1.5 rounded-full ${STATUS_DOT[run.status] ?? "bg-muted-foreground"}`} />
                      <span>{benchmarkSuiteLabel(run.app, run.suite)}</span>
                      {value && <span className="font-mono text-muted-foreground">{value}</span>}
                      {!value && run.status !== "completed" && <span className="text-muted-foreground">{STATUS_TEXT[run.status] ?? run.status}</span>}
                    </span>
                  )
                })}
              </span>
              <span className="flex flex-wrap items-center justify-between gap-2 border-t border-border/60 pt-2 text-xs text-muted-foreground">
                <span className="flex min-w-0 items-center gap-1.5"><Layers3 size={13} /><span className="truncate font-mono" title={names.join("\n")}>{names.slice(0, 3).join(", ")}{names.length > 3 ? ` +${names.length - 3}` : ""}</span></span>
                {totals.length > 0 && <span className="flex flex-wrap justify-end gap-x-3">{totals.slice(0, 3).map(total => <span key={total}>{total}</span>)}</span>}
              </span>
            </button>
            {isOpen && <div className="space-y-3 border-t border-border/60 bg-background/40 p-3">{totals.length > 0 && <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground" aria-label="Totales de los intentos terminados">{totals.map(total => <span key={total}>{total}</span>)}</div>}
              {group.runs.map((run) => <div key={run.id}>{renderRun(run)}</div>)}</div>}
          </article>
        )
      })}
    </div>
  )
}
