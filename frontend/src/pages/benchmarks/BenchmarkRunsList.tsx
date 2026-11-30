import { useState, type ReactNode } from "react"
import { ChevronDown, ChevronRight, Clock3, Cloud, Server } from "lucide-react"
import type { BenchmarkRun, BenchmarkRunStatus } from "@/types"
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

export function BenchmarkRunsList({ runs, renderRun }: { runs: BenchmarkRun[]; renderRun: (run: BenchmarkRun) => ReactNode }) {
  const groups = groupRuns(runs)
  const [open, setOpen] = useState<Set<string>>(() => new Set(groups.filter((group) => group.active).map((group) => group.id)))
  const toggle = (id: string) => setOpen((current) => {
    const next = new Set(current)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    return next
  })

  return (
    <div className="overflow-hidden rounded-xl border border-border bg-card">
      <div className="hidden grid-cols-[18px_110px_minmax(150px,0.9fr)_minmax(260px,2fr)_minmax(160px,1fr)_80px] gap-3 border-b border-border bg-muted/30 px-3 py-2 text-[11px] text-muted-foreground lg:grid">
        <span /><span>Fecha</span><span>Máquina</span><span>Pruebas</span><span>Modelos</span><span className="text-right">Duración</span>
      </div>
      {groups.map((group) => {
        const isOpen = open.has(group.id)
        const where = machine(group)
        const names = models(group)
        const totals = isOpen ? usage(group) : []
        return (
          <div key={group.id} className="border-b border-border/60 last:border-b-0">
            <button
              type="button"
              onClick={() => toggle(group.id)}
              aria-expanded={isOpen}
              className={`grid w-full grid-cols-[18px_minmax(0,1fr)] gap-3 px-3 py-2.5 text-left text-xs hover:bg-muted/30 lg:grid-cols-[18px_110px_minmax(150px,0.9fr)_minmax(260px,2fr)_minmax(160px,1fr)_80px] ${group.active ? "bg-sky-500/5" : ""}`}
            >
              <span className="pt-0.5 text-muted-foreground">{isOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}</span>
              <span className="text-muted-foreground">{new Date(group.createdAt).toLocaleString("es-ES", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" })}</span>
              <span className="min-w-0">
                <span className="flex items-center gap-1 truncate font-mono" title={where.label}>{where.pod ? <Cloud size={11} /> : <Server size={11} />}{where.label}</span>
                {where.cloud && <span className="block truncate text-[11px] text-muted-foreground" title={where.cloud}>{where.cloud}</span>}
              </span>
              <span className="flex flex-wrap gap-1.5">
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
              <span className="min-w-0 truncate font-mono text-muted-foreground" title={names.join("\n")}>
                {names.slice(0, 2).join(", ")}{names.length > 2 ? ` +${names.length - 2}` : ""}
              </span>
              <span className="flex items-center justify-end gap-1 text-muted-foreground"><Clock3 size={11} />{span(group)}</span>
            </button>
            {isOpen && <div className="space-y-3 border-t border-border/60 bg-background/40 p-3">{totals.length > 0 && <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground" aria-label="Totales de los intentos terminados">{totals.map(total => <span key={total}>{total}</span>)}</div>}
              {group.runs.map((run) => <div key={run.id}>{renderRun(run)}</div>)}</div>}
          </div>
        )
      })}
    </div>
  )
}
