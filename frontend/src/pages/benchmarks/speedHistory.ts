import type { BenchmarkAttempt, BenchmarkRun } from "@/types"
import { parseBenchmarkResults } from "./resultAdapters"
import { splitBackendPrefix } from "./modelRanking"

export interface SpeedObservation {
  key: string
  configuration: string
  model: string
  profile: string
  host: string
  hardware: string
  backend: string
  suite: string
  generation: number | null
  batches: Record<number, Record<string, number>>
  attempt: BenchmarkAttempt
}

function hardwareLabel(attempt: BenchmarkAttempt): string {
  const { hardware, provider } = attempt.environment
  if (provider) return "Hardware del proveedor sin informar"
  const overrides = attempt.environment.model?.snapshot?.loadOverrides
  const gpuLayers = overrides?.gpuLayers ?? overrides?.gpu_layers
  if (gpuLayers === 0) return "CPU"
  if (hardware?.source === "hub") return "Hardware remoto sin verificar"
  const cards = (hardware?.gpus ?? []).map(card => {
    const vram = card.totalVramMb ? ` · ${Math.round(card.totalVramMb / 1024)} GB` : ""
    return `${card.name ?? "GPU sin identificar"}${vram}`
  }).sort()
  const groups = Array.from(new Set(cards)).map(card => {
    const quantity = cards.filter(value => value === card).length
    return quantity > 1 ? `${quantity} × ${card}` : card
  })
  return groups.join(" + ") || "Hardware sin informar"
}

function hostLabel(attempt: BenchmarkAttempt): string {
  const { hardware, node, provider } = attempt.environment
  if (provider) return provider.name
  if (hardware?.source === "hub" && node?.name) return node.name
  return hardware?.nodes?.map(value => value === "local" ? "Hub" : value).join(" + ")
    || node?.name || "Host sin informar"
}

function median(values: number[]): number | null {
  const ordered = [...values].sort((a, b) => a - b)
  const middle = Math.floor(ordered.length / 2)
  if (!ordered.length) return null
  return ordered.length % 2 ? ordered[middle] : (ordered[middle - 1] + ordered[middle]) / 2
}

export function speedObservations(runs: BenchmarkRun[]): SpeedObservation[] {
  return runs.flatMap(run => run.attempts.flatMap(attempt => {
    if (run.scoringIssue || attempt.status !== "completed") return []
    const result = attempt.result ?? run.result[attempt.model]
    if (!result) return []
    const embeddings = run.app === "ocabra" && run.suite === "velocidad_embeddings"
    const dedicated = ["ocabra", "api"].includes(run.app) && run.suite === "velocidad"
    const legacyKey = run.app === "corrala" ? "decode_tok_s_p50" : "speed_tok_s"
    const rows = parseBenchmarkResults({ [attempt.model]: result })
    const generation = median(rows.flatMap(row => row.metrics.flatMap(metric =>
      metric.key === (embeddings ? "embedding_tokens_s" : dedicated ? "decode_tok_s" : legacyKey)
        && typeof metric.value === "number" ? [metric.value] : [],
    )).slice(0, dedicated || embeddings ? 1 : undefined))
    const batches: SpeedObservation["batches"] = {}
    for (const row of rows) {
      if (typeof row.raw.concurrency !== "number" || !row.scope.startsWith("×")) continue
      batches[row.raw.concurrency] = Object.fromEntries(row.metrics.flatMap(metric =>
        typeof metric.value === "number" ? [[metric.key, metric.value]] : [],
      ))
    }
    if (generation == null && !Object.keys(batches).length) return []
    const provider = attempt.environment.provider
    const [prefix, model] = provider ? [null, attempt.model] : splitBackendPrefix(attempt.model)
    const backend = attempt.environment.model?.backends?.join(" + ") || prefix || "Backend sin informar"
    const host = hostLabel(attempt)
    const hardware = hardwareLabel(attempt)
    const suite = embeddings ? "Embeddings" : dedicated ? "Velocidad"
      : run.app === "corrala" ? "Corrala · histórico" : "Escriba · histórico"
    const configuration = JSON.stringify([attempt.model, host, hardware, provider?.id ?? backend, suite])
    return [{ key: attempt.id, configuration, model, profile: attempt.model, host, hardware,
      backend, suite, generation, batches, attempt }]
  })).sort((left, right) => right.attempt.startedAt.localeCompare(left.attempt.startedAt))
}

export function latestSpeedRows(rows: SpeedObservation[]): SpeedObservation[] {
  const seen = new Set<string>()
  return rows.filter(row => {
    if (seen.has(row.configuration)) return false
    seen.add(row.configuration)
    return true
  })
}
