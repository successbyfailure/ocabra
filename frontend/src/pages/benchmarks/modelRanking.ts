import type { BenchmarkAttempt, BenchmarkRun } from "@/types"
import { parseBenchmarkResults, type BenchmarkMetric } from "./resultAdapters"

export type RankingDimension = "ifeval" | "bfcl" | "corrala" | "fulcrum" | "escriba" | "mapa"
export type RankingFactor = RankingDimension | "speed"
export type RankingProfileId = "balanced" | "agents" | "text" | "speed" | "custom"

export type RankingWeights = Record<RankingFactor, number>

export interface RankingProfile {
  id: Exclude<RankingProfileId, "custom">
  label: string
  description: string
  weights: RankingWeights
}

export interface RankingFilters {
  ocabraVersion: string
  hardware: string
}

/** One test of one model: the value shown and where it was measured. */
export interface RankingCell {
  dimension: RankingDimension
  /** 0..1, the value the score uses. */
  quality: number
  /** What the cell says, e.g. "92 %" or "0,4 perfectas". */
  label: string
  /** Name of the metric behind ``quality``. */
  metric: string
  /** Extra detail for the tooltip (loose IFEval, Fulcrum breakdown…). */
  detail: string[]
  runId: string
  suite: string
  createdAt: string
  node: string | null
  hardware: string
  version: string
  /** A newer run of this test exists for the model but gave no score. */
  newerWithoutScore: string | null
}

export interface RankingSource {
  dimension: RankingDimension
  runId: string
  app: string
  suite: string
  revision: string
  createdAt: string
  quality: number
  node: string | null
  hardware: string
}

export interface ModelRankingRow {
  id: string
  /** Model name without the backend prefix (``gemma4:26b``). */
  model: string
  /** Name the runs used (``llama_cpp/gemma4:26b`` or ``gemma4:26b``). */
  profile: string
  backend: string
  score: number
  /** Weighted quality over the five tests, missing ones count as 0 (0..100). */
  quality: number
  /** Mean of the measured tests only (0..100). */
  measuredQuality: number
  /** Decode tokens/s measured (Corrala, else Escriba), on ``speedHardware``. */
  speedTokS: number | null
  speedHardware: string | null
  /** ``speedTokS`` relative to the fastest row (0..100). */
  speed: number
  /** Share of requests without error in the measured attempts (0..100). */
  reliability: number
  coverage: number
  dimensions: RankingDimension[]
  cells: Partial<Record<RankingDimension, RankingCell>>
  eligible: boolean
  versions: string[]
  /** Pruebas cuya única nota es de una versión anterior del benchmark (no cuentan). */
  outdated: Partial<Record<RankingDimension, OutdatedVersion>>
  hardware: string[]
  /** Cuantizaciones medidas (GGUF); más de una = notas de pesos distintos. */
  quantizations: string[]
  nodes: string[]
  sources: RankingSource[]
  contributions: Record<RankingFactor, number>
}

interface Observation {
  identity: string
  model: string
  profile: string
  backend: string
  dimension: RankingDimension
  run: BenchmarkRun
  attempt?: BenchmarkAttempt
  quality: number
  label: string
  metric: string
  detail: string[]
  speedTokS: number | null
  reliability: number
  version: string
  hardware: string
}

export const QUALITY_DIMENSIONS: RankingDimension[] = ["ifeval", "bfcl", "corrala", "fulcrum", "escriba", "mapa"]
export const DIMENSION_LABELS: Record<RankingDimension, string> = {
  ifeval: "IFEval",
  bfcl: "BFCL",
  corrala: "Corrala",
  fulcrum: "Fulcrum",
  escriba: "Escriba",
  mapa: "Mapa",
}
export const DIMENSION_HELP: Record<RankingDimension, string> = {
  ifeval: "Cumplimiento de instrucciones verificables (strict, 50 casos: ±4 puntos es ruido).",
  bfcl: "Llamadas a funciones bien formadas (simple_python, 400 casos).",
  corrala: "Tareas reales de agente: enrutado, triaje, bucles (tasa de aprobados).",
  fulcrum: "Orquestar varias sesiones de agentes muchos turnos (5 repeticiones).",
  escriba: "Extraer actas de una transcripción (media de cobertura y precisión).",
  mapa: "JSON, cálculo, contexto largo real, estado conversacional, seguridad agéntica y robustez en español.",
}
/** Minimum tests measured to enter the classification. */
export const MIN_DIMENSIONS = 3
const UNKNOWN_BACKEND = "backend no informado"
const BACKEND_PREFIXES = ["llamacpp_mks", "llama_cpp", "ollama", "vllm", "sglang", "bitnet"]

export const RANKING_PROFILES: RankingProfile[] = [
  {
    id: "balanced",
    label: "Equilibrado",
    description: "Las seis dimensiones pesan igual; la velocidad cuenta un poco.",
    weights: { ifeval: 15, bfcl: 15, corrala: 15, fulcrum: 15, escriba: 15, mapa: 15, speed: 10 },
  },
  {
    id: "agents",
    label: "Agentes",
    description: "Orquestación, tareas de agente y llamadas a funciones.",
    weights: { ifeval: 8, bfcl: 22, corrala: 22, fulcrum: 25, escriba: 5, mapa: 13, speed: 5 },
  },
  {
    id: "text",
    label: "Texto e instrucciones",
    description: "Seguir instrucciones y redactar a partir de documentos.",
    weights: { ifeval: 25, bfcl: 5, corrala: 8, fulcrum: 5, escriba: 27, mapa: 20, speed: 10 },
  },
  {
    id: "speed",
    label: "Velocidad",
    description: "Calidad suficiente y, sobre todo, tokens por segundo (depende del hardware donde se midió).",
    weights: { ifeval: 10, bfcl: 10, corrala: 10, fulcrum: 10, escriba: 10, mapa: 10, speed: 40 },
  },
]

export const DEFAULT_CUSTOM_WEIGHTS: RankingWeights = {
  ifeval: 15, bfcl: 15, corrala: 15, fulcrum: 15, escriba: 15, mapa: 15, speed: 10,
}

function clamp(value: number): number {
  return Math.max(0, Math.min(1, value))
}

function pct(value: number): string {
  return `${Math.round(value * 100)} %`
}

function dimensionFor(run: BenchmarkRun): RankingDimension | null {
  if (run.suite.startsWith("criba")) return null
  if (run.app === "corrala" && run.suite === "llm") return "corrala"
  if (run.app === "escriba" && run.suite === "llm") return "escriba"
  if (run.app === "bfcl") return "bfcl"
  if (run.app === "ifeval") return "ifeval"
  if (run.app === "fulcrum" && run.suite === "orquestacion") return "fulcrum"
  if (run.app === "ocabra" && run.suite === "capacidades") return "mapa"
  return null
}

function latestAttempt(run: BenchmarkRun, profile: string): BenchmarkAttempt | undefined {
  return [...run.attempts].reverse().find((attempt) => (
    attempt.status === "completed"
    && (attempt.model === profile || attempt.environment.model?.profile === profile)
  ))
}

/**
 * La nota de ``run.result[profile]`` es la de su último intento completado: si
 * ese intento está marcado como no válido (errores del proveedor, respuestas
 * cortadas por el tope…), la ejecución no cuenta para ese modelo y el ranking
 * usa la medida válida anterior.
 */
function invalidForProfile(run: BenchmarkRun, profile: string): boolean {
  return Boolean(latestAttempt(run, profile)?.scoringIssue)
}

/** ``llama_cpp/gemma4:26b`` -> ``["llama_cpp", "gemma4:26b"]``. */
export function splitBackendPrefix(profile: string): [string | null, string] {
  const slash = profile.indexOf("/")
  if (slash > 0) {
    const prefix = profile.slice(0, slash)
    if (BACKEND_PREFIXES.includes(prefix)) return [prefix, profile.slice(slash + 1)]
  }
  return [null, profile]
}

function attemptBackend(attempt: BenchmarkAttempt | undefined, profile: string): string {
  const recorded = attempt?.environment.model?.backends?.join("+")
  if (recorded) return recorded
  return splitBackendPrefix(profile)[0] ?? UNKNOWN_BACKEND
}

/** Límite de potencia si no es el de fábrica: una 3090 a 305 W (el hub) no
 * rinde como una a 350 W (un pod). Sin datos de la máquina, nada. */
export function powerLimitLabel(attempt: BenchmarkAttempt | undefined, index: number): string | null {
  const gpu = attempt?.environment.model?.snapshot?.machine?.gpus?.find((item) => item.index === index)
  if (!gpu?.powerLimitW) return null
  if (gpu.powerDefaultLimitW && Math.abs(gpu.powerLimitW - gpu.powerDefaultLimitW) < 1) return null
  return `${Math.round(gpu.powerLimitW)} W`
}

/** Cuantización de los pesos medidos (de la cabecera GGUF), o null si no consta. */
export function attemptQuantization(attempt: BenchmarkAttempt | undefined): string | null {
  return attempt?.environment.model?.snapshot?.weights?.quantization ?? null
}

function attemptHardware(attempt: BenchmarkAttempt | undefined): string {
  if (attempt?.environment.provider) return attempt.environment.provider.name
  const gpus = attempt?.environment.hardware?.gpus ?? []
  if (gpus.length === 0) return "GPU no informada"
  const names = gpus.map((gpu) => {
    const power = powerLimitLabel(attempt, gpu.index)
    return `${gpu.name || `GPU ${gpu.index}`}${power ? ` (${power})` : ""}`
  }).join(" + ")
  // Una misma GPU en Community y en Secure Cloud no es el mismo hardware
  // (vecinos, red, disco): en pods se separan.
  const cloud = attempt?.environment.node?.cloud?.cloudType
  return cloud ? `${names} · ${cloud === "SECURE" ? "Secure" : "Community"} Cloud` : names
}

function attemptVersion(attempt: BenchmarkAttempt | undefined): string {
  return attempt?.environment.software?.ocabra || "versión no informada"
}

function numericMetric(metrics: BenchmarkMetric[], keys: string[]): BenchmarkMetric | undefined {
  for (const key of keys) {
    const found = metrics.find((metric) => metric.key === key && typeof metric.value === "number")
    if (found) return found
  }
  return undefined
}

function value(metrics: BenchmarkMetric[], key: string): number | null {
  const found = numericMetric(metrics, [key])?.value
  return typeof found === "number" ? found : null
}

function harmonicMean(left: number, right: number): number {
  return left > 0 && right > 0 ? (2 * left * right) / (left + right) : 0
}

interface Measured {
  quality: number
  label: string
  metric: string
  detail: string[]
}

function observationQuality(run: BenchmarkRun, profile: string, dimension: RankingDimension): Measured | null {
  const result = run.result[profile]
  if (!result) return null
  const rows = parseBenchmarkResults({ [profile]: result })
  if (rows.length === 0) return null
  const all = rows.flatMap((row) => row.metrics)

  if (dimension === "mapa") {
    const found = numericMetric(all, ["overall_accuracy"])
    if (typeof found?.value !== "number") return null
    const detailKeys = [
      "structured_output_accuracy", "quantitative_reasoning_accuracy",
      "long_context_reasoning_accuracy", "conversational_state_accuracy",
      "agentic_security_accuracy", "spanish_robustness_accuracy",
    ]
    return {
      quality: clamp(found.value), label: pct(found.value), metric: found.label,
      detail: detailKeys.flatMap(key => {
        const item = numericMetric(all, [key])
        return typeof item?.value === "number" ? [`${item.label} ${pct(item.value)}`] : []
      }),
    }
  }

  if (dimension === "corrala") {
    const global = rows.find((row) => row.scope.startsWith("Global")) ?? rows[0]
    const found = numericMetric(global.metrics, ["pass_rate", "primary_rate"])
    if (typeof found?.value !== "number") return null
    const errors = value(global.metrics, "errors")
    return {
      quality: clamp(found.value), label: pct(found.value), metric: found.label,
      detail: errors ? [`${errors} errores`] : [],
    }
  }
  if (dimension === "escriba") {
    const values = rows.flatMap((row) => {
      const coverage = value(row.metrics, "coverage")
      const precision = value(row.metrics, "precision")
      if (coverage !== null && precision !== null) {
        return [{ score: harmonicMean(clamp(coverage), clamp(precision)), coverage, precision }]
      }
      // El modelo contestó pero sin un JSON con claims (p. ej. agotó el tope
      // razonando): fallo del modelo, puntúa 0. Un error HTTP o sin embeddings
      // es infraestructura y se queda sin nota.
      const groups = Object.values((row.raw?.quality ?? {}) as Record<string, Record<string, unknown>>)
      const failed = groups.length > 0 && groups.every((group) => group && group.valid_json === false && !group.error)
      return failed ? [{ score: 0, coverage: 0, precision: 0 }] : []
    })
    if (values.length === 0) return null
    const mean = values.reduce((sum, item) => sum + item.score, 0) / values.length
    return {
      quality: mean, label: pct(mean), metric: "Cobertura × precisión",
      detail: values.map((item) => `cobertura ${pct(item.coverage)} · precisión ${pct(item.precision)}`),
    }
  }
  if (dimension === "fulcrum") {
    const found = numericMetric(all, ["capability_rate", "perfect_rate"])
    if (typeof found?.value !== "number") return null
    const perfect = value(all, "perfect_rate")
    const complete = value(all, "completo_rate")
    const queue = value(all, "cola_rate")
    return {
      quality: clamp(found.value), label: pct(found.value), metric: found.label,
      detail: [
        perfect !== null ? `perfectas ${pct(perfect)}` : null,
        complete !== null ? `completas ${pct(complete)}` : null,
        queue !== null ? `cola ${pct(queue)}` : null,
      ].filter((item): item is string => item !== null),
    }
  }
  // BFCL: la métrica principal que declara el runner. En simple_python,
  // non_live_accuracy promedia categorías que no se midieron (sale ~0,08).
  const declared = typeof result.primary_metric === "string" ? [result.primary_metric] : []
  const keys = dimension === "bfcl"
    ? run.suite === "simple_python"
      ? [...declared, "simple_accuracy"]
      : [...declared, "non_live_accuracy", "simple_accuracy", "multiple_accuracy"]
    : ["strict_prompt_accuracy", "strict_instruction_accuracy", "loose_prompt_accuracy"]
  const found = numericMetric(all, keys)
  if (typeof found?.value !== "number") return null
  const loose = dimension === "ifeval" ? value(all, "loose_prompt_accuracy") : null
  return {
    quality: clamp(found.value), label: pct(found.value), metric: found.label,
    detail: loose !== null ? [`loose ${pct(loose)}`] : [],
  }
}

/** Decode tokens/s: comparable across tests, unlike latency (depends on the prompt). */
function speedTokS(run: BenchmarkRun, profile: string, dimension: RankingDimension): number | null {
  if (dimension !== "corrala" && dimension !== "escriba") return null
  const result = run.result[profile]
  if (!result) return null
  const metrics = parseBenchmarkResults({ [profile]: result }).flatMap((row) => row.metrics)
  const found = numericMetric(metrics, dimension === "corrala" ? ["decode_tok_s_p50"] : ["quality_tok_s", "speed_tok_s"])
  return typeof found?.value === "number" && found.value > 0 ? found.value : null
}

function attemptReliability(attempt: BenchmarkAttempt | undefined): number {
  if (!attempt) return 1
  const count = attempt.environment.requests?.count ?? 0
  const errors = attempt.environment.requests?.errors ?? 0
  if (attempt.status !== "completed") return 0
  return count > 0 ? clamp(1 - errors / count) : 1
}

/** ``model::backend::dimension`` -> date of the newest run that gave no score. */
type Unscored = Map<string, string>
/** Celda con nota de una versión anterior del benchmark: no compara con la actual. */
export interface OutdatedVersion { measured: string; current: string }
type Outdated = Map<string, OutdatedVersion & { createdAt: string }>

/** Un benchmark tiene una versión de casos y puntuación por app (por suite en las de oCabra). */
function versionFamily(run: BenchmarkRun): string {
  return ["ocabra", "api"].includes(run.app) ? `${run.app}/${run.suite}` : run.app
}

/**
 * La versión vigente de cada benchmark: la de la medida válida más reciente que
 * la publique. Las notas de otras versiones no se comparan (política de Corrala:
 * «sólo comparar baterías con la misma versión»).
 */
function currentBenchmarkVersions(runs: BenchmarkRun[]): Map<string, string> {
  const current = new Map<string, string>()
  for (const run of [...runs].sort((a, b) => b.createdAt.localeCompare(a.createdAt))) {
    if (run.scoringIssue) continue
    const family = versionFamily(run)
    if (current.has(family)) continue
    for (const profile of Object.keys(run.result ?? {})) {
      const attempt = latestAttempt(run, profile)
      if (attempt && !attempt.scoringIssue && attempt.benchmarkVersion) {
        current.set(family, attempt.benchmarkVersion)
        break
      }
    }
  }
  return current
}

/** Versión medida si no es la vigente de su benchmark; null si compara. */
function staleVersion(run: BenchmarkRun, attempt: BenchmarkAttempt | undefined, current: Map<string, string>): OutdatedVersion | null {
  const vigente = current.get(versionFamily(run))
  const measured = attempt?.benchmarkVersion ?? null
  return vigente && measured !== vigente ? { measured: measured ?? "sin versión", current: vigente } : null
}

function observations(
  runs: BenchmarkRun[],
  filters: RankingFilters,
  unscored: Unscored = new Map(),
  outdated: Outdated = new Map(),
): Observation[] {
  const result: Observation[] = []
  const current = currentBenchmarkVersions(runs)
  // Una nota invalidada por un fallo conocido del arnés no compara con nada.
  // El muestreo del fabricante es otra condición de medida: no se mezcla.
  // Por intento, no por ejecución: una ejecución de varios modelos que falla
  // por uno conserva las notas válidas de los demás (run.result solo guarda
  // las de intentos completados).
  runs.filter((run) => !run.scoringIssue && run.sampling !== "recommended" && Object.keys(run.result ?? {}).length > 0).forEach((run) => {
    const dimension = dimensionFor(run)
    if (!dimension) return
    Object.keys(run.result).forEach((profile) => {
      if (invalidForProfile(run, profile)) return
      const attempt = latestAttempt(run, profile)
      const version = attemptVersion(attempt)
      const hardware = attemptHardware(attempt)
      if (filters.ocabraVersion && version !== filters.ocabraVersion) return
      if (filters.hardware && hardware !== filters.hardware) return
      const measured = observationQuality(run, profile, dimension)
      const backend = attemptBackend(attempt, profile)
      // El nodo donde se midió es un dato de la medida, no otro modelo: un
      // pod nuevo por batería partía cada modelo en varias filas.
      const model = attempt?.environment.provider ? profile : splitBackendPrefix(profile)[1]
      const identity = `${model}::${attempt?.environment.provider?.id ?? backend}`
      const stale = staleVersion(run, attempt, current)
      if (stale) {
        const key = `${identity}::${dimension}`
        if ((outdated.get(key)?.createdAt ?? "") < run.createdAt) outdated.set(key, { ...stale, createdAt: run.createdAt })
        return
      }
      if (measured === null) {
        // Se ve en la celda: si no, la nota antigua parecía la actual.
        const key = `${identity}::${dimension}`
        if ((unscored.get(key) ?? "") < run.createdAt) unscored.set(key, run.createdAt)
        return
      }
      result.push({
        identity,
        model,
        profile,
        backend,
        dimension,
        run,
        attempt,
        ...measured,
        // Coincidió con tráfico de usuarios que no competía: la nota vale,
        // la velocidad medida no.
        speedTokS: attempt?.environment.externalTraffic?.speedReliable === false
          ? null
          : speedTokS(run, profile, dimension),
        reliability: attemptReliability(attempt),
        version,
        hardware,
      })
    })
  })

  // Resultados antiguos sin backend: si el modelo solo tiene uno conocido, es ese.
  const knownBackends = new Map<string, Set<string>>()
  result.forEach((item) => {
    if (item.backend === UNKNOWN_BACKEND) return
    const values = knownBackends.get(item.model) ?? new Set<string>()
    values.add(item.backend)
    knownBackends.set(item.model, values)
  })
  result.forEach((item) => {
    const candidates = knownBackends.get(item.model)
    if (item.backend !== UNKNOWN_BACKEND || !candidates) return
    // Con varios, el de llama.cpp de la casa (el que sirve el nombre a secas).
    const chosen = candidates.size === 1 ? [...candidates][0] : candidates.has("llamacpp_mks") ? "llamacpp_mks" : null
    if (!chosen) return
    item.backend = chosen
    item.identity = `${item.model}::${item.backend}`
  })
  return result
}

function preferredSuite(dimension: RankingDimension, suite: string): number {
  if (dimension === "bfcl") return suite === "core" ? 2 : 1
  if (dimension === "ifeval") return suite === "full" ? 2 : 1
  return 1
}

function latestByDimension(items: Observation[]): Observation[] {
  const selected = new Map<RankingDimension, Observation>()
  items.forEach((item) => {
    const current = selected.get(item.dimension)
    if (!current) {
      selected.set(item.dimension, item)
      return
    }
    const suiteDelta = preferredSuite(item.dimension, item.run.suite) - preferredSuite(current.dimension, current.run.suite)
    if (suiteDelta > 0 || (suiteDelta === 0 && item.run.createdAt > current.run.createdAt)) {
      selected.set(item.dimension, item)
    }
  })
  return [...selected.values()]
}

export function normalizeWeights(weights: RankingWeights): RankingWeights {
  const entries = Object.entries(weights) as Array<[RankingFactor, number]>
  const total = entries.reduce((sum, [, weight]) => sum + Math.max(0, weight), 0) || 1
  return Object.fromEntries(entries.map(([key, weight]) => [key, Math.max(0, weight) / total])) as RankingWeights
}

function deploymentMetrics(runs: BenchmarkRun[], suite: string, key: string, filters: RankingFilters) {
  const latest = new Map<string, { value: number, hardware: string, profile: string }>()
  const current = currentBenchmarkVersions(runs)
  for (const run of [...runs].sort((a, b) => b.createdAt.localeCompare(a.createdAt))) {
    if (run.scoringIssue || run.sampling === "recommended" || !["ocabra", "api"].includes(run.app) || run.suite !== suite) continue
    for (const [profile, result] of Object.entries(run.result)) {
      if (invalidForProfile(run, profile)) continue
      const attempt = latestAttempt(run, profile)
      if (staleVersion(run, attempt, current)) continue
      const hardware = attemptHardware(attempt)
      if (filters.hardware && hardware !== filters.hardware || filters.ocabraVersion && attemptVersion(attempt) !== filters.ocabraVersion) continue
      const model = attempt?.environment.provider ? profile : splitBackendPrefix(profile)[1]
      const id = model + "::" + (attempt?.environment.provider?.id ?? attemptBackend(attempt, profile))
      const measured = parseBenchmarkResults({ [profile]: result })[0]?.metrics.find(m => m.key === key)?.value
      if (!latest.has(id) && typeof measured === "number") latest.set(id, { value: measured, hardware, profile })
    }
  }
  return latest
}

export function capabilityRows(runs: BenchmarkRun[], rows: ModelRankingRow[]) {
  const filters = { hardware: "", ocabraVersion: "" }
  const retrieval = deploymentMetrics(runs, "documentos", "retrieval_accuracy", filters)
  const grounded = deploymentMetrics(runs, "fuentes", "grounded_accuracy", filters)
  const abstention = deploymentMetrics(runs, "fuentes", "abstention_accuracy", filters)
  const mapMetrics = [
    "structured_output_accuracy", "quantitative_reasoning_accuracy",
    "long_context_reasoning_accuracy", "conversational_state_accuracy",
    "agentic_security_accuracy", "spanish_robustness_accuracy",
  ].map(key => deploymentMetrics(runs, "capacidades", key, filters))
  const profiles = new Map([
    ...retrieval, ...grounded, ...abstention, ...mapMetrics.flatMap(values => [...values]),
  ].map(([id, value]) => [id, value.profile]))
  const ranked = new Map(rows.map(row => [row.id, row]))
  for (const row of rows) profiles.set(row.id, row.profile)
  return [...profiles].map(([id, profile]) => {
    const cells = ranked.get(id)?.cells
    return { id, profile, values: [
      cells?.escriba?.quality, retrieval.get(id)?.value, cells?.ifeval?.quality,
      cells?.fulcrum?.quality, cells?.bfcl?.quality, grounded.get(id)?.value, abstention.get(id)?.value,
      ...mapMetrics.map(values => values.get(id)?.value),
    ] }
  })
}

export function buildModelRanking(
  runs: BenchmarkRun[],
  weights: RankingWeights,
  filters: RankingFilters = { ocabraVersion: "", hardware: "" },
): ModelRankingRow[] {
  const normalized = normalizeWeights(weights)
  const grouped = new Map<string, Observation[]>()
  const unscored: Unscored = new Map()
  const outdated: Outdated = new Map()
  observations(runs, filters, unscored, outdated).forEach((item) => grouped.set(item.identity, [...(grouped.get(item.identity) ?? []), item]))

  const speedRuns = deploymentMetrics(runs, "velocidad", "decode_tok_s", filters)
  const partial = [...grouped.entries()].map(([id, allItems]) => {
    const items = latestByDimension(allItems)
    const dedicated = speedRuns.get(id)
    const speedSource = dedicated ? { speedTokS: dedicated.value, hardware: dedicated.hardware } : items.find((item) => item.dimension === "corrala" && item.speedTokS !== null)
      ?? items.find((item) => item.speedTokS !== null)
    const cells: Partial<Record<RankingDimension, RankingCell>> = {}
    items.forEach((item) => {
      cells[item.dimension] = {
        dimension: item.dimension,
        quality: item.quality,
        label: item.label,
        metric: item.metric,
        detail: item.detail,
        runId: item.run.id,
        suite: item.run.suite,
        createdAt: item.run.createdAt,
        node: item.run.node ?? null,
        hardware: item.hardware,
        version: item.version,
        newerWithoutScore: (() => {
          const newer = unscored.get(`${item.identity}::${item.dimension}`)
            ?? unscored.get(`${item.model}::backend no informado::${item.dimension}`)
          return newer && newer > item.run.createdAt ? newer : null
        })(),
      }
    })
    const first = items[0]
    return { id, items, cells, first, speedSource }
  })

  const fastest = Math.max(0, ...partial.map((row) => row.speedSource?.speedTokS ?? 0))
  const qualityWeight = QUALITY_DIMENSIONS.reduce((sum, dimension) => sum + normalized[dimension], 0)

  const ranking = partial.map(({ id, items, cells, first, speedSource }) => {
    const dimensions = QUALITY_DIMENSIONS.filter((dimension) => cells[dimension])
    const speed = speedSource?.speedTokS && fastest > 0 ? speedSource.speedTokS / fastest : 0
    const contributions = Object.fromEntries([
      ...QUALITY_DIMENSIONS.map((dimension) => [dimension, (cells[dimension]?.quality ?? 0) * normalized[dimension]]),
      ["speed", speed * normalized.speed],
    ]) as Record<RankingFactor, number>
    const qualityPoints = QUALITY_DIMENSIONS.reduce((sum, dimension) => sum + contributions[dimension], 0)
    const measured = dimensions.map((dimension) => cells[dimension]?.quality ?? 0)
    return {
      id,
      model: first.model,
      profile: first.profile,
      backend: first.backend,
      score: Object.values(contributions).reduce((sum, item) => sum + item, 0) * 100,
      quality: qualityWeight > 0 ? (qualityPoints / qualityWeight) * 100 : 0,
      measuredQuality: measured.length > 0 ? (measured.reduce((sum, item) => sum + item, 0) / measured.length) * 100 : 0,
      speedTokS: speedSource?.speedTokS ?? null,
      speedHardware: speedSource?.hardware ?? null,
      speed: speed * 100,
      reliability: (items.reduce((sum, item) => sum + item.reliability, 0) / items.length) * 100,
      coverage: dimensions.length / QUALITY_DIMENSIONS.length,
      dimensions,
      cells,
      eligible: dimensions.length >= MIN_DIMENSIONS,
      versions: Array.from(new Set(items.map((item) => item.version))),
      outdated: Object.fromEntries(
        QUALITY_DIMENSIONS.flatMap((dimension) => {
          if (cells[dimension]) return []
          const found = outdated.get(`${id}::${dimension}`)
          return found ? [[dimension, { measured: found.measured, current: found.current }]] : []
        }),
      ) as Partial<Record<RankingDimension, OutdatedVersion>>,
      hardware: Array.from(new Set(items.map((item) => item.hardware))),
      quantizations: Array.from(new Set(items.map((item) => attemptQuantization(item.attempt)).filter((item): item is string => Boolean(item)))),
      nodes: Array.from(new Set(items.map((item) => item.attempt?.environment.provider?.name ?? item.run.node ?? "hub"))),
      sources: items.map((item) => ({
        dimension: item.dimension,
        runId: item.run.id,
        app: item.run.app,
        suite: item.run.suite,
        revision: item.run.revision,
        createdAt: item.run.createdAt,
        quality: item.quality * 100,
        node: item.run.node ?? null,
        hardware: item.hardware,
      })),
      contributions,
    } satisfies ModelRankingRow
  })
  return ranking.sort((left, right) => Number(right.eligible) - Number(left.eligible) || right.score - left.score || left.model.localeCompare(right.model))
}

export function rankingFilterOptions(runs: BenchmarkRun[]): { versions: string[]; hardware: string[] } {
  const attempts = runs.flatMap((run) => run.attempts).filter((attempt) => attempt.status === "completed")
  return {
    versions: Array.from(new Set(attempts.map(attemptVersion).filter((item) => item !== "versión no informada"))).sort().reverse(),
    hardware: Array.from(new Set(attempts.map(attemptHardware).filter((item) => item !== "GPU no informada"))).sort(),
  }
}

/** Models measured with more than one backend, for the side-by-side view. */
export function backendComparison(rows: ModelRankingRow[]): Array<{ model: string; rows: ModelRankingRow[] }> {
  const byModel = new Map<string, ModelRankingRow[]>()
  rows.forEach((row) => byModel.set(row.model, [...(byModel.get(row.model) ?? []), row]))
  return [...byModel.entries()]
    .filter(([, items]) => items.length > 1)
    .map(([model, items]) => ({
      model,
      rows: [...items].sort((left, right) => backendOrder(left.backend) - backendOrder(right.backend)),
    }))
    .sort((left, right) => left.model.localeCompare(right.model))
}

const BACKEND_ORDER = ["llamacpp_mks", "llama_cpp", "ollama"]

export function backendOrder(backend: string): number {
  const index = BACKEND_ORDER.indexOf(backend)
  return index === -1 ? BACKEND_ORDER.length : index
}
