import type { BenchmarkCloudSpec, BenchmarkRun } from "@/types"

export type EstimateConfidence = "high" | "medium" | "low"
export type EstimateSource = "model_history" | "scaled_model_history" | "performance" | "suite_history" | "scaled_suite_history" | "fallback"

export interface ModelTimeEstimate {
  model: string
  seconds: number
  lowerSeconds: number
  upperSeconds: number
  confidence: EstimateConfidence
  source: EstimateSource
  samples: number
}

export interface BenchmarkTimeEstimate {
  seconds: number
  lowerSeconds: number
  upperSeconds: number
  setupSeconds: number
  confidence: EstimateConfidence
  historicalModels: number
  models: ModelTimeEstimate[]
}

export interface BenchmarkRemainingEstimate {
  currentSeconds: number | null
  totalSeconds: number
  confidence: EstimateConfidence
}

const FALLBACK_SECONDS: Record<string, number> = {
  "corrala/llm": 8 * 60,
  "bfcl/simple_python": 20 * 60,
  "bfcl/core": 90 * 60,
  "ifeval/quick": 15 * 60,
  "ifeval/full": 100 * 60,
  "fulcrum/orquestacion": 60 * 60,
  "escriba/llm": 3 * 60,
  "escriba/stt": 12 * 60,
  "escriba/stt_diarization": 40 * 60,
  "escriba/embeddings": 10 * 60,
  "ocabra/velocidad_embeddings": 3 * 60,
}

const CORRALA_CASES: Record<string, number> = {
  quick: 34,
  standard: 54,
  full: 83,
  final: 249,
}

const IFEVAL_CASES: Record<string, number> = { quick: 50, full: 541 }

function median(values: number[]): number {
  if (values.length === 0) return 0
  const sorted = [...values].sort((left, right) => left - right)
  const middle = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 0 ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle]
}

function durationSeconds(startedAt: string, finishedAt: string | null): number | null {
  if (!finishedAt) return null
  const seconds = (new Date(finishedAt).getTime() - new Date(startedAt).getTime()) / 1_000
  return Number.isFinite(seconds) && seconds > 0 ? seconds : null
}

function argsKey(args: string[]): string {
  return JSON.stringify(args)
}

function corralaProfile(args: string[]): string {
  const index = args.indexOf("--profile")
  return index >= 0 ? args[index + 1] ?? "standard" : "standard"
}

function workloadScale(
  sourceApp: string,
  sourceSuite: string,
  sourceArgs: string[],
  targetApp: string,
  targetSuite: string,
  targetArgs: string[],
): number | null {
  if (sourceApp !== targetApp) return null
  if (sourceApp === "corrala" && sourceSuite === "llm" && targetSuite === "llm") {
    const sourceCases = CORRALA_CASES[corralaProfile(sourceArgs)]
    const targetCases = CORRALA_CASES[corralaProfile(targetArgs)]
    return sourceCases && targetCases ? targetCases / sourceCases : null
  }
  if (sourceApp === "ifeval") {
    const sourceCases = IFEVAL_CASES[sourceSuite]
    const targetCases = IFEVAL_CASES[targetSuite]
    return sourceCases && targetCases ? targetCases / sourceCases : null
  }
  return null
}

function modelRunSample(run: BenchmarkRun, model: string): number[] {
  const attempts = run.attempts
    .filter((attempt) => attempt.model === model)
    .sort((left, right) => left.attemptNumber - right.attemptNumber)
  let completedIndex = -1
  attempts.forEach((attempt, index) => {
    if (attempt.status === "completed") completedIndex = index
  })
  if (completedIndex < 0) return []
  let chainStart = 0
  attempts.slice(0, completedIndex).forEach((attempt, index) => {
    if (attempt.status === "contaminated") chainStart = index + 1
  })
  const chain = attempts.slice(chainStart, completedIndex + 1)
  const requestCounts = chain.map((attempt) => attempt.environment.requests?.count)
  if (requestCounts.every((count) => count !== undefined) && requestCounts.reduce((sum, count) => sum + (count ?? 0), 0) === 0) {
    return []
  }
  const seconds = chain.reduce((sum, attempt) => (
    sum + (durationSeconds(attempt.startedAt, attempt.finishedAt) ?? 0)
  ), 0)
  return seconds > 0 ? [seconds] : []
}

function ranges(seconds: number, confidence: EstimateConfidence): [number, number] {
  if (confidence === "high") return [seconds * 0.85, seconds * 1.2]
  if (confidence === "medium") return [seconds * 0.7, seconds * 1.4]
  return [seconds * 0.5, seconds * 1.8]
}

type Destination = { providerId?: string | null; node?: string | null; cloud?: BenchmarkCloudSpec | null; app?: string }

export function matchesBenchmarkDestination(run: BenchmarkRun, target: Destination): boolean {
  const provider = (item: Destination) => item.providerId ?? (item.app === "api" ? "00000000-0000-0000-0000-000000000001" : null)
  if (provider(run) || provider(target)) return provider(run) === provider(target)
  if (target.cloud || run.cloud) {
    return Boolean(target.cloud && run.cloud && target.cloud.gpu_count === run.cloud.gpu_count
      && target.cloud.gpu_type_ids.join(",") === run.cloud.gpu_type_ids.join(","))
  }
  return (run.node ?? "") === (target.node ?? "")
}

function calibratedSamples(runs: BenchmarkRun[], exact: BenchmarkRun[], model: string, args: string[], app: string): number[] {
  const index = args.indexOf("--concurrency")
  const concurrent = args.find(arg => arg.startsWith("--concurrency="))?.split("=")[1]
  const level = ["bfcl", "ifeval"].includes(app) ? Number(concurrent ?? (index >= 0 ? args[index + 1] : 4)) : 1
  const times = new Map<string, number>()
  for (const run of runs) {
    if (run.suite !== "velocidad" || run.status !== "completed" || run.scoringIssue) continue
    for (const [profile, result] of Object.entries(run.result)) {
      if (times.has(profile) || !Array.isArray(result.parallel_batches)) continue
      const elapsed = result.parallel_batches.find(batch => batch?.concurrency === level)?.batch_elapsed_s
      if (typeof elapsed === "number" && elapsed > 0) times.set(profile, elapsed)
    }
  }
  const measured = times.get(model)
  if (!measured) return []
  return exact.flatMap(run => run.models.flatMap(candidate => {
    const reference = times.get(candidate)
    return reference ? modelRunSample(run, candidate).map(duration => duration * measured / reference) : []
  }))
}

function modelEstimate(
  runs: BenchmarkRun[],
  app: string,
  suite: string,
  suiteArgs: string[],
  model: string,
): ModelTimeEstimate {
  const historical = runs.filter((run) => run.status !== "queued" && run.status !== "cancelled")
  const exactRuns = historical.filter((run) => (
    run.app === app && run.suite === suite && argsKey(run.suiteArgs) === argsKey(suiteArgs)
  ))
  const direct = exactRuns.flatMap((run) => modelRunSample(run, model))
  let seconds: number
  let confidence: EstimateConfidence
  let source: EstimateSource
  let samples: number

  if (direct.length > 0) {
    seconds = median(direct)
    confidence = direct.length >= 2 ? "high" : "medium"
    source = "model_history"
    samples = direct.length
  } else {
    const scaledModel = historical.flatMap((run) => {
      const scale = workloadScale(run.app, run.suite, run.suiteArgs, app, suite, suiteArgs)
      return scale === null ? [] : modelRunSample(run, model).map((value) => value * scale)
    })
    if (scaledModel.length > 0) {
      seconds = median(scaledModel)
      confidence = "medium"
      source = "scaled_model_history"
      samples = scaledModel.length
    } else {
      const suiteSamples = exactRuns.flatMap((run) => run.models.flatMap((candidate) => modelRunSample(run, candidate)))
      const calibrated = calibratedSamples(historical, exactRuns, model, suiteArgs, app)
      if (calibrated.length > 0) {
        seconds = median(calibrated)
        confidence = "low"
        source = "performance"
        samples = calibrated.length
      } else if (suiteSamples.length > 0) {
        seconds = median(suiteSamples)
        confidence = suiteSamples.length >= 3 ? "medium" : "low"
        source = "suite_history"
        samples = suiteSamples.length
      } else {
        const scaledSuite = historical.flatMap((run) => {
          const scale = workloadScale(run.app, run.suite, run.suiteArgs, app, suite, suiteArgs)
          if (scale === null) return []
          return run.models.flatMap((candidate) => modelRunSample(run, candidate).map((value) => value * scale))
        })
        if (scaledSuite.length > 0) {
          seconds = median(scaledSuite)
          confidence = "low"
          source = "scaled_suite_history"
          samples = scaledSuite.length
        } else {
          seconds = FALLBACK_SECONDS[`${app}/${suite}`] ?? 15 * 60
          if (app === "corrala" && suite === "llm") {
            seconds *= (CORRALA_CASES[corralaProfile(suiteArgs)] ?? 54) / 54
          }
          confidence = "low"
          source = "fallback"
          samples = 0
        }
      }
    }
  }
  const [lowerSeconds, upperSeconds] = ranges(seconds, confidence)
  return { model, seconds, lowerSeconds, upperSeconds, confidence, source, samples }
}

function setupEstimate(runs: BenchmarkRun[], app: string, suite: string, suiteArgs: string[]): number {
  const overheads = runs.flatMap((run) => {
    if (
      run.status !== "completed"
      || run.app !== app
      || run.suite !== suite
      || argsKey(run.suiteArgs) !== argsKey(suiteArgs)
      || !run.startedAt
      || !run.finishedAt
      || run.contaminatedAttempts > 0
    ) return []
    const total = durationSeconds(run.startedAt, run.finishedAt)
    if (total === null) return []
    const attemptSeconds = run.attempts.reduce((sum, attempt) => (
      sum + (durationSeconds(attempt.startedAt, attempt.finishedAt) ?? 0)
    ), 0)
    const overhead = total - attemptSeconds
    return overhead >= 0 && overhead <= 2 * 60 * 60 ? [overhead] : []
  })
  return overheads.length > 0 ? median(overheads) : 60
}

export function estimateBenchmarkTime(
  runs: BenchmarkRun[],
  app: string,
  suite: string,
  suiteArgs: string[],
  models: string[],
): BenchmarkTimeEstimate | null {
  if (!app || !suite || models.length === 0) return null
  const estimates = models.map((model) => modelEstimate(runs, app, suite, suiteArgs, model))
  const setupSeconds = setupEstimate(runs, app, suite, suiteArgs)
  const historicalModels = estimates.filter((item) => item.source !== "fallback").length
  const directModels = estimates.filter((item) => item.source === "model_history").length
  const confidence: EstimateConfidence = estimates.every(item => item.confidence === "low") ? "low" : directModels === models.length && estimates.every((item) => item.confidence === "high")
    ? "high"
    : historicalModels >= Math.ceil(models.length / 2) ? "medium" : "low"
  return {
    seconds: setupSeconds + estimates.reduce((sum, item) => sum + item.seconds, 0),
    lowerSeconds: setupSeconds + estimates.reduce((sum, item) => sum + item.lowerSeconds, 0),
    upperSeconds: setupSeconds + estimates.reduce((sum, item) => sum + item.upperSeconds, 0),
    setupSeconds,
    confidence,
    historicalModels,
    models: estimates,
  }
}

function usefulCurrentSeconds(run: BenchmarkRun, now: Date): number {
  if (!run.currentModel) return 0
  const attempts = run.attempts
    .filter((attempt) => attempt.model === run.currentModel)
    .sort((left, right) => left.attemptNumber - right.attemptNumber)
  let chainStart = 0
  attempts.forEach((attempt, index) => {
    if (attempt.status === "contaminated") chainStart = index + 1
  })
  return attempts.slice(chainStart).reduce((sum, attempt) => {
    const runningEnd = attempt.status === "running" && ["running", "pausing", "cancelling"].includes(run.status)
      ? now.toISOString()
      : attempt.finishedAt
    return sum + (durationSeconds(attempt.startedAt, runningEnd) ?? 0)
  }, 0)
}

export function estimateBenchmarkRemaining(
  runs: BenchmarkRun[],
  run: BenchmarkRun,
  now = new Date(),
): BenchmarkRemainingEstimate | null {
  if (["completed", "failed", "cancelled"].includes(run.status) || run.models.length === 0) return null

  const currentIndex = Math.min(run.currentModelIndex, run.models.length)
  const pendingModels = run.models.slice(run.currentModel ? currentIndex + 1 : currentIndex)
  const history = runs.filter(sample => matchesBenchmarkDestination(sample, run))
  const pending = estimateBenchmarkTime(history, run.app, run.suite, run.suiteArgs, pendingModels)
  let currentSeconds: number | null = null
  let confidence: EstimateConfidence = pending?.confidence ?? "low"

  if (run.currentModel) {
    const historical = modelEstimate(history, run.app, run.suite, run.suiteArgs, run.currentModel)
    const elapsed = usefulCurrentSeconds(run, now)
    let projected = historical.seconds
    const progress = run.testProgress
    if (progress && progress.completed > 0 && progress.total > 0 && elapsed > 0) {
      const observedProjection = elapsed / Math.min(1, progress.completed / progress.total)
      const observedWeight = Math.min(0.85, progress.completed / Math.min(progress.total, 10))
      projected = historical.seconds * (1 - observedWeight) + observedProjection * observedWeight
    }
    currentSeconds = Math.max(0, projected - elapsed)
    if (run.testProgress?.stage === "scoring" && currentSeconds < 30) currentSeconds = 30
    confidence = historical.confidence
  }

  return {
    currentSeconds,
    totalSeconds: (currentSeconds ?? 0)
      + (pending?.models.reduce((sum, item) => sum + item.seconds, 0) ?? 0)
      + (run.currentModel ? 0 : pending?.setupSeconds ?? 0),
    confidence,
  }
}

export function formatEstimatedDuration(seconds: number): string {
  const minutes = Math.max(1, Math.round(seconds / 60))
  if (minutes < 60) return `${minutes} min`
  const hours = Math.floor(minutes / 60)
  const remainder = minutes % 60
  return remainder === 0 ? `${hours} h` : `${hours} h ${remainder} min`
}
