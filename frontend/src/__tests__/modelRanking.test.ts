import { describe, expect, it } from "vitest"
import { paretoIds, scatterPointRows } from "@/pages/benchmarks/BenchmarkModelRanking"
import {
  backendComparison,
  buildModelRanking,
  capabilityRows,
  RANKING_PROFILES,
  powerLimitLabel,
  rankingFilterOptions,
  type ModelRankingRow,
} from "@/pages/benchmarks/modelRanking"
import type { BenchmarkRun } from "@/types"

function run(
  app: string,
  suite: string,
  profile: string,
  quality: number,
  options: { backend?: string; version?: string; gpu?: string; speed?: number; errors?: number; recordBackend?: boolean } = {},
): BenchmarkRun {
  const metrics = app === "corrala"
    ? { metrics: [{ model: profile, suite: "routing", runs: 10, status: "completed", quality: { pass_rate: quality, primary_rate: quality, errors: options.errors ?? 0 }, speed: { latency_s_p50: options.speed ?? 2 } }] }
    : app === "escriba"
      ? { [profile]: { status: "OK", transcript_size: "M", speed: { tok_s: options.speed ?? 50 }, quality: { default: { coverage: quality, precision: quality } } } }
      : app === "bfcl"
        ? { benchmark: "bfcl_v4", model: profile, status: "completed", metrics: { non_live_accuracy: quality, latency_s_p50: options.speed ?? 2 } }
        : app === "fulcrum"
          ? { benchmark: "fulcrum_orchestration", model: profile, status: "completed", cases: 5, metrics: { capability_rate: quality, perfect_rate: quality / 2, latency_s_p50: options.speed ?? 2 } }
          : { benchmark: "ifeval", model: profile, status: "completed", metrics: { strict_prompt_accuracy: quality, latency_s_p50: options.speed ?? 2 } }
  return {
    id: `${app}-${suite}-${profile}-${options.backend ?? "llama_cpp"}`,
    app,
    suite,
    revision: "revision-1",
    models: [profile],
    suiteArgs: [],
    status: "completed",
    phase: "completed",
    scheduleId: null,
    isBaseline: false,
    autoPause: true,
    pauseReason: null,
    currentModelIndex: 1,
    currentModel: null,
    testProgress: null,
    result: { [profile]: metrics },
    contaminatedAttempts: 0,
    error: null,
    externalActivityAt: null,
    createdAt: "2026-11-23T12:00:00Z",
    startedAt: "2026-11-23T12:00:01Z",
    finishedAt: "2026-11-23T12:01:00Z",
    attempts: [{
      id: `attempt-${app}-${profile}`,
      model: profile,
      attemptNumber: 1,
      status: "completed",
      environment: {
        software: { ocabra: options.version ?? "0.128.0" },
        model: { profile, backends: options.recordBackend === false ? [] : [options.backend ?? "llama_cpp"] },
        hardware: { gpus: [{ index: 0, name: options.gpu ?? "RTX 3090" }] },
        requests: { count: 10, errors: options.errors ?? 0 },
      },
      returnCode: 0,
      externalRequests: [],
      error: null,
      startedAt: "2026-11-23T12:00:01Z",
      finishedAt: "2026-11-23T12:01:00Z",
      result: metrics,
    }],
  }
}

const balanced = RANKING_PROFILES[0].weights

describe("global benchmark ranking", () => {
  it("combines the five quality dimensions and keeps model plus backend as identity", () => {
    const runs = [
      run("corrala", "llm", "qwen", 0.8),
      run("escriba", "llm", "qwen", 0.8),
      run("bfcl", "core", "qwen", 0.8),
      run("ifeval", "full", "qwen", 0.8),
      run("fulcrum", "orquestacion", "qwen", 0.8),
      run("bfcl", "core", "ollama/qwen", 0.9, { backend: "ollama" }),
      run("ifeval", "full", "ollama/qwen", 0.9, { backend: "ollama" }),
      run("corrala", "llm", "ollama/qwen", 0.9, { backend: "ollama" }),
    ]

    const ranking = buildModelRanking(runs, balanced)

    expect(ranking).toHaveLength(2)
    expect(ranking[0]).toMatchObject({ model: "qwen", backend: "llama_cpp", coverage: 5 / 6, eligible: true })
    // 0,8 en cinco de seis dimensiones (75 % del peso) + la velocidad (10 %).
    expect(ranking[0].score).toBeCloseTo(70)
    expect(ranking[1]).toMatchObject({ model: "qwen", backend: "ollama", coverage: 0.5, eligible: true })
    expect(ranking[1].score).toBeLessThan(ranking[0].score)
  })

  it("the node where a test ran is a detail of the cell, not another model", () => {
    const pod = { ...run("bfcl", "core", "qwen", 0.9), node: "ocabra-bench-1" }
    const ranking = buildModelRanking([pod, run("ifeval", "full", "qwen", 0.8), run("corrala", "llm", "qwen", 0.7)], balanced)
    expect(ranking).toHaveLength(1)
    expect(ranking[0].cells.bfcl).toMatchObject({ node: "ocabra-bench-1", label: "90 %" })
    expect(ranking[0].nodes).toEqual(expect.arrayContaining(["ocabra-bench-1", "hub"]))
  })

  it("scores Fulcrum orchestration by its capability rate", () => {
    const ranking = buildModelRanking([
      run("fulcrum", "orquestacion", "gestor", 0.9),
      run("ifeval", "full", "gestor", 0.9),
    ], balanced)

    expect(ranking[0].dimensions).toEqual(expect.arrayContaining(["fulcrum", "ifeval"]))
    expect(ranking[0].sources.find((source) => source.dimension === "fulcrum")?.quality).toBeCloseTo(90)
  })

  it("needs three tests to enter the classification", () => {
    const ranking = buildModelRanking([
      run("bfcl", "core", "partial", 1),
      run("ifeval", "full", "partial", 1),
      run("corrala", "llm", "covered", 0.6),
      run("ifeval", "full", "covered", 0.6),
      run("bfcl", "core", "covered", 0.6),
    ], balanced)

    expect(ranking.find((row) => row.model === "partial")).toMatchObject({ eligible: false, coverage: 1 / 3 })
    expect(ranking[0].model).toBe("covered")
  })

  it("merges legacy results without backend into the model's only known backend", () => {
    const ranking = buildModelRanking([
      run("bfcl", "core", "bonsai", 0.8, { recordBackend: false }),
      run("ifeval", "full", "bonsai", 0.8, { backend: "llamacpp_mks" }),
    ], balanced)

    expect(ranking).toHaveLength(1)
    expect(ranking[0]).toMatchObject({
      model: "bonsai",
      backend: "llamacpp_mks",
      dimensions: expect.arrayContaining(["bfcl", "ifeval"]),
    })
  })

  it("filters cohorts by the recorded oCabra version and GPU", () => {
    const runs = [
      run("bfcl", "core", "old", 0.7, { version: "0.127.0", gpu: "RTX 3060" }),
      run("ifeval", "full", "old", 0.7, { version: "0.127.0", gpu: "RTX 3060" }),
      run("bfcl", "core", "new", 0.8, { version: "0.128.0", gpu: "RTX 3090" }),
      run("ifeval", "full", "new", 0.8, { version: "0.128.0", gpu: "RTX 3090" }),
    ]

    const ranking = buildModelRanking(runs, balanced, { ocabraVersion: "0.128.0", hardware: "RTX 3090" })

    expect(ranking.map((row) => row.model)).toEqual(["new"])
  })

  it("identifies the quality-speed Pareto frontier", () => {
    const row = (id: string, measuredQuality: number, speedTokS: number): ModelRankingRow => ({
      id, model: id, profile: id, backend: "test", score: 0, quality: measuredQuality, measuredQuality,
      speedTokS, speedHardware: null, speed: 0, reliability: 100, coverage: 1, dimensions: ["bfcl", "ifeval", "corrala"],
      cells: {}, eligible: true, versions: [], outdated: {}, hardware: [], quantizations: [], nodes: [], sources: [],
      contributions: { corrala: 0, escriba: 0, bfcl: 0, ifeval: 0, fulcrum: 0, mapa: 0, speed: 0 },
    })
    expect([...paretoIds([row("balanced", 80, 80), row("slow", 90, 60), row("dominated", 70, 70)])].sort()).toEqual(["balanced", "slow"])
  })

  it("disambiguates the same model on two backends in the chart labels", () => {
    const rows = buildModelRanking([
      run("bfcl", "core", "same-model", 0.8, { backend: "llama_cpp" }),
      run("ifeval", "full", "same-model", 0.8, { backend: "llama_cpp" }),
      run("bfcl", "core", "ollama/same-model", 0.9, { backend: "ollama" }),
      run("ifeval", "full", "ollama/same-model", 0.9, { backend: "ollama" }),
    ], balanced)

    expect(scatterPointRows(rows).map((row) => row.pointLabel).sort()).toEqual([
      "same-model · llama_cpp",
      "same-model · ollama",
    ])
    expect(backendComparison(rows)).toHaveLength(1)
  })
})

describe("notas invalidadas", () => {
  it("Escriba sin claims válidos por culpa del modelo puntúa 0", () => {
    const failed = run("escriba", "llm", "qwen", 0.5)
    failed.result = { qwen: { qwen: { status: "OK", speed: { tok_s: 50 }, quality: { default: { claims: 0, valid_json: false, out_tokens: 16384 } } } } }
    const row = buildModelRanking([failed, run("ifeval", "full", "qwen", 0.8), run("bfcl", "core", "qwen", 0.8)], balanced)[0]
    expect(row.cells.escriba?.quality).toBe(0)
  })

  it("una ejecución que falló por otro modelo conserva las notas válidas", () => {
    const failed = { ...run("bfcl", "core", "qwen", 0.8), status: "failed" as const }
    const ranking = buildModelRanking([failed, run("ifeval", "full", "qwen", 0.8), run("corrala", "llm", "qwen", 0.8)], balanced)
    expect(ranking[0].dimensions).toContain("bfcl")
  })

  it("con tráfico ajeno que no competía cuenta la nota pero no la velocidad", () => {
    const busy = run("corrala", "llm", "qwen", 0.8, { speed: 3 })
    busy.attempts[0] = { ...busy.attempts[0], environment: { ...busy.attempts[0].environment, externalTraffic: { requests: 2, speedReliable: false } } }
    const row = buildModelRanking([busy, run("ifeval", "full", "qwen", 0.8), run("bfcl", "core", "qwen", 0.8)], balanced)[0]
    expect(row.dimensions).toContain("corrala")
    expect(row.speedTokS).toBeNull()
  })

  it("un intento con nota no válida deja paso a la medida válida anterior", () => {
    const valid = { ...run("ifeval", "full", "qwen", 0.8), id: "old", createdAt: "2026-11-20T12:00:00Z" }
    const broken = run("ifeval", "full", "qwen", 0.2)
    broken.attempts[0] = { ...broken.attempts[0], scoringIssue: { reason: "respuestas cortadas" } }
    const ranking = buildModelRanking([valid, broken, run("bfcl", "core", "qwen", 0.8), run("corrala", "llm", "qwen", 0.8)], balanced)
    expect(ranking[0].dimensions).toContain("ifeval")
    expect(buildModelRanking([broken, run("bfcl", "core", "qwen", 0.8)], balanced)[0].dimensions).not.toContain("ifeval")
  })

  it("solo compara notas de la versión vigente de cada benchmark", () => {
    const old = { ...run("corrala", "llm", "local", 0.9), id: "old", createdAt: "2026-11-20T12:00:00Z" }
    const nueva = { ...run("corrala", "llm", "nvidia", 0.7), id: "new", createdAt: "2026-12-01T12:00:00Z" }
    nueva.attempts[0] = { ...nueva.attempts[0], benchmarkVersion: "1.0" }
    const others = ["local", "nvidia"].flatMap((profile) => [run("ifeval", "full", profile, 0.8), run("bfcl", "core", profile, 0.8)])
    const ranking = buildModelRanking([old, nueva, ...others], balanced)
    const local = ranking.find((row) => row.model === "local")!
    const nvidia = ranking.find((row) => row.model === "nvidia")!
    expect(nvidia.dimensions).toContain("corrala")
    expect(local.dimensions).not.toContain("corrala")
    expect(local.outdated.corrala).toEqual({ measured: "sin versión", current: "1.0" })
    // Sin ninguna versión publicada todo sigue comparando como antes.
    expect(buildModelRanking([old, ...others], balanced).find((row) => row.model === "local")!.dimensions).toContain("corrala")
  })

  it("una ejecución con scoringIssue no entra en el ranking", () => {
    const broken = { ...run("bfcl", "core", "qwen", 0.2), scoringIssue: { reason: "x", fixedIn: "0.137.0" } }
    const ranking = buildModelRanking([broken, run("ifeval", "full", "qwen", 0.8), run("corrala", "llm", "qwen", 0.8)], balanced)
    expect(ranking[0].dimensions).not.toContain("bfcl")
  })
})

describe("hardware en la nube", () => {
  it("la misma GPU en Community y en Secure son hardware distinto", () => {
    const pod = (cloudType: "COMMUNITY" | "SECURE", quality: number) => {
      const base = run("ifeval", "full", `m-${cloudType}`, quality, { gpu: "RTX 4090" })
      base.attempts[0].environment.node = { name: "pod", cloud: { cloudType } }
      return base
    }
    const options = rankingFilterOptions([pod("COMMUNITY", 0.8), pod("SECURE", 0.9)])
    expect(options.hardware).toEqual(["RTX 4090 · Community Cloud", "RTX 4090 · Secure Cloud"])
  })
})


describe("BFCL simple_python", () => {
  it("puntúa por la precisión simple, no por la media non-live", () => {
    const simple = run("bfcl", "simple_python", "g", 0.93)
    simple.result.g = { benchmark: "bfcl_v4", model: "g", status: "completed", primary_metric: "simple_accuracy",
      metrics: { simple_accuracy: 0.93, non_live_accuracy: 0.077, latency_s_p50: 2 } }
    const ranking = buildModelRanking([simple, run("ifeval", "full", "g", 0.9)], balanced)
    expect(ranking[0].sources.find((source) => source.dimension === "bfcl")?.quality).toBeCloseTo(93)
  })
})

it("usa velocidad dedicada, excluye la criba y muestra la recuperación exacta", () => {
  const speed = run("ocabra", "velocidad", "m", 0)
  speed.result.m = { benchmark: "speed", metrics: { decode_tok_s: 77 } }
  const docs = run("ocabra", "documentos", "m", 0)
  docs.result.m = { benchmark: "documents", metrics: { retrieval_accuracy: 2 / 3 } }
  const sources = run("ocabra", "fuentes", "m", 0)
  sources.result.m = { benchmark: "sources", metrics: { grounded_accuracy: 0.5, abstention_accuracy: 1 } }
  const short = run("ocabra", "criba_fuentes", "m", 0)
  short.result.m = { benchmark: "screen_sources", metrics: { grounded_accuracy: 1, abstention_accuracy: 0 } }
  const runs = [speed, docs, sources, short, run("ifeval", "criba", "m", 1), run("escriba", "llm", "m", 0.8)]
  const rows = buildModelRanking(runs, RANKING_PROFILES[0].weights)
  expect(rows[0].speedTokS).toBe(77)
  expect(capabilityRows(runs, rows)[0].values).toEqual([
    expect.closeTo(0.8), 2 / 3, undefined, undefined, undefined, 0.5, 1,
    undefined, undefined, undefined, undefined, undefined, undefined,
  ])
})

it("integra el mapa complementario en la nota y desglosa sus seis capacidades", () => {
  const mapped = run("ocabra", "capacidades", "m", 0)
  mapped.result.m = { benchmark: "capabilities", model: "m", status: "completed", metrics: {
    overall_accuracy: 0.75,
    structured_output_accuracy: 1,
    quantitative_reasoning_accuracy: 2 / 3,
    long_context_reasoning_accuracy: 1 / 3,
    conversational_state_accuracy: 1,
    agentic_security_accuracy: 2 / 3,
    spanish_robustness_accuracy: 1,
  } }
  const rows = buildModelRanking([mapped, run("ifeval", "full", "m", 0.8), run("bfcl", "core", "m", 0.7)], balanced)

  expect(rows[0].cells.mapa).toMatchObject({ quality: 0.75, label: "75 %" })
  expect(capabilityRows([mapped], rows)[0].values.slice(7)).toEqual([1, 2 / 3, 1 / 3, 1, 2 / 3, 1])
})

it("compara una suite externa con el hub y conserva la identidad de cada proveedor", () => {
  const local = run("ifeval", "full", "model", 0.4)
  const external = run("ifeval", "full", "model", 0.7, {backend: "API · proveedor"})
  external.attempts[0].environment.provider = {id: "provider-id", name: "proveedor", host: "example.invalid"}
  const speed = run("ocabra", "velocidad", "model", 0, {backend: "API · proveedor"})
  speed.result.model = { benchmark: "speed", metrics: { decode_tok_s: 77 } }
  speed.attempts[0].environment.provider = external.attempts[0].environment.provider
  const rows = buildModelRanking([local, external, speed], RANKING_PROFILES[0].weights)
  expect(rows).toHaveLength(2)
  const remote = rows.find(row => row.id === "model::provider-id")
  expect(remote?.cells.ifeval?.quality).toBe(0.7)
  expect(remote?.speedTokS).toBe(77)
  expect(remote?.nodes).toEqual(["proveedor"])
})

it("shows a non-factory power limit and the measured quantization", () => {
  const limited = run("ifeval", "full", "gemma4:26b", 0.8)
  const stock = run("bfcl", "core", "gemma4:26b", 0.7)
  const gpu = { index: 0, powerDefaultLimitW: 370 }
  limited.attempts[0].environment.model!.snapshot = {
    weights: { format: "gguf", quantization: "Q4_K_M" },
    machine: { gpus: [{ ...gpu, powerLimitW: 305 }] },
  }
  stock.attempts[0].environment.model!.snapshot = {
    weights: { format: "gguf", quantization: "IQ4_XS" },
    machine: { gpus: [{ ...gpu, powerLimitW: 370 }] },
  }
  expect(powerLimitLabel(limited.attempts[0], 0)).toBe("305 W")
  expect(powerLimitLabel(stock.attempts[0], 0)).toBeNull()
  expect(powerLimitLabel(run("ifeval", "full", "x", 1).attempts[0], 0)).toBeNull()

  const [row] = buildModelRanking([limited, stock], balanced)
  expect(row.hardware.sort()).toEqual(["RTX 3090", "RTX 3090 (305 W)"])
  expect(row.quantizations.sort()).toEqual(["IQ4_XS", "Q4_K_M"])
})
