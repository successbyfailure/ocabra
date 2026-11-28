import { describe, expect, it } from "vitest"
import { groupRuns, headline } from "@/pages/benchmarks/BenchmarkRunsList"
import type { BenchmarkRun } from "@/types"

function run(id: string, app: string, extra: Partial<BenchmarkRun> = {}): BenchmarkRun {
  return {
    id, app, suite: "quick", revision: "r", models: ["m"], suiteArgs: [], status: "completed", phase: "completed",
    scheduleId: null, isBaseline: false, autoPause: true, pauseReason: null, currentModelIndex: 1, currentModel: null,
    testProgress: null, result: {}, contaminatedAttempts: 0, error: null, externalActivityAt: null,
    createdAt: "2026-11-28T00:00:00Z", startedAt: null, finishedAt: null, attempts: [], ...extra,
  } as BenchmarkRun
}

describe("lista de ejecuciones", () => {
  it("agrupa las pruebas de una batería y pone primero las que están en curso", () => {
    const groups = groupRuns([
      run("a", "ifeval", { batchId: "b1" }),
      run("b", "bfcl", { batchId: "b1" }),
      run("c", "corrala", { createdAt: "2026-11-27T00:00:00Z", status: "running" }),
    ])
    expect(groups.map((group) => group.runs.length)).toEqual([1, 2])
    expect(groups[0].active).toBe(true)
  })

  it("muestra la métrica principal de cada prueba, no la primera que haya", () => {
    const fulcrum = run("f", "fulcrum", { result: { m: { benchmark: "fulcrum_orchestration", model: "m", status: "completed", metrics: { cola_rate: 1, capability_rate: 0.93 } } } })
    expect(headline(fulcrum)).toBe("93.0%")
    const escriba = run("e", "escriba", { result: { m: { m: { status: "OK", speed: { tok_s: 50 }, quality: { default: { claims: 30, valid_json: true } } } } } })
    expect(headline(escriba)).toBe("sin nota")
    expect(headline(run("x", "ifeval", { result: { a: {}, b: {} } }))).toBe("2 modelos")
  })
})
