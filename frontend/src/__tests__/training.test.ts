import { describe, expect, it } from "vitest"
import { curveRows } from "@/pages/training/TrainingJobDetail"
import { podCostCap } from "@/pages/training/TrainingJobDialog"
import { statsTable } from "@/pages/training/TrainingDatasets"
import { elapsed, jobProgressPct } from "@/pages/training/trainingFormat"
import type { CloudGpuType, TrainingJob } from "@/types"

const job = (extra: Partial<TrainingJob>): TrainingJob => ({
  id: "j", name: "n", datasetId: null, baseModel: "b", servedModelId: null, params: {}, target: "local",
  targetSpec: { gpu: 1 }, status: "running", phase: null, progress: null, curve: null, report: null,
  artifacts: null, profileId: null, podId: null, costPerHr: null, error: null, createdAt: null,
  startedAt: null, finishedAt: null, ...extra,
})

describe("entrenamiento", () => {
  it("junta loss y eval por paso para la gráfica", () => {
    expect(curveRows({ loss: [[10, 1.2], [20, 1.0]], eval_loss: [[20, 1.1]] })).toEqual([
      { step: 10, loss: 1.2 },
      { step: 20, loss: 1.0, eval_loss: 1.1 },
    ])
    expect(curveRows(null)).toEqual([])
  })

  it("calcula el progreso y el tiempo", () => {
    expect(jobProgressPct(job({ progress: { step: 50, total_steps: 200 } }))).toBe(25)
    expect(jobProgressPct(job({ progress: null }))).toBeNull()
    expect(jobProgressPct(job({ status: "completed" }))).toBe(100)
    expect(elapsed("2026-12-03T00:00:00Z", "2026-12-03T01:05:00Z")).toBe("1 h 5 min")
    expect(elapsed(null, null)).toBe("")
  })

  it("acota el coste del pod con el tope de horas", () => {
    const gpu = { price_secure: 0.59, price_community: 0.35 } as CloudGpuType
    expect(podCostCap(gpu, "SECURE", 6)).toBeCloseTo(3.54)
    expect(podCostCap(gpu, "COMMUNITY", 2)).toBeCloseTo(0.7)
    expect(podCostCap(undefined, "SECURE", 6)).toBeNull()
  })

  it("monta la tabla por fuente si stats la trae", () => {
    const table = statsTable({ by_source: { "nvidia/When2Call": { read: 100, kept: 80, note: "x" } } })
    expect(table?.columns).toEqual(["read", "kept"])
    expect(table?.rows[0][0]).toBe("nvidia/When2Call")
    expect(statsTable({ total: 3 })).toBeNull()
  })
})
