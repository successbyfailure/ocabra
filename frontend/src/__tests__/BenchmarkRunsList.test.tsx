import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { BenchmarkRunsList } from "@/pages/benchmarks/BenchmarkRunsList"
import type { BenchmarkRun } from "@/types"

function run(id: string, extra: Partial<BenchmarkRun> = {}): BenchmarkRun {
  return {
    id, app: "ifeval", suite: "criba", revision: "r", models: ["modelo-a", "modelo-b"],
    suiteArgs: [], status: "completed", phase: "completed", scheduleId: null, isBaseline: false,
    autoPause: true, pauseReason: null, currentModelIndex: 2, currentModel: null, testProgress: null,
    result: {}, contaminatedAttempts: 0, error: null, externalActivityAt: null,
    createdAt: "2026-11-30T00:00:00Z", startedAt: "2026-11-30T00:00:00Z",
    finishedAt: "2026-11-30T00:10:00Z", attempts: [], batchId: "battery", ...extra,
  } as BenchmarkRun
}

describe("tarjeta colapsada de un lote", () => {
  it("muestra estado, progreso, totales y tiempos sin abrir el detalle", () => {
    const completed = run("done")
    const active = run("active", {
      app: "bfcl", suite: "criba_mixta", status: "running", currentModelIndex: 0,
      currentModel: "modelo-a", finishedAt: null,
      testProgress: { completed: 5, total: 10, unit: "casos", stage: "generating", updatedAt: "2026-11-30T00:05:00Z" },
    })
    render(<BenchmarkRunsList runs={[completed, active]} renderRun={() => <div>detalle interno</div>} />)

    expect(screen.getAllByText("en curso").length).toBeGreaterThan(0)
    expect(screen.getByText("Progreso total")).toBeTruthy()
    expect(screen.getByText("63 %")).toBeTruthy()
    expect(screen.getByText("1/2", { selector: "span" })).toBeTruthy()
    expect(screen.getByText("2/4", { selector: "span" })).toBeTruthy()
    expect(screen.getByText("transcurrido")).toBeTruthy()
    expect(screen.getByText("restante")).toBeTruthy()
    expect(screen.queryByText("detalle interno")).toBeNull()
  })
})
