// @vitest-environment jsdom
import { render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

const { modelChurn } = vi.hoisted(() => ({ modelChurn: vi.fn() }))
vi.mock("@/api/client", () => ({ api: { modelChurn } }))
// recharts needs a real layout; the chart itself is not under test here.
vi.mock("recharts", async () => {
  const Stub = ({ children }: { children?: React.ReactNode }) => <div>{children}</div>
  return {
    ResponsiveContainer: Stub,
    BarChart: Stub,
    Bar: () => null,
    CartesianGrid: () => null,
    Legend: () => null,
    Tooltip: () => null,
    XAxis: () => null,
    YAxis: () => null,
  }
})

import { ModelChurnPanel } from "@/components/stats/ModelChurnPanel"

describe("ModelChurnPanel", () => {
  it("shows totals, who evicts whom and per-model swaps", async () => {
    modelChurn.mockResolvedValue({
      bucket: "hour",
      swapWindowMin: 10,
      shortResidencyS: 120,
      totals: {
        loads: 15, failedLoads: 1, rejectedLoads: 4, loadSeconds: 1500, weightsGb: 260.5,
        diskReadGb: 12.3, unloads: 14, evictions: 11, swaps: 6, shortStays: 3, avgRequestsPerLoad: 2.4,
      },
      unloadReasons: [{ reason: "vram_pressure", count: 11 }],
      pairs: [{ by: "llamacpp_mks/ornith-1.5:35b", victim: "llamacpp_mks/gemma4:26b", count: 5 }],
      models: [
        {
          model: "llamacpp_mks/gemma4:26b", loads: 6, failedLoads: 0, rejectedLoads: 0, loadSeconds: 300,
          avgLoadSeconds: 50, weightsGb: 100, diskReadGb: 2, unloads: 6, evicted: 5, evictedOthers: 1,
          swaps: 4, avgResidencyMin: 3, avgRequestsPerLoad: 1.5, medianRequestsPerLoad: 1, shortStays: 2,
        },
      ],
      series: [{ t: "2026-12-11T05:00:00Z", loads: 4, failedLoads: 0, loadSeconds: 200, evictions: 3 }],
    })
    render(<ModelChurnPanel from="a" to="b" />)
    expect(await screen.findByText("Cargas y expulsiones de modelos")).toBeTruthy()
    expect(screen.getByText("15")).toBeTruthy()
    expect(screen.getByText("25 min")).toBeTruthy() // 1500 s loading
    expect(screen.getByText("Presión de VRAM (otro modelo necesitaba sitio)")).toBeTruthy()
    expect(screen.getByText("llamacpp_mks/ornith-1.5:35b")).toBeTruthy()
    expect(screen.getAllByText("llamacpp_mks/gemma4:26b").length).toBe(2)
  })
})
