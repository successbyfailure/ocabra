import { describe, expect, it } from "vitest"
import { benchmarkSuiteKeyLabel, benchmarkSuiteLabel } from "@/pages/benchmarks/benchmarkLabels"

describe("benchmark suite labels", () => {
  it("translates the public benchmark batteries to task-oriented names", () => {
    expect(benchmarkSuiteLabel("bfcl", "criba_mixta")).toBe("Herramientas · criba")
    expect(benchmarkSuiteKeyLabel("ocabra/velocidad")).toBe("Velocidad y concurrencia")
    expect(benchmarkSuiteKeyLabel("ocabra/velocidad_embeddings")).toBe("Velocidad de embeddings")
  })

  it("keeps unknown suites identifiable without exposing snake case", () => {
    expect(benchmarkSuiteLabel("custom", "long_context")).toBe("custom · long context")
  })
})
