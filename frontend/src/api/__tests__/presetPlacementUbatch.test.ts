import { describe, expect, it } from "vitest"

import { fromPresetPlacement, toPresetPlacement } from "@/api/models"

describe("ubatch_size del peldaño", () => {
  it("va y vuelve del servidor", () => {
    const p = toPresetPlacement({ n_cpu_moe: 15, mmap: false, ubatch_size: 2048, auto: true })
    expect(p?.ubatchSize).toBe(2048)
    expect(fromPresetPlacement(p)?.ubatch_size).toBe(2048)
  })

  it("sin él queda vacío", () => {
    const p = toPresetPlacement({ n_cpu_moe: 15 })
    expect(p?.ubatchSize).toBeNull()
    expect(fromPresetPlacement(p)?.ubatch_size).toBeNull()
  })
})
