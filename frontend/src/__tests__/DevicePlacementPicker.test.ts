import { describe, expect, it } from "vitest"
import { assessPlacement } from "@/components/explore/DevicePlacementPicker"

const RTX = [
  { index: 0, name: "NVIDIA GeForce RTX 3060", totalVramMb: 12288 },
  { index: 1, name: "NVIDIA GeForce RTX 3090", totalVramMb: 24576 },
]
const M1660 = [{ index: 0, name: "NVIDIA GeForce GTX 1660", totalVramMb: 6144 }]

describe("assessPlacement", () => {
  it("cabe en la grande y con dos GPU anuncia el peldaño extendido", () => {
    const a = assessPlacement(17, RTX, [0, 1], false)
    expect(a.verdict).toBe("fits_one")
    expect(a.message).toContain("RTX 3090")
    expect(a.message).toContain("2 GPU")
    expect(a.canInstall).toBe(true)
  })

  it("solo cabe repartido entre las dos", () => {
    expect(assessPlacement(30, RTX, [0, 1], false).verdict).toBe("split")
  })

  it("no cabe sin la CPU: avisa pero deja descargar (es una estimación)", () => {
    const sin = assessPlacement(17, M1660, [0], false)
    expect(sin.verdict).toBe("needs_cpu")
    expect(sin.canInstall).toBe(true)
    expect(sin.warning).toBe(true)
    const con = assessPlacement(17, M1660, [0], true)
    expect(con.canInstall).toBe(true)
  })

  it("Bonsai 9B (2,4 GB de pesos) cabe en el presupuesto de una 1660 de 6 GB", () => {
    const budget = { gpus: [{ index: 0, name: "GTX 1660", totalMb: 6144, budgetMb: 4265 }], ramTotalMb: 32010, ramAvailableMb: 19467 }
    expect(assessPlacement(2.381, M1660, [0], false, budget).verdict).toBe("fits_one")
    // Con el tamaño de la página (pesos + proyector de visión) salía «needs_cpu».
    expect(assessPlacement(3.2, M1660, [0], false, budget).verdict).toBe("needs_cpu")
  })

  it("sin dispositivos no deja instalar", () => {
    expect(assessPlacement(4, RTX, [], false).canInstall).toBe(false)
    expect(assessPlacement(4, RTX, [], true).verdict).toBe("cpu_only")
  })

  it("sin tamaño conocido deja decidir al servidor", () => {
    expect(assessPlacement(null, RTX, [1], false).verdict).toBe("unknown")
  })
})

describe("CPU-only server", () => {
  const budget = { gpus: [], ramTotalMb: 32768, ramAvailableMb: 20480 }
  it("judges fit against RAM and picks the default when it fits", async () => {
    const { variantFit, pickBestVariant } = await import("@/components/explore/DevicePlacementPicker")
    expect(variantFit(5, [], budget)).toBe("ram")
    expect(variantFit(40, [], budget)).toBe("too_big")
    const variants = [
      { id: "big", sizeGb: 30 },
      { id: "def", sizeGb: 5, isDefault: true },
      { id: "mid", sizeGb: 12 },
    ]
    expect(pickBestVariant(variants, [], budget)).toBe("def")
    expect(pickBestVariant([{ id: "a", sizeGb: 30, isDefault: true }, { id: "b", sizeGb: 12 }], [], budget)).toBe("b")
  })
})
